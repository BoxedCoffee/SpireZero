from __future__ import annotations

import argparse
import collections
import os
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.distributed import copy_weights_from_shared, copy_weights_to_shared, make_shared_state
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.mcts import NeuralMCTS
from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict
from spirezero.ppo_learner import PPOConfig, PPOLearner
from spirezero.self_play import _pi_from_visits, _sample_action
from spirezero.self_play_act1 import ACT1_FLOOR_LIMIT, Act1Episode, _alloc_v2_bufs, _build_tensors, _fill_v2, _obs_v1
from spirezero.self_play_act1 import compute_act1_returns
from spirezero.self_play_combat import Transition


def _load_model(path: str, *, device: torch.device) -> PolicyValueNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = None
    if isinstance(ckpt, dict):
        state = ckpt.get("model_state")
        if not isinstance(state, dict):
            state = ckpt.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint missing model weights: {path}")
    model = PolicyValueNet().to(device)
    load_policy_value_net_state_dict(model, state, strict=False)
    model.eval()
    return model


@dataclass
class StrategyMCTSConfig:
    num_simulations: int = 100
    c_puct: float = 1.25
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.0
    visit_temperature: float = 0.0
    sample_actions: bool = False


def play_act1_episode_strategy_mcts(
    *,
    env: LightspeedSimEnv,
    strategy_model: PolicyValueNet,
    combat_model: PolicyValueNet,
    device: torch.device,
    seed: int,
    char_class: str,
    ascension: int,
    max_steps: int,
    mcts_cfg: StrategyMCTSConfig,
) -> Act1Episode:
    episode = Act1Episode(seed=int(seed))
    env.reset_tensor_v1(seed=int(seed), character_class=str(char_class), ascension=int(ascension))

    v2 = _alloc_v2_bufs()
    obs0 = _obs_v1(env)
    episode.hp_start = int(obs0.get("current_hp") or 80)
    episode.floor_reached = int(obs0.get("floor") or 0)

    rng = np.random.RandomState(int(seed))

    strategy_model.eval()
    combat_model.eval()

    last_seen_floor = int(obs0.get("floor") or 0)
    steps = 0

    while steps < int(max_steps):
        obs = _obs_v1(env)
        if env.is_terminal(obs):
            break

        floor = int(obs.get("floor") or 0)
        if floor >= int(ACT1_FLOOR_LIMIT):
            episode.act1_complete = True
            break

        in_combat = isinstance(obs.get("combat_state"), dict) and str(obs.get("screen_type", "NONE")).upper() == "NONE"

        legal_mask = get_legal_action_mask(obs)
        legal = np.flatnonzero(legal_mask)
        if legal.size == 0:
            break

        if in_combat:
            supports_clone = callable(getattr(env._sim, "clone", None))
            root_bytes: bytes | None = None
            if not supports_clone:
                try:
                    root_bytes = env._sim.save_state_to_bytes()
                except Exception:
                    root_bytes = None

            if root_bytes is None and not supports_clone:
                action = int(legal[0])
            else:
                mcts = NeuralMCTS(
                    sim=env._sim,
                    model=combat_model,
                    c_puct=float(mcts_cfg.c_puct),
                    dirichlet_alpha=float(mcts_cfg.dirichlet_alpha),
                    dirichlet_epsilon=float(mcts_cfg.dirichlet_epsilon),
                    rng=rng,
                )
                root = mcts.run(root_state_bytes=root_bytes, num_simulations=int(mcts_cfg.num_simulations))
                pi = _pi_from_visits(root, temperature=float(mcts_cfg.visit_temperature)) if root.children else np.zeros((DEFAULT_ACTION_SPACE_CONFIG.size,), dtype=np.float32)
                pi = pi * legal_mask.astype(np.float32)
                s = float(pi.sum())
                if s <= 0.0:
                    pi = np.zeros((DEFAULT_ACTION_SPACE_CONFIG.size,), dtype=np.float32)
                    pi[legal] = 1.0 / float(legal.size)
                else:
                    pi = pi / s

                action = _sample_action(pi, rng) if bool(mcts_cfg.sample_actions) else int(pi.argmax())
                if root_bytes is not None:
                    env._sim.load_state_from_bytes(root_bytes)

            try:
                env.step_tensor_v1(int(action))
            except Exception:
                candidates = legal[legal <= int(DEFAULT_ACTION_SPACE_CONFIG.end_turn_index)]
                if candidates.size == 0:
                    break
                env.step_tensor_v1(int(candidates[0]))

            steps += 1
            continue

        _fill_v2(env, v2)
        tensors = _build_tensors(env, v2, device)

        with torch.no_grad():
            logits_t, value_t = strategy_model(**tensors)
        logits = logits_t.squeeze(0)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
        mask_t = torch.from_numpy(legal_mask).to(device)
        logits = logits.masked_fill(~mask_t, float("-inf"))
        probs = torch.softmax(logits, dim=-1)

        if torch.isfinite(probs).all() and float(probs.sum().item()) > 0.0:
            action_t = torch.multinomial(probs, 1)
            action = int(action_t.item())
            log_prob = float(torch.log(probs[action_t]).item())
        else:
            action = int(legal[0])
            log_prob = 0.0

        value = float(value_t.detach().cpu().numpy().reshape(-1)[0])

        episode.transitions.append(
            Transition(
                obs_tensors={k: v.detach().cpu() for k, v in tensors.items()},
                action=int(action),
                log_prob=float(log_prob),
                value=float(value),
                reward=0.0,
                done=False,
                legal_mask=legal_mask.astype(np.bool_),
                heuristic_action=0,
            )
        )

        try:
            env.step_tensor_v1(int(action))
        except Exception:
            try:
                env.step_tensor_v1(int(legal[0]))
            except Exception:
                break

        next_obs = _obs_v1(env)
        next_floor = int(next_obs.get("floor") or 0)
        if next_floor > last_seen_floor:
            episode.floor_reached = max(int(episode.floor_reached), int(next_floor))
            last_seen_floor = int(next_floor)

        steps += 1

    episode.steps = int(steps)
    end_obs = _obs_v1(env)
    episode.hp_end = int(end_obs.get("current_hp") or 0)
    episode.gold_end = int(end_obs.get("gold") or 0)
    episode.terminal_screen = str(end_obs.get("screen_type", ""))
    if episode.transitions:
        episode.transitions[-1].done = True
        if env.is_terminal(end_obs):
            st = str(end_obs.get("screen_type", "NONE")).upper()
            terminal = -1.0 if st == "GAME_OVER" else 1.0
        else:
            terminal = 1.0 if bool(episode.act1_complete) else 0.0
        episode.transitions[-1].reward = float(terminal)

    return episode


def _worker_fn(
    *,
    worker_id: int,
    shared_state: dict,
    version_counter: Any,
    stop_flag: Any,
    episode_queue: mp.Queue,
    strategy_checkpoint: str,
    combat_checkpoint: str,
    char_class: str,
    ascension: int,
    max_steps: int,
    seed_offset: int,
    mcts_cfg: StrategyMCTSConfig,
) -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    os.environ.setdefault("STS_ENV_QUARANTINE", "1")

    device = torch.device("cpu")
    env = LightspeedSimEnv()

    combat_model = _load_model(combat_checkpoint, device=device)
    for p in combat_model.parameters():
        p.requires_grad_(False)

    strategy_model = _load_model(strategy_checkpoint, device=device)

    quarantine = os.environ.get("STS_ENV_QUARANTINE", "1").strip().lower() in {"1", "true", "yes"}
    recycle_every = int(os.environ.get("STS_ENV_RECYCLE_EVERY", "0") or 0)
    episodes_since_reset = 0

    def _dispose_env(old_env: LightspeedSimEnv) -> None:
        sim = getattr(old_env, "_sim", None)
        if sim is None:
            return
        for name in ("close", "shutdown", "terminate", "destroy"):
            fn = getattr(sim, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break

    last_version = -1
    seed_base = int(worker_id) * 200_000 + int(seed_offset)
    local_seed = seed_base

    while not bool(stop_flag.value):
        current_version = int(version_counter.value)
        if current_version != last_version:
            copy_weights_from_shared(strategy_model, shared_state)
            last_version = current_version

        try:
            if recycle_every > 0 and episodes_since_reset >= recycle_every:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0

            ep = play_act1_episode_strategy_mcts(
                env=env,
                strategy_model=strategy_model,
                combat_model=combat_model,
                device=device,
                seed=int(local_seed),
                char_class=str(char_class),
                ascension=int(ascension),
                max_steps=int(max_steps),
                mcts_cfg=mcts_cfg,
            )
            ep.worker_id = int(worker_id)
            episode_queue.put(ep)
            episodes_since_reset += 1
        except Exception:
            if quarantine:
                try:
                    new_env = LightspeedSimEnv()
                    _dispose_env(env)
                    env = new_env
                    episodes_since_reset = 0
                except Exception:
                    pass
            episode_queue.put(None)

        local_seed += 1
        if local_seed > seed_base + 1_000_000:
            local_seed = seed_base


def _ppo_update_act1(learner: PPOLearner, episodes: list[Act1Episode], gamma: float, lam: float) -> dict[str, float]:
    for ep in episodes:
        learner._win_history.append(1 if ep.act1_complete else 0)
    if len(learner._win_history) > learner.cfg.win_rate_window:
        learner._win_history = learner._win_history[-learner.cfg.win_rate_window:]
    learner._win_rate = sum(learner._win_history) / len(learner._win_history) if learner._win_history else 0.0

    all_transitions: list[Transition] = []
    all_advantages: list[float] = []
    all_returns: list[float] = []

    for ep in episodes:
        if not ep.transitions:
            continue
        advantages, returns = compute_act1_returns(ep, gamma=gamma, lam=lam)
        all_transitions.extend(ep.transitions)
        all_advantages.extend(advantages)
        all_returns.extend(returns)

    if not all_transitions:
        return {}

    return learner.update_from_transitions(transitions=all_transitions, advantages=all_advantages, returns=all_returns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--episodes-per-update", type=int, default=32)
    ap.add_argument("--queue-mult", type=int, default=20)
    ap.add_argument("--max-episodes", type=int, default=100_000)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--char-class", default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)

    ap.add_argument("--strategy-init-from", type=str, required=True)
    ap.add_argument("--combat-checkpoint", type=str, required=True)

    ap.add_argument("--checkpoint", type=str, default="checkpoints/strategy_mcts_latest.pt")
    ap.add_argument("--log-dir", type=str, default="runs/run_strategy_mcts")

    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--c-entropy", type=float, default=0.02)
    ap.add_argument("--c-value", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.97)

    ap.add_argument("--num-simulations", type=int, default=100)
    ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-epsilon", type=float, default=0.0)
    ap.add_argument("--visit-temperature", type=float, default=0.0)

    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=42)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mcts_cfg = StrategyMCTSConfig(
        num_simulations=int(args.num_simulations),
        c_puct=float(args.c_puct),
        dirichlet_alpha=float(args.dirichlet_alpha),
        dirichlet_epsilon=float(args.dirichlet_epsilon),
        visit_temperature=float(args.visit_temperature),
        sample_actions=False,
    )

    ppo_cfg = PPOConfig(
        lr=float(args.lr),
        clip_eps=float(args.clip_eps),
        c_entropy=float(args.c_entropy),
        c_value=float(args.c_value),
        c_bc_max=0.0,
        epochs_per_batch=int(args.epochs),
        minibatch_size=int(args.minibatch),
        gamma=float(args.gamma),
        lam=float(args.lam),
        win_rate_window=200,
    )

    strategy_model = _load_model(str(args.strategy_init_from), device=device)
    learner = PPOLearner(model=strategy_model, config=ppo_cfg, device=device)

    shared_state = make_shared_state(PolicyValueNet())
    copy_weights_to_shared(strategy_model.to(torch.device("cpu")), shared_state)

    version_counter = mp.Value("i", 0)
    stop_flag = mp.Value("b", 0)

    episode_queue: mp.Queue = mp.Queue(maxsize=max(1, int(args.num_workers) * int(args.queue_mult)))

    workers: list[mp.Process] = []
    for wid in range(int(args.num_workers)):
        p = mp.Process(
            target=_worker_fn,
            kwargs={
                "worker_id": int(wid),
                "shared_state": shared_state,
                "version_counter": version_counter,
                "stop_flag": stop_flag,
                "episode_queue": episode_queue,
                "strategy_checkpoint": str(args.strategy_init_from),
                "combat_checkpoint": str(args.combat_checkpoint),
                "char_class": str(args.char_class),
                "ascension": int(args.ascension),
                "max_steps": int(args.max_steps),
                "seed_offset": int(args.seed_offset),
                "mcts_cfg": mcts_cfg,
            },
            daemon=True,
            name=f"strategy_mcts_worker_{wid}",
        )
        p.start()
        workers.append(p)
        print("Spawned worker", wid, "pid=", p.pid, flush=True)

    log_dir = str(args.log_dir)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=log_dir)

    episodes_seen = 0
    updates = 0
    recent: collections.deque[int] = collections.deque(maxlen=50)

    ckpt_path = Path(str(args.checkpoint))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        while episodes_seen < int(args.max_episodes):
            batch_eps: list[Act1Episode] = []
            while len(batch_eps) < int(args.episodes_per_update):
                try:
                    item = episode_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                if item is None:
                    continue
                batch_eps.append(item)

            episodes_seen += len(batch_eps)

            metrics = _ppo_update_act1(learner, batch_eps, gamma=float(args.gamma), lam=float(args.lam))
            if metrics:
                updates += 1
                writer.add_scalar("PPO/Policy", float(metrics.get("policy", 0.0)), learner.step)
                writer.add_scalar("PPO/Value", float(metrics.get("value", 0.0)), learner.step)
                writer.add_scalar("PPO/Entropy", float(metrics.get("entropy", 0.0)), learner.step)
                writer.add_scalar("PPO/KL", float(metrics.get("approx_kl", 0.0)), learner.step)
                writer.add_scalar("PPO/WinRate", float(metrics.get("win_rate", 0.0)), learner.step)

            for ep in batch_eps:
                recent.append(1 if ep.act1_complete else 0)

            if recent:
                act1_rate = float(sum(recent)) / float(len(recent))
                writer.add_scalar("Episode/Act1_Rate_50", act1_rate, episodes_seen)

            copy_weights_to_shared(strategy_model.to(torch.device("cpu")), shared_state)
            version_counter.value = int(version_counter.value) + 1

            if int(args.save_every) > 0 and episodes_seen % int(args.save_every) == 0:
                torch.save(
                    {
                        "model_state": strategy_model.state_dict(),
                        "ppo_step": int(learner.step),
                        "episodes": int(episodes_seen),
                        "win_rate": float(learner.win_rate),
                    },
                    str(ckpt_path),
                )

            if updates % 10 == 0:
                print(
                    f"[StrategyMCTS] episodes={episodes_seen} ppo_step={learner.step} win_rate={learner.win_rate:.3f}",
                    flush=True,
                )

    except KeyboardInterrupt:
        stop_flag.value = 1
    finally:
        stop_flag.value = 1
        for p in workers:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
        writer.flush()
        writer.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
