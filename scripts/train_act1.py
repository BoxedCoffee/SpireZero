"""scripts/train_act1.py

Stage 3 PPO training on full Act 1 runs.

Loads combat_final.pt (the combat-curriculum checkpoint) and continues
training on complete Act 1 episodes — teaching map navigation, card
selection, and long-horizon planning that isolated combat can't provide.

Architecture:
    N worker processes each own a LightspeedSimEnv and a model copy.
    Workers run episodes continuously against the shared model weights.
    Main process batches episodes and runs PPO updates.
    Weights are broadcast to workers after each update via shared memory.

Win gate:
    Act 1 boss kill rate >= 10% over the last win_rate_window episodes
    → logs graduation signal for AlphaZero Stage 4.

Usage:
    # Single-process (debug / low-core machines):
    python scripts/train_act1.py --num-workers 0

    # Multi-process:
    python scripts/train_act1.py --num-workers 8

    # Resume from checkpoint:
    python scripts/train_act1.py --checkpoint checkpoints/act1_latest.pt

    # Start from combat curriculum checkpoint:
    python scripts/train_act1.py --init-from checkpoints/combat_final.pt
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import numpy as np
import torch
import torch.multiprocessing as mp

from spirezero.distributed import (
    make_shared_state,
    copy_weights_to_shared,
    copy_weights_from_shared,
)
from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict, sanitize_optimizer_state
from spirezero.ppo_learner import PPOConfig, PPOLearner
from spirezero.self_play_act1 import Act1Episode, play_act1_episode, compute_act1_returns
from spirezero.self_play_combat import CombatEpisode, Transition


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fmt_exitcode(code: int | None) -> str:
    if code is None:
        return "None"
    if code < 0:
        return str(code)
    return f"{code} (0x{code:08X})"


def _append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        if os.environ.get("STS_METRICS_FSYNC"):
            os.fsync(f.fileno())


def _load_eval_seeds(path: str) -> list[int]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("eval seeds json must be a list")
        out: list[int] = []
        for x in data:
            if isinstance(x, int):
                out.append(int(x))
            elif isinstance(x, str) and x.strip():
                out.append(int(x.strip()))
        return out

    out: list[int] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        out.append(int(s))
    return out


def _greedy_eval(
    *,
    model: torch.nn.Module,
    device: torch.device,
    seeds: list[int],
    char_class: str,
    ascension: int,
    max_steps: int,
) -> dict[str, float]:
    from spirezero.action_mask import get_legal_action_mask
    from spirezero.lightspeed_env import LightspeedSimEnv

    env = LightspeedSimEnv()
    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)
    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)
    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)
    reward_card_ids = np.zeros((5,), dtype=np.int32)
    reward_card_mask = np.zeros((5,), dtype=np.bool_)

    def _t(arr: np.ndarray) -> torch.Tensor:
        a = arr
        if a.dtype == np.int32:
            a = a.astype(np.int64)
        return torch.from_numpy(a).unsqueeze(0).to(device)

    floors: list[int] = []
    steps_list: list[int] = []
    boss_kills = 0

    was_training = model.training
    model.eval()
    try:
        for seed in seeds:
            steps = 0
            try:
                env.reset_tensor_v1(seed=int(seed), character_class=str(char_class), ascension=int(ascension))
                while steps < int(max_steps):
                    obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
                    screen = str(obs.get("screen_type", "NONE")).upper()
                    hp = int(obs.get("current_hp") or 0)
                    floor = int(obs.get("floor") or 0)
                    if screen == "GAME_OVER" or hp <= 0:
                        break
                    if floor >= 17:
                        boss_kills += 1
                        break

                    legal_mask = get_legal_action_mask(obs)
                    legal_indices = np.flatnonzero(legal_mask)
                    if legal_indices.size == 0:
                        break

                    env._sim.write_state_v2_into(
                        deck_ids, deck_feats, deck_mask,
                        relic_ids, relic_feats, relic_mask,
                        map_ids, map_feats, map_mask,
                    )
                    try:
                        env._sim.write_card_reward_into(reward_card_ids, reward_card_mask)
                    except Exception:
                        reward_card_ids.fill(0)
                        reward_card_mask.fill(False)

                    tensors = {
                        "global_feats": _t(env._tensor_global_feats),
                        "hand_ids": _t(env._tensor_hand_ids),
                        "hand_feats": _t(env._tensor_hand_feats),
                        "hand_mask": _t(env._tensor_hand_mask),
                        "monster_ids": _t(env._tensor_monster_ids),
                        "monster_feats": _t(env._tensor_monster_feats),
                        "monster_mask": _t(env._tensor_monster_mask),
                        "deck_ids": _t(deck_ids),
                        "deck_feats": _t(deck_feats),
                        "deck_mask": _t(deck_mask),
                        "relic_ids": _t(relic_ids),
                        "relic_feats": _t(relic_feats),
                        "relic_mask": _t(relic_mask),
                        "map_ids": _t(map_ids),
                        "map_feats": _t(map_feats),
                        "map_mask": _t(map_mask),
                        "reward_card_ids": _t(reward_card_ids),
                        "reward_card_mask": _t(reward_card_mask),
                    }
                    with torch.no_grad():
                        policy_logits, _ = model(**tensors)

                    logits = policy_logits.squeeze(0)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
                    mask_t = torch.from_numpy(legal_mask).to(device)
                    logits = logits.masked_fill(~mask_t, float("-inf"))
                    probs = torch.softmax(logits, dim=-1)
                    if torch.isfinite(probs).all() and float(probs.sum().item()) > 0.0:
                        action = int(torch.multinomial(probs, 1).item())
                    else:
                        action = int(legal_indices[0])

                    try:
                        env.step_tensor_v1(action)
                    except Exception:
                        try:
                            env.step_tensor_v1(int(legal_indices[0]))
                        except Exception:
                            break

                    steps += 1

            except Exception:
                pass

            final_obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
            floors.append(int(final_obs.get("floor") or 0))
            steps_list.append(int(steps))

    finally:
        model.train(was_training)

    n = max(len(floors), 1)
    return {
        "eval_floor_mean": float(np.mean(floors)) if floors else 0.0,
        "eval_floor_max": float(max(floors)) if floors else 0.0,
        "eval_steps_mean": float(np.mean(steps_list)) if steps_list else 0.0,
        "eval_boss_kill_rate": float(boss_kills) / float(n),
    }


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    learner: PPOLearner,
    episode: int,
    metrics: dict,
) -> None:
    tmp = str(path) + ".tmp"
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "ppo_step": learner.step,
        "win_history": learner._win_history,
        "win_rate": learner.win_rate,
        "episode": episode,
        "metrics": metrics,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, model: torch.nn.Module, learner: PPOLearner) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_policy_value_net_state_dict(model, ckpt["model_state"], strict=True)
    if "optimizer_state" in ckpt:
        try:
            learner.optimizer.load_state_dict(ckpt["optimizer_state"])
            for group in learner.optimizer.param_groups:
                group["lr"] = float(learner.cfg.lr)
            for state in learner.optimizer.state.values():
                for k, v in list(state.items()):
                    if torch.is_tensor(v):
                        state[k] = v.to(learner.device)
            sanitize_optimizer_state(learner.optimizer)
        except Exception as e:
            raise RuntimeError(f"Failed to load optimizer_state from checkpoint: {e}") from e
    learner.step = ckpt.get("ppo_step", 0)
    learner._win_history = ckpt.get("win_history", [])
    learner._win_rate = ckpt.get("win_rate", 0.0)
    return ckpt


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------

def _worker_fn(
    worker_id: int,
    shared_state: dict,
    version_counter,      # mp.Value('i', 0)
    stop_flag,            # mp.Value('i', 0)
    episode_queue: mp.Queue,
    heartbeat,            # mp.managers.DictProxy
    char_class: str,
    ascension: int,
    max_steps: int,
    seed_offset: int,
) -> None:
    """
    Persistent worker process.  Runs Act 1 episodes with the latest shared
    model weights and enqueues results.  Terminates when stop_flag is set.
    """
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    from spirezero.lightspeed_env import LightspeedSimEnv
    from spirezero.network import PolicyValueNet

    device = torch.device("cpu")
    env = LightspeedSimEnv()
    model = PolicyValueNet().to(device)
    model.eval()

    quarantine = os.environ.get("STS_ENV_QUARANTINE", "0").strip().lower() in {"1", "true", "yes"}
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

    last_seen_version = -1
    seed_base = worker_id * 200_000 + int(seed_offset)
    local_seed = seed_base

    hb_ring: collections.deque[dict[str, object]] = collections.deque(maxlen=5)

    def _hb_push(obs: dict[str, object] | None, *, step_idx: int) -> None:
        if obs is None:
            return
        screen_type = str(obs.get("screen_type", "NONE")).upper()
        floor = int(obs.get("floor") or 0)
        hand_n = 0
        combat_state = obs.get("combat_state")
        if isinstance(combat_state, dict):
            hand = combat_state.get("hand")
            if isinstance(hand, list):
                hand_n = len(hand)
        encounter = None
        if isinstance(combat_state, dict):
            encounter = combat_state.get("encounter_id") or combat_state.get("encounter")
        hb_ring.append({
            "t": time.strftime("%H:%M:%S"),
            "seed": int(local_seed),
            "step": int(step_idx),
            "floor": int(floor),
            "screen": str(screen_type),
            "hand_n": int(hand_n),
            "encounter": encounter if isinstance(encounter, (str, int)) else None,
        })
        try:
            heartbeat[int(worker_id)] = list(hb_ring)
        except Exception:
            pass

    while not stop_flag.value:
        # Pull fresh weights when model has been updated
        current_version = version_counter.value
        if current_version != last_seen_version:
            copy_weights_from_shared(model, shared_state)
            last_seen_version = current_version

        try:
            if recycle_every > 0 and episodes_since_reset >= recycle_every:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0
            episode = play_act1_episode(
                env=env,
                model=model,
                device=device,
                seed=local_seed,
                char_class=char_class,
                ascension=ascension,
                max_steps=max_steps,
                heartbeat_fn=lambda obs, step_idx: _hb_push(obs, step_idx=step_idx),
            )
            episode.worker_id = int(worker_id)
            episode_queue.put(episode)
            episodes_since_reset += 1
        except Exception as e:
            if quarantine:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0
            episode_queue.put(None)   # sentinel for failed episode

        local_seed += 1
        if local_seed > seed_base + 1_000_000:
            local_seed = seed_base


# ---------------------------------------------------------------------------
# Single-process episode collection (--num-workers 0)
# ---------------------------------------------------------------------------

def _collect_single_process(
    env_pool: list,
    model: torch.nn.Module,
    device: torch.device,
    n: int,
    char_class: str,
    ascension: int,
    max_steps: int,
    seed_counter: list,   # [int] mutable counter
) -> list[Act1Episode]:
    episodes = []
    env = env_pool[0]
    for _ in range(n):
        try:
            ep = play_act1_episode(
                env=env,
                model=model,
                device=device,
                seed=seed_counter[0],
                char_class=char_class,
                ascension=ascension,
                max_steps=max_steps,
            )
            episodes.append(ep)
        except Exception as e:
            log(f"Episode failed: {e}")
        seed_counter[0] += 1
    return episodes


# ---------------------------------------------------------------------------
# PPO update adapted for Act1Episode (uses compute_act1_returns)
# ---------------------------------------------------------------------------

def _ppo_update_act1(
    learner: PPOLearner,
    episodes: list[Act1Episode],
    gamma: float,
    lam: float,
) -> dict[str, float]:
    """
    Run PPO update on a batch of Act1Episodes.
    Uses compute_act1_returns (clipped GAE) instead of the combat variant.
    Records boss kill as a 'win' in the learner's win-rate tracker.
    """
    # Record outcomes for win-rate tracking
    for ep in episodes:
        learner._win_history.append(1 if ep.act1_complete else 0)
    if len(learner._win_history) > learner.cfg.win_rate_window:
        learner._win_history = learner._win_history[-learner.cfg.win_rate_window:]
    learner._win_rate = (
        sum(learner._win_history) / len(learner._win_history)
        if learner._win_history else 0.0
    )

    # Compute GAE for each episode, assemble flat arrays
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

    return learner.update_from_transitions(
        transitions=all_transitions,
        advantages=all_advantages,
        returns=all_returns,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-workers", type=int, default=4,
                    help="Parallel episode workers (0 = single-process)")
    ap.add_argument("--episodes-per-update", type=int, default=32)
    ap.add_argument("--queue-mult", type=int, default=20,
                    help="Episode queue maxsize = num_workers * queue_mult")
    ap.add_argument("--max-episodes", type=int, default=100_000)
    ap.add_argument("--max-steps", type=int, default=1200,
                    help="Max steps per episode before truncation")
    ap.add_argument("--char-class", default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--checkpoint-dir", default=str(repo_root / "checkpoints"))
    ap.add_argument("--checkpoint", default=None,
                    help="Resume full training state from this path")
    ap.add_argument("--init-from", default=None,
                    help="Initialise model weights only from this path "
                         "(e.g. combat_final.pt)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--metrics-jsonl", type=str, default="metrics.jsonl")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="Run greedy eval every N episodes (0 = disabled)")
    ap.add_argument("--eval-seeds", type=str, default=None,
                    help="Path to fixed eval seeds (json list or newline-separated)")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="Lower LR than combat (longer horizon, finer signal)")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--c-entropy", type=float, default=0.02)
    ap.add_argument("--c-value", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.97)
    ap.add_argument("--boss-kill-gate", type=float, default=0.10,
                    help="Boss kill rate threshold to log AlphaZero graduation")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # Model and learner
    ppo_cfg = PPOConfig(
        lr=args.lr,
        clip_eps=float(args.clip_eps),
        c_entropy=float(args.c_entropy),
        c_value=float(args.c_value),
        c_bc_max=0.0,        # BC disabled — combat is already trained
        epochs_per_batch=int(args.epochs),
        minibatch_size=int(args.minibatch),
        gamma=args.gamma,
        lam=args.lam,
        win_rate_window=200, # larger window for noisier Act 1 outcomes
    )
    model = PolicyValueNet().to(device)
    learner = PPOLearner(model=model, config=ppo_cfg, device=device)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_jsonl_path: Path | None
    if isinstance(args.metrics_jsonl, str) and args.metrics_jsonl.strip():
        p = Path(args.metrics_jsonl)
        metrics_jsonl_path = p if p.is_absolute() else (ckpt_dir / p)
    else:
        metrics_jsonl_path = None

    log(f"cwd={Path.cwd()} ckpt_dir={ckpt_dir.resolve()} metrics_jsonl={metrics_jsonl_path}")

    eval_seeds: list[int] | None = None
    if args.eval_seeds:
        eval_seeds = _load_eval_seeds(str(args.eval_seeds))

    start_episode = 0

    # Initialise from combat curriculum if requested
    if args.init_from:
        init_path = Path(args.init_from)
        if init_path.exists():
            ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
            missing, unexpected = load_policy_value_net_state_dict(model, ckpt["model_state"], strict=False)
            if missing:
                log(f"  New keys initialised from scratch: {missing}")
            if unexpected:
                log(f"  Unexpected keys ignored: {unexpected}")
            log(f"Initialised weights from {init_path}")
        else:
            log(f"WARNING: --init-from path not found: {init_path}")

    # Resume full state if requested
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            ckpt = load_checkpoint(ckpt_path, model, learner)
            start_episode = ckpt.get("episode", 0)
            log(f"Resumed from {ckpt_path} | ep={start_episode} "
                f"boss_kill_rate={learner.win_rate:.2%}")
        else:
            log(f"WARNING: --checkpoint path not found: {ckpt_path}")

    # Auto-init from combat_final.pt if nothing else specified and it exists
    if not args.init_from and not args.checkpoint:
        default_init = ckpt_dir / "combat_final.pt"
        if default_init.exists():
            ckpt = torch.load(default_init, map_location="cpu", weights_only=False)
            load_policy_value_net_state_dict(model, ckpt["model_state"], strict=True)
            log(f"Auto-loaded weights from {default_init}")

    log(
        f"PPO config: lr={ppo_cfg.lr} clip_eps={ppo_cfg.clip_eps} "
        f"c_entropy={ppo_cfg.c_entropy} c_value={ppo_cfg.c_value} "
        f"epochs={ppo_cfg.epochs_per_batch} minibatch={ppo_cfg.minibatch_size} "
        f"gamma={ppo_cfg.gamma} lam={ppo_cfg.lam}"
    )
    log(f"Episodes per update: {args.episodes_per_update}")
    log(f"Boss kill gate: {args.boss_kill_gate:.0%}")
    log("")

    episode_count = start_episode
    t_start = time.monotonic()
    metrics_history: list[dict] = []
    gate_logged = False
    interval_state = {
        "last_log_episode": int(episode_count) - int(args.log_every),
        "last_save_episode": int(episode_count) - int(args.save_every),
        "last_eval_episode": int(episode_count),
    }

    # -----------------------------------------------------------------------
    # Multi-process path
    # -----------------------------------------------------------------------
    if args.num_workers > 0:
        mp.set_start_method("spawn", force=True)

        shared_state = make_shared_state(model)
        copy_weights_to_shared(model, shared_state)
        version_counter = mp.Value("i", 0)
        stop_flag = mp.Value("i", 0)
        episode_queue: mp.Queue = mp.Queue(maxsize=max(1, int(args.num_workers) * int(args.queue_mult)))

        manager = mp.Manager()
        heartbeat = manager.dict()  # wid -> list[dict]

        next_seed: dict[int, int] = {}

        def _flush_worker_queue(worker_id: int) -> int:
            kept: list[Act1Episode] = []
            dropped = 0
            while True:
                try:
                    item = episode_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break

                wid = getattr(item, "worker_id", None)
                if wid == worker_id:
                    dropped += 1
                else:
                    if item is not None:
                        kept.append(item)

            for item in kept:
                try:
                    episode_queue.put_nowait(item)
                except Exception:
                    break
            return dropped

        def _drain_episode_queue() -> int:
            drained = 0
            while True:
                try:
                    episode_queue.get_nowait()
                    drained += 1
                except queue.Empty:
                    break
                except Exception:
                    break
            return drained

        def _start_worker(wid: int) -> mp.Process:
            p = mp.Process(
                target=_worker_fn,
                args=(
                    wid, shared_state, version_counter, stop_flag,
                    episode_queue, heartbeat, args.char_class, args.ascension, args.max_steps,
                    next_seed.get(wid, seed_offset + wid * 200_000),
                ),
                daemon=True,
            )
            p.start()
            return p

        workers: dict[int, mp.Process] = {}
        seed_offset = int(start_episode) * 7 + 42
        for wid in range(args.num_workers):
            next_seed[wid] = seed_offset + wid * 200_000
        for wid in range(args.num_workers):
            workers[wid] = _start_worker(wid)

        log(f"Spawned {args.num_workers} workers")

        batch: list[Act1Episode] = []
        try:
            while episode_count < args.max_episodes + start_episode:
                # Drain queue until we have a full batch
                while len(batch) < args.episodes_per_update:
                    worker_crashed = False
                    for wid, w in list(workers.items()):
                        if not w.is_alive():
                            code = w.exitcode
                            try:
                                w.join(timeout=0)
                            except Exception:
                                pass
                            worker_crashed = True
                            try:
                                hb = heartbeat.get(wid)
                            except Exception:
                                hb = None
                            if isinstance(hb, list) and hb:
                                log(f"Heartbeat worker {wid}: {hb}")
                            if code == 3221225477:
                                dropped = _flush_worker_queue(wid)
                                if dropped:
                                    log(f"WARNING: flushed {dropped} queued items for worker {wid} after 0xC0000005")
                            log(f"WARNING: worker {wid} died (exitcode={_fmt_exitcode(code)}); restarting")
                            workers[wid] = _start_worker(wid)

                    if worker_crashed:
                        drained = _drain_episode_queue()
                        if drained:
                            log(f"WARNING: worker died mid-rollout; dropped tainted batch (drained {drained} queued items)")
                        batch.clear()
                        continue
                    try:
                        item = episode_queue.get(timeout=10)
                    except Exception:
                        continue
                    if item is not None:
                        wid = getattr(item, "worker_id", -1)
                        if isinstance(wid, int) and wid in next_seed:
                            s = getattr(item, "seed", None)
                            if isinstance(s, int):
                                next_seed[wid] = int(s) + 1
                        batch.append(item)

                losses = _ppo_update_act1(learner, batch, args.gamma, args.lam)

                episode_count += len(batch)
                _log_and_checkpoint(
                    learner, model, batch, losses, episode_count,
                    args, ckpt_dir, metrics_history, t_start, gate_logged,
                    metrics_jsonl_path=metrics_jsonl_path,
                    eval_seeds=eval_seeds,
                    device=device,
                    interval_state=interval_state,
                )
                gate_logged = _check_gate(learner, args.boss_kill_gate, gate_logged)

                # Broadcast updated weights to workers
                copy_weights_to_shared(model, shared_state)
                version_counter.value += 1
                batch.clear()
                t_start = time.monotonic()

        finally:
            stop_flag.value = 1
            try:
                episode_queue.cancel_join_thread()
            except Exception:
                pass
            for w in workers.values():
                w.join(timeout=5)
                if w.is_alive():
                    try:
                        w.terminate()
                    except Exception:
                        pass

    # -----------------------------------------------------------------------
    # Single-process path (--num-workers 0)
    # -----------------------------------------------------------------------
    else:
        from spirezero.lightspeed_env import LightspeedSimEnv

        env_pool = [LightspeedSimEnv()]
        seed_counter = [start_episode * 7 + 42]   # deterministic but varied

        log("Running single-process (--num-workers 0)")

        batch: list[Act1Episode] = []
        while episode_count < args.max_episodes + start_episode:
            new_eps = _collect_single_process(
                env_pool, model, device,
                n=args.episodes_per_update,
                char_class=args.char_class,
                ascension=args.ascension,
                max_steps=args.max_steps,
                seed_counter=seed_counter,
            )
            batch.extend(new_eps)

            losses = _ppo_update_act1(learner, batch, args.gamma, args.lam)
            episode_count += len(batch)

            _log_and_checkpoint(
                learner, model, batch, losses, episode_count,
                args, ckpt_dir, metrics_history, t_start, gate_logged,
                metrics_jsonl_path=metrics_jsonl_path,
                eval_seeds=eval_seeds,
                device=device,
                interval_state=interval_state,
            )
            gate_logged = _check_gate(learner, args.boss_kill_gate, gate_logged)

            batch.clear()
            t_start = time.monotonic()

    log("Training complete.")
    save_checkpoint(
        ckpt_dir / "act1_final.pt", model, learner.optimizer, learner,
        episode_count, {}
    )


# ---------------------------------------------------------------------------
# Helpers shared between single/multi-process paths
# ---------------------------------------------------------------------------

def _log_and_checkpoint(
    learner: PPOLearner,
    model: torch.nn.Module,
    batch: list[Act1Episode],
    losses: dict,
    episode_count: int,
    args,
    ckpt_dir: Path,
    metrics_history: list,
    t_start: float,
    gate_logged: bool,
    *,
    metrics_jsonl_path: Path | None,
    eval_seeds: list[int] | None,
    device: torch.device,
    interval_state: dict[str, int],
) -> None:
    floors = [ep.floor_reached for ep in batch]
    boss_kills = sum(1 for ep in batch if ep.act1_complete)
    steps_list = [ep.steps for ep in batch]
    hp_end = [ep.hp_end for ep in batch]
    deck_sizes = [ep.deck_size_end for ep in batch]
    relic_counts = [ep.relic_count_end for ep in batch]
    gold_end = [ep.gold_end for ep in batch]
    card_opens = [ep.card_reward_opens for ep in batch]
    card_picks = [ep.card_reward_picks for ep in batch]
    card_skips = [ep.card_reward_skips for ep in batch]
    card_bowls = [ep.card_reward_bowls for ep in batch]
    truncated = sum(1 for ep in batch if ep.truncated)

    metrics: dict[str, float] = {
        "floor_mean": float(np.mean(floors)) if floors else 0.0,
        "floor_max": float(max(floors)) if floors else 0.0,
        "floor_p50": float(np.percentile(floors, 50)) if floors else 0.0,
        "floor_p90": float(np.percentile(floors, 90)) if floors else 0.0,
        "boss_kills": float(boss_kills),
        "boss_kill_rate_batch": float(boss_kills) / float(max(len(batch), 1)),
        "steps_mean": float(np.mean(steps_list)) if steps_list else 0.0,
        "steps_p90": float(np.percentile(steps_list, 90)) if steps_list else 0.0,
        "hp_end_mean": float(np.mean(hp_end)) if hp_end else 0.0,
        "deck_size_mean": float(np.mean(deck_sizes)) if deck_sizes else 0.0,
        "relic_count_mean": float(np.mean(relic_counts)) if relic_counts else 0.0,
        "gold_end_mean": float(np.mean(gold_end)) if gold_end else 0.0,
        "card_reward_opens_mean": float(np.mean(card_opens)) if card_opens else 0.0,
        "card_reward_picks_mean": float(np.mean(card_picks)) if card_picks else 0.0,
        "card_reward_skips_mean": float(np.mean(card_skips)) if card_skips else 0.0,
        "card_reward_bowls_mean": float(np.mean(card_bowls)) if card_bowls else 0.0,
        "truncated_rate_batch": float(truncated) / float(max(len(batch), 1)),
    }
    metrics_history.append(metrics)

    eval_metrics: dict[str, float] = {}
    if (
        eval_seeds
        and int(args.eval_every) > 0
        and (episode_count - int(interval_state.get("last_eval_episode", 0))) >= int(args.eval_every)
    ):
        n = min(int(args.eval_episodes), len(eval_seeds))
        eval_metrics = _greedy_eval(
            model=model,
            device=device,
            seeds=eval_seeds[:n],
            char_class=str(args.char_class),
            ascension=int(args.ascension),
            max_steps=int(args.max_steps),
        )
        interval_state["last_eval_episode"] = int(episode_count)

    elapsed = time.monotonic() - t_start
    eps_per_sec = len(batch) / max(elapsed, 0.01)

    if (
        episode_count <= args.episodes_per_update
        or (episode_count - int(interval_state.get("last_log_episode", 0))) >= int(args.log_every)
    ):
        msg = (
            f"ep={episode_count:>7} "
            f"floor={metrics['floor_mean']:.1f}/{metrics['floor_max']:.0f} "
            f"boss%={learner.win_rate:.1%} "
            f"loss={losses.get('total', 0):.4f} "
            f"policy={losses.get('policy', 0):.4f} "
            f"value={losses.get('value', 0):.4f} "
            f"ent={losses.get('entropy', 0):.3f} "
            f"kl={losses.get('approx_kl', 0):.4f} "
            f"clip={losses.get('clip_frac', 0):.2f} "
            f"eps/s={eps_per_sec:.1f}"
        )
        if eval_metrics:
            msg += (
                f" evalFloor={eval_metrics.get('eval_floor_mean', 0):.1f}"
                f" evalBoss%={eval_metrics.get('eval_boss_kill_rate', 0):.1%}"
            )
        log(msg)
        interval_state["last_log_episode"] = int(episode_count)

    if metrics_jsonl_path is not None:
        row: dict[str, object] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "episode": int(episode_count),
            "ppo_step": int(getattr(learner, "step", 0)),
            "batch": int(len(batch)),
            "eps_per_sec": float(eps_per_sec),
            "win_rate": float(learner.win_rate),
        }
        row.update(metrics)
        for k, v in (losses or {}).items():
            if k not in row:
                row[k] = float(v)
        row.update(eval_metrics)
        _append_jsonl(metrics_jsonl_path, row)

    if (episode_count - int(interval_state.get("last_save_episode", 0))) >= int(args.save_every):
        ckpt_path = ckpt_dir / f"act1_{episode_count}.pt"
        save_checkpoint(ckpt_path, model, learner.optimizer, learner, episode_count, {**metrics, **eval_metrics})
        save_checkpoint(
            ckpt_dir / "act1_latest.pt",
            model, learner.optimizer, learner, episode_count, {**metrics, **eval_metrics}
        )
        log(f"Saved checkpoint: {ckpt_path}")
        interval_state["last_save_episode"] = int(episode_count)


def _check_gate(learner: PPOLearner, threshold: float, already_logged: bool) -> bool:
    if not already_logged and learner._win_history:
        if len(learner._win_history) >= learner.cfg.win_rate_window:
            if learner.win_rate >= threshold:
                log("")
                log("=" * 60)
                log(f"GATE CLEARED: Act 1 boss kill rate {learner.win_rate:.1%} >= {threshold:.0%}")
                log("Value function has meaningful signal. Ready to introduce MCTS.")
                log("Next step: switch to AlphaZero (scripts/train_async.py) using")
                log("  --init-from checkpoints/act1_latest.pt")
                log("=" * 60)
                log("")
                return True
    return already_logged


if __name__ == "__main__":
    main()
