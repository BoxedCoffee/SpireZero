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
import os
import sys
import time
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
from spirezero.network import PolicyValueNet
from spirezero.ppo_learner import PPOConfig, PPOLearner, _stack_obs_tensors
from spirezero.self_play_act1 import Act1Episode, play_act1_episode, compute_act1_returns
from spirezero.self_play_combat import CombatEpisode, Transition


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    model.load_state_dict(ckpt["model_state"])
    if "optimizer_state" in ckpt:
        try:
            learner.optimizer.load_state_dict(ckpt["optimizer_state"])
        except Exception:
            pass   # optimizer state mismatch is non-fatal (e.g. init from combat ckpt)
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

    last_seen_version = -1
    seed_base = worker_id * 200_000 + int(seed_offset)
    local_seed = seed_base

    while not stop_flag.value:
        # Pull fresh weights when model has been updated
        current_version = version_counter.value
        if current_version != last_seen_version:
            copy_weights_from_shared(model, shared_state)
            last_seen_version = current_version

        try:
            episode = play_act1_episode(
                env=env,
                model=model,
                device=device,
                seed=local_seed,
                char_class=char_class,
                ascension=ascension,
                max_steps=max_steps,
            )
            episode_queue.put(episode)
        except Exception as e:
            # Don't crash the worker — log and continue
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

    n = len(all_transitions)
    if n == 0:
        return {}

    device = learner.device

    adv_arr = torch.tensor(all_advantages, dtype=torch.float32, device=device)
    adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    ret_arr = torch.tensor(all_returns, dtype=torch.float32, device=device)
    old_lp_arr = torch.tensor(
        [t.log_prob for t in all_transitions], dtype=torch.float32, device=device
    )
    actions_arr = torch.tensor(
        [t.action for t in all_transitions], dtype=torch.long, device=device
    )
    legal_masks = torch.stack([
        torch.from_numpy(t.legal_mask).to(device) for t in all_transitions
    ])

    import torch.nn.functional as F
    import random

    cfg = learner.cfg
    total_losses = {
        "policy": 0.0,
        "value": 0.0,
        "entropy": 0.0,
        "total": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
    }
    update_count = 0

    learner.model.train()

    for _ in range(cfg.epochs_per_batch):
        indices = list(range(n))
        random.shuffle(indices)

        for start in range(0, n, cfg.minibatch_size):
            mb_idx = indices[start: start + cfg.minibatch_size]
            if not mb_idx:
                continue

            mb_transitions = [all_transitions[i] for i in mb_idx]
            try:
                batched = _stack_obs_tensors(mb_transitions, device)
            except Exception:
                continue

            policy_logits, value_pred = learner.model(**batched)
            policy_logits = policy_logits.squeeze(1) if policy_logits.dim() == 3 else policy_logits
            value_pred = value_pred.squeeze(-1)

            mb_legal = legal_masks[mb_idx]
            mb_adv = adv_arr[mb_idx]
            mb_ret = ret_arr[mb_idx]
            mb_old_lp = old_lp_arr[mb_idx]
            mb_actions = actions_arr[mb_idx]

            masked_logits = policy_logits.masked_fill(~mb_legal, float("-inf"))
            log_probs_all = F.log_softmax(masked_logits, dim=-1)
            probs_all = F.softmax(masked_logits, dim=-1)

            new_lp = log_probs_all.gather(1, mb_actions.unsqueeze(1)).squeeze(1)

            log_ratio = (new_lp - mb_old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            clip_mask = (ratio > (1 + cfg.clip_eps)) | (ratio < (1 - cfg.clip_eps))
            clip_frac = clip_mask.to(torch.float32).mean()
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(value_pred, mb_ret)
            entropy = -(probs_all * log_probs_all.clamp(min=-20)).sum(dim=-1).mean()
            loss = policy_loss + cfg.c_value * value_loss - cfg.c_entropy * entropy

            if not torch.isfinite(loss):
                continue

            learner.optimizer.zero_grad()
            loss.backward()

            has_nan = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in learner.model.parameters()
            )
            if has_nan:
                learner.optimizer.zero_grad()
                continue

            torch.nn.utils.clip_grad_norm_(learner.model.parameters(), cfg.max_grad_norm)
            learner.optimizer.step()
            learner.step += 1

            total_losses["policy"] += policy_loss.item()
            total_losses["value"] += value_loss.item()
            total_losses["entropy"] += entropy.item()
            total_losses["total"] += loss.item()
            total_losses["approx_kl"] += (mb_old_lp - new_lp).mean().item()
            total_losses["clip_frac"] += clip_frac.item()
            update_count += 1

    if update_count > 0:
        for k in total_losses:
            total_losses[k] /= update_count

    total_losses["win_rate"] = learner._win_rate
    return total_losses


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
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="Lower LR than combat (longer horizon, finer signal)")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--c-entropy", type=float, default=0.01)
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

    start_episode = 0

    # Initialise from combat curriculum if requested
    if args.init_from:
        init_path = Path(args.init_from)
        if init_path.exists():
            ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
            missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
            if missing:
                log(f"  New keys initialised from scratch: {missing}")
            if unexpected:
                log(f"  Unexpected keys ignored: {unexpected}")
            log(f"Initialised weights from {init_path}")
            if not args.checkpoint and isinstance(ckpt, dict) and "episode" in ckpt:
                try:
                    start_episode = int(ckpt["episode"])
                except Exception:
                    pass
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
            model.load_state_dict(ckpt["model_state"])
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

        workers = []
        seed_offset = int(start_episode) * 7 + 42
        for wid in range(args.num_workers):
            p = mp.Process(
                target=_worker_fn,
                args=(
                    wid, shared_state, version_counter, stop_flag,
                    episode_queue, args.char_class, args.ascension, args.max_steps,
                    seed_offset,
                ),
                daemon=True,
            )
            p.start()
            workers.append(p)

        log(f"Spawned {args.num_workers} workers")

        batch: list[Act1Episode] = []
        try:
            while episode_count < args.max_episodes + start_episode:
                # Drain queue until we have a full batch
                while len(batch) < args.episodes_per_update:
                    try:
                        item = episode_queue.get(timeout=120)
                    except Exception:
                        log("WARNING: episode queue timeout — workers may be stuck")
                        continue
                    if item is not None:
                        batch.append(item)

                losses = _ppo_update_act1(learner, batch, args.gamma, args.lam)

                episode_count += len(batch)
                _log_and_checkpoint(
                    learner, model, batch, losses, episode_count,
                    args, ckpt_dir, metrics_history, t_start, gate_logged
                )
                gate_logged = _check_gate(learner, args.boss_kill_gate, gate_logged)

                # Broadcast updated weights to workers
                copy_weights_to_shared(model, shared_state)
                version_counter.value += 1
                batch.clear()
                t_start = time.monotonic()

        finally:
            stop_flag.value = 1
            for w in workers:
                w.join(timeout=5)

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
                args, ckpt_dir, metrics_history, t_start, gate_logged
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
) -> None:
    floors = [ep.floor_reached for ep in batch]
    boss_kills = sum(1 for ep in batch if ep.act1_complete)
    steps_list = [ep.steps for ep in batch]

    metrics = {
        "floor_mean": float(np.mean(floors)) if floors else 0.0,
        "floor_max": float(max(floors)) if floors else 0.0,
        "boss_kills": boss_kills,
        "boss_kill_rate_batch": boss_kills / max(len(batch), 1),
        "steps_mean": float(np.mean(steps_list)) if steps_list else 0.0,
    }
    metrics_history.append(metrics)

    if episode_count % args.log_every == 0 or episode_count <= args.episodes_per_update:
        elapsed = time.monotonic() - t_start
        eps_per_sec = len(batch) / max(elapsed, 0.01)
        log(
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

    if episode_count % args.save_every == 0:
        ckpt_path = ckpt_dir / f"act1_{episode_count}.pt"
        save_checkpoint(ckpt_path, model, learner.optimizer, learner, episode_count, metrics)
        save_checkpoint(
            ckpt_dir / "act1_latest.pt",
            model, learner.optimizer, learner, episode_count, metrics
        )
        log(f"Saved checkpoint: {ckpt_path}")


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
