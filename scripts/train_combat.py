"""scripts/train_combat.py

Stage 1-2 curriculum training driver.
Runs PPO on isolated combat snapshots until win rate gates are met,
then advances to the next curriculum tier.

Win Rate Gates:
    act1_easy   > 50% → advance to act1_hard
    act1_hard   > 40% → advance to act1_elites
    act1_elites > 30% → graduate to full Act 1 runs (AlphaZero Stage 3)

Usage:
    python scripts/train_combat.py
    python scripts/train_combat.py --checkpoint checkpoints/combat_stage1.pt
    python scripts/train_combat.py --tier act1_elites --episodes 5000
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import torch

import lightspeed_core
from spirezero.self_play_combat import CombatLibrary, play_combat_episode
from spirezero.ppo_learner import PPOConfig, PPOLearner
from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict, sanitize_optimizer_state


# ---------------------------------------------------------------------------
# Win rate gates per tier
# ---------------------------------------------------------------------------
TIER_SEQUENCE = ["act1_easy", "act1_hard", "act1_elites"]
TIER_WIN_GATE = {
    "act1_easy": 0.50,
    "act1_hard": 0.40,
    "act1_elites": 0.30,
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    learner: PPOLearner,
    tier: str,
    episode: int,
) -> None:
    tmp = str(path) + ".tmp"
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "ppo_step": learner.step,
        "win_rate": learner.win_rate,
        "win_history": list(learner._win_history),
        "tier": tier,
        "episode": episode,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    learner: PPOLearner,
) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_policy_value_net_state_dict(model, ckpt["model_state"], strict=True)
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        sanitize_optimizer_state(optimizer)
    learner.step = ckpt.get("ppo_step", 0)
    learner.set_win_history(ckpt.get("win_history", []))
    if "win_rate" in ckpt and not learner._win_history:
        learner._win_rate = float(ckpt.get("win_rate", 0.0))
    return ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curriculum-dir", default=str(repo_root / "curriculum"))
    ap.add_argument("--checkpoint-dir", default=str(repo_root / "checkpoints"))
    ap.add_argument("--checkpoint", default=None, help="Resume from checkpoint path")
    ap.add_argument("--tier", default=None, help="Start from this tier")
    ap.add_argument("--episodes-per-update", type=int, default=32,
                    help="Episodes to collect before each PPO update")
    ap.add_argument("--max-episodes", type=int, default=50_000)
    ap.add_argument("--char-class", default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    model = PolicyValueNet().to(device)
    ppo_cfg = PPOConfig()
    learner = PPOLearner(model=model, config=ppo_cfg, device=device)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint if provided
    start_tier = TIER_SEQUENCE[0]
    start_episode = 0

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            ckpt = load_checkpoint(ckpt_path, model, learner.optimizer, learner)
            start_tier = ckpt.get("tier", start_tier)
            start_episode = ckpt.get("episode", 0)
            log(f"Resumed from {ckpt_path} | tier={start_tier} episode={start_episode} "
                f"win_rate={learner.win_rate:.2%}")

    if args.tier:
        start_tier = args.tier

    # Load combat library
    library = CombatLibrary(args.curriculum_dir)
    if library.total() == 0:
        log("ERROR: No combat snapshots found. Run scripts/harvest_combats.py first.")
        sys.exit(1)

    # Simulator (single process for Stage 1 — scale to multiprocess later)
    sim = lightspeed_core.Simulator(
        0, args.char_class, args.ascension, auto_resolve_neow=True
    )

    tier_idx = TIER_SEQUENCE.index(start_tier) if start_tier in TIER_SEQUENCE else 0
    episode_count = start_episode
    episodes_in_tier = 0

    log(f"Starting Stage 1 PPO | tier={start_tier} | library={library.total()} snapshots")
    log(f"BC coefficient at 0% win rate: {ppo_cfg.c_bc_max:.2f}")
    log(f"Win gate for {start_tier}: {TIER_WIN_GATE.get(start_tier, 0):.0%}")
    log("")

    batch_episodes: list = []
    t_start = time.monotonic()

    for _ in range(args.max_episodes):
        current_tier = TIER_SEQUENCE[tier_idx]

        # Sample a combat snapshot
        try:
            snapshot = library.sample(current_tier)
        except RuntimeError:
            snapshot = library.sample()

        # Run one episode
        try:
            episode = play_combat_episode(
                sim=sim,
                model=model,
                device=device,
                snapshot_json=snapshot,
            )
        except Exception as e:
            log(f"Episode failed: {e}")
            continue

        learner.record_episode(episode)
        batch_episodes.append(episode)
        episode_count += 1
        episodes_in_tier += 1

        # PPO update
        if len(batch_episodes) >= args.episodes_per_update:
            losses = learner.update(batch_episodes)
            batch_episodes.clear()

            if episode_count % args.log_every == 0:
                elapsed = time.monotonic() - t_start
                eps_per_sec = args.log_every / max(elapsed, 1)
                t_start = time.monotonic()
                log(
                    f"ep={episode_count:>6} tier={current_tier} "
                    f"win_rate={learner.win_rate:.2%} "
                    f"loss={losses.get('total', 0):.4f} "
                    f"policy={losses.get('policy', 0):.4f} "
                    f"value={losses.get('value', 0):.4f} "
                    f"bc={losses.get('bc', 0):.4f} "
                    f"c_bc={losses.get('c_bc', 0):.3f} "
                    f"eps/s={eps_per_sec:.1f}"
                )

        # Checkpoint
        if episode_count % args.save_every == 0:
            ckpt_path = ckpt_dir / f"combat_{current_tier}_{episode_count}.pt"
            save_checkpoint(ckpt_path, model, learner.optimizer, learner, current_tier, episode_count)
            save_checkpoint(
                ckpt_dir / "combat_latest.pt",
                model, learner.optimizer, learner, current_tier, episode_count
            )
            log(f"Saved checkpoint: {ckpt_path}")

        # Win rate gate check — advance tier
        if (
            episodes_in_tier >= ppo_cfg.win_rate_window
            and learner.win_rate >= TIER_WIN_GATE.get(current_tier, 1.0)
        ):
            log(f"\n{'='*60}")
            log(f"WIN RATE GATE CLEARED: {current_tier} @ {learner.win_rate:.2%}")
            log(f"{'='*60}\n")

            save_checkpoint(
                ckpt_dir / f"combat_{current_tier}_COMPLETE.pt",
                model, learner.optimizer, learner, current_tier, episode_count
            )

            tier_idx += 1
            episodes_in_tier = 0

            if tier_idx >= len(TIER_SEQUENCE):
                log("All combat curriculum tiers complete.")
                log("Ready to graduate to full Act 1 AlphaZero training.")
                break

            next_tier = TIER_SEQUENCE[tier_idx]
            log(f"Advancing to: {next_tier} | win gate: {TIER_WIN_GATE[next_tier]:.0%}")

            # Reset win history for new tier
            learner._win_history.clear()
            learner._win_rate = 0.0

    log("Training complete.")
    save_checkpoint(
        ckpt_dir / "combat_final.pt",
        model, learner.optimizer, learner,
        TIER_SEQUENCE[min(tier_idx, len(TIER_SEQUENCE)-1)],
        episode_count
    )


if __name__ == "__main__":
    main()
