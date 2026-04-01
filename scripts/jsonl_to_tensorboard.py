from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        raise RuntimeError("Missing TensorBoard dependency. Run: .\\venv\\Scripts\\pip install tensorboard")
    return SummaryWriter(log_dir=str(log_dir))


SCALAR_GROUPS: dict[str, str] = {
    "performance/floor_mean": "floor_mean",
    "performance/floor_p50": "floor_p50",
    "performance/floor_p90": "floor_p90",
    "performance/floor_max": "floor_max",
    "performance/boss_kill_rate": "boss_kill_rate_batch",
    "performance/win_rate": "win_rate",
    "drafting/card_reward_picks": "card_reward_picks_mean",
    "drafting/card_reward_skips": "card_reward_skips_mean",
    "drafting/card_reward_opens": "card_reward_opens_mean",
    "drafting/deck_size": "deck_size_mean",
    "survival/hp_end_mean": "hp_end_mean",
    "survival/steps_mean": "steps_mean",
    "survival/steps_p90": "steps_p90",
    "economy/gold_end": "gold_end_mean",
    "economy/relic_count": "relic_count_mean",
    "ppo/entropy": "entropy",
    "ppo/approx_kl": "approx_kl",
    "ppo/clip_frac": "clip_frac",
    "ppo/policy_loss": "policy",
    "ppo/value_loss": "value",
    "ppo/total_loss": "total",
    "throughput/eps_per_sec": "eps_per_sec",
    "throughput/truncated_rate": "truncated_rate_batch",
    "eval/floor_mean": "eval_floor_mean",
    "eval/floor_max": "eval_floor_max",
    "eval/boss_kill_rate": "eval_boss_kill_rate",
    "eval/steps_mean": "eval_steps_mean",
}


def convert(metrics_jsonl: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = _load_writer(out_dir)

    count = 0
    with metrics_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            step = rec.get("episode")
            if step is None:
                step = rec.get("ep", 0)
            step_i = int(step)

            for tag, key in SCALAR_GROUPS.items():
                val = rec.get(key)
                if val is None:
                    continue
                try:
                    writer.add_scalar(tag, float(val), global_step=step_i)
                except Exception:
                    continue

            count += 1

    writer.close()
    print(f"Wrote {count} records to {out_dir}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics_jsonl", type=str)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args(argv)

    metrics_jsonl = Path(args.metrics_jsonl)
    if not metrics_jsonl.exists():
        print(f"File not found: {metrics_jsonl}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else (metrics_jsonl.parent / "tb")
    return convert(metrics_jsonl, out_dir)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
