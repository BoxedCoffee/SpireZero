from __future__ import annotations

import argparse
import json
import sys
import statistics
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.action_mask import get_legal_action_mask
from tests.builders import make_card, make_combat_obs, make_monster, make_power, make_potion, make_relic


def build_sample_obs() -> list[dict]:
    obs_a = make_combat_obs(
        hand=[make_card(), make_card(type="SKILL", has_target=False), make_card(id="Bash", cost=2)],
        monsters=[make_monster(id="A"), make_monster(id="B")],
        powers=[make_power(id="Strength", amount=2)],
        potions=[make_potion(requires_target=True)],
        relics=[make_relic(id="Burning Blood")],
    )

    obs_b = {
        "screen_type": "GRID",
        "screen_state": {
            "cards": [{"uuid": i} for i in range(10)],
            "selected_cards": [{"uuid": 0}, {"uuid": 1}],
            "num_cards": 3,
            "any_number": False,
            "confirm_up": False,
        },
        "available_commands": ["choose", "confirm", "state"],
        "gold": 99,
        "keys": {"ruby": False},
        "relics": [],
        "potions": [],
    }

    obs_c = {
        "screen_type": "SHOP_SCREEN",
        "screen_state": {
            "cards": [{"price": 50}, {"price": 120}],
            "relics": [{"price": 200}],
            "potions": [{"price": 35}],
            "purge_available": True,
            "purge_cost": 75,
        },
        "available_commands": ["choose", "leave", "state"],
        "gold": 100,
        "keys": {"ruby": False},
        "relics": [],
        "potions": [
            {"id": "EmptyPotionSlot", "can_use": False, "can_discard": False, "requires_target": False}
        ],
    }

    return [obs_a, obs_b, obs_c]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    idx = max(0, min(len(values) - 1, int((p / 100.0) * (len(values) - 1))))
    return values[idx]


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark action mask latency/throughput")
    ap.add_argument("--iterations", type=int, default=20000, help="Number of benchmark iterations")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON metrics")
    args = ap.parse_args()

    samples = build_sample_obs()
    iterations = max(1, int(args.iterations))

    latencies_ms: list[float] = []
    start = time.perf_counter()
    for i in range(iterations):
        obs = samples[i % len(samples)]
        t0 = time.perf_counter()
        get_legal_action_mask(obs)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    elapsed = time.perf_counter() - start

    latencies_ms.sort()

    metrics = {
        "iterations": iterations,
        "total_s": elapsed,
        "throughput_ops_s": iterations / elapsed,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "mean_ms": statistics.mean(latencies_ms),
    }

    print(f"iterations: {metrics['iterations']}")
    print(f"total_s: {metrics['total_s']:.4f}")
    print(f"throughput_ops_s: {metrics['throughput_ops_s']:.2f}")
    print(f"p50_ms: {metrics['p50_ms']:.6f}")
    print(f"p95_ms: {metrics['p95_ms']:.6f}")
    print(f"p99_ms: {metrics['p99_ms']:.6f}")
    print(f"mean_ms: {metrics['mean_ms']:.6f}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"json_out: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
