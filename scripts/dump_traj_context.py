from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any


def _seed_counts(obs: Any) -> dict[str, int]:
    if not isinstance(obs, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in obs.items():
        if isinstance(k, str) and k.startswith("seed_count_") and isinstance(v, int):
            out[k] = v
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("traj", type=Path)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--window", type=int, default=2)
    p.add_argument("--combat", action="store_true", help="Print combat monsters/powers when present")
    args = p.parse_args()

    with gzip.open(args.traj, "rt", encoding="utf-8") as f:
        for run_idx, line in enumerate(f):
            if run_idx != args.run:
                continue
            run = json.loads(line)
            break
        else:
            raise SystemExit(f"run {args.run} not found")

    steps = run.get("steps") or []
    lo = max(0, args.step - args.window)
    hi = min(len(steps) - 1, args.step + args.window)

    for j in range(lo, hi + 1):
        s = steps[j]
        print(f"--- step {j} ---")
        print(f"screen_type={s.get('screen_type')} action_index={s.get('action_index')}")
        nxt = s.get("next_obs_v1")
        if not isinstance(nxt, dict):
            print("next_obs_v1=<missing>")
            continue
        print(f"next.screen_type={nxt.get('screen_type')} room_phase={nxt.get('room_phase')}")
        cs = nxt.get("combat_state")
        if isinstance(cs, dict):
            hand = cs.get("hand")
            if isinstance(hand, list):
                hand_ids = [c.get("id") for c in hand if isinstance(c, dict)]
                hand_costs = [c.get("cost") for c in hand if isinstance(c, dict)]
                print(f"hand_ids={hand_ids}")
                print(f"hand_costs={hand_costs}")

            if args.combat:
                monsters = cs.get("monsters")
                if isinstance(monsters, list):
                    monster_ids = [m.get("id") for m in monsters if isinstance(m, dict)]
                    print(f"monster_ids={monster_ids}")
                player = cs.get("player")
                if isinstance(player, dict):
                    powers = player.get("powers")
                    if isinstance(powers, list):
                        power_ids = [p.get("id") for p in powers if isinstance(p, dict)]
                        print(f"player_powers={power_ids}")
        seeds = _seed_counts(nxt)
        if seeds:
            for k in sorted(seeds):
                print(f"{k}={seeds[k]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
