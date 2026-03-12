from __future__ import annotations

import os
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.seeded_trajectories import (  # noqa: E402
    build_seeded_trajectories,
    save_seeded_trajectories_json_gz,
)


def main() -> int:
    log_path = Path(os.environ.get("STS_LOG", str(repo_root / "logs" / "smoke_test.jsonl")))
    out_dir = Path(os.environ.get("STS_TRAJ_DIR", str(repo_root / "trajectories")))

    if not log_path.exists():
        sys.stderr.write(f"missing log: {log_path}\n")
        return 2

    include_next = os.environ.get("STS_TRAJ_INCLUDE_NEXT", "1").strip() not in {"0", "false", "no"}
    runs = build_seeded_trajectories(log_path, include_next_obs=include_next)

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"trajectories_{ts}.json.gz"
    save_seeded_trajectories_json_gz(runs, out_path)

    total_steps = sum(len(r.steps) for r in runs)
    print(f"runs: {len(runs)}")
    print(f"steps: {total_steps}")
    if runs:
        by_char = {}
        for r in runs:
            by_char[r.player_class] = by_char.get(r.player_class, 0) + 1
        print(f"by_class: {by_char}")
    print(f"wrote: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
