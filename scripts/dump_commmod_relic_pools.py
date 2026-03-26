from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=-2784619450918829688)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    default_game_dir = repo_root / "GOG" / "SlayTheSpire"
    sts_dir = Path(os.environ.get("STS_GAME_DIR", str(default_game_dir)))
    out_path = sts_dir / "relic_pool_dump_commmod.txt"
    if out_path.exists():
        out_path.unlink()

    env = os.environ.copy()
    env["STS_SEED_OVERRIDE"] = str(args.seed)

    proc = subprocess.Popen(
        [str(sts_dir / "RunModded.bat")],
        cwd=str(sts_dir),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=True,
    )

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        if out_path.exists() and out_path.stat().st_size > 0:
            break
        time.sleep(0.5)

    try:
        proc.terminate()
    except Exception:
        pass

    if not out_path.exists():
        raise SystemExit(f"dump not created: {out_path}")

    print(out_path)
    print(out_path.read_text(encoding="utf-8", errors="replace")[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
