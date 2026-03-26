from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.fixture_runner import load_fixtures_json_gz
from spirezero.fixtures import normalize_and_hash


def find_latest(fixtures_dir: Path) -> Path | None:
    files = sorted(fixtures_dir.glob("fixtures_*.json.gz"))
    if not files:
        return None
    return files[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark fixture loading and hash throughput")
    ap.add_argument("fixture_file", nargs="?", help="Path to fixtures_*.json.gz")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON metrics")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    fixtures_dir = Path(os.environ.get("STS_FIXTURES_DIR", str(repo_root / "fixtures")))
    if args.fixture_file:
        fixture_path = Path(args.fixture_file)
    else:
        latest = find_latest(fixtures_dir)
        if latest is None:
            print(f"no fixtures found in {fixtures_dir}")
            return 2
        fixture_path = latest

    t0 = time.perf_counter()
    fixtures = load_fixtures_json_gz(fixture_path)
    t1 = time.perf_counter()

    hashes = []
    for fx in fixtures:
        hashes.append(normalize_and_hash(fx.obs_v1))
    t2 = time.perf_counter()

    load_s = t1 - t0
    hash_s = t2 - t1
    total = len(fixtures)

    metrics = {
        "fixture_file": str(fixture_path),
        "count": total,
        "load_s": load_s,
        "load_fixtures_per_s": (total / load_s) if load_s > 0 else 0.0,
        "hash_s": hash_s,
        "hash_fixtures_per_s": (total / hash_s) if hash_s > 0 else 0.0,
        "unique_obs_hash": len(set(hashes)),
    }

    print(f"fixture_file: {metrics['fixture_file']}")
    print(f"count: {metrics['count']}")
    print(f"load_s: {metrics['load_s']:.4f}")
    print(f"load_fixtures_per_s: {metrics['load_fixtures_per_s']:.2f}")
    print(f"hash_s: {metrics['hash_s']:.4f}")
    print(f"hash_fixtures_per_s: {metrics['hash_fixtures_per_s']:.2f}")
    print(f"unique_obs_hash: {metrics['unique_obs_hash']}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"json_out: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
