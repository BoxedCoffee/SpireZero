from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _find_latest_parity_jsonl(parity_root: Path) -> Path | None:
    dirs = sorted([p for p in parity_root.iterdir() if p.is_dir()])
    for d in reversed(dirs):
        cand = d / "parity.jsonl"
        if cand.exists():
            return cand
    return None


def _load_gate_config(path: Path | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "max_obs_mismatch": 0,
        "max_error": 0,
        "min_run_start": 1,
        "min_step": 1,
        "require_run_end": False,
    }
    if path is None:
        return defaults
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return defaults
    defaults.update(raw)
    return defaults


def main() -> int:
    ap = argparse.ArgumentParser(description="Check parity.jsonl against configurable thresholds")
    ap.add_argument("parity_file", nargs="?", help="Path to parity.jsonl. Defaults to latest under logs/parity")
    ap.add_argument(
        "--config",
        type=str,
        default="scripts/parity_gate_config.json",
        help="Path to JSON gate config",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    parity_root = repo_root / "logs" / "parity"

    if args.parity_file:
        parity_file = Path(args.parity_file)
    else:
        latest = _find_latest_parity_jsonl(parity_root)
        if latest is None:
            print(json.dumps({"ok": False, "reason": f"no parity.jsonl found under {parity_root}"}, indent=2))
            return 2
        parity_file = latest

    if not parity_file.exists():
        print(json.dumps({"ok": False, "reason": f"missing parity file: {parity_file}"}, indent=2))
        return 2

    config_path = Path(args.config) if args.config else None
    config = _load_gate_config(config_path if config_path and config_path.exists() else None)

    counts: Counter[str] = Counter()
    total = 0
    with parity_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                counts["bad_json"] += 1
                continue
            kind = rec.get("kind")
            if isinstance(kind, str):
                counts[kind] += 1
            else:
                counts["missing_kind"] += 1

    obs_mismatch = counts.get("obs_mismatch", 0)
    errors = counts.get("error", 0)
    run_start = counts.get("run_start", 0)
    steps = counts.get("step", 0)
    run_end = counts.get("run_end", 0)

    checks = {
        "obs_mismatch_ok": obs_mismatch <= int(config.get("max_obs_mismatch", 0)),
        "error_ok": errors <= int(config.get("max_error", 0)),
        "run_start_ok": run_start >= int(config.get("min_run_start", 1)),
        "step_ok": steps >= int(config.get("min_step", 1)),
        "run_end_ok": (run_end > 0) if bool(config.get("require_run_end", False)) else True,
    }

    ok = all(checks.values())

    out = {
        "ok": ok,
        "parity_file": str(parity_file),
        "config": config,
        "counts": {
            "total_records": total,
            "obs_mismatch": obs_mismatch,
            "error": errors,
            "run_start": run_start,
            "step": steps,
            "run_end": run_end,
            "bad_json": counts.get("bad_json", 0),
            "missing_kind": counts.get("missing_kind", 0),
        },
        "checks": checks,
    }

    print(json.dumps(out, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
