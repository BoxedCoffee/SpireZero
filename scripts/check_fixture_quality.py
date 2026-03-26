from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.fixture_report import build_report  # noqa: E402
from spirezero.fixture_runner import (  # noqa: E402
    load_fixtures_json_gz,
    load_simulator,
    verify_fixtures,
    verify_fixtures_with_sim_env,
)


JsonDict = dict[str, Any]


def _failure_dicts(failures: list[Any]) -> list[JsonDict]:
    out: list[JsonDict] = []
    for f in failures:
        if dataclasses.is_dataclass(f):
            out.append(dataclasses.asdict(f))
        elif isinstance(f, dict):
            out.append(f)
        else:
            out.append({"value": repr(f)})
    return out


def _find_latest_fixture(fixtures_dir: Path) -> Path | None:
    files = sorted(fixtures_dir.glob("fixtures_*.json.gz"))
    if not files:
        return None
    return files[-1]


def _parse_require_categories(raw: str) -> list[str]:
    out = []
    for tok in raw.split(","):
        tok = tok.strip().upper()
        if tok:
            out.append(tok)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Check fixture quality and optional simulator verification.")
    ap.add_argument("fixture_file", nargs="?", help="Path to fixtures_*.json.gz. Defaults to latest in fixtures dir.")
    ap.add_argument("--min-total", type=int, default=100, help="Minimum required fixture count.")
    ap.add_argument(
        "--require-categories",
        type=str,
        default="COMBAT,MAP,EVENT",
        help="Comma-separated categories that must be present.",
    )
    ap.add_argument(
        "--verify-sim",
        action="store_true",
        help="Run verify_fixtures with STS_SIM_FACTORY and fail on mismatches.",
    )
    ap.add_argument(
        "--max-failures",
        type=int,
        default=20,
        help="Maximum failures to collect during simulator verification.",
    )
    args = ap.parse_args()

    fixtures_dir = Path(os.environ.get("STS_FIXTURES_DIR", str(repo_root / "fixtures")))
    fixture_path: Path
    if args.fixture_file:
        fixture_path = Path(args.fixture_file)
    else:
        latest = _find_latest_fixture(fixtures_dir)
        if latest is None:
            print(json.dumps({"ok": False, "reason": f"no fixtures found in {fixtures_dir}"}, indent=2))
            return 2
        fixture_path = latest

    if not fixture_path.exists():
        print(json.dumps({"ok": False, "reason": f"missing fixture file: {fixture_path}"}, indent=2))
        return 2

    fixtures = load_fixtures_json_gz(fixture_path)
    report = build_report(fixtures)

    required_categories = _parse_require_categories(args.require_categories)
    missing_categories = [c for c in required_categories if report.by_category.get(c, 0) <= 0]

    checks: JsonDict = {
        "fixture_file": str(fixture_path),
        "total": report.total,
        "by_category": report.by_category,
        "unique_obs_hash": report.unique_obs_hash,
        "unique_next_obs_hash": report.unique_next_obs_hash,
        "min_total": args.min_total,
        "required_categories": required_categories,
        "missing_categories": missing_categories,
        "quality_ok": report.total >= args.min_total and len(missing_categories) == 0,
    }

    verify_ok = True
    verify_details: JsonDict | None = None
    if args.verify_sim:
        sim_factory = os.environ.get("STS_SIM_FACTORY")
        if not sim_factory:
            print(json.dumps({"ok": False, "reason": "--verify-sim set but STS_SIM_FACTORY is not set"}, indent=2))
            return 2
        sim = load_simulator(sim_factory)
        if hasattr(sim, "reset_to_obs") and hasattr(sim, "step_action_index"):
            verify_report = verify_fixtures(sim, fixtures, max_failures=args.max_failures)
            verify_ok = verify_report.failed == 0
            verify_details = {
                "mode": "fixture_protocol",
                "total": verify_report.total,
                "passed": verify_report.passed,
                "failed": verify_report.failed,
                "failures": _failure_dicts(verify_report.failures),
            }
        elif hasattr(sim, "reset") and hasattr(sim, "step"):
            compat_report = verify_fixtures_with_sim_env(sim, fixtures, max_failures=args.max_failures)
            verify_ok = compat_report.failed == 0 and compat_report.attempted > 0
            verify_details = {
                "mode": "sim_env_reset_aligned_subset",
                "total": compat_report.total,
                "attempted": compat_report.attempted,
                "passed": compat_report.passed,
                "failed": compat_report.failed,
                "skipped_not_reset_aligned": compat_report.skipped_not_reset_aligned,
                "skipped_missing_seed_info": compat_report.skipped_missing_seed_info,
                "failures": _failure_dicts(compat_report.failures),
            }
            if compat_report.attempted == 0:
                verify_details["reason"] = "no reset-aligned fixtures were eligible for sim_env compatibility replay"
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "reason": (
                            "simulator does not implement supported verify protocol: "
                            "requires either fixture protocol (reset_to_obs/step_action_index) "
                            "or SimEnv protocol (reset/step)"
                        ),
                        "sim_factory": sim_factory,
                        "sim_type": type(sim).__name__,
                    },
                    indent=2,
                )
            )
            return 2

    out: JsonDict = {
        "ok": checks["quality_ok"] and verify_ok,
        "quality": checks,
        "verification": verify_details,
    }
    print(json.dumps(out, indent=2))

    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
