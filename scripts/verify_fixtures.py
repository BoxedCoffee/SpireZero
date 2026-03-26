from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

from spirezero.fixture_runner import load_fixtures_json_gz, load_simulator, verify_fixtures


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    fixture_path = Path(
        os.environ.get("STS_FIXTURE_FILE", str(repo_root / "fixtures" / "fixtures_latest.json.gz"))
    )
    sim_factory = os.environ.get("STS_SIM_FACTORY")

    if len(sys.argv) >= 2:
        fixture_path = Path(sys.argv[1])

    if not sim_factory:
        sys.stderr.write("Set STS_SIM_FACTORY=your.module:make_sim\n")
        return 2

    if not fixture_path.exists():
        sys.stderr.write(f"Missing fixture file: {fixture_path}\n")
        return 2

    fixtures = load_fixtures_json_gz(fixture_path)
    sim = load_simulator(sim_factory)

    report = verify_fixtures(sim, fixtures)

    failures: list[dict[str, object]] = []
    for f in report.failures:
        if dataclasses.is_dataclass(f):
            failures.append(dataclasses.asdict(f))
        elif isinstance(f, dict):
            failures.append(f)
        else:
            failures.append({"value": repr(f)})

    out = {
        "total": report.total,
        "passed": report.passed,
        "failed": report.failed,
        "failures": failures,
    }
    print(json.dumps(out, indent=2))

    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
