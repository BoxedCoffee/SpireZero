from __future__ import annotations

import os
import time
from pathlib import Path

import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.fixture_report import build_report, print_report, report_to_json  # noqa: E402
from spirezero.fixtures import FixtureExtractor  # noqa: E402


def main() -> int:
    log_path = Path(os.environ.get("STS_LOG", str(repo_root / "logs" / "smoke_test.jsonl")))
    out_dir = Path(os.environ.get("STS_FIXTURES_DIR", str(repo_root / "fixtures")))
    limit_raw = os.environ.get("STS_FIXTURES_LIMIT")
    limit = int(limit_raw) if limit_raw else None

    if not log_path.exists():
        raise SystemExit(f"missing log: {log_path}")

    extractor = FixtureExtractor(drop_bad_terminal=True)
    fixtures = extractor.extract(log_path, limit=limit)

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"fixtures_{ts}.json.gz"
    extractor.save_json_gz(fixtures, out_path)

    report = build_report(fixtures)
    print_report(report)

    report_path = out_dir / f"fixtures_{ts}.report.json"
    report_path.write_text(report_to_json(report) + "\n", encoding="utf-8")

    print(f"wrote: {out_path}")
    print(f"wrote: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
