from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from spirezero.fixtures import TransitionFixture, normalize_and_hash


@dataclass(frozen=True, slots=True)
class FixtureReport:
    total: int
    by_category: dict[str, int]
    unique_next_obs_hash: int
    unique_obs_hash: int


def build_report(fixtures: Iterable[TransitionFixture]) -> FixtureReport:
    by_category: Counter[str] = Counter()
    next_hashes: set[str] = set()
    obs_hashes: set[str] = set()

    total = 0
    for fx in fixtures:
        total += 1
        by_category[fx.category] += 1
        next_hashes.add(fx.next_obs_hash)
        obs_hashes.add(normalize_and_hash(fx.obs_v1))

    return FixtureReport(
        total=total,
        by_category=dict(by_category),
        unique_next_obs_hash=len(next_hashes),
        unique_obs_hash=len(obs_hashes),
    )


def report_to_json(report: FixtureReport) -> str:
    return json.dumps(asdict(report), indent=2, sort_keys=True)


def print_report(report: FixtureReport) -> None:
    lines = []
    lines.append(f"fixtures: {report.total}")
    lines.append(f"unique_obs_hash: {report.unique_obs_hash}")
    lines.append(f"unique_next_obs_hash: {report.unique_next_obs_hash}")
    lines.append("by_category:")
    for k, v in sorted(report.by_category.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {k}: {v}")
    print("\n".join(lines))
