from __future__ import annotations

import gzip
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, ActionSpaceConfig
from spirezero.fixtures import TransitionFixture, normalize_and_hash


JsonDict = dict[str, Any]


class Simulator(Protocol):
    def reset_to_obs(self, obs_v1: JsonDict) -> None: ...

    def step_action_index(self, action_index: int) -> JsonDict: ...


@dataclass(frozen=True, slots=True)
class FixtureFailure:
    index: int
    category: str
    expected_next_hash: str
    actual_next_hash: str


@dataclass(frozen=True, slots=True)
class FixtureVerificationReport:
    total: int
    passed: int
    failed: int
    failures: list[FixtureFailure]


def load_fixtures_json_gz(path: str | Path) -> list[TransitionFixture]:
    p = Path(path)
    fixtures: list[TransitionFixture] = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fixtures.append(
                TransitionFixture(
                    obs_v1=rec["obs_v1"],
                    legal_action_mask=list(rec["legal_action_mask"]),
                    action_index=int(rec["action_index"]),
                    next_obs_hash=str(rec["next_obs_hash"]),
                    category=str(rec.get("category", "OTHER")),
                )
            )
    return fixtures


def verify_fixtures(
    sim: Simulator,
    fixtures: Iterable[TransitionFixture],
    *,
    cfg: ActionSpaceConfig = DEFAULT_ACTION_SPACE_CONFIG,
    max_failures: int = 20,
) -> FixtureVerificationReport:
    total = 0
    passed = 0
    failures: list[FixtureFailure] = []

    for i, fx in enumerate(fixtures):
        total += 1

        if fx.action_index < 0 or fx.action_index >= cfg.size:
            failures.append(
                FixtureFailure(
                    index=i,
                    category=fx.category,
                    expected_next_hash=fx.next_obs_hash,
                    actual_next_hash="invalid_action_index",
                )
            )
            if len(failures) >= max_failures:
                break
            continue

        if fx.legal_action_mask and fx.action_index < len(fx.legal_action_mask):
            if int(fx.legal_action_mask[fx.action_index]) != 1:
                failures.append(
                    FixtureFailure(
                        index=i,
                        category=fx.category,
                        expected_next_hash=fx.next_obs_hash,
                        actual_next_hash="masked_illegal",
                    )
                )
                if len(failures) >= max_failures:
                    break
                continue

        sim.reset_to_obs(fx.obs_v1)
        next_obs = sim.step_action_index(fx.action_index)
        actual_hash = normalize_and_hash(next_obs)

        if actual_hash == fx.next_obs_hash:
            passed += 1
            continue

        failures.append(
            FixtureFailure(
                index=i,
                category=fx.category,
                expected_next_hash=fx.next_obs_hash,
                actual_next_hash=actual_hash,
            )
        )
        if len(failures) >= max_failures:
            break

    return FixtureVerificationReport(
        total=total,
        passed=passed,
        failed=(total - passed),
        failures=failures,
    )


def load_simulator(factory_path: str) -> Simulator:
    mod_name, _, attr = factory_path.partition(":")
    if not mod_name or not attr:
        raise ValueError("factory_path must be like 'package.module:make_sim'")
    mod = importlib.import_module(mod_name)
    factory = getattr(mod, attr)
    sim = factory()
    return sim
