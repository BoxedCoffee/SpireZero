from __future__ import annotations

import gzip
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, ActionSpaceConfig
from spirezero.fixtures import TransitionFixture, filter_strict_obs_v1, normalize_and_hash


JsonDict = dict[str, Any]


def _remap_sim_env_action(obs_v1: JsonDict, action_index: int, cfg: ActionSpaceConfig) -> int:
    if str(obs_v1.get("screen_type", "")).upper() != "EVENT":
        return action_index
    if not (cfg.event_offset <= action_index < (cfg.event_offset + cfg.max_event_options)):
        return action_index

    # In early Neow reward events, simulator indexing can be shifted by +1
    # relative to recorded CommMod-style action indices.
    if not isinstance(obs_v1.get("seed_count_neow"), int):
        return action_index

    screen_state = obs_v1.get("screen_state")
    if not isinstance(screen_state, dict):
        return action_index
    options = screen_state.get("options")
    if not isinstance(options, list) or len(options) <= 1:
        return action_index

    remapped = action_index + 1
    max_idx = cfg.event_offset + cfg.max_event_options - 1
    return remapped if remapped <= max_idx else action_index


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


@dataclass(frozen=True, slots=True)
class FixtureVerificationCompatReport:
    total: int
    attempted: int
    passed: int
    failed: int
    skipped_not_reset_aligned: int
    skipped_missing_seed_info: int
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


def verify_fixtures_with_sim_env(
    sim_env: Any,
    fixtures: Iterable[TransitionFixture],
    *,
    cfg: ActionSpaceConfig = DEFAULT_ACTION_SPACE_CONFIG,
    max_failures: int = 20,
) -> FixtureVerificationCompatReport:
    total = 0
    attempted = 0
    passed = 0
    failures: list[FixtureFailure] = []
    skipped_not_reset_aligned = 0
    skipped_missing_seed_info = 0
    seen_run_keys: set[tuple[int, str, int]] = set()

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

        obs_v1 = fx.obs_v1 if isinstance(fx.obs_v1, dict) else {}
        seed = obs_v1.get("seed")
        character_class = obs_v1.get("class")
        ascension = obs_v1.get("ascension_level")

        if not isinstance(seed, int) or not isinstance(character_class, str) or not isinstance(ascension, int):
            skipped_missing_seed_info += 1
            continue

        run_key = (seed, character_class, ascension)
        if run_key in seen_run_keys:
            skipped_not_reset_aligned += 1
            continue
        seen_run_keys.add(run_key)

        try:
            reset_obs = sim_env.reset(seed=seed, character_class=character_class, ascension=ascension)
        except Exception:
            failures.append(
                FixtureFailure(
                    index=i,
                    category=fx.category,
                    expected_next_hash=fx.next_obs_hash,
                    actual_next_hash="reset_failed",
                )
            )
            if len(failures) >= max_failures:
                break
            continue

        if filter_strict_obs_v1(reset_obs) != filter_strict_obs_v1(obs_v1):
            skipped_not_reset_aligned += 1
            continue

        attempted += 1
        applied_action_index = _remap_sim_env_action(reset_obs, fx.action_index, cfg)
        try:
            next_obs = sim_env.step(applied_action_index)
        except Exception:
            failures.append(
                FixtureFailure(
                    index=i,
                    category=fx.category,
                    expected_next_hash=fx.next_obs_hash,
                    actual_next_hash="step_failed",
                )
            )
            if len(failures) >= max_failures:
                break
            continue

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

    failed = len(failures)
    return FixtureVerificationCompatReport(
        total=total,
        attempted=attempted,
        passed=passed,
        failed=failed,
        skipped_not_reset_aligned=skipped_not_reset_aligned,
        skipped_missing_seed_info=skipped_missing_seed_info,
        failures=failures,
    )
