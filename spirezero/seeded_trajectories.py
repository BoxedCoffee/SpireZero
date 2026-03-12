from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from spirezero.fixtures import normalize_and_hash


JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class TrajectoryStep:
    action_index: int
    obs_hash: str
    next_obs_hash: str
    screen_type: str
    next_obs_v1: JsonDict | None = None


@dataclass(frozen=True, slots=True)
class SeededTrajectoryFixture:
    seed: int
    player_class: str
    ascension_level: int
    steps: list[TrajectoryStep]


def iter_transition_records(path: str | Path) -> Iterator[JsonDict]:
    p = Path(path)
    with p.open("rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def build_seeded_trajectories(path: str | Path, *, include_next_obs: bool = True) -> list[SeededTrajectoryFixture]:
    runs: list[SeededTrajectoryFixture] = []

    current_seed: int | None = None
    current_class: str | None = None
    current_asc: int | None = None
    current_steps: list[TrajectoryStep] = []

    last_floor: int | None = None

    def flush() -> None:
        nonlocal current_seed, current_class, current_asc, current_steps, last_floor
        if current_seed is None or current_class is None or current_asc is None:
            current_seed = None
            current_class = None
            current_asc = None
            current_steps = []
            last_floor = None
            return
        if not current_steps:
            current_seed = None
            current_class = None
            current_asc = None
            current_steps = []
            last_floor = None
            return
        runs.append(
            SeededTrajectoryFixture(
                seed=current_seed,
                player_class=current_class,
                ascension_level=current_asc,
                steps=current_steps,
            )
        )
        current_seed = None
        current_class = None
        current_asc = None
        current_steps = []
        last_floor = None

    for rec in iter_transition_records(path):
        obs = rec.get("obs_v1")
        next_obs = rec.get("next_obs_v1")
        action_index = rec.get("action_index")

        if not isinstance(obs, dict) or not isinstance(next_obs, dict) or not isinstance(action_index, int):
            continue

        seed = obs.get("seed")
        if not isinstance(seed, int):
            continue

        floor = obs.get("floor")
        floor_i = int(floor) if isinstance(floor, int) else None

        if current_seed is not None:
            if seed != current_seed:
                flush()
            elif last_floor is not None and floor_i is not None and floor_i < last_floor:
                flush()

        if current_seed is None:
            current_seed = seed
            current_class = str(obs.get("class", ""))
            current_asc = int(obs.get("ascension_level", 0) or 0)
            current_steps = []
            last_floor = floor_i

        if floor_i is not None:
            last_floor = floor_i

        obs_hash = normalize_and_hash(obs)
        next_hash = normalize_and_hash(next_obs)

        screen_type = str(obs.get("screen_type", ""))

        current_steps.append(
            TrajectoryStep(
                action_index=action_index,
                obs_hash=obs_hash,
                next_obs_hash=next_hash,
                screen_type=screen_type,
                next_obs_v1=next_obs if include_next_obs else None,
            )
        )

    flush()
    return runs


def save_seeded_trajectories_json_gz(runs: list[SeededTrajectoryFixture], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for run in runs:
            f.write(json.dumps(asdict(run), sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            f.write("\n")
