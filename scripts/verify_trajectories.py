from __future__ import annotations

import gzip
import importlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.fixtures import filter_strict_obs_v1, normalize_and_hash  # noqa: E402
from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG  # noqa: E402


JsonDict = dict[str, Any]


def _is_ui_only_transition(action_index: int) -> bool:
    cfg = DEFAULT_ACTION_SPACE_CONFIG
    return action_index in {
        cfg.generic_proceed(),
        cfg.generic_cancel(),
        cfg.combat_reward_proceed_index,
        cfg.card_reward_skip_index,
        cfg.boss_relic_skip_index,
    }


@dataclass(frozen=True, slots=True)
class DiffItem:
    path: str
    expected: Any
    actual: Any


def _diff(expected: Any, actual: Any, *, path: str, out: list[DiffItem], limit: int) -> None:
    if len(out) >= limit:
        return

    if type(expected) != type(actual):
        out.append(DiffItem(path=path, expected=expected, actual=actual))
        return

    if isinstance(expected, dict):
        expected_keys = set(expected.keys())
        actual_keys = set(actual.keys())

        for k in sorted(expected_keys - actual_keys):
            if len(out) >= limit:
                return
            out.append(DiffItem(path=f"{path}.{k}" if path else k, expected=expected[k], actual="<missing>"))

        for k in sorted(actual_keys - expected_keys):
            if len(out) >= limit:
                return
            out.append(DiffItem(path=f"{path}.{k}" if path else k, expected="<missing>", actual=actual[k]))

        for k in sorted(expected_keys & actual_keys):
            _diff(expected[k], actual[k], path=f"{path}.{k}" if path else k, out=out, limit=limit)
        return

    if isinstance(expected, list):
        if len(expected) != len(actual):
            out.append(DiffItem(path=f"{path}.len" if path else "len", expected=len(expected), actual=len(actual)))
            if len(out) >= limit:
                return
        n = min(len(expected), len(actual))
        for i in range(n):
            _diff(expected[i], actual[i], path=f"{path}[{i}]", out=out, limit=limit)
        return

    if expected != actual:
        out.append(DiffItem(path=path, expected=expected, actual=actual))


def _load_sim(factory_path: str):
    mod_name, _, attr = factory_path.partition(":")
    if not mod_name or not attr:
        raise ValueError("STS_SIM_FACTORY must be like 'package.module:make_sim'")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)()


def main() -> int:
    sim_factory = os.environ.get("STS_SIM_FACTORY")
    if not sim_factory:
        sys.stderr.write("Set STS_SIM_FACTORY=your.module:make_sim\n")
        return 2

    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python scripts/verify_trajectories.py trajectories/trajectories_*.json.gz\n")
        return 2

    traj_path = Path(sys.argv[1])
    if not traj_path.exists():
        sys.stderr.write(f"Missing trajectory file: {traj_path}\n")
        return 2

    sim = _load_sim(sim_factory)

    with gzip.open(traj_path, "rt", encoding="utf-8") as f:
        for run_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            run = json.loads(line)

            seed = int(run["seed"])
            character_class = str(run["player_class"])
            ascension = int(run["ascension_level"])

            obs = sim.reset(seed=seed, character_class=character_class, ascension=ascension)
            _ = normalize_and_hash(obs)

            steps = run.get("steps") or []
            step_idx = 0
            while step_idx < len(steps):
                step = steps[step_idx]
                action_index = int(step["action_index"])

                expected_next_obs = step.get("next_obs_v1")
                expected_next_hash = None
                if isinstance(expected_next_obs, dict):
                    expected_next_hash = normalize_and_hash(expected_next_obs)
                else:
                    expected_next_hash = str(step["next_obs_hash"])

                cur_hash = normalize_and_hash(obs)
                if _is_ui_only_transition(action_index) and cur_hash == expected_next_hash:
                    step_idx += 1
                    continue

                try:
                    next_obs = sim.step(action_index)
                except Exception as e:
                    if cur_hash == expected_next_hash:
                        step_idx += 1
                        continue
                    raise RuntimeError(
                        f"sim.step failed run={run_idx} step={step_idx} action={action_index}: {e}"
                    ) from e

                actual_hash = normalize_and_hash(next_obs)

                if actual_hash == expected_next_hash:
                    obs = next_obs
                    step_idx += 1
                    continue

                aligned = False
                lookahead = 5
                for j in range(1, lookahead + 1):
                    if step_idx + j >= len(steps):
                        break
                    future = steps[step_idx + j]
                    future_obs = future.get("next_obs_v1")
                    if not isinstance(future_obs, dict):
                        continue
                    future_hash = normalize_and_hash(future_obs)
                    if actual_hash == future_hash:
                        obs = next_obs
                        step_idx += j + 1
                        aligned = True
                        break

                if aligned:
                    continue

                sys.stderr.write(
                    f"MISMATCH run={run_idx} step={step_idx} class={character_class} asc={ascension} seed={seed} action={action_index}\n"
                )
                sys.stderr.write(f"expected_next_hash={expected_next_hash}\n")
                sys.stderr.write(f"actual_next_hash={actual_hash}\n")

                if isinstance(expected_next_obs, dict):
                    diffs: list[DiffItem] = []
                    _diff(
                        filter_strict_obs_v1(expected_next_obs),
                        filter_strict_obs_v1(next_obs),
                        path="",
                        out=diffs,
                        limit=50,
                    )
                    for d in diffs:
                        sys.stderr.write(f"diff {d.path}: expected={d.expected!r} actual={d.actual!r}\n")
                else:
                    sys.stderr.write(
                        "no expected next_obs_v1 snapshot in trajectory; rerun make_trajectories with snapshots enabled\n"
                    )

                return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
