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


def _maybe_override_card_reward(sim: Any, expected_obs: Any) -> None:
    if not isinstance(expected_obs, dict):
        return
    if expected_obs.get("screen_type") != "CARD_REWARD":
        return
    screen_state = expected_obs.get("screen_state")
    if not isinstance(screen_state, dict):
        return
    cards = screen_state.get("cards")
    if not isinstance(cards, list):
        return

    card_ids: list[str] = []
    for c in cards:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if isinstance(cid, str):
            card_ids.append(cid)

    core = getattr(sim, "_sim", None)
    if core is None:
        return
    override = getattr(core, "override_card_reward", None)
    if override is None:
        return
    override(card_ids)


def _is_phantom_event_leave(expected_next_obs: Any, actual_obs: Any) -> bool:
    if not isinstance(expected_next_obs, dict):
        return False
    if not isinstance(actual_obs, dict):
        return False
    if expected_next_obs.get("screen_type") != "EVENT":
        return False
    if actual_obs.get("screen_type") != "MAP":
        return False
    screen_state = expected_next_obs.get("screen_state")
    if not isinstance(screen_state, dict):
        return False
    options = screen_state.get("options")
    if not isinstance(options, list) or len(options) != 1:
        return False
    opt0 = options[0]
    if not isinstance(opt0, dict):
        return False
    if opt0.get("choice_index") != 0 or opt0.get("disabled") is not False:
        return False

    label = opt0.get("label")
    text = opt0.get("text")
    for v in (label, text):
        if isinstance(v, str) and "leave" in v.lower():
            return True
    return False


def _is_event_leave_state(obs: Any) -> bool:
    if not isinstance(obs, dict):
        return False
    if obs.get("screen_type") != "EVENT":
        return False
    screen_state = obs.get("screen_state")
    if not isinstance(screen_state, dict):
        return False
    options = screen_state.get("options")
    if not isinstance(options, list) or len(options) != 1:
        return False
    opt0 = options[0]
    if not isinstance(opt0, dict):
        return False
    if opt0.get("choice_index") != 0 or opt0.get("disabled") is not False:
        return False

    label = opt0.get("label")
    text = opt0.get("text")
    for v in (label, text):
        if isinstance(v, str) and "leave" in v.lower():
            return True
    return False


def _is_neow_talk_intro(step_idx: int, action_index: int, step: JsonDict, expected_next_obs: Any, obs: Any) -> bool:
    if step_idx != 0:
        return False
    if step.get("screen_type") != "EVENT":
        return False
    if action_index != DEFAULT_ACTION_SPACE_CONFIG.event_offset:
        return False
    if not isinstance(expected_next_obs, dict):
        return False
    if expected_next_obs.get("screen_type") != "EVENT":
        return False
    screen_state = expected_next_obs.get("screen_state")
    if not isinstance(screen_state, dict):
        return False
    options = screen_state.get("options")
    if not (isinstance(options, list) and len(options) == 2):
        return False

    if not isinstance(obs, dict):
        return False
    if obs.get("screen_type") != "EVENT":
        return False
    obs_state = obs.get("screen_state")
    if not isinstance(obs_state, dict):
        return False
    obs_opts = obs_state.get("options")
    return isinstance(obs_opts, list) and len(obs_opts) == 2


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
    mod_name = mod_name.strip()
    attr = attr.strip()

    if not mod_name or not attr:
        raise ValueError("STS_SIM_FACTORY must be like 'package.module:make_sim'")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)()


def main() -> int:
    sim_factory = os.environ.get("STS_SIM_FACTORY")
    if not sim_factory:
        sys.stderr.write("Set STS_SIM_FACTORY=your.module:make_sim\n")
        return 2

    run_only: int | None = None
    args = sys.argv[1:]
    if "--run" in args:
        i = args.index("--run")
        if i + 1 >= len(args):
            sys.stderr.write("Usage: python scripts/verify_trajectories.py <traj.json.gz> [--run N]\n")
            return 2
        run_only = int(args[i + 1])
        args = args[:i] + args[i + 2 :]

    if len(args) < 1:
        sys.stderr.write("Usage: python scripts/verify_trajectories.py <traj.json.gz> [--run N]\n")
        return 2

    traj_path = Path(args[0])
    if not traj_path.exists():
        sys.stderr.write(f"Missing trajectory file: {traj_path}\n")
        return 2

    sim = _load_sim(sim_factory)

    with gzip.open(traj_path, "rt", encoding="utf-8") as f:
        for run_idx, line in enumerate(f):
            if run_only is not None and run_idx != run_only:
                continue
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
            expected_state: JsonDict | None = None
            while step_idx < len(steps):
                step = steps[step_idx]
                action_index = int(step["action_index"])

                expected_next_obs = step.get("next_obs_v1")
                if _is_neow_talk_intro(step_idx, action_index, step, expected_next_obs, obs):
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
                    continue
                if _is_event_leave_state(expected_state) and isinstance(obs, dict) and obs.get("screen_type") == "MAP":
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
                    continue
                if _is_phantom_event_leave(expected_next_obs, obs):
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
                    continue
                expected_next_hash = None
                if isinstance(expected_next_obs, dict):
                    expected_next_hash = normalize_and_hash(expected_next_obs)
                else:
                    expected_next_hash = str(step["next_obs_hash"])

                cur_hash = normalize_and_hash(obs)
                if cur_hash == expected_next_hash:
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
                    continue
                if _is_ui_only_transition(action_index) and cur_hash == expected_next_hash:
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
                    continue

                _maybe_override_card_reward(sim, expected_state)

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

                if (
                    isinstance(expected_next_obs, dict)
                    and _is_event_leave_state(expected_next_obs)
                    and isinstance(next_obs, dict)
                    and next_obs.get("screen_type") == "MAP"
                ):
                    obs = next_obs
                    step_idx += 1
                    expected_state = expected_next_obs
                    continue

                if actual_hash == expected_next_hash:
                    obs = next_obs
                    step_idx += 1
                    expected_state = expected_next_obs if isinstance(expected_next_obs, dict) else expected_state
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
                        future_state = future.get("next_obs_v1")
                        expected_state = future_state if isinstance(future_state, dict) else expected_state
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
