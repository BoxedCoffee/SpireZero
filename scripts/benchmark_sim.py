from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import os
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["env", "core", "group"], default="env")
    p.add_argument("--mode", choices=["full", "tensor", "step-only", "compare"], default="full")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=8200308523772694147)
    p.add_argument("--character-class", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--group-par", choices=["0", "1"], default="1")
    return p.parse_args()


def _action_for_obs(obs: dict[str, Any], *, cfg: Any, rng: random.Random, policy: str) -> int:
    screen_type = str(obs.get("screen_type", "NONE")).upper()
    available = obs.get("available_commands")
    available_set = {str(c).strip().lower() for c in available} if isinstance(available, list) else set()

    if screen_type in {"NONE", "COMBAT"} or isinstance(obs.get("combat_state"), dict):
        if policy == "random":
            combat = obs.get("combat_state")
            hand = combat.get("hand") if isinstance(combat, dict) else None
            monsters = combat.get("monsters") if isinstance(combat, dict) else None
            hand_len = len(hand) if isinstance(hand, list) else 0
            monster_len = len(monsters) if isinstance(monsters, list) else 0
            if hand_len > 0 and "play" in available_set:
                hand_idx = rng.randrange(min(hand_len, cfg.max_hand))
                target_idx = 0
                if monster_len > 0:
                    target_idx = rng.randrange(min(monster_len, cfg.max_monsters)) + 1
                return cfg.play_card_index(hand_idx, target_idx)
        return cfg.end_turn_index

    if screen_type == "MAP":
        return cfg.map_offset

    if screen_type == "EVENT":
        return cfg.event_offset

    if screen_type == "COMBAT_REWARD":
        return cfg.combat_reward_proceed_index

    if screen_type == "CARD_REWARD":
        return cfg.card_reward_offset

    if screen_type == "BOSS_REWARD":
        return cfg.boss_relic_offset

    if screen_type in {"CHEST", "TREASURE"}:
        return cfg.generic_choose_offset

    if screen_type in {"SHOP_ROOM", "SHOP_SCREEN"}:
        if "choose" in available_set:
            return cfg.generic_choose_offset
        return cfg.generic_proceed_index

    if screen_type == "REST":
        ss = obs.get("screen_state")
        rest_options = ss.get("rest_options") if isinstance(ss, dict) else None
        if isinstance(rest_options, list) and len(rest_options) == 0:
            return cfg.generic_proceed_index
        return cfg.campfire_rest_index()

    if screen_type == "GRID":
        ss = obs.get("screen_state")
        confirm_up = ss.get("confirm_up") if isinstance(ss, dict) else None
        if confirm_up is True:
            return cfg.grid_confirm_index
        return cfg.grid_select_offset

    if screen_type in {"HAND_SELECT"}:
        return cfg.generic_cancel_index

    if screen_type in {"GAME_OVER", "VICTORY", "COMPLETE"}:
        return cfg.generic_proceed_index

    if "proceed" in available_set or "confirm" in available_set:
        return cfg.generic_proceed_index

    if "choose" in available_set:
        return cfg.generic_choose_offset

    return cfg.generic_cancel_index


class _Backend:
    def reset_full(self) -> dict[str, Any]:
        raise NotImplementedError

    def step_full(self, action_index: int) -> dict[str, Any]:
        raise NotImplementedError

    def step_only(self, action_index: int) -> None:
        raise NotImplementedError

    def write_tensor_into(self, scalar_features: Any, categorical_features: Any) -> None:
        raise NotImplementedError


def _make_backend(name: str, *, seed: int, character_class: str, ascension: int) -> _Backend:
    if name == "env":
        from spirezero.sim_factory import make_sim

        class EnvBackend(_Backend):
            def __init__(self) -> None:
                self._sim = make_sim()

            def reset_full(self) -> dict[str, Any]:
                return self._sim.reset(seed=seed, character_class=character_class, ascension=ascension)

            def step_full(self, action_index: int) -> dict[str, Any]:
                return self._sim.step(int(action_index))

            def step_only(self, action_index: int) -> None:
                core = getattr(self._sim, "_sim", None)
                if core is None:
                    raise RuntimeError("env backend not initialized")
                core.step(int(action_index))

            def write_tensor_into(self, scalar_features: Any, categorical_features: Any) -> None:
                core = getattr(self._sim, "_sim", None)
                if core is None:
                    raise RuntimeError("env backend not initialized")
                core.write_state_into(scalar_features, categorical_features)

        return EnvBackend()

    import lightspeed_core  # type: ignore

    auto_resolve = os.environ.get("STS_AUTO_RESOLVE_NEOW", "1").strip().lower() not in {"0", "false", "no"}

    class CoreBackend(_Backend):
        def __init__(self) -> None:
            self._sim = lightspeed_core.Simulator(
                int(seed),
                str(character_class),
                int(ascension),
                auto_resolve_neow=auto_resolve,
            )

        def reset_full(self) -> dict[str, Any]:
            self._sim = lightspeed_core.Simulator(
                int(seed),
                str(character_class),
                int(ascension),
                auto_resolve_neow=auto_resolve,
            )
            return self._sim.get_state_dict()

        def step_full(self, action_index: int) -> dict[str, Any]:
            self._sim.step(int(action_index))
            return self._sim.get_state_dict()

        def step_only(self, action_index: int) -> None:
            self._sim.step(int(action_index))

        def write_tensor_into(self, scalar_features: Any, categorical_features: Any) -> None:
            self._sim.write_state_into(scalar_features, categorical_features)

    return CoreBackend()


def _run_group_tensor(*, steps: int, num_envs: int, seed: int, character_class: str, ascension: int) -> float:
    import numpy as np

    import lightspeed_core  # type: ignore

    from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG

    auto_resolve = os.environ.get("STS_AUTO_RESOLVE_NEOW", "1").strip().lower() not in {"0", "false", "no"}

    seeds = np.full((num_envs,), int(seed), dtype=np.int64)
    group = lightspeed_core.SimulatorGroup(seeds, str(character_class), int(ascension), auto_resolve_neow=auto_resolve)
    actions = np.full((num_envs,), int(DEFAULT_ACTION_SPACE_CONFIG.end_turn_index), dtype=np.int32)
    scalar = np.empty((num_envs, 3), dtype=np.float32)
    cat = np.empty((num_envs, 0), dtype=np.int32)

    group.step_batch_into(actions, scalar, cat)
    start = time.perf_counter()
    for _ in range(steps):
        group.step_batch_into(actions, scalar, cat)
    return time.perf_counter() - start


def _make_action_plan(
    backend: _Backend,
    *,
    cfg: Any,
    rng: random.Random,
    policy: str,
    warmup_steps: int,
    steps: int,
) -> list[int]:
    import numpy as np

    from spirezero.action_mask import get_legal_action_mask

    obs = backend.reset_full()
    actions: list[int] = []
    total = warmup_steps + steps
    for _ in range(total):
        mask = get_legal_action_mask(obs)
        if policy == "random":
            legal = np.flatnonzero(mask)
            if len(legal) == 0:
                raise RuntimeError("no legal actions")
            a = int(rng.choice(legal))
        else:
            if bool(mask[cfg.end_turn_index]):
                a = int(cfg.end_turn_index)
            else:
                legal = np.flatnonzero(mask)
                if len(legal) == 0:
                    raise RuntimeError("no legal actions")
                a = int(legal[0])
        actions.append(int(a))
        obs = backend.step_full(int(a))
    return actions


def _run_full_replay(backend: _Backend, *, actions: list[int], warmup_steps: int) -> float:
    _ = backend.reset_full()
    for a in actions[:warmup_steps]:
        _ = backend.step_full(int(a))

    start = time.perf_counter()
    for a in actions[warmup_steps:]:
        _ = backend.step_full(int(a))
    return time.perf_counter() - start


def _run_step_only_replay(backend: _Backend, *, actions: list[int], warmup_steps: int) -> float:
    _ = backend.reset_full()
    for a in actions[:warmup_steps]:
        backend.step_only(int(a))

    start = time.perf_counter()
    for a in actions[warmup_steps:]:
        backend.step_only(int(a))
    return time.perf_counter() - start


def _run_tensor_replay(
    backend: _Backend,
    *,
    actions: list[int],
    warmup_steps: int,
    scalar_features: Any,
    categorical_features: Any,
) -> float:
    _ = backend.reset_full()
    backend.write_tensor_into(scalar_features, categorical_features)
    for a in actions[:warmup_steps]:
        backend.step_only(int(a))
        backend.write_tensor_into(scalar_features, categorical_features)

    start = time.perf_counter()
    for a in actions[warmup_steps:]:
        backend.step_only(int(a))
        backend.write_tensor_into(scalar_features, categorical_features)
    return time.perf_counter() - start


def main() -> int:
    args = _parse_args()

    os.environ["STS_GROUP_PAR"] = str(args.group_par)

    from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg

    rng = random.Random(int(args.rng_seed))

    if args.impl == "group":
        n = int(args.num_envs)
        if n <= 0:
            raise RuntimeError("--num-envs must be positive")
        total_target = int(args.steps)
        elapsed = _run_group_tensor(
            steps=total_target,
            num_envs=n,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        agg_sps = (total_target * n) / elapsed if elapsed > 0 else 0.0
        print(
            f"impl=group mode=tensor num_envs={n} steps={total_target} elapsed_s={elapsed:.6f} agg_sps={agg_sps:.2f}"
        )
        return 0

    total_target = int(args.steps)
    warmup = max(0, int(args.warmup_steps))

    if args.mode == "full":
        backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        obs = backend.reset_full()
        screens = Counter()
        resets = 0

        for _ in range(warmup):
            a = _action_for_obs(obs, cfg=cfg, rng=rng, policy=str(args.policy))
            try:
                obs = backend.step_full(int(a))
            except Exception:
                obs = backend.reset_full()
                resets += 1

        start = time.perf_counter()
        for _ in range(total_target):
            screens[str(obs.get("screen_type", "<missing>")).upper()] += 1
            a = _action_for_obs(obs, cfg=cfg, rng=rng, policy=str(args.policy))
            try:
                obs = backend.step_full(int(a))
            except Exception:
                obs = backend.reset_full()
                resets += 1
        elapsed = time.perf_counter() - start
        sps = total_target / elapsed if elapsed > 0 else 0.0

        print(
            f"impl={args.impl} mode={args.mode} policy={args.policy} steps={total_target} "
            f"elapsed_s={elapsed:.6f} sps={sps:.2f} resets={resets}"
        )
        top = screens.most_common(10)
        print("top_screens=" + ",".join(f"{k}:{v}" for k, v in top))
        return 0

    if args.mode == "tensor":
        import numpy as np

        plan_backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        actions = _make_action_plan(
            plan_backend,
            cfg=cfg,
            rng=rng,
            policy=str(args.policy),
            warmup_steps=warmup,
            steps=total_target,
        )

        backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        scalar_features = np.empty((3,), dtype=np.float32)
        categorical_features = np.empty((0,), dtype=np.int32)
        elapsed = _run_tensor_replay(
            backend,
            actions=actions,
            warmup_steps=warmup,
            scalar_features=scalar_features,
            categorical_features=categorical_features,
        )
        sps = total_target / elapsed if elapsed > 0 else 0.0
        print(
            f"impl={args.impl} mode={args.mode} policy={args.policy} steps={total_target} "
            f"elapsed_s={elapsed:.6f} sps={sps:.2f}"
        )
        return 0

    if args.mode in {"step-only", "compare"}:
        plan_backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        actions = _make_action_plan(
            plan_backend,
            cfg=cfg,
            rng=rng,
            policy=str(args.policy),
            warmup_steps=warmup,
            steps=total_target,
        )

        if args.mode == "step-only":
            step_backend = _make_backend(
                args.impl,
                seed=int(args.seed),
                character_class=str(args.character_class),
                ascension=int(args.ascension),
            )
            elapsed = _run_step_only_replay(step_backend, actions=actions, warmup_steps=warmup)
            sps = total_target / elapsed if elapsed > 0 else 0.0
            print(
                f"impl={args.impl} mode={args.mode} policy={args.policy} steps={total_target} "
                f"elapsed_s={elapsed:.6f} sps={sps:.2f}"
            )
            return 0

        import numpy as np

        full_backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        tensor_backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )
        step_backend = _make_backend(
            args.impl,
            seed=int(args.seed),
            character_class=str(args.character_class),
            ascension=int(args.ascension),
        )

        full_elapsed = _run_full_replay(full_backend, actions=actions, warmup_steps=warmup)
        scalar_features = np.empty((3,), dtype=np.float32)
        categorical_features = np.empty((0,), dtype=np.int32)
        tensor_elapsed = _run_tensor_replay(
            tensor_backend,
            actions=actions,
            warmup_steps=warmup,
            scalar_features=scalar_features,
            categorical_features=categorical_features,
        )
        step_elapsed = _run_step_only_replay(step_backend, actions=actions, warmup_steps=warmup)

        full_sps = total_target / full_elapsed if full_elapsed > 0 else 0.0
        tensor_sps = total_target / tensor_elapsed if tensor_elapsed > 0 else 0.0
        step_sps = total_target / step_elapsed if step_elapsed > 0 else 0.0
        dict_overhead_pct = ((full_elapsed - step_elapsed) / full_elapsed * 100.0) if full_elapsed > 0 else 0.0
        tensor_overhead_pct = ((tensor_elapsed - step_elapsed) / tensor_elapsed * 100.0) if tensor_elapsed > 0 else 0.0

        print(
            f"impl={args.impl} mode=compare policy={args.policy} steps={total_target} "
            f"full_elapsed_s={full_elapsed:.6f} full_sps={full_sps:.2f} "
            f"tensor_elapsed_s={tensor_elapsed:.6f} tensor_sps={tensor_sps:.2f} "
            f"step_only_elapsed_s={step_elapsed:.6f} step_only_sps={step_sps:.2f} "
            f"dict_overhead_pct={dict_overhead_pct:.2f} tensor_overhead_pct={tensor_overhead_pct:.2f}"
        )
        return 0

    raise RuntimeError(f"unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
