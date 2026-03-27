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
    p.add_argument("--impl", choices=["env", "core"], default="env")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=8200308523772694147)
    p.add_argument("--character-class", type=str, default="IRONCLAD")
    p.add_argument("--ascension", type=int, default=0)
    p.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=200)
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


def _load_impl(name: str, *, seed: int, character_class: str, ascension: int):
    if name == "env":
        from spirezero.sim_factory import make_sim

        sim = make_sim()
        obs = sim.reset(seed=seed, character_class=character_class, ascension=ascension)
        step_fn = sim.step
        reset_fn = lambda: sim.reset(seed=seed, character_class=character_class, ascension=ascension)
        return obs, step_fn, reset_fn

    import lightspeed_core  # type: ignore

    auto_resolve = os.environ.get("STS_AUTO_RESOLVE_NEOW", "1").strip().lower() not in {"0", "false", "no"}
    sim = lightspeed_core.Simulator(int(seed), str(character_class), int(ascension), auto_resolve_neow=auto_resolve)
    obs = sim.get_state_dict()

    def step_fn(action_index: int):
        sim.step(int(action_index))
        return sim.get_state_dict()

    def reset_fn():
        nonlocal sim
        sim = lightspeed_core.Simulator(int(seed), str(character_class), int(ascension), auto_resolve_neow=auto_resolve)
        return sim.get_state_dict()

    return obs, step_fn, reset_fn


def main() -> int:
    args = _parse_args()

    from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg

    rng = random.Random(int(args.rng_seed))

    obs, step_fn, reset_fn = _load_impl(
        args.impl,
        seed=int(args.seed),
        character_class=str(args.character_class),
        ascension=int(args.ascension),
    )

    screens = Counter()
    resets = 0

    total_target = int(args.steps)
    warmup = max(0, int(args.warmup_steps))

    for _ in range(warmup):
        a = _action_for_obs(obs, cfg=cfg, rng=rng, policy=str(args.policy))
        try:
            obs = step_fn(a)
        except Exception:
            obs = reset_fn()
            resets += 1

    start = time.perf_counter()

    for _ in range(total_target):
        screens[str(obs.get("screen_type", "<missing>")).upper()] += 1
        a = _action_for_obs(obs, cfg=cfg, rng=rng, policy=str(args.policy))
        try:
            obs = step_fn(a)
        except Exception:
            obs = reset_fn()
            resets += 1

    elapsed = time.perf_counter() - start
    sps = total_target / elapsed if elapsed > 0 else 0.0

    print(f"impl={args.impl} policy={args.policy} steps={total_target} elapsed_s={elapsed:.6f} sps={sps:.2f} resets={resets}")
    top = screens.most_common(10)
    print("top_screens=" + ",".join(f"{k}:{v}" for k, v in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
