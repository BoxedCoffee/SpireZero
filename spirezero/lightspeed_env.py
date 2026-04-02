from __future__ import annotations

import faulthandler
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spirezero.sim_env import JsonDict, SimEnv

faulthandler.enable(all_threads=True)


def _prefer_local_lightspeed_core_build() -> None:
    try:
        repo_root = Path(__file__).resolve().parents[1]
        candidate = repo_root / "sim_build" / "build" / "Release"
        if not candidate.exists():
            return
        p = str(candidate)
        if p not in sys.path:
            sys.path.insert(0, p)
    except Exception:
        return


def make_sim(**kwargs: Any) -> SimEnv:
    return LightspeedSimEnv(**kwargs)


_BASE_COMMANDS: tuple[str, ...] = ("key", "click", "wait", "state")


def _synthesize_available_commands(obs_v1: JsonDict) -> list[str]:
    screen_type = str(obs_v1.get("screen_type", "NONE")).upper()

    screen_state = obs_v1.get("screen_state")
    if not isinstance(screen_state, dict):
        screen_state = {}
    if screen_type == "GAME_OVER":
        return ["proceed", *_BASE_COMMANDS]

    if screen_type == "HAND_SELECT":
        cmds: list[str] = ["choose"]
        can_pick_zero = screen_state.get("can_pick_zero")
        if isinstance(can_pick_zero, bool) and can_pick_zero:
            cmds.append("cancel")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    if isinstance(obs_v1.get("combat_state"), dict):
        return ["play", "end", *_BASE_COMMANDS]

    potions = obs_v1.get("potions")
    has_player_potion = False
    if isinstance(potions, list):
        for p in potions:
            if not isinstance(p, dict):
                continue
            if p.get("can_discard") is True:
                has_player_potion = True
                break

    if screen_type == "MAP":
        return ["choose", "return", *_BASE_COMMANDS]

    if screen_type == "EVENT":
        return ["choose", *_BASE_COMMANDS]

    if screen_type == "COMBAT_REWARD":
        return ["choose", "proceed", *_BASE_COMMANDS]

    if screen_type == "CHEST":
        cmds: list[str] = ["choose", "proceed"]
        if has_player_potion:
            cmds.insert(1, "potion")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    if screen_type == "GRID":
        confirm_up = screen_state.get("confirm_up")
        if isinstance(confirm_up, bool) and confirm_up:
            return ["confirm", "cancel", *_BASE_COMMANDS]
        cancel_available = screen_state.get("cancel_available")
        if isinstance(cancel_available, bool) and cancel_available:
            return ["choose", "cancel", *_BASE_COMMANDS]
        return ["choose", *_BASE_COMMANDS]

    if screen_type == "SHOP_ROOM":
        cmds: list[str] = ["choose"]
        if has_player_potion:
            cmds.append("potion")
        cmds.append("proceed")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    if screen_type == "SHOP_SCREEN":
        gold = obs_v1.get("gold")
        gold_i = int(gold) if isinstance(gold, int) else 0

        inv_potions = obs_v1.get("potions")
        has_empty_potion_slot = False
        if isinstance(inv_potions, list):
            for p in inv_potions:
                if not isinstance(p, dict):
                    continue
                if (p.get("can_use") is False) and (p.get("can_discard") is False):
                    has_empty_potion_slot = True
                    break

        def any_affordable(items: Any) -> bool:
            if not isinstance(items, list):
                return False
            for it in items:
                if not isinstance(it, dict):
                    continue
                price = it.get("price")
                if isinstance(price, int) and price <= gold_i:
                    return True
            return False

        can_afford_cards = any_affordable(screen_state.get("cards"))
        can_afford_relics = any_affordable(screen_state.get("relics"))
        can_afford_potions = has_empty_potion_slot and any_affordable(screen_state.get("potions"))

        purge_available = screen_state.get("purge_available")
        purge_cost = screen_state.get("purge_cost")
        can_afford_purge = (
            isinstance(purge_available, bool)
            and purge_available
            and isinstance(purge_cost, int)
            and purge_cost <= gold_i
        )

        can_afford_any = can_afford_cards or can_afford_relics or can_afford_potions or can_afford_purge

        cmds: list[str] = []
        if can_afford_any:
            cmds.append("choose")
        if has_player_potion:
            cmds.append("potion")
        cmds.append("leave")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    if screen_type == "BOSS_REWARD":
        return ["choose", "skip", *_BASE_COMMANDS]

    if screen_type == "CARD_REWARD":
        cmds = ["choose"]
        if bool(screen_state.get("skip_available", False)):
            cmds.append("skip")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    if screen_type == "REST":
        rest_options = screen_state.get("rest_options")
        cmds: list[str] = []
        if isinstance(rest_options, list) and len(rest_options) == 0:
            cmds.append("proceed")
        else:
            cmds.append("choose")
        if has_player_potion:
            cmds.append("potion")
        cmds.extend(_BASE_COMMANDS)
        return cmds

    return list(_BASE_COMMANDS)


@dataclass
class LightspeedSimEnv(SimEnv):
    _sim: Any | None = None
    _last_seed: int | None = None
    _last_class: str | None = None
    _last_ascension: int | None = None
    _tensor_scalar: Any | None = None
    _tensor_categorical: Any | None = None
    _tensor_global_feats: Any | None = None
    _tensor_hand_ids: Any | None = None
    _tensor_hand_feats: Any | None = None
    _tensor_hand_mask: Any | None = None
    _tensor_monster_ids: Any | None = None
    _tensor_monster_feats: Any | None = None
    _tensor_monster_mask: Any | None = None
    _tensor_deck_ids: Any | None = None
    _tensor_deck_feats: Any | None = None
    _tensor_deck_mask: Any | None = None
    _tensor_relic_ids: Any | None = None
    _tensor_relic_feats: Any | None = None
    _tensor_relic_mask: Any | None = None
    _tensor_map_ids: Any | None = None
    _tensor_map_feats: Any | None = None
    _tensor_map_mask: Any | None = None

    def reset(self, *, seed: int, character_class: str, ascension: int) -> JsonDict:
        try:
            _prefer_local_lightspeed_core_build()
            import lightspeed_core  # type: ignore

            auto_resolve_neow = os.environ.get("STS_AUTO_RESOLVE_NEOW", "1").strip().lower() not in {"0", "false", "no"}

            self._last_seed = int(seed)
            self._last_class = str(character_class)
            self._last_ascension = int(ascension)

            self._sim = lightspeed_core.Simulator(
                int(seed),
                str(character_class),
                int(ascension),
                auto_resolve_neow=auto_resolve_neow,
            )
            raw = self._sim.get_state_dict()
            return self._to_obs_v1(raw)
        except Exception as e:
            raise RuntimeError(f"lightspeed_core reset failed: {e}") from e

    def reset_same_seed(self) -> JsonDict:
        if self._last_seed is None or self._last_class is None or self._last_ascension is None:
            raise RuntimeError("No prior reset() call to replay")
        return self.reset(seed=self._last_seed, character_class=self._last_class, ascension=self._last_ascension)

    def step(self, action_index: int) -> JsonDict:
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset() first")
        try:
            self._sim.step(int(action_index))
            raw = self._sim.get_state_dict()
            return self._to_obs_v1(raw)
        except Exception as e:
            raise RuntimeError(f"lightspeed_core step failed: {e}") from e

    def reset_tensor(self, *, seed: int, character_class: str, ascension: int):
        import numpy as np

        obs = self.reset(seed=seed, character_class=character_class, ascension=ascension)
        self._tensor_scalar = np.empty((3,), dtype=np.float32)
        self._tensor_categorical = np.empty((0,), dtype=np.int32)
        if self._sim is not None:
            self._sim.write_state_into(self._tensor_scalar, self._tensor_categorical)
        return self._tensor_scalar, self._tensor_categorical

    def step_tensor(self, action_index: int):
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset_tensor() first")
        if self._tensor_scalar is None or self._tensor_categorical is None:
            raise RuntimeError("Tensor buffers not initialized; call reset_tensor() first")
        self._sim.step(int(action_index))
        self._sim.write_state_into(self._tensor_scalar, self._tensor_categorical)
        return self._tensor_scalar, self._tensor_categorical

    def reset_tensor_v1(self, *, seed: int, character_class: str, ascension: int):
        import numpy as np

        self.reset(seed=seed, character_class=character_class, ascension=ascension)

        self._tensor_global_feats = np.zeros((16,), dtype=np.float32)
        self._tensor_hand_ids = np.zeros((20,), dtype=np.int32)
        self._tensor_hand_feats = np.zeros((20, 9), dtype=np.float32)
        self._tensor_hand_mask = np.zeros((20,), dtype=np.bool_)
        self._tensor_monster_ids = np.zeros((6,), dtype=np.int32)
        self._tensor_monster_feats = np.zeros((6, 12), dtype=np.float32)
        self._tensor_monster_mask = np.zeros((6,), dtype=np.bool_)

        if self._sim is not None:
            self._sim.write_state_v1_into(
                self._tensor_global_feats,
                self._tensor_hand_ids,
                self._tensor_hand_feats,
                self._tensor_hand_mask,
                self._tensor_monster_ids,
                self._tensor_monster_feats,
                self._tensor_monster_mask,
            )

        return {
            "global_feats": self._tensor_global_feats,
            "hand_ids": self._tensor_hand_ids,
            "hand_feats": self._tensor_hand_feats,
            "hand_mask": self._tensor_hand_mask,
            "monster_ids": self._tensor_monster_ids,
            "monster_feats": self._tensor_monster_feats,
            "monster_mask": self._tensor_monster_mask,
        }

    def reset_tensor_v2(self, *, seed: int, character_class: str, ascension: int):
        import numpy as np

        self.reset(seed=seed, character_class=character_class, ascension=ascension)

        self._tensor_deck_ids = np.zeros((100,), dtype=np.int32)
        self._tensor_deck_feats = np.zeros((100, 4), dtype=np.float32)
        self._tensor_deck_mask = np.zeros((100,), dtype=np.bool_)

        self._tensor_relic_ids = np.zeros((50,), dtype=np.int32)
        self._tensor_relic_feats = np.zeros((50, 2), dtype=np.float32)
        self._tensor_relic_mask = np.zeros((50,), dtype=np.bool_)

        self._tensor_map_ids = np.zeros((15,), dtype=np.int32)
        self._tensor_map_feats = np.zeros((15, 3), dtype=np.float32)
        self._tensor_map_mask = np.zeros((15,), dtype=np.bool_)

        if self._sim is not None:
            self._sim.write_state_v2_into(
                self._tensor_deck_ids,
                self._tensor_deck_feats,
                self._tensor_deck_mask,
                self._tensor_relic_ids,
                self._tensor_relic_feats,
                self._tensor_relic_mask,
                self._tensor_map_ids,
                self._tensor_map_feats,
                self._tensor_map_mask,
            )

        return {
            "deck_ids": self._tensor_deck_ids,
            "deck_feats": self._tensor_deck_feats,
            "deck_mask": self._tensor_deck_mask,
            "relic_ids": self._tensor_relic_ids,
            "relic_feats": self._tensor_relic_feats,
            "relic_mask": self._tensor_relic_mask,
            "map_ids": self._tensor_map_ids,
            "map_feats": self._tensor_map_feats,
            "map_mask": self._tensor_map_mask,
        }

    def step_tensor_v2(self, action_index: int):
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset_tensor_v2() first")
        if (
            self._tensor_deck_ids is None
            or self._tensor_deck_feats is None
            or self._tensor_deck_mask is None
            or self._tensor_relic_ids is None
            or self._tensor_relic_feats is None
            or self._tensor_relic_mask is None
            or self._tensor_map_ids is None
            or self._tensor_map_feats is None
            or self._tensor_map_mask is None
        ):
            raise RuntimeError("Tensor buffers not initialized; call reset_tensor_v2() first")

        self._sim.step(int(action_index))
        self._sim.write_state_v2_into(
            self._tensor_deck_ids,
            self._tensor_deck_feats,
            self._tensor_deck_mask,
            self._tensor_relic_ids,
            self._tensor_relic_feats,
            self._tensor_relic_mask,
            self._tensor_map_ids,
            self._tensor_map_feats,
            self._tensor_map_mask,
        )
        return {
            "deck_ids": self._tensor_deck_ids,
            "deck_feats": self._tensor_deck_feats,
            "deck_mask": self._tensor_deck_mask,
            "relic_ids": self._tensor_relic_ids,
            "relic_feats": self._tensor_relic_feats,
            "relic_mask": self._tensor_relic_mask,
            "map_ids": self._tensor_map_ids,
            "map_feats": self._tensor_map_feats,
            "map_mask": self._tensor_map_mask,
        }

    def step_tensor_v1(self, action_index: int):
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset_tensor_v1() first")
        if (
            self._tensor_global_feats is None
            or self._tensor_hand_ids is None
            or self._tensor_hand_feats is None
            or self._tensor_hand_mask is None
            or self._tensor_monster_ids is None
            or self._tensor_monster_feats is None
            or self._tensor_monster_mask is None
        ):
            raise RuntimeError("Tensor buffers not initialized; call reset_tensor_v1() first")

        self._sim.step(int(action_index))
        self._sim.write_state_v1_into(
            self._tensor_global_feats,
            self._tensor_hand_ids,
            self._tensor_hand_feats,
            self._tensor_hand_mask,
            self._tensor_monster_ids,
            self._tensor_monster_feats,
            self._tensor_monster_mask,
        )
        return {
            "global_feats": self._tensor_global_feats,
            "hand_ids": self._tensor_hand_ids,
            "hand_feats": self._tensor_hand_feats,
            "hand_mask": self._tensor_hand_mask,
            "monster_ids": self._tensor_monster_ids,
            "monster_feats": self._tensor_monster_feats,
            "monster_mask": self._tensor_monster_mask,
        }

    def serialize_combat_state(self) -> str:
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset() first")
        return str(self._sim.serialize_combat_state())

    def load_combat_state(self, snapshot_json: str) -> JsonDict:
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset() first")
        self._sim.load_combat_state(str(snapshot_json))
        raw = self._sim.get_state_dict()
        return self._to_obs_v1(raw)

    def _to_obs_v1(self, raw_state: Any) -> JsonDict:
        if not isinstance(raw_state, dict):
            raise TypeError(f"lightspeed_core.get_state_dict() must return dict, got {type(raw_state)}")
        obs_v1: JsonDict = raw_state
        cmds = obs_v1.get("available_commands")
        if (
            not isinstance(cmds, list)
            or not all(isinstance(c, str) for c in cmds)
            or len(cmds) == 0
        ):
            obs_v1["available_commands"] = _synthesize_available_commands(obs_v1)
        return obs_v1

    def is_terminal(self, obs_v1: JsonDict) -> bool:
        st = str(obs_v1.get("screen_type", "")).upper()
        return st in {"GAME_OVER", "COMPLETE", "VICTORY"}
