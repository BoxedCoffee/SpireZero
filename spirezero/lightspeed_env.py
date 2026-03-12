from __future__ import annotations

import faulthandler
from dataclasses import dataclass
from typing import Any

from spirezero.sim_env import JsonDict, SimEnv

faulthandler.enable(all_threads=True)


def make_sim(**kwargs: Any) -> SimEnv:
    return LightspeedSimEnv(**kwargs)


@dataclass
class LightspeedSimEnv(SimEnv):
    _sim: Any | None = None

    def reset(self, *, seed: int, character_class: str, ascension: int) -> JsonDict:
        try:
            import lightspeed_core  # type: ignore

            self._sim = lightspeed_core.Simulator(int(seed), str(character_class), int(ascension))
            raw = self._sim.get_state_dict()
            return self._to_obs_v1(raw)
        except Exception as e:
            raise RuntimeError(f"lightspeed_core reset failed: {e}") from e

    def step(self, action_index: int) -> JsonDict:
        if self._sim is None:
            raise RuntimeError("Simulator not initialized; call reset() first")
        try:
            self._sim.step(int(action_index))
            raw = self._sim.get_state_dict()
            return self._to_obs_v1(raw)
        except Exception as e:
            raise RuntimeError(f"lightspeed_core step failed: {e}") from e

    def _to_obs_v1(self, raw_state: Any) -> JsonDict:
        if not isinstance(raw_state, dict):
            raise TypeError(f"lightspeed_core.get_state_dict() must return dict, got {type(raw_state)}")
        return raw_state
