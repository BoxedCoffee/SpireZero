from __future__ import annotations

from typing import Any

from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.sim_env import SimEnv


def make_sim(**kwargs: Any) -> SimEnv:
    return LightspeedSimEnv(**kwargs)


LightspeedBackedSimEnv = LightspeedSimEnv
