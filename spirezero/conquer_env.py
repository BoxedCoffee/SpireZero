from __future__ import annotations

import faulthandler
from typing import Any

from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.sim_env import SimEnv

faulthandler.enable(all_threads=True)


def make_sim(**kwargs: Any) -> SimEnv:
    return LightspeedSimEnv(**kwargs)


ConquerSimEnv = LightspeedSimEnv
