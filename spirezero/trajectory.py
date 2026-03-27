from __future__ import annotations

from dataclasses import dataclass

import numpy as np


StateV1 = dict[str, np.ndarray]


@dataclass(slots=True)
class Transition:
    state_v1: StateV1
    pi: np.ndarray
    reward: float


def copy_state_v1(state_v1: StateV1) -> StateV1:
    return {k: np.copy(v) for k, v in state_v1.items()}
