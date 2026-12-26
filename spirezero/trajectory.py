from __future__ import annotations

from dataclasses import dataclass

import numpy as np


StateV1 = dict[str, np.ndarray]
StateV2 = dict[str, np.ndarray]


@dataclass(slots=True)
class Transition:
    state_v1: StateV1
    state_v2: StateV2
    search_type: str
    pi: np.ndarray
    reward: float
    legal_mask: np.ndarray | None = None


def copy_state_v1(state_v1: StateV1) -> StateV1:
    return {k: np.copy(v) for k, v in state_v1.items()}


def copy_state_v2(state_v2: StateV2) -> StateV2:
    return {k: np.copy(v) for k, v in state_v2.items()}
