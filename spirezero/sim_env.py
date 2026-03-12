from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


JsonDict = dict[str, Any]


class SimEnv(Protocol):
    def reset(self, *, seed: int, character_class: str, ascension: int) -> JsonDict: ...

    def step(self, action_index: int) -> JsonDict: ...


@dataclass
class NotImplementedSimEnv:
    def reset(self, *, seed: int, character_class: str, ascension: int) -> JsonDict:
        raise NotImplementedError("SimEnv.reset not implemented yet")

    def step(self, action_index: int) -> JsonDict:
        raise NotImplementedError("SimEnv.step not implemented yet")
