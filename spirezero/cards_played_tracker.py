from __future__ import annotations

from typing import Any

JsonDict = dict[str, Any]


class CardsPlayedTracker:
    def __init__(self) -> None:
        self._in_combat = False
        self._turn: int | None = None
        self._count = 0
        self._prev_hand_size: int | None = None
        self._uncertain = False

    def reset(self) -> None:
        self._in_combat = False
        self._turn = None
        self._count = 0
        self._prev_hand_size = None
        self._uncertain = False

    def update(self, obs_v1: JsonDict, *, action_was_play: bool) -> None:
        combat = obs_v1.get("combat_state")
        if not isinstance(combat, dict):
            self.reset()
            return

        turn = combat.get("turn")
        hand_any = combat.get("hand") or []
        hand_size = len(hand_any) if isinstance(hand_any, list) else 0

        if not self._in_combat:
            self._in_combat = True
            self._turn = int(turn) if isinstance(turn, int) else None
            self._count = 0
            self._prev_hand_size = hand_size
            self._uncertain = False
            return

        if isinstance(turn, int) and self._turn is not None and turn != self._turn:
            self._turn = turn
            self._count = 0
            self._prev_hand_size = hand_size
            self._uncertain = False
            return

        if action_was_play:
            if self._prev_hand_size is not None and hand_size < self._prev_hand_size:
                self._count += 1
                self._uncertain = False
            else:
                self._uncertain = True

        self._prev_hand_size = hand_size

    def get_count(self, *, normality_active: bool) -> int:
        if normality_active and self._uncertain:
            return 3
        return self._count
