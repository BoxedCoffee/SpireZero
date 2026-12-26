"""spirezero/tensor_bridge.py

Single source of truth for allocating, filling, and converting V1 + V2 + card-reward
observation buffers between `lightspeed_core.Simulator` and `PolicyValueNet`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class StateBuffers:
    # V1 — combat / global
    global_feats: np.ndarray
    hand_ids: np.ndarray
    hand_feats: np.ndarray
    hand_mask: np.ndarray
    monster_ids: np.ndarray
    monster_feats: np.ndarray
    monster_mask: np.ndarray
    # V2 — deck / relics / map
    deck_ids: np.ndarray
    deck_feats: np.ndarray
    deck_mask: np.ndarray
    relic_ids: np.ndarray
    relic_feats: np.ndarray
    relic_mask: np.ndarray
    map_ids: np.ndarray
    map_feats: np.ndarray
    map_mask: np.ndarray
    # Card reward options
    reward_card_ids: np.ndarray
    reward_card_mask: np.ndarray

    @classmethod
    def allocate(cls) -> "StateBuffers":
        return cls(
            global_feats=np.zeros((16,), dtype=np.float32),
            hand_ids=np.zeros((20,), dtype=np.int32),
            hand_feats=np.zeros((20, 9), dtype=np.float32),
            hand_mask=np.zeros((20,), dtype=np.bool_),
            monster_ids=np.zeros((6,), dtype=np.int32),
            monster_feats=np.zeros((6, 12), dtype=np.float32),
            monster_mask=np.zeros((6,), dtype=np.bool_),
            deck_ids=np.zeros((100,), dtype=np.int32),
            deck_feats=np.zeros((100, 4), dtype=np.float32),
            deck_mask=np.zeros((100,), dtype=np.bool_),
            relic_ids=np.zeros((50,), dtype=np.int32),
            relic_feats=np.zeros((50, 2), dtype=np.float32),
            relic_mask=np.zeros((50,), dtype=np.bool_),
            map_ids=np.zeros((15,), dtype=np.int32),
            map_feats=np.zeros((15, 3), dtype=np.float32),
            map_mask=np.zeros((15,), dtype=np.bool_),
            reward_card_ids=np.zeros((5,), dtype=np.int32),
            reward_card_mask=np.zeros((5,), dtype=np.bool_),
        )

    def fill(self, sim: Any) -> None:
        sim.write_state_v1_into(
            self.global_feats,
            self.hand_ids,
            self.hand_feats,
            self.hand_mask,
            self.monster_ids,
            self.monster_feats,
            self.monster_mask,
        )
        sim.write_state_v2_into(
            self.deck_ids,
            self.deck_feats,
            self.deck_mask,
            self.relic_ids,
            self.relic_feats,
            self.relic_mask,
            self.map_ids,
            self.map_feats,
            self.map_mask,
        )
        if callable(getattr(sim, "write_card_reward_into", None)):
            try:
                sim.write_card_reward_into(self.reward_card_ids, self.reward_card_mask)
                return
            except Exception:
                pass
        self.reward_card_ids.fill(0)
        self.reward_card_mask.fill(False)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "global_feats": self.global_feats,
            "hand_ids": self.hand_ids,
            "hand_feats": self.hand_feats,
            "hand_mask": self.hand_mask,
            "monster_ids": self.monster_ids,
            "monster_feats": self.monster_feats,
            "monster_mask": self.monster_mask,
            "deck_ids": self.deck_ids,
            "deck_feats": self.deck_feats,
            "deck_mask": self.deck_mask,
            "relic_ids": self.relic_ids,
            "relic_feats": self.relic_feats,
            "relic_mask": self.relic_mask,
            "map_ids": self.map_ids,
            "map_feats": self.map_feats,
            "map_mask": self.map_mask,
            "reward_card_ids": self.reward_card_ids,
            "reward_card_mask": self.reward_card_mask,
        }

    def to_cpu_numpy(self) -> dict[str, np.ndarray]:
        """Return deep-copied arrays with leading batch dim=1 on CPU."""
        out: dict[str, np.ndarray] = {}
        for k, arr in self.as_dict().items():
            a = arr.astype(np.int64, copy=True) if arr.dtype == np.int32 else arr.copy()
            out[k] = np.expand_dims(a, axis=0)
        return out

    def to_torch(self, device: Any) -> dict[str, Any]:
        """Return batched (B=1) PyTorch tensors on `device`."""
        import torch

        out: dict[str, Any] = {}
        for k, arr in self.as_dict().items():
            a = arr.astype(np.int64, copy=True) if arr.dtype == np.int32 else arr.copy()
            out[k] = torch.from_numpy(a).unsqueeze(0).to(device)
        return out
