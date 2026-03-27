from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from spirezero.mcts import ACTION_SPACE_SIZE
from spirezero.trajectory import Transition


@dataclass(slots=True)
class Batch:
    global_feats: object
    hand_ids: object
    hand_feats: object
    hand_mask: object
    monster_ids: object
    monster_feats: object
    monster_mask: object
    pi: object
    z: object


class ReplayBuffer:
    def __init__(self, *, max_size: int = 10_000, seed: int = 0) -> None:
        self._rng = random.Random(int(seed))
        self._data: deque[Transition] = deque(maxlen=int(max_size))

    def __len__(self) -> int:
        return len(self._data)

    def add(self, transition: Transition) -> None:
        self._data.append(transition)

    def add_episode(self, episode: list[Transition]) -> None:
        for t in episode:
            self._data.append(t)

    def sample(self, batch_size: int) -> Batch:
        try:
            import torch
        except ImportError as e:
            raise ImportError("ReplayBuffer.sample requires PyTorch installed") from e

        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if len(self._data) < batch_size:
            raise ValueError("not enough samples")

        items = self._rng.sample(list(self._data), k=int(batch_size))

        global_feats = np.stack([t.state_v1["global_feats"] for t in items]).astype(np.float32)
        hand_ids = np.stack([t.state_v1["hand_ids"] for t in items]).astype(np.int64)
        hand_feats = np.stack([t.state_v1["hand_feats"] for t in items]).astype(np.float32)
        hand_mask = np.stack([t.state_v1["hand_mask"] for t in items]).astype(np.bool_)
        monster_ids = np.stack([t.state_v1["monster_ids"] for t in items]).astype(np.int64)
        monster_feats = np.stack([t.state_v1["monster_feats"] for t in items]).astype(np.float32)
        monster_mask = np.stack([t.state_v1["monster_mask"] for t in items]).astype(np.bool_)

        pi = np.stack([t.pi for t in items]).astype(np.float32)
        if pi.shape != (batch_size, ACTION_SPACE_SIZE):
            raise ValueError("unexpected pi shape")

        z = np.asarray([[t.reward] for t in items], dtype=np.float32)

        return Batch(
            global_feats=torch.from_numpy(global_feats),
            hand_ids=torch.from_numpy(hand_ids),
            hand_feats=torch.from_numpy(hand_feats),
            hand_mask=torch.from_numpy(hand_mask),
            monster_ids=torch.from_numpy(monster_ids),
            monster_feats=torch.from_numpy(monster_feats),
            monster_mask=torch.from_numpy(monster_mask),
            pi=torch.from_numpy(pi),
            z=torch.from_numpy(z),
        )
