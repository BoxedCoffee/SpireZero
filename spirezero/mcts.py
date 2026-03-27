from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask


ACTION_SPACE_SIZE = DEFAULT_ACTION_SPACE_CONFIG.size


@dataclass(slots=True)
class Node:
    state_bytes: bytes
    prior_probability: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "Node"] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        if self.visit_count <= 0:
            return 0.0
        return self.value_sum / self.visit_count

    @property
    def is_expanded(self) -> bool:
        return bool(self.children)

    @property
    def is_terminal(self) -> bool:
        return len(self.state_bytes) == 0

    def select_child(self, *, c_puct: float, rng: random.Random) -> tuple[int, "Node"]:
        if not self.children:
            raise RuntimeError("cannot select child from unexpanded node")

        parent_n = self.visit_count if self.visit_count > 0 else 1
        sqrt_parent = math.sqrt(parent_n)

        items = list(self.children.items())
        rng.shuffle(items)

        best_action = items[0][0]
        best_child = items[0][1]
        best_score = -1e30

        for action, child in items:
            q = child.q_value
            u = c_puct * child.prior_probability * sqrt_parent / (1.0 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child


@dataclass(slots=True)
class TensorV1Buffers:
    global_feats: np.ndarray
    hand_ids: np.ndarray
    hand_feats: np.ndarray
    hand_mask: np.ndarray
    monster_ids: np.ndarray
    monster_feats: np.ndarray
    monster_mask: np.ndarray

    @classmethod
    def allocate(cls) -> "TensorV1Buffers":
        return cls(
            global_feats=np.zeros((16,), dtype=np.float32),
            hand_ids=np.zeros((20,), dtype=np.int32),
            hand_feats=np.zeros((20, 8), dtype=np.float32),
            hand_mask=np.zeros((20,), dtype=np.bool_),
            monster_ids=np.zeros((6,), dtype=np.int32),
            monster_feats=np.zeros((6, 12), dtype=np.float32),
            monster_mask=np.zeros((6,), dtype=np.bool_),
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


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if logits.shape != mask.shape:
        raise ValueError("logits/mask shape mismatch")

    legal = mask.nonzero()[0]
    if legal.size == 0:
        raise ValueError("no legal actions")

    x = logits[legal].astype(np.float64)
    x = x - float(x.max())
    exp_x = np.exp(x)
    denom = float(exp_x.sum())
    if not math.isfinite(denom) or denom <= 0.0:
        probs = np.full((legal.size,), 1.0 / legal.size, dtype=np.float64)
    else:
        probs = exp_x / denom

    out = np.zeros_like(logits, dtype=np.float32)
    out[legal] = probs.astype(np.float32)
    return out


class NeuralMCTS:
    def __init__(
        self,
        *,
        sim: Any,
        model: Any | None = None,
        c_puct: float = 1.5,
        rng: random.Random | None = None,
    ) -> None:
        self._sim = sim
        self._model = model
        self._c_puct = float(c_puct)
        self._rng = rng or random.Random(0)
        self._buffers = TensorV1Buffers.allocate()

    def run(self, *, root_state_bytes: bytes, num_simulations: int) -> Node:
        root = Node(state_bytes=root_state_bytes, prior_probability=1.0)
        for _ in range(int(num_simulations)):
            self._simulate(root)
        return root

    def select_action(self, root: Node) -> int:
        if not root.children:
            raise RuntimeError("root has no children; run search first")
        return max(root.children.items(), key=lambda kv: kv[1].visit_count)[0]

    def _simulate(self, root: Node) -> None:
        node = root
        path: list[Node] = [node]

        while node.is_expanded and not node.is_terminal:
            _, node = node.select_child(c_puct=self._c_puct, rng=self._rng)
            path.append(node)

        if node.is_terminal:
            value = 0.0
        else:
            value = self._expand_and_evaluate(node)

        for n in path:
            n.visit_count += 1
            n.value_sum += value

    def _expand_and_evaluate(self, node: Node) -> float:
        if node.is_terminal:
            return 0.0

        self._sim.load_state_from_bytes(node.state_bytes)
        obs = self._sim.get_state_dict()

        if not isinstance(obs.get("combat_state"), dict):
            return 0.0

        legal_mask = get_legal_action_mask(obs)

        policy_logits, value = self._infer_policy_value()
        priors = masked_softmax(policy_logits, legal_mask)

        for action in priors.nonzero()[0]:
            a = int(action)
            p = float(priors[a])
            if p <= 0.0:
                continue
            self._sim.load_state_from_bytes(node.state_bytes)
            self._sim.step(a)
            child_bytes: bytes
            try:
                child_bytes = self._sim.save_state_to_bytes()
            except Exception:
                child_bytes = b""
            node.children[a] = Node(state_bytes=child_bytes, prior_probability=p)

        if not node.children:
            legal = legal_mask.nonzero()[0]
            for action in legal:
                a = int(action)
                self._sim.load_state_from_bytes(node.state_bytes)
                self._sim.step(a)
                child_bytes: bytes
                try:
                    child_bytes = self._sim.save_state_to_bytes()
                except Exception:
                    child_bytes = b""
                node.children[a] = Node(state_bytes=child_bytes, prior_probability=1.0 / float(len(legal)))

        return float(value)

    def _infer_policy_value(self) -> tuple[np.ndarray, float]:
        self._buffers.fill(self._sim)

        if self._model is None:
            return np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32), 0.0

        try:
            import torch
        except Exception:
            return np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32), 0.0

        global_feats = torch.from_numpy(self._buffers.global_feats).unsqueeze(0)
        hand_ids = torch.from_numpy(self._buffers.hand_ids).unsqueeze(0)
        hand_feats = torch.from_numpy(self._buffers.hand_feats).unsqueeze(0)
        hand_mask = torch.from_numpy(self._buffers.hand_mask).unsqueeze(0)
        monster_ids = torch.from_numpy(self._buffers.monster_ids).unsqueeze(0)
        monster_feats = torch.from_numpy(self._buffers.monster_feats).unsqueeze(0)
        monster_mask = torch.from_numpy(self._buffers.monster_mask).unsqueeze(0)

        self._model.eval()
        with torch.no_grad():
            policy_logits_t, value_t = self._model(
                global_feats=global_feats,
                hand_ids=hand_ids,
                hand_feats=hand_feats,
                hand_mask=hand_mask,
                monster_ids=monster_ids,
                monster_feats=monster_feats,
                monster_mask=monster_mask,
            )

        policy_logits = policy_logits_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
        if policy_logits.shape != (ACTION_SPACE_SIZE,):
            raise ValueError("model returned unexpected policy_logits shape")

        value = float(value_t.detach().cpu().numpy().reshape(-1)[0])
        return policy_logits, value
