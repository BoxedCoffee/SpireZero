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
            hand_feats=np.zeros((20, 9), dtype=np.float32),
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


@dataclass(slots=True)
class TensorV2Buffers:
    deck_ids: np.ndarray
    deck_feats: np.ndarray
    deck_mask: np.ndarray
    relic_ids: np.ndarray
    relic_feats: np.ndarray
    relic_mask: np.ndarray
    map_ids: np.ndarray
    map_feats: np.ndarray
    map_mask: np.ndarray

    @classmethod
    def allocate(cls) -> "TensorV2Buffers":
        return cls(
            deck_ids=np.zeros((100,), dtype=np.int32),
            deck_feats=np.zeros((100, 4), dtype=np.float32),
            deck_mask=np.zeros((100,), dtype=np.bool_),
            relic_ids=np.zeros((50,), dtype=np.int32),
            relic_feats=np.zeros((50, 2), dtype=np.float32),
            relic_mask=np.zeros((50,), dtype=np.bool_),
            map_ids=np.zeros((15,), dtype=np.int32),
            map_feats=np.zeros((15, 3), dtype=np.float32),
            map_mask=np.zeros((15,), dtype=np.bool_),
        )

    def fill(self, sim: Any) -> None:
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
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        rng: random.Random | None = None,
        heartbeat_fn: Any | None = None,
    ) -> None:
        self._sim = sim
        self._model = model
        self._c_puct = float(c_puct)
        self._dirichlet_alpha = float(dirichlet_alpha)
        self._dirichlet_epsilon = float(dirichlet_epsilon)
        self._rng = rng or random.Random(0)
        self._heartbeat_fn = heartbeat_fn
        self._buffers = TensorV1Buffers.allocate()
        self._buffers_v2 = TensorV2Buffers.allocate()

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
            value = self._expand_and_evaluate(node, add_dirichlet_noise=(node is root), depth=len(path) - 1)

        for n in path:
            n.visit_count += 1
            n.value_sum += value

    def _expand_and_evaluate(self, node: Node, *, add_dirichlet_noise: bool = False, depth: int = 0) -> float:
        if node.is_terminal:
            return 0.0

        self._sim.load_state_from_bytes(node.state_bytes)
        obs = self._sim.get_state_dict()
        if self._heartbeat_fn is not None:
            try:
                self._heartbeat_fn(obs, {"phase": "mcts_expand", "depth": int(depth)})
            except Exception:
                pass

        try:
            legal_mask = get_legal_action_mask(obs)
        except Exception:
            node.state_bytes = b""
            return 0.0

        if not legal_mask.any():
            node.state_bytes = b""
            return 0.0

        policy_logits, value = self._infer_policy_value()
        try:
            priors = masked_softmax(policy_logits, legal_mask)
        except Exception:
            priors = legal_mask.astype(np.float32)
            priors = priors / float(priors.sum())

        if bool(add_dirichlet_noise):
            legal = priors.nonzero()[0]
            if int(legal.size) > 1:
                alpha = float(self._dirichlet_alpha)
                epsilon = float(self._dirichlet_epsilon)
                if epsilon > 0.0 and alpha > 0.0:
                    np_rng = np.random.default_rng(int(self._rng.randint(0, 2**32 - 1)))
                    noise = np_rng.dirichlet([alpha] * int(legal.size)).astype(np.float32)
                    priors[legal] = (1.0 - float(epsilon)) * priors[legal] + float(epsilon) * noise
                    s = float(priors.sum())
                    if s > 0.0:
                        priors = priors / s

        for action in priors.nonzero()[0]:
            a = int(action)
            p = float(priors[a])
            if p <= 0.0:
                continue
            self._sim.load_state_from_bytes(node.state_bytes)
            try:
                self._sim.step(a)
            except Exception:
                continue
            child_bytes: bytes
            try:
                child_bytes = self._sim.save_state_to_bytes()
            except Exception:
                child_bytes = b""
            node.children[a] = Node(state_bytes=child_bytes, prior_probability=p)

        if not node.children:
            legal = legal_mask.nonzero()[0]
            ok_actions: list[int] = []
            for action in legal:
                a = int(action)
                self._sim.load_state_from_bytes(node.state_bytes)
                try:
                    self._sim.step(a)
                except Exception:
                    continue
                child_bytes: bytes
                try:
                    child_bytes = self._sim.save_state_to_bytes()
                except Exception:
                    child_bytes = b""
                ok_actions.append(a)
                node.children[a] = Node(state_bytes=child_bytes, prior_probability=1.0)

            if not ok_actions:
                node.state_bytes = b""
                return 0.0

            uniform = 1.0 / float(len(ok_actions))
            for a in ok_actions:
                node.children[a].prior_probability = uniform

        return float(value)

    def _infer_policy_value(self) -> tuple[np.ndarray, float]:
        self._buffers.fill(self._sim)
        self._buffers_v2.fill(self._sim)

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

        deck_ids = torch.from_numpy(self._buffers_v2.deck_ids).unsqueeze(0)
        deck_feats = torch.from_numpy(self._buffers_v2.deck_feats).unsqueeze(0)
        deck_mask = torch.from_numpy(self._buffers_v2.deck_mask).unsqueeze(0)
        relic_ids = torch.from_numpy(self._buffers_v2.relic_ids).unsqueeze(0)
        relic_feats = torch.from_numpy(self._buffers_v2.relic_feats).unsqueeze(0)
        relic_mask = torch.from_numpy(self._buffers_v2.relic_mask).unsqueeze(0)
        map_ids = torch.from_numpy(self._buffers_v2.map_ids).unsqueeze(0)
        map_feats = torch.from_numpy(self._buffers_v2.map_feats).unsqueeze(0)
        map_mask = torch.from_numpy(self._buffers_v2.map_mask).unsqueeze(0)

        try:
            model_device = next(self._model.parameters()).device
        except Exception:
            model_device = torch.device("cpu")

        global_feats = global_feats.to(model_device)
        hand_ids = hand_ids.to(model_device)
        hand_feats = hand_feats.to(model_device)
        hand_mask = hand_mask.to(model_device)
        monster_ids = monster_ids.to(model_device)
        monster_feats = monster_feats.to(model_device)
        monster_mask = monster_mask.to(model_device)
        deck_ids = deck_ids.to(model_device)
        deck_feats = deck_feats.to(model_device)
        deck_mask = deck_mask.to(model_device)
        relic_ids = relic_ids.to(model_device)
        relic_feats = relic_feats.to(model_device)
        relic_mask = relic_mask.to(model_device)
        map_ids = map_ids.to(model_device)
        map_feats = map_feats.to(model_device)
        map_mask = map_mask.to(model_device)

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
                deck_ids=deck_ids,
                deck_feats=deck_feats,
                deck_mask=deck_mask,
                relic_ids=relic_ids,
                relic_feats=relic_feats,
                relic_mask=relic_mask,
                map_ids=map_ids,
                map_feats=map_feats,
                map_mask=map_mask,
            )

        policy_logits = policy_logits_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
        if policy_logits.shape != (ACTION_SPACE_SIZE,):
            raise ValueError("model returned unexpected policy_logits shape")

        value = float(value_t.detach().cpu().numpy().reshape(-1)[0])
        return policy_logits, value
