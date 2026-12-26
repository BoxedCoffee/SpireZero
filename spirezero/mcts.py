from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.tensor_bridge import StateBuffers


ACTION_SPACE_SIZE = DEFAULT_ACTION_SPACE_CONFIG.size


def _evaluate_terminal_outcome(obs: dict[str, Any]) -> float | None:
    """Return terminal value (+1.0 win, -1.0 loss) if combat/run ended, else None."""
    screen = str(obs.get("screen_type", "NONE")).upper()
    combat = obs.get("combat_state")
    player = combat.get("player") if isinstance(combat, dict) else None

    hp_raw = None
    if isinstance(player, dict) and player.get("current_hp") is not None:
        hp_raw = player.get("current_hp")
    elif obs.get("current_hp") is not None:
        hp_raw = obs.get("current_hp")
    hp = int(hp_raw) if hp_raw is not None else 1

    if screen == "GAME_OVER" or hp <= 0:
        return -1.0

    if screen in {"VICTORY", "COMPLETE", "COMBAT_REWARD"}:
        return 1.0

    # If combat_state disappeared without GAME_OVER and player is alive, combat was won.
    if not isinstance(combat, dict) and screen not in {"HAND_SELECT", "GRID"}:
        return 1.0

    # Check if all monsters are dead/gone during combat.
    if isinstance(combat, dict):
        monsters = combat.get("monsters")
        if isinstance(monsters, list) and len(monsters) > 0:
            any_alive = any(
                isinstance(m, dict)
                and not m.get("is_gone", False)
                and not m.get("is_dead", False)
                and not m.get("half_dead", False)
                and int(m.get("current_hp") or 0) > 0
                for m in monsters
            )
            if not any_alive:
                return 1.0

    return None


@dataclass(slots=True)
class Node:
    state_bytes: bytes | None
    prior_probability: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "Node"] = field(default_factory=dict)
    terminal_value: float | None = None
    state_sim: Any | None = None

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
        return self.terminal_value is not None

    @property
    def is_materialized(self) -> bool:
        return self.state_sim is not None or (self.state_bytes is not None and len(self.state_bytes) > 0)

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
        # Upper bound 2**31 - 1 keeps compatibility with both random.Random and np.random.RandomState on Windows.
        self._np_rng = np.random.default_rng(int(self._rng.randint(0, 2**31 - 1)))
        self._heartbeat_fn = heartbeat_fn
        self._state_buffers = StateBuffers.allocate()
        self._supports_clone = callable(getattr(sim, "clone", None))

    def run(self, *, root_state_bytes: bytes | None = None, num_simulations: int) -> Node:
        root_sim = self._sim.clone() if self._supports_clone else None
        root = Node(
            state_bytes=root_state_bytes,
            prior_probability=1.0,
            state_sim=root_sim,
        )
        for _ in range(int(num_simulations)):
            self._simulate(root)
        return root

    def select_action(self, root: Node) -> int:
        if not root.children:
            raise RuntimeError("root has no children; run search first")
        max_visits = max(child.visit_count for child in root.children.values())
        best_actions = [a for a, c in root.children.items() if c.visit_count == max_visits]
        return int(self._rng.choice(best_actions))

    def _materialize_child(self, parent: Node, action: int, child: Node) -> Any | None:
        """Lazily step parent state by `action` to populate `child`."""
        if parent.state_sim is not None:
            sim_copy = parent.state_sim.clone()
            try:
                sim_copy.step(int(action))
            except Exception:
                child.terminal_value = -1.0
                return None
            obs = sim_copy.get_state_dict()
            term = _evaluate_terminal_outcome(obs)
            if term is not None:
                child.terminal_value = term
                return None
            child.state_sim = sim_copy
            return sim_copy

        if parent.state_bytes is None or len(parent.state_bytes) == 0:
            child.terminal_value = 0.0
            return None

        self._sim.load_state_from_bytes(parent.state_bytes)
        try:
            self._sim.step(int(action))
        except Exception:
            child.terminal_value = -1.0
            return None

        obs = self._sim.get_state_dict()
        term = _evaluate_terminal_outcome(obs)
        if term is not None:
            child.terminal_value = term
            child.state_bytes = b""
            return None

        try:
            child.state_bytes = self._sim.save_state_to_bytes()
        except Exception:
            child.terminal_value = _evaluate_terminal_outcome(obs)
            if child.terminal_value is None:
                child.terminal_value = 0.0
            child.state_bytes = b""
            return None
        return self._sim

    def _simulate(self, root: Node) -> None:
        node = root
        path: list[Node] = [node]

        while node.is_expanded and not node.is_terminal:
            action, child = node.select_child(c_puct=self._c_puct, rng=self._rng)
            if not child.is_terminal and not child.is_materialized:
                self._materialize_child(node, action, child)
            node = child
            path.append(node)

        if node.is_terminal:
            value = float(node.terminal_value or 0.0)
        else:
            value = self._expand_and_evaluate(node, add_dirichlet_noise=(node is root), depth=len(path) - 1)

        for n in path:
            n.visit_count += 1
            n.value_sum += value

    def _expand_and_evaluate(self, node: Node, *, add_dirichlet_noise: bool = False, depth: int = 0) -> float:
        if node.is_terminal:
            return float(node.terminal_value or 0.0)

        if node.state_sim is not None:
            active_sim = node.state_sim
        else:
            if not node.state_bytes:
                node.terminal_value = 0.0
                return 0.0
            self._sim.load_state_from_bytes(node.state_bytes)
            active_sim = self._sim

        obs = active_sim.get_state_dict()
        if self._heartbeat_fn is not None:
            try:
                self._heartbeat_fn(obs, {"phase": "mcts_expand", "depth": int(depth)})
            except Exception:
                pass

        term = _evaluate_terminal_outcome(obs)
        if term is not None:
            node.terminal_value = term
            node.state_bytes = b""
            node.state_sim = None
            return float(term)

        try:
            legal_mask = get_legal_action_mask(obs)
        except Exception:
            node.terminal_value = -1.0
            node.state_bytes = b""
            node.state_sim = None
            return -1.0

        if not legal_mask.any():
            node.terminal_value = -1.0
            node.state_bytes = b""
            node.state_sim = None
            return -1.0

        policy_logits, value = self._infer_policy_value(active_sim)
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
                    noise = self._np_rng.dirichlet([alpha] * int(legal.size)).astype(np.float32)
                    priors[legal] = (1.0 - float(epsilon)) * priors[legal] + float(epsilon) * noise
                    s = float(priors.sum())
                    if s > 0.0:
                        priors = priors / s

        # Lazy child creation: do NOT step simulator for unvisited children.
        legal_actions = legal_mask.nonzero()[0]
        for action in legal_actions:
            a = int(action)
            p = float(priors[a])
            node.children[a] = Node(state_bytes=None, prior_probability=p, state_sim=None)

        return float(value)

    def _infer_policy_value(self, active_sim: Any) -> tuple[np.ndarray, float]:
        self._state_buffers.fill(active_sim)

        if self._model is None:
            return np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32), 0.0

        try:
            import torch
        except Exception:
            return np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32), 0.0

        try:
            model_device = next(self._model.parameters()).device
        except Exception:
            model_device = torch.device("cpu")

        tensors = self._state_buffers.to_torch(model_device)

        self._model.eval()
        with torch.no_grad():
            policy_logits_t, value_t = self._model(**tensors)

        policy_logits = policy_logits_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
        if policy_logits.shape != (ACTION_SPACE_SIZE,):
            raise ValueError("model returned unexpected policy_logits shape")

        value = float(value_t.detach().cpu().numpy().reshape(-1)[0])
        return policy_logits, value
