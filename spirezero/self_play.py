from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from spirezero.mcts import ACTION_SPACE_SIZE, NeuralMCTS
from spirezero.trajectory import Transition, copy_state_v1


@dataclass(slots=True)
class MCTSConfig:
    num_simulations: int = 100
    c_puct: float = 1.5
    temperature: float = 1.0
    sample_actions: bool = True
    seed: int = 0
    max_steps: int | None = None


def _pi_from_visits(root: Any, *, temperature: float) -> np.ndarray:
    visits = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
    for action, child in root.children.items():
        visits[int(action)] = float(getattr(child, "visit_count", 0))

    legal = visits > 0
    if not legal.any():
        legal = np.zeros((ACTION_SPACE_SIZE,), dtype=bool)
        for action in root.children.keys():
            legal[int(action)] = True
        n = int(legal.sum())
        if n <= 0:
            raise RuntimeError("no legal actions to build pi")
        visits = legal.astype(np.float32)

    if temperature <= 0:
        pi = np.zeros_like(visits)
        best = int(visits.argmax())
        pi[best] = 1.0
        return pi

    scaled = np.zeros_like(visits)
    scaled[legal] = visits[legal] ** (1.0 / float(temperature))
    denom = float(scaled.sum())
    if denom <= 0.0:
        scaled[legal] = 1.0
        denom = float(scaled.sum())
    return scaled / denom


def _sample_action(pi: np.ndarray, rng: random.Random) -> int:
    probs = pi.astype(np.float64)
    probs = probs / float(probs.sum())
    r = rng.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += float(p)
        if r <= cum:
            return i
    return int(probs.argmax())


def _is_done(obs_v1: dict[str, Any]) -> bool:
    if not isinstance(obs_v1.get("combat_state"), dict):
        return True
    st = str(obs_v1.get("screen_type", "")).upper()
    return st != "NONE"


def _obs_v1(env: Any) -> dict[str, Any]:
    raw = env._sim.get_state_dict()
    return env._to_obs_v1(raw)


def _step_until_combat(env: Any, max_steps: int = 400) -> None:
    for _ in range(max_steps):
        obs = _obs_v1(env)
        if isinstance(obs.get("combat_state"), dict):
            return
        mask = env._action_mask(obs)
        legal = mask.nonzero()[0]
        if legal.size == 0:
            raise RuntimeError(f"no legal actions in screen_type={obs.get('screen_type')}")
        env.step_tensor_v1(int(legal[0]))
    raise RuntimeError("failed to reach combat")


def play_episode(env: Any, mcts_config: MCTSConfig, network: Any | None) -> list[Transition]:
    rng = random.Random(int(mcts_config.seed))
    env.reset_tensor_v1(seed=int(mcts_config.seed), character_class="ironclad", ascension=0)

    env._action_mask = getattr(env, "_action_mask", None) or (lambda obs: __import__("spirezero.action_mask", fromlist=["get_legal_action_mask"]).get_legal_action_mask(obs))
    _step_until_combat(env)

    episode: list[Transition] = []

    step_count = 0
    while True:
        obs = _obs_v1(env)
        if _is_done(obs):
            break
        if mcts_config.max_steps is not None and step_count >= int(mcts_config.max_steps):
            break

        root_bytes = env._sim.save_state_to_bytes()
        mcts = NeuralMCTS(sim=env._sim, model=network, c_puct=mcts_config.c_puct, rng=rng)
        root = mcts.run(root_state_bytes=root_bytes, num_simulations=mcts_config.num_simulations)

        pi = _pi_from_visits(root, temperature=float(mcts_config.temperature))
        if mcts_config.sample_actions:
            action = _sample_action(pi, rng)
        else:
            action = int(pi.argmax())

        state = {
            "global_feats": env._tensor_global_feats,
            "hand_ids": env._tensor_hand_ids,
            "hand_feats": env._tensor_hand_feats,
            "hand_mask": env._tensor_hand_mask,
            "monster_ids": env._tensor_monster_ids,
            "monster_feats": env._tensor_monster_feats,
            "monster_mask": env._tensor_monster_mask,
        }
        episode.append(Transition(state_v1=copy_state_v1(state), pi=pi.astype(np.float32), reward=0.0))

        env.step_tensor_v1(int(action))
        step_count += 1

    z = 0.0
    if step_count > 0:
        obs = _obs_v1(env)
        if env.is_terminal(obs):
            z = -1.0
        elif not isinstance(obs.get("combat_state"), dict):
            z = 1.0

    for t in episode:
        t.reward = float(z)

    return episode
