from __future__ import annotations

import random
from pathlib import Path
from typing import Any
from collections.abc import Callable

import numpy as np

from spirezero.action_mask import get_legal_action_mask
from spirezero.mcts import ACTION_SPACE_SIZE, NeuralMCTS
from spirezero.self_play import MCTSConfig, _pi_from_visits, _sample_action, _obs_v1
from spirezero.trajectory import Transition, copy_state_v1, copy_state_v2


def play_combat_episode(
    env: Any,
    mcts_config: MCTSConfig,
    network: Any | None,
    *,
    curriculum_dir: str,
    curriculum_tier: str,
    heartbeat_fn: Callable[[dict[str, Any], int], None] | None = None,
) -> tuple[list[Transition], dict[str, float]]:
    rng = random.Random(int(mcts_config.seed))

    if env._sim is None or env._tensor_global_feats is None:
        env.reset_tensor_v1(seed=int(mcts_config.seed), character_class="ironclad", ascension=0)

    tier_dir = Path(curriculum_dir) / curriculum_tier
    candidates = sorted(tier_dir.glob("*.json"))
    if not candidates:
        raise RuntimeError(f"no combat snapshots found in {tier_dir}")

    snapshot_json = rng.choice(candidates).read_text(encoding="utf-8")
    env._sim.load_combat_state(snapshot_json)

    env._sim.write_state_v1_into(
        env._tensor_global_feats,
        env._tensor_hand_ids,
        env._tensor_hand_feats,
        env._tensor_hand_mask,
        env._tensor_monster_ids,
        env._tensor_monster_feats,
        env._tensor_monster_mask,
    )

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)

    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)

    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    obs = _obs_v1(env, heartbeat_fn, step_idx=0)
    start_hp = float(obs.get("current_hp") or 0.0)
    start_max_hp = float(obs.get("max_hp") or 0.0)
    start_gold = float(obs.get("gold") or 0.0)

    episode: list[Transition] = []

    max_steps = 200
    if mcts_config.max_steps is not None:
        max_steps = min(max_steps, int(mcts_config.max_steps))

    step_count = 0
    while step_count < max_steps:
        obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
        if env.is_terminal(obs):
            break
        if not isinstance(obs.get("combat_state"), dict):
            break

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        supports_clone = callable(getattr(env._sim, "clone", None))
        root_bytes: bytes | None = None
        if not supports_clone:
            try:
                root_bytes = env._sim.save_state_to_bytes()
            except Exception:
                root_bytes = None

        if root_bytes is None and not supports_clone:
            pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            pi[legal] = 1.0 / float(legal.size)
        else:
            mcts = NeuralMCTS(
                sim=env._sim,
                model=network,
                c_puct=mcts_config.c_puct,
                dirichlet_alpha=mcts_config.dirichlet_alpha,
                dirichlet_epsilon=mcts_config.dirichlet_epsilon,
                rng=rng,
                heartbeat_fn=(
                    (lambda o, meta: heartbeat_fn(o, int(step_count)))
                    if heartbeat_fn is not None
                    else None
                ),
            )
            root = mcts.run(root_state_bytes=root_bytes, num_simulations=mcts_config.num_simulations)
            pi = (
                _pi_from_visits(root, temperature=float(getattr(mcts_config, "temperature", 1.0)))
                if root.children
                else np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            )
            pi = pi * legal_mask.astype(np.float32)
            if float(pi.sum()) <= 0.0:
                pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                pi[legal] = 1.0 / float(legal.size)

        if mcts_config.sample_actions:
            action = _sample_action(pi, rng)
        else:
            action = int(pi.argmax())

        state_v1 = {
            "global_feats": env._tensor_global_feats,
            "hand_ids": env._tensor_hand_ids,
            "hand_feats": env._tensor_hand_feats,
            "hand_mask": env._tensor_hand_mask,
            "monster_ids": env._tensor_monster_ids,
            "monster_feats": env._tensor_monster_feats,
            "monster_mask": env._tensor_monster_mask,
        }

        env._sim.write_state_v2_into(
            deck_ids,
            deck_feats,
            deck_mask,
            relic_ids,
            relic_feats,
            relic_mask,
            map_ids,
            map_feats,
            map_mask,
        )
        state_v2 = {
            "deck_ids": deck_ids,
            "deck_feats": deck_feats,
            "deck_mask": deck_mask,
            "relic_ids": relic_ids,
            "relic_feats": relic_feats,
            "relic_mask": relic_mask,
            "map_ids": map_ids,
            "map_feats": map_feats,
            "map_mask": map_mask,
        }

        episode.append(
            Transition(
                state_v1=copy_state_v1(state_v1),
                state_v2=copy_state_v2(state_v2),
                search_type="mcts",
                pi=pi.astype(np.float32),
                reward=0.0,
                legal_mask=legal_mask.copy(),
            )
        )

        if root_bytes is not None:
            env._sim.load_state_from_bytes(root_bytes)
        env.step_tensor_v1(int(action))
        step_count += 1

    obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
    end_hp = float(obs.get("current_hp") or 0.0)
    end_max_hp = float(obs.get("max_hp") or 0.0)
    end_gold = float(obs.get("gold") or 0.0)
    game_over = str(obs.get("screen_type", "")).upper() == "GAME_OVER"
    still_in_combat = isinstance(obs.get("combat_state"), dict)

    if game_over or end_hp <= 0.0:
        terminal = -1.0
        forced_terminal = 0.0
    elif still_in_combat:
        # Timed out at max_steps without finishing combat — penalize stalling instead of rewarding +1.0.
        terminal = -0.2
        forced_terminal = 1.0
    else:
        terminal = 1.0
        forced_terminal = 0.0

    hp_lost = max(0.0, float(start_hp) - float(end_hp))
    final_return = terminal - float(hp_lost) * 0.02
    final_return = float(np.clip(final_return, -1.0, 1.0))

    for t in episode:
        t.reward = float(final_return)

    metrics = {
        "floor": float(obs.get("floor") or 0.0),
        "steps": float(len(episode)),
        "mcts_steps": float(len(episode)),
        "victory": float(1.0 if terminal > 0 else 0.0),
        "terminal": float(terminal),
        "hp_start": float(start_hp),
        "hp_end": float(end_hp),
        "max_hp_start": float(start_max_hp),
        "max_hp_end": float(end_max_hp),
        "gold_start": float(start_gold),
        "gold_end": float(end_gold),
        "combat_hp_lost": float(hp_lost),
        "hp_lost": float(hp_lost),
        "forced_terminal": float(forced_terminal),
    }

    return episode, metrics
