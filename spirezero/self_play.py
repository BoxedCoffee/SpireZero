from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.mcts import ACTION_SPACE_SIZE, NeuralMCTS
from spirezero.trajectory import Transition, copy_state_v1, copy_state_v2


FLOOR_BONUS = 0.01
ELITE_BONUS = 0.05
HP_PENALTY = 0.001


@dataclass(slots=True)
class MCTSConfig:
    num_simulations: int = 100
    c_puct: float = 1.5
    temperature: float = 1.0
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    sample_actions: bool = True
    seed: int = 0
    max_steps: int | None = None
    progress: int = 0
    value_mix_start: float = 0.7
    value_mix_end: float = 0.3
    value_mix_decay_versions: int = 50_000
    curriculum_dir: str = ""
    curriculum_tier: str = ""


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


def _obs_v1(
    env: Any,
    heartbeat_fn: Callable[[dict[str, Any], int], None] | None = None,
    *,
    step_idx: int = 0,
) -> dict[str, Any]:
    raw = env._sim.get_state_dict()
    obs = env._to_obs_v1(raw)
    if heartbeat_fn is not None:
        try:
            heartbeat_fn(obs, int(step_idx))
        except Exception:
            pass
    return obs


def play_episode(
    env: Any,
    mcts_config: MCTSConfig,
    network: Any | None,
    *,
    trace: list[str] | None = None,
    heartbeat_fn: Callable[[dict[str, Any], int], None] | None = None,
) -> tuple[list[Transition], dict[str, float]]:
    rng = random.Random(int(mcts_config.seed))
    env.reset_tensor_v1(seed=int(mcts_config.seed), character_class="ironclad", ascension=0)

    temperature = float(getattr(mcts_config, "temperature", 1.0))

    async_stagnation_steps = int(np.clip(float(os.environ.get("STS_ASYNC_STAGNATION_STEPS", "50")), 0.0, 10_000.0))
    async_stagnation_terminal = float(os.environ.get("STS_ASYNC_STAGNATION_TERMINAL", "-0.2"))
    stagnant_steps = 0
    last_total_hp: int | None = None
    forced_terminal: float | None = None

    max_steps = 2000
    if mcts_config.max_steps is not None:
        max_steps = min(max_steps, int(mcts_config.max_steps))

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)

    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)

    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    episode: list[Transition] = []
    shaped_rewards: list[float] = []

    obs = _obs_v1(env, heartbeat_fn, step_idx=0)
    start_hp = float(obs.get("current_hp") or 0.0)
    start_max_hp = float(obs.get("max_hp") or 0.0)
    start_gold = float(obs.get("gold") or 0.0)
    prev_hp = int(obs.get("current_hp") or 0)
    prev_floor = int(obs.get("floor") or 0)
    prev_in_combat = isinstance(obs.get("combat_state"), dict)
    prev_room_type = str(obs.get("room_type", "")).upper()
    if trace is not None:
        trace.append(str(obs.get("screen_type", "")))

    step_count = 0
    while True:
        obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
        if env.is_terminal(obs):
            break
        if step_count >= max_steps:
            break

        in_combat = isinstance(obs.get("combat_state"), dict)
        if in_combat and async_stagnation_steps > 0:
            monsters = (obs.get("combat_state") or {}).get("monsters")
            total_monster_hp = 0
            if isinstance(monsters, list):
                for m in monsters:
                    if not isinstance(m, dict):
                        continue
                    if bool(m.get("is_gone", False)) or bool(m.get("is_dead", False)) or bool(m.get("half_dead", False)):
                        continue
                    mhp = m.get("current_hp")
                    if isinstance(mhp, int) and mhp > 0:
                        total_monster_hp += int(mhp)
            total_hp = int(obs.get("current_hp") or 0) + int(total_monster_hp)
            if last_total_hp is None:
                last_total_hp = total_hp
                stagnant_steps = 0
            elif total_hp == last_total_hp:
                stagnant_steps += 1
            else:
                stagnant_steps = 0
                last_total_hp = total_hp

            if stagnant_steps >= async_stagnation_steps:
                forced_terminal = async_stagnation_terminal
                break
        else:
            stagnant_steps = 0
            last_total_hp = None

        if trace is not None:
            trace.append(str(obs.get("screen_type", "")))

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        supports_clone = callable(getattr(env._sim, "clone", None))
        root_bytes: bytes | None = None
        if in_combat and not supports_clone:
            try:
                root_bytes = env._sim.save_state_to_bytes()
            except Exception:
                root_bytes = None

        use_mcts = in_combat and (supports_clone or root_bytes is not None)
        if use_mcts:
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
                _pi_from_visits(root, temperature=float(temperature))
                if root.children
                else np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            )
            pi = pi * legal_mask.astype(np.float32)
            if float(pi.sum()) <= 0.0:
                pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                pi[legal] = 1.0 / float(legal.size)
        else:
            if network is None:
                pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                pi[legal] = 1.0 / float(legal.size)
            else:
                import torch

                try:
                    model_device = next(network.parameters()).device
                except Exception:
                    model_device = torch.device("cpu")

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

                deck_ids_safe = np.where(deck_mask, deck_ids, 0).astype(np.int64)
                relic_ids_safe = np.where(relic_mask, relic_ids, 0).astype(np.int64)
                map_ids_safe = np.where(map_mask, map_ids, 0).astype(np.int64)

                with torch.no_grad():
                    hand_feats = env._tensor_hand_feats
                    if hand_feats.shape[-1] == 8:
                        pad = np.zeros((hand_feats.shape[0], 1), dtype=hand_feats.dtype)
                        hand_feats = np.concatenate([hand_feats, pad], axis=-1)
                    logits_t, _ = network(
                        global_feats=torch.from_numpy(env._tensor_global_feats).unsqueeze(0).to(model_device),
                        hand_ids=torch.from_numpy(env._tensor_hand_ids.astype(np.int64)).unsqueeze(0).to(model_device),
                        hand_feats=torch.from_numpy(hand_feats).unsqueeze(0).to(model_device),
                        hand_mask=torch.from_numpy(env._tensor_hand_mask).unsqueeze(0).to(model_device),
                        monster_ids=torch.from_numpy(env._tensor_monster_ids.astype(np.int64)).unsqueeze(0).to(model_device),
                        monster_feats=torch.from_numpy(env._tensor_monster_feats).unsqueeze(0).to(model_device),
                        monster_mask=torch.from_numpy(env._tensor_monster_mask).unsqueeze(0).to(model_device),
                        deck_ids=torch.from_numpy(deck_ids_safe).unsqueeze(0).to(model_device),
                        deck_feats=torch.from_numpy(deck_feats).unsqueeze(0).to(model_device),
                        deck_mask=torch.from_numpy(deck_mask).unsqueeze(0).to(model_device),
                        relic_ids=torch.from_numpy(relic_ids_safe).unsqueeze(0).to(model_device),
                        relic_feats=torch.from_numpy(relic_feats).unsqueeze(0).to(model_device),
                        relic_mask=torch.from_numpy(relic_mask).unsqueeze(0).to(model_device),
                        map_ids=torch.from_numpy(map_ids_safe).unsqueeze(0).to(model_device),
                        map_feats=torch.from_numpy(map_feats).unsqueeze(0).to(model_device),
                        map_mask=torch.from_numpy(map_mask).unsqueeze(0).to(model_device),
                    )

                logits = logits_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
                if temperature <= 0.0:
                    pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                    pi[int(legal[np.argmax(logits[legal])])] = 1.0
                else:
                    x = (logits[legal] / float(temperature)).astype(np.float64)
                    x = x - float(x.max())
                    exp_x = np.exp(x)
                    denom = float(exp_x.sum())
                    probs = exp_x / denom if denom > 0.0 else np.full((legal.size,), 1.0 / float(legal.size))
                    pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                    pi[legal] = probs.astype(np.float32)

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
                state_v1=copy_state_v1(state),
                state_v2=copy_state_v2(state_v2),
                search_type="mcts" if use_mcts else "single_step",
                pi=pi.astype(np.float32),
                reward=0.0,
                legal_mask=legal_mask.copy(),
            )
        )

        if root_bytes is not None:
            env._sim.load_state_from_bytes(root_bytes)
        try:
            env.step_tensor_v1(int(action))
        except Exception:
            if legal.size <= 0:
                break

            fallback_candidates = legal
            if in_combat:
                fallback_candidates = fallback_candidates[fallback_candidates <= int(DEFAULT_ACTION_SPACE_CONFIG.end_turn_index)]
            if fallback_candidates.size <= 0:
                break

            fallback = int(fallback_candidates[0])
            episode[-1].pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            episode[-1].pi[fallback] = 1.0
            if root_bytes is not None:
                env._sim.load_state_from_bytes(root_bytes)
            env.step_tensor_v1(fallback)

        next_obs = _obs_v1(env)
        next_hp = int(next_obs.get("current_hp") or 0)
        next_floor = int(next_obs.get("floor") or 0)
        next_in_combat = isinstance(next_obs.get("combat_state"), dict)
        next_room_type = str(next_obs.get("room_type", "")).upper()

        shaped = 0.0
        if next_floor > prev_floor:
            shaped += float(FLOOR_BONUS) * float(next_floor - prev_floor)
        if prev_in_combat and (not next_in_combat) and prev_room_type == "ELITE":
            shaped += float(ELITE_BONUS)
        dmg = max(0, prev_hp - next_hp)
        shaped -= float(HP_PENALTY) * float(dmg)
        shaped_rewards.append(float(shaped))

        prev_hp = next_hp
        prev_floor = next_floor
        prev_in_combat = next_in_combat
        prev_room_type = next_room_type

        step_count += 1

    terminal = 0.0
    obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
    end_hp = float(obs.get("current_hp") or 0.0)
    end_max_hp = float(obs.get("max_hp") or 0.0)
    end_gold = float(obs.get("gold") or 0.0)
    if env.is_terminal(obs):
        st = str(obs.get("screen_type", "")).upper()
        terminal = -1.0 if st == "GAME_OVER" else 1.0
    elif forced_terminal is not None:
        terminal = float(forced_terminal)

    if episode:
        gamma = 0.99
        done = bool(env.is_terminal(obs) or (forced_terminal is not None))
        sparse_G = float(terminal) if done else 0.0
        shaped_G = float(terminal) if done else 0.0

        start_w = float(mcts_config.value_mix_start)
        end_w = float(mcts_config.value_mix_end)
        decay = max(1, int(mcts_config.value_mix_decay_versions))
        frac = min(1.0, float(int(mcts_config.progress)) / float(decay))
        shaped_w = start_w + (end_w - start_w) * frac
        shaped_w = float(np.clip(shaped_w, min(start_w, end_w), max(start_w, end_w)))
        sparse_w = 1.0 - shaped_w

        for i in range(len(episode) - 1, -1, -1):
            if i == len(episode) - 1 and done:
                pass
            else:
                sparse_G = gamma * sparse_G
                r = shaped_rewards[i] if i < len(shaped_rewards) else 0.0
                shaped_G = float(r) + gamma * shaped_G
            v = shaped_w * shaped_G + sparse_w * sparse_G
            episode[i].reward = float(np.clip(v, -1.0, 1.0))

    st = str(obs.get("screen_type", "")).upper()
    floor = float(int(obs.get("floor") or 0))
    steps = float(len(episode))
    mcts_steps = float(sum(1 for t in episode if t.search_type == "mcts"))
    victory = 1.0 if st in {"VICTORY", "COMPLETE"} else 0.0
    act1_clear = 1.0 if floor >= 17.0 else 0.0
    metrics = {
        "floor": floor,
        "steps": steps,
        "mcts_steps": mcts_steps,
        "victory": float(victory),
        "act1_clear": float(act1_clear),
        "terminal": float(terminal),
        "hp_start": float(start_hp),
        "hp_end": float(end_hp),
        "max_hp_start": float(start_max_hp),
        "max_hp_end": float(end_max_hp),
        "gold_start": float(start_gold),
        "gold_end": float(end_gold),
        "hp_lost": float(max(0.0, start_hp - end_hp)),
        "forced_terminal": float(1.0 if forced_terminal is not None else 0.0),
    }

    return episode, metrics


def play_episode_split(
    env: Any,
    mcts_config: MCTSConfig,
    *,
    strategy_network: Any | None,
    combat_network: Any | None,
    trace: list[str] | None = None,
    heartbeat_fn: Callable[[dict[str, Any], int], None] | None = None,
) -> tuple[list[Transition], dict[str, float]]:
    rng = random.Random(int(mcts_config.seed))
    env.reset_tensor_v1(seed=int(mcts_config.seed), character_class="ironclad", ascension=0)

    temperature = float(getattr(mcts_config, "temperature", 1.0))

    async_stagnation_steps = int(np.clip(float(os.environ.get("STS_ASYNC_STAGNATION_STEPS", "50")), 0.0, 10_000.0))
    async_stagnation_terminal = float(os.environ.get("STS_ASYNC_STAGNATION_TERMINAL", "-0.2"))
    stagnant_steps = 0
    last_total_hp: int | None = None
    forced_terminal: float | None = None

    max_steps = 2000
    if mcts_config.max_steps is not None:
        max_steps = min(max_steps, int(mcts_config.max_steps))

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)

    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)

    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    episode: list[Transition] = []
    shaped_rewards: list[float] = []

    combat_steps = 0
    strat_steps = 0

    obs = _obs_v1(env, heartbeat_fn, step_idx=0)
    start_hp = float(obs.get("current_hp") or 0.0)
    start_max_hp = float(obs.get("max_hp") or 0.0)
    start_gold = float(obs.get("gold") or 0.0)
    prev_hp = int(obs.get("current_hp") or 0)
    prev_floor = int(obs.get("floor") or 0)
    prev_in_combat = isinstance(obs.get("combat_state"), dict)
    prev_room_type = str(obs.get("room_type", "")).upper()
    if trace is not None:
        trace.append(str(obs.get("screen_type", "")))

    step_count = 0
    while True:
        obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
        if env.is_terminal(obs):
            break
        if step_count >= max_steps:
            break

        in_combat = isinstance(obs.get("combat_state"), dict)
        if in_combat:
            combat_steps += 1
        else:
            strat_steps += 1
        if in_combat and async_stagnation_steps > 0:
            monsters = (obs.get("combat_state") or {}).get("monsters")
            total_monster_hp = 0
            if isinstance(monsters, list):
                for m in monsters:
                    if not isinstance(m, dict):
                        continue
                    if bool(m.get("is_gone", False)) or bool(m.get("is_dead", False)) or bool(m.get("half_dead", False)):
                        continue
                    mhp = m.get("current_hp")
                    if isinstance(mhp, int) and mhp > 0:
                        total_monster_hp += int(mhp)
            total_hp = int(obs.get("current_hp") or 0) + int(total_monster_hp)
            if last_total_hp is None:
                last_total_hp = total_hp
                stagnant_steps = 0
            elif total_hp == last_total_hp:
                stagnant_steps += 1
            else:
                stagnant_steps = 0
                last_total_hp = total_hp

            if stagnant_steps >= async_stagnation_steps:
                forced_terminal = async_stagnation_terminal
                break
        else:
            stagnant_steps = 0
            last_total_hp = None

        if trace is not None:
            trace.append(str(obs.get("screen_type", "")))

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        supports_clone = callable(getattr(env._sim, "clone", None))
        root_bytes: bytes | None = None
        if in_combat and not supports_clone:
            try:
                root_bytes = env._sim.save_state_to_bytes()
            except Exception:
                root_bytes = None

        search_type = "single_step"
        if in_combat and (supports_clone or root_bytes is not None):
            mcts = NeuralMCTS(
                sim=env._sim,
                model=combat_network,
                c_puct=mcts_config.c_puct,
                dirichlet_alpha=mcts_config.dirichlet_alpha,
                dirichlet_epsilon=mcts_config.dirichlet_epsilon,
                rng=rng,
                heartbeat_fn=((lambda o, meta: heartbeat_fn(o, int(step_count))) if heartbeat_fn is not None else None),
            )
            root = mcts.run(root_state_bytes=root_bytes, num_simulations=mcts_config.num_simulations)
            pi = (
                _pi_from_visits(root, temperature=float(temperature))
                if root.children
                else np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            )
            pi = pi * legal_mask.astype(np.float32)
            if float(pi.sum()) <= 0.0:
                pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                pi[legal] = 1.0 / float(legal.size)
            search_type = "mcts"
        else:
            net = combat_network if in_combat else strategy_network
            if net is None:
                pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                pi[legal] = 1.0 / float(legal.size)
            else:
                import torch

                try:
                    model_device = next(net.parameters()).device
                except Exception:
                    model_device = torch.device("cpu")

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

                deck_ids_safe = np.where(deck_mask, deck_ids, 0).astype(np.int64)
                relic_ids_safe = np.where(relic_mask, relic_ids, 0).astype(np.int64)
                map_ids_safe = np.where(map_mask, map_ids, 0).astype(np.int64)

                with torch.no_grad():
                    hand_feats = env._tensor_hand_feats
                    if hand_feats.shape[-1] == 8:
                        pad = np.zeros((hand_feats.shape[0], 1), dtype=hand_feats.dtype)
                        hand_feats = np.concatenate([hand_feats, pad], axis=-1)
                    logits_t, _ = net(
                        global_feats=torch.from_numpy(env._tensor_global_feats).unsqueeze(0).to(model_device),
                        hand_ids=torch.from_numpy(env._tensor_hand_ids.astype(np.int64)).unsqueeze(0).to(model_device),
                        hand_feats=torch.from_numpy(hand_feats).unsqueeze(0).to(model_device),
                        hand_mask=torch.from_numpy(env._tensor_hand_mask).unsqueeze(0).to(model_device),
                        monster_ids=torch.from_numpy(env._tensor_monster_ids.astype(np.int64)).unsqueeze(0).to(model_device),
                        monster_feats=torch.from_numpy(env._tensor_monster_feats).unsqueeze(0).to(model_device),
                        monster_mask=torch.from_numpy(env._tensor_monster_mask).unsqueeze(0).to(model_device),
                        deck_ids=torch.from_numpy(deck_ids_safe).unsqueeze(0).to(model_device),
                        deck_feats=torch.from_numpy(deck_feats).unsqueeze(0).to(model_device),
                        deck_mask=torch.from_numpy(deck_mask).unsqueeze(0).to(model_device),
                        relic_ids=torch.from_numpy(relic_ids_safe).unsqueeze(0).to(model_device),
                        relic_feats=torch.from_numpy(relic_feats).unsqueeze(0).to(model_device),
                        relic_mask=torch.from_numpy(relic_mask).unsqueeze(0).to(model_device),
                        map_ids=torch.from_numpy(map_ids_safe).unsqueeze(0).to(model_device),
                        map_feats=torch.from_numpy(map_feats).unsqueeze(0).to(model_device),
                        map_mask=torch.from_numpy(map_mask).unsqueeze(0).to(model_device),
                    )

                logits = logits_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
                if temperature <= 0.0:
                    pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                    pi[int(legal[np.argmax(logits[legal])])] = 1.0
                else:
                    x = (logits[legal] / float(temperature)).astype(np.float64)
                    x = x - float(x.max())
                    exp_x = np.exp(x)
                    denom = float(exp_x.sum())
                    probs = exp_x / denom if denom > 0.0 else np.full((legal.size,), 1.0 / float(legal.size))
                    pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
                    pi[legal] = probs.astype(np.float32)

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
                state_v1=copy_state_v1(state),
                state_v2=copy_state_v2(state_v2),
                search_type=str(search_type),
                pi=pi.astype(np.float32),
                reward=0.0,
                legal_mask=legal_mask.copy(),
            )
        )

        if root_bytes is not None:
            env._sim.load_state_from_bytes(root_bytes)
        try:
            env.step_tensor_v1(int(action))
        except Exception:
            if legal.size <= 0:
                break
            fallback = int(legal[0])
            episode[-1].pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
            episode[-1].pi[fallback] = 1.0
            if root_bytes is not None:
                env._sim.load_state_from_bytes(root_bytes)
            env.step_tensor_v1(fallback)

        next_obs = _obs_v1(env)
        next_hp = int(next_obs.get("current_hp") or 0)
        next_floor = int(next_obs.get("floor") or 0)
        next_in_combat = isinstance(next_obs.get("combat_state"), dict)
        next_room_type = str(next_obs.get("room_type", "")).upper()

        shaped = 0.0
        if next_floor > prev_floor:
            shaped += float(FLOOR_BONUS) * float(next_floor - prev_floor)
        if prev_in_combat and (not next_in_combat) and prev_room_type == "ELITE":
            shaped += float(ELITE_BONUS)
        dmg = max(0, prev_hp - next_hp)
        shaped -= float(HP_PENALTY) * float(dmg)
        shaped_rewards.append(float(shaped))

        prev_hp = next_hp
        prev_floor = next_floor
        prev_in_combat = next_in_combat
        prev_room_type = next_room_type

        step_count += 1

    terminal = 0.0
    obs = _obs_v1(env, heartbeat_fn, step_idx=int(step_count))
    end_hp = float(obs.get("current_hp") or 0.0)
    end_max_hp = float(obs.get("max_hp") or 0.0)
    end_gold = float(obs.get("gold") or 0.0)
    if env.is_terminal(obs):
        st = str(obs.get("screen_type", "")).upper()
        terminal = -1.0 if st == "GAME_OVER" else 1.0
    elif forced_terminal is not None:
        terminal = float(forced_terminal)

    if episode:
        gamma = 0.99
        done = bool(env.is_terminal(obs) or (forced_terminal is not None))
        sparse_G = float(terminal) if done else 0.0
        shaped_G = float(terminal) if done else 0.0

        start_w = float(mcts_config.value_mix_start)
        end_w = float(mcts_config.value_mix_end)
        decay = max(1, int(mcts_config.value_mix_decay_versions))
        frac = min(1.0, float(int(mcts_config.progress)) / float(decay))
        shaped_w = start_w + (end_w - start_w) * frac
        shaped_w = float(np.clip(shaped_w, min(start_w, end_w), max(start_w, end_w)))
        sparse_w = 1.0 - shaped_w

        for i in range(len(episode) - 1, -1, -1):
            if i == len(episode) - 1 and done:
                pass
            else:
                sparse_G = gamma * sparse_G
                r = shaped_rewards[i] if i < len(shaped_rewards) else 0.0
                shaped_G = float(r) + gamma * shaped_G
            v = shaped_w * shaped_G + sparse_w * sparse_G
            episode[i].reward = float(np.clip(v, -1.0, 1.0))

    st = str(obs.get("screen_type", "")).upper()
    floor = float(int(obs.get("floor") or 0))
    steps = float(len(episode))
    mcts_steps = float(sum(1 for t in episode if t.search_type == "mcts"))
    victory = 1.0 if st in {"VICTORY", "COMPLETE"} else 0.0
    act1_clear = 1.0 if floor >= 17.0 else 0.0
    metrics = {
        "floor": floor,
        "steps": steps,
        "mcts_steps": mcts_steps,
        "combat_steps": float(combat_steps),
        "strat_steps": float(strat_steps),
        "victory": float(victory),
        "act1_clear": float(act1_clear),
        "terminal": float(terminal),
        "hp_start": float(start_hp),
        "hp_end": float(end_hp),
        "max_hp_start": float(start_max_hp),
        "max_hp_end": float(end_max_hp),
        "gold_start": float(start_gold),
        "gold_end": float(end_gold),
        "hp_lost": float(max(0.0, start_hp - end_hp)),
        "forced_terminal": float(1.0 if forced_terminal is not None else 0.0),
    }

    return episode, metrics
