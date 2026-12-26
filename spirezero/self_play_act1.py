"""spirezero/self_play_act1.py

PPO rollout collector for full Act 1 episodes.

Uses LightspeedSimEnv (which maintains V1 tensor buffers atomically via
step_tensor_v1) plus manually maintained V2 buffers (deck / relics / map).

Episode terminates at:
  - GAME_OVER screen (player died)
  - floor >= ACT1_FLOOR_LIMIT (Act 1 boss cleared, entering Act 2)
  - max_steps exceeded (truncated — no terminal penalty)

Reward per step:
  - floor advance:   +FLOOR_BONUS × floors_gained
  - elite kill exit: +ELITE_BONUS  (fires once when leaving elite combat alive)
  - HP loss:         -HP_PENALTY_COEFF × (hp_lost / max_hp)
  Terminal:          +1.0 boss kill, -1.0 death, 0.0 truncated

GAE returns are clipped to [-1, 1] to stay within the Tanh value head range.

BC auxiliary signal is deliberately disabled (heuristic_action=0 everywhere)
because combat is already trained. The BC coefficient in PPOConfig should be
0.0 when using this module.
"""
from __future__ import annotations

import random
import os
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.self_play_combat import Transition, compute_gae_returns, _extract_hp, _extract_max_hp

JsonDict = dict[str, Any]

_fallback_log_count = 0

ACT1_FLOOR_LIMIT: int = 17
MAX_STEPS_DEFAULT: int = 1200
STAGNATION_STEPS: int = int(os.environ.get("STS_STAGNATION_STEPS", "150"))
TRUNCATION_PENALTY: float = -0.2
DEATH_PENALTY: float = -1.0

HP_PENALTY_COEFF: float = 0.005
FLOOR_REWARD_PER_FLOOR: float = 0.5 / float(ACT1_FLOOR_LIMIT)

CARD_REWARD_OPEN_BONUS: float = 0.01
CARD_REWARD_PICK_BONUS: float = 0.0


@dataclass
class Act1Episode:
    transitions: list[Transition] = field(default_factory=list)
    act1_complete: bool = False   # True iff boss killed (floor >= ACT1_FLOOR_LIMIT)
    floor_reached: int = 0
    steps: int = 0
    hp_start: int = 80
    hp_end: int = 0
    seed: int = 0
    card_reward_opens: int = 0
    card_reward_picks: int = 0
    card_reward_skips: int = 0
    card_reward_bowls: int = 0
    deck_size_end: int = 0
    relic_count_end: int = 0
    gold_end: int = 0
    terminal_screen: str = ""
    truncated: bool = False
    worker_id: int = -1
    last_value: float = 0.0


# ---------------------------------------------------------------------------
# Tensor construction
# ---------------------------------------------------------------------------

def _alloc_v2_bufs() -> dict[str, np.ndarray]:
    """Allocate V2 numpy buffers (deck / relics / map)."""
    return {
        "deck_ids":    np.zeros((100,),    dtype=np.int32),
        "deck_feats":  np.zeros((100, 4),  dtype=np.float32),
        "deck_mask":   np.zeros((100,),    dtype=np.bool_),
        "relic_ids":   np.zeros((50,),     dtype=np.int32),
        "relic_feats": np.zeros((50, 2),   dtype=np.float32),
        "relic_mask":  np.zeros((50,),     dtype=np.bool_),
        "map_ids":     np.zeros((15,),     dtype=np.int32),
        "map_feats":   np.zeros((15, 3),   dtype=np.float32),
        "map_mask":    np.zeros((15,),     dtype=np.bool_),
        "reward_card_ids": np.zeros((5,), dtype=np.int32),
        "reward_card_mask": np.zeros((5,), dtype=np.bool_),
    }


def _fill_v2(env: Any, v2: dict[str, np.ndarray]) -> None:
    env._sim.write_state_v2_into(
        v2["deck_ids"], v2["deck_feats"], v2["deck_mask"],
        v2["relic_ids"], v2["relic_feats"], v2["relic_mask"],
        v2["map_ids"], v2["map_feats"], v2["map_mask"],
    )
    try:
        env._sim.write_card_reward_into(v2["reward_card_ids"], v2["reward_card_mask"])
    except Exception:
        v2["reward_card_ids"].fill(0)
        v2["reward_card_mask"].fill(False)


def _build_tensors(env: Any, v2: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """
    Build the full tensor dict matching PolicyValueNet.forward() keyword args.
    V1 tensors are read from env._tensor_* (maintained by step_tensor_v1).
    V2 tensors are read from v2 bufs (filled by _fill_v2 immediately before).
    All ID arrays are cast to int64 for embedding lookups.
    """
    def _t(arr: np.ndarray) -> torch.Tensor:
        a = arr.copy()
        if a.dtype == np.int32:
            a = a.astype(np.int64)
        return torch.from_numpy(a).unsqueeze(0).to(device)

    return {
        # V1 — combat / global
        "global_feats":  _t(env._tensor_global_feats),
        "hand_ids":      _t(env._tensor_hand_ids),
        "hand_feats":    _t(env._tensor_hand_feats),
        "hand_mask":     _t(env._tensor_hand_mask),
        "monster_ids":   _t(env._tensor_monster_ids),
        "monster_feats": _t(env._tensor_monster_feats),
        "monster_mask":  _t(env._tensor_monster_mask),
        # V2 — deck / relics / map
        "deck_ids":      _t(v2["deck_ids"]),
        "deck_feats":    _t(v2["deck_feats"]),
        "deck_mask":     _t(v2["deck_mask"]),
        "relic_ids":     _t(v2["relic_ids"]),
        "relic_feats":   _t(v2["relic_feats"]),
        "relic_mask":    _t(v2["relic_mask"]),
        "map_ids":       _t(v2["map_ids"]),
        "map_feats":     _t(v2["map_feats"]),
        "map_mask":      _t(v2["map_mask"]),
        "reward_card_ids": _t(v2["reward_card_ids"]),
        "reward_card_mask": _t(v2["reward_card_mask"]),
    }


# ---------------------------------------------------------------------------
# obs_v1 helper — mirrors self_play.py's _obs_v1
# ---------------------------------------------------------------------------

def _obs_v1(env: Any) -> JsonDict:
    raw = env._sim.get_state_dict()
    return env._to_obs_v1(raw)


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def play_act1_episode(
    env: Any,
    model: torch.nn.Module,
    device: torch.device,
    seed: int,
    char_class: str = "IRONCLAD",
    ascension: int = 0,
    max_steps: int = MAX_STEPS_DEFAULT,
    heartbeat_fn: Callable[[JsonDict, int], None] | None = None,
) -> Act1Episode:
    """
    Run one full Act 1 episode using PPO policy (no MCTS).

    Args:
        env:        LightspeedSimEnv instance (reused across episodes)
        model:      PolicyValueNet
        device:     torch device
        seed:       game seed
        char_class: character class string
        ascension:  ascension level
        max_steps:  hard step cap

    Returns:
        Act1Episode with transitions ready for PPO GAE computation.
    """
    episode = Act1Episode(seed=seed)

    # Reset — initialises V1 buffers inside env
    env.reset_tensor_v1(seed=seed, character_class=char_class, ascension=ascension)

    v2 = _alloc_v2_bufs()

    obs = _obs_v1(env)
    prev_hp = _extract_hp(obs, default=80)
    max_hp = _extract_max_hp(obs, default=80)
    prev_floor = int(obs.get("floor") or 0)

    stagnant_steps = 0
    last_total_hp: int | None = None

    episode.hp_start = prev_hp
    episode.floor_reached = prev_floor

    model.eval()

    sanity_check = os.environ.get("STS_TENSOR_SANITY", "0").strip().lower() in {"1", "true", "yes"}

    for _step in range(max_steps):
        obs = _obs_v1(env)
        if heartbeat_fn is not None:
            try:
                heartbeat_fn(obs, int(_step))
            except Exception:
                pass

        combat_state = obs.get("combat_state")
        if isinstance(combat_state, dict):
            monsters = combat_state.get("monsters")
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
            total_hp = _extract_hp(obs, default=0) + int(total_monster_hp)
            if last_total_hp is None:
                last_total_hp = total_hp
                stagnant_steps = 0
            elif total_hp == last_total_hp:
                stagnant_steps += 1
            else:
                stagnant_steps = 0
                last_total_hp = total_hp
        else:
            stagnant_steps = 0
            last_total_hp = None

        # Terminal checks
        if env.is_terminal(obs):
            break
        floor = int(obs.get("floor") or 0)
        if floor >= ACT1_FLOOR_LIMIT:
            episode.act1_complete = True
            break

        # Legal mask
        try:
            legal_mask = get_legal_action_mask(obs)
        except ValueError:
            break
        legal_indices = np.flatnonzero(legal_mask)
        if len(legal_indices) == 0:
            break

        # Fill V2 from current sim state (V1 already current via step_tensor_v1)
        _fill_v2(env, v2)
        tensors = _build_tensors(env, v2, device)

        if sanity_check:
            bad = False
            for k, t in tensors.items():
                if torch.is_tensor(t):
                    if t.dtype.is_floating_point:
                        if not torch.isfinite(t).all().item():
                            bad = True
                            break
            if bad:
                break

        stored_tensors: dict[str, Any] = tensors
        if os.environ.get("STS_MP_SAFE_TENSORS", "1") != "0":
            stored_tensors = {k: v.detach().cpu().numpy().copy() for k, v in tensors.items()}

        # Network forward
        with torch.no_grad():
            policy_logits, value_pred = model(**tensors)

        # Guard against NaN from all-masked Transformer inputs (non-combat screens
        # have empty hand/monster encoders, which produce NaN in attention softmax)
        policy_logits = policy_logits.squeeze(0)
        policy_logits = torch.nan_to_num(policy_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        value_pred = torch.nan_to_num(value_pred, nan=0.0)

        mask_tensor = torch.from_numpy(legal_mask).to(device)
        policy_logits = policy_logits.masked_fill(~mask_tensor, float("-inf"))

        probs = F.softmax(policy_logits, dim=-1)
        if not torch.isfinite(probs).all():
            probs = mask_tensor.float() / mask_tensor.float().sum()

        dist = torch.distributions.Categorical(probs)
        action_tensor = dist.sample()
        action = int(action_tensor.item())
        log_prob = float(dist.log_prob(action_tensor).item())
        value = float(value_pred.squeeze().item())

        hp_before = _extract_hp(obs, default=prev_hp)
        floor_before = int(obs.get("floor") or prev_floor)

        # Step — updates V1 tensors atomically
        try:
            env.step_tensor_v1(action)
        except Exception:
            # Fallback to first legal action
            if os.environ.get("STS_LOG_FALLBACKS"):
                global _fallback_log_count
                if _fallback_log_count < int(os.environ.get("STS_FALLBACK_LOG_LIMIT", "20")):
                    _fallback_log_count += 1
                    li = legal_indices
                    screen = str(obs.get("screen_type", "NONE")).upper()
                    print(
                        f"[fallback] screen={screen} action={action} legal_count={len(li)} "
                        f"legal_min={int(li[0])} legal_max={int(li[-1])}",
                        flush=True,
                    )
            try:
                fallback_action = int(legal_indices[0])
                env.step_tensor_v1(fallback_action)
                action = fallback_action
                log_prob = float(dist.log_prob(torch.tensor(action, device=device)).item())
            except Exception:
                break

        bonus = 0.0
        screen_type = str(obs.get("screen_type", "NONE")).upper()
        if screen_type == "COMBAT_REWARD":
            rel = int(action) - int(DEFAULT_ACTION_SPACE_CONFIG.combat_reward_offset)
            rewards = (obs.get("screen_state") or {}).get("rewards") or []
            if 0 <= rel < len(rewards) and isinstance(rewards[rel], dict):
                if str(rewards[rel].get("reward_type", "")).upper() == "CARD":
                    bonus += float(CARD_REWARD_OPEN_BONUS)
                    episode.card_reward_opens += 1
        elif screen_type == "CARD_REWARD":
            rel = int(action) - int(DEFAULT_ACTION_SPACE_CONFIG.card_reward_offset)
            cards = (obs.get("screen_state") or {}).get("cards") or []
            if 0 <= rel < len(cards):
                bonus += float(CARD_REWARD_PICK_BONUS)
                episode.card_reward_picks += 1
            elif rel == int(DEFAULT_ACTION_SPACE_CONFIG.max_card_reward):
                episode.card_reward_skips += 1
            elif rel == int(DEFAULT_ACTION_SPACE_CONFIG.max_card_reward) + 1:
                episode.card_reward_bowls += 1

        next_obs = _obs_v1(env)
        if heartbeat_fn is not None:
            try:
                heartbeat_fn(next_obs, int(_step) + 1)
            except Exception:
                pass
        next_hp = _extract_hp(next_obs, default=0)
        next_floor = int(next_obs.get("floor") or floor_before)
        next_max_hp = _extract_max_hp(next_obs, default=max_hp)

        # Shaped per-step reward
        shaped: float = 0.0
        if next_floor > floor_before:
            shaped += float(FLOOR_REWARD_PER_FLOOR) * float(next_floor - floor_before)
        hp_lost = max(0, hp_before - next_hp)
        shaped -= HP_PENALTY_COEFF * (hp_lost / max(next_max_hp, 1))

        # Terminal detection for this step
        next_screen = str(next_obs.get("screen_type", "NONE")).upper()
        next_floor_val = int(next_obs.get("floor") or next_floor)
        if next_screen == "GAME_OVER" or next_hp <= 0:
            reward = shaped + bonus + float(DEATH_PENALTY)
            done = True
        elif env.is_terminal(next_obs) or next_floor_val >= ACT1_FLOOR_LIMIT:
            reward = shaped + bonus + 1.0
            done = True
            episode.act1_complete = True
        else:
            reward = shaped + bonus
            done = False

        if (not done) and stagnant_steps >= STAGNATION_STEPS:
            reward = float(reward) + float(TRUNCATION_PENALTY)
            done = True
            episode.truncated = True

        episode.transitions.append(Transition(
            obs_tensors=stored_tensors,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=float(np.clip(reward, -2.0, 2.0)),
            done=done,
            legal_mask=legal_mask,
            heuristic_action=0,   # BC disabled for full runs
        ))
        episode.steps += 1

        prev_hp = next_hp
        prev_floor = next_floor_val
        max_hp = next_max_hp

        if done:
            episode.terminal_screen = next_screen
            break

    else:
        episode.truncated = True
        # Bootstrap from true V(s_T) when truncated by max_steps (keep t.done = False
        # so compute_act1_returns uses episode.last_value instead of zeroing it).
        try:
            _fill_v2(env, v2)
            final_tensors = _build_tensors(env, v2, device)
            with torch.no_grad():
                _, final_val = model(**final_tensors)
            episode.last_value = float(torch.nan_to_num(final_val, nan=0.0).squeeze().item())
        except Exception:
            episode.last_value = 0.0
        if episode.transitions:
            t = episode.transitions[-1]
            t.reward = float(np.clip(float(t.reward) + float(TRUNCATION_PENALTY), -2.0, 2.0))

    episode.floor_reached = prev_floor
    episode.hp_end = prev_hp
    episode.gold_end = int((_obs_v1(env).get("gold") or 0))
    try:
        _fill_v2(env, v2)
        episode.deck_size_end = int(v2["deck_mask"].sum())
        episode.relic_count_end = int(v2["relic_mask"].sum())
    except Exception:
        pass
    return episode


# ---------------------------------------------------------------------------
# GAE returns for a full-run episode — clips to [-1, 1] for Tanh value head
# ---------------------------------------------------------------------------

def compute_act1_returns(
    episode: Act1Episode,
    gamma: float = 0.99,
    lam: float = 0.97,
) -> tuple[list[float], list[float]]:
    """
    Compute GAE advantages and clipped returns for a full-run episode.
    Returns are clipped to [-1, 1] to match the Tanh value head range.
    """
    if not episode.transitions:
        return [], []
    last_value = 0.0 if episode.transitions[-1].done else float(getattr(episode, "last_value", 0.0))
    advantages, returns = compute_gae_returns(
        episode,   # type: ignore[arg-type]  # duck-typed via .transitions
        gamma=gamma,
        lam=lam,
        last_value=last_value,
    )
    returns = [float(np.clip(r, -1.0, 1.0)) for r in returns]
    return advantages, returns
