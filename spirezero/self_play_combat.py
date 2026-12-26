"""spirezero/self_play_combat.py

PPO rollout collector for isolated combat episodes.

Replaces the MCTS-based curriculum self-play for Stage 1-2 training.
Loads combat snapshots from the curriculum library, runs the network
directly (no tree search), and returns transitions for PPO update.

Episode structure:
    load_combat_state → write_state_v1/v2_into → model(**tensors) → step → ...

Reward:
    +1.0  win (all monsters dead / combat reward screen reached)
    -1.0  loss (player HP <= 0 / GAME_OVER)
    -0.01 * (hp_lost / max_hp) per step  (teaches blocking)

BC auxiliary target:
    Heuristic action stored per transition for the annealed BC loss.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg, get_legal_action_mask
from spirezero.heuristic import get_heuristic_action
from spirezero.tensor_bridge import StateBuffers

JsonDict = dict[str, Any]

MAX_COMBAT_STEPS = 120   # Hard cap — prevents infinite loops on broken states

# Screens that occur mid-combat (e.g. Armaments, True Grit+, Burning Pact, Seek, Headbutt)
_IN_COMBAT_SCREENS = frozenset({"NONE", "HAND_SELECT", "GRID"})


def _extract_hp(obs: JsonDict, default: int = 0) -> int:
    """Read player current_hp without letting 0 fall through via Python `or`."""
    combat = obs.get("combat_state")
    if isinstance(combat, dict):
        player = combat.get("player")
        if isinstance(player, dict) and player.get("current_hp") is not None:
            return int(player["current_hp"])
    if obs.get("current_hp") is not None:
        return int(obs["current_hp"])
    return int(default)


def _extract_max_hp(obs: JsonDict, default: int = 80) -> int:
    combat = obs.get("combat_state")
    if isinstance(combat, dict):
        player = combat.get("player")
        if isinstance(player, dict) and player.get("max_hp") is not None:
            return int(player["max_hp"])
    if obs.get("max_hp") is not None:
        return int(obs["max_hp"])
    return int(default)


def _is_in_combat(obs: JsonDict) -> bool:
    """True when combat is still active, including mid-combat HAND_SELECT / GRID prompts."""
    screen = str(obs.get("screen_type", "NONE")).upper()
    return isinstance(obs.get("combat_state"), dict) and screen in _IN_COMBAT_SCREENS


@dataclass
class Transition:
    """Single environment step for PPO."""
    obs_tensors: dict[str, Any]            # full tensor schema, batch dim=1 (CPU numpy or torch)
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool
    legal_mask: np.ndarray
    heuristic_action: int                  # BC teacher target


@dataclass
class CombatEpisode:
    transitions: list[Transition] = field(default_factory=list)
    win: bool = False
    steps: int = 0
    hp_start: int = 0
    hp_end: int = 0
    last_value: float = 0.0


# ---------------------------------------------------------------------------
# Curriculum snapshot loader
# ---------------------------------------------------------------------------

class CombatLibrary:
    """Loads combat snapshot JSONs from the curriculum directory."""

    def __init__(self, curriculum_dir: str | Path) -> None:
        self.root = Path(curriculum_dir)
        self._cache: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        self._cache.clear()
        for tier_dir in sorted(self.root.iterdir()):
            if not tier_dir.is_dir():
                continue
            jsons = [p.read_text() for p in sorted(tier_dir.glob("*.json"))]
            if jsons:
                self._cache[tier_dir.name] = jsons
                print(f"[CombatLibrary] {tier_dir.name}: {len(jsons)} snapshots")

    def sample(self, tier: str | None = None) -> str:
        """Return a random JSON string from the given tier (or any tier)."""
        if tier and tier in self._cache:
            return random.choice(self._cache[tier])
        all_snapshots = [s for snaps in self._cache.values() for s in snaps]
        if not all_snapshots:
            raise RuntimeError(
                f"No combat snapshots found in {self.root}. "
                "Run scripts/harvest_combats.py first."
            )
        return random.choice(all_snapshots)

    @property
    def tiers(self) -> list[str]:
        return list(self._cache.keys())

    def total(self) -> int:
        return sum(len(v) for v in self._cache.values())


def _get_obs(sim: Any) -> JsonDict:
    """Get obs_v1 dict from simulator with available_commands injected."""
    obs = sim.get_state_dict()
    if not isinstance(obs, dict):
        obs = {}
    if "available_commands" not in obs:
        screen = str(obs.get("screen_type", "NONE")).upper()
        if screen == "HAND_SELECT":
            obs["available_commands"] = ["choose", "cancel", "state"]
        elif screen == "GRID":
            obs["available_commands"] = ["choose", "confirm", "cancel", "state"]
        elif isinstance(obs.get("combat_state"), dict):
            obs["available_commands"] = ["play", "end", "state"]
        else:
            obs["available_commands"] = ["proceed", "state"]
    return obs


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def play_combat_episode(
    sim: Any,
    model: torch.nn.Module,
    device: torch.device,
    snapshot_json: str,
    temperature: float = 1.0,
) -> CombatEpisode:
    """
    Run one combat episode using PPO policy (no MCTS).
    """
    episode = CombatEpisode()

    sim.load_combat_state(snapshot_json)

    obs = _get_obs(sim)
    episode.hp_start = _extract_hp(obs, default=80)

    state_bufs = StateBuffers.allocate()
    model.eval()

    for _step in range(MAX_COMBAT_STEPS):
        obs = _get_obs(sim)
        screen = str(obs.get("screen_type", "NONE")).upper()

        if screen == "GAME_OVER":
            episode.win = False
            break

        if not _is_in_combat(obs):
            episode.win = True
            break

        cur_hp = _extract_hp(obs, default=0)
        if cur_hp <= 0:
            episode.win = False
            break

        try:
            legal_mask = get_legal_action_mask(obs)
        except ValueError:
            obs["available_commands"] = ["play", "end", "state"]
            legal_mask = get_legal_action_mask(obs)

        legal_indices = np.flatnonzero(legal_mask)
        if len(legal_indices) == 0:
            break

        state_bufs.fill(sim)
        tensors = state_bufs.to_torch(device)
        stored_obs = state_bufs.to_cpu_numpy()

        with torch.no_grad():
            policy_logits, value_pred = model(**tensors)

        policy_logits = policy_logits.squeeze(0)
        policy_logits = torch.nan_to_num(policy_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        mask_tensor = torch.from_numpy(legal_mask).to(device)
        policy_logits = policy_logits.masked_fill(~mask_tensor, float("-inf"))

        if temperature != 1.0:
            policy_logits = policy_logits / temperature
        probs = F.softmax(policy_logits, dim=-1)
        if not torch.isfinite(probs).all():
            probs = mask_tensor.float() / mask_tensor.float().sum()
        dist = torch.distributions.Categorical(probs)
        action_tensor = dist.sample()
        action = int(action_tensor.item())
        log_prob = float(dist.log_prob(action_tensor).item())
        value = float(value_pred.squeeze().item())

        heuristic_act = get_heuristic_action(obs)

        hp_before = cur_hp
        max_hp = _extract_max_hp(obs, default=80)

        try:
            sim.step(action)
        except Exception:
            fallback = cfg.end_turn_index if bool(legal_mask[cfg.end_turn_index]) else int(legal_indices[0])
            try:
                sim.step(fallback)
                action = fallback
                log_prob = float(dist.log_prob(torch.tensor(action, device=device)).item())
            except Exception:
                break

        next_obs = _get_obs(sim)
        next_screen = str(next_obs.get("screen_type", "NONE")).upper()
        hp_after = _extract_hp(next_obs, default=0)

        hp_lost = max(0, hp_before - hp_after)
        hp_penalty = -0.01 * (hp_lost / max(max_hp, 1))

        next_in_combat = _is_in_combat(next_obs)

        if next_screen == "GAME_OVER" or hp_after <= 0:
            reward = -1.0 + hp_penalty
            done = True
        elif not next_in_combat:
            reward = 1.0 + hp_penalty
            done = True
        else:
            reward = hp_penalty
            done = False

        episode.transitions.append(Transition(
            obs_tensors=stored_obs,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=done,
            legal_mask=legal_mask,
            heuristic_action=heuristic_act,
        ))
        episode.steps += 1

        if done:
            episode.win = (reward > 0)
            break
    else:
        # Truncated at MAX_COMBAT_STEPS — compute true V(s_T) for GAE bootstrap.
        try:
            state_bufs.fill(sim)
            final_tensors = state_bufs.to_torch(device)
            with torch.no_grad():
                _, final_val = model(**final_tensors)
            episode.last_value = float(torch.nan_to_num(final_val, nan=0.0).squeeze().item())
        except Exception:
            episode.last_value = 0.0

    try:
        final_obs = _get_obs(sim)
        episode.hp_end = _extract_hp(final_obs, default=0)
    except Exception:
        episode.hp_end = 0

    return episode


# ---------------------------------------------------------------------------
# GAE return computation
# ---------------------------------------------------------------------------

def compute_gae_returns(
    episode: CombatEpisode,
    gamma: float = 0.99,
    lam: float = 0.95,
    last_value: float = 0.0,
) -> tuple[list[float], list[float]]:
    """
    Compute GAE advantages and discounted returns.

    Returns:
        advantages: list of advantage estimates per transition
        returns: list of value targets per transition
    """
    transitions = episode.transitions
    n = len(transitions)
    if n == 0:
        return [], []

    advantages = [0.0] * n
    gae = 0.0

    for t in reversed(range(n)):
        tr = transitions[t]
        next_value = last_value if t == n - 1 else transitions[t + 1].value
        if tr.done:
            next_value = 0.0

        delta = tr.reward + gamma * next_value - tr.value
        gae = delta + gamma * lam * (0.0 if tr.done else gae)
        advantages[t] = gae

    returns = [adv + transitions[i].value for i, adv in enumerate(advantages)]
    return advantages, returns
