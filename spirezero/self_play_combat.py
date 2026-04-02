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

JsonDict = dict[str, Any]

MAX_COMBAT_STEPS = 120   # Hard cap — prevents infinite loops on broken states


@dataclass
class Transition:
    """Single environment step for PPO."""
    obs_tensors: dict[str, torch.Tensor]   # full tensor schema, batch dim=1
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


# ---------------------------------------------------------------------------
# Tensor bridge — uses C++ write_state_v1/v2_into for correct schema
# ---------------------------------------------------------------------------

def _alloc_buffers() -> dict[str, np.ndarray]:
    """Allocate numpy buffers matching TENSOR_SCHEMA_V1 + V2 shapes."""
    return {
        # V1 — combat
        "global_feats":  np.zeros((16,),     dtype=np.float32),
        "hand_ids":      np.zeros((20,),     dtype=np.int32),
        "hand_feats":    np.zeros((20, 9),   dtype=np.float32),
        "hand_mask":     np.zeros((20,),     dtype=np.bool_),
        "monster_ids":   np.zeros((6,),      dtype=np.int32),
        "monster_feats": np.zeros((6, 12),   dtype=np.float32),
        "monster_mask":  np.zeros((6,),      dtype=np.bool_),
        # V2 — deck / relics / map
        "deck_ids":      np.zeros((100,),    dtype=np.int32),
        "deck_feats":    np.zeros((100, 4),  dtype=np.float32),
        "deck_mask":     np.zeros((100,),    dtype=np.bool_),
        "relic_ids":     np.zeros((50,),     dtype=np.int32),
        "relic_feats":   np.zeros((50, 2),   dtype=np.float32),
        "relic_mask":    np.zeros((50,),     dtype=np.bool_),
        "map_ids":       np.zeros((15,),     dtype=np.int32),
        "map_feats":     np.zeros((15, 3),   dtype=np.float32),
        "map_mask":      np.zeros((15,),     dtype=np.bool_),
    }


def _fill_buffers(sim: Any, bufs: dict[str, np.ndarray]) -> None:
    """Write current sim state into pre-allocated numpy buffers."""
    sim.write_state_v1_into(
        bufs["global_feats"],
        bufs["hand_ids"],
        bufs["hand_feats"],
        bufs["hand_mask"],
        bufs["monster_ids"],
        bufs["monster_feats"],
        bufs["monster_mask"],
    )
    sim.write_state_v2_into(
        bufs["deck_ids"],
        bufs["deck_feats"],
        bufs["deck_mask"],
        bufs["relic_ids"],
        bufs["relic_feats"],
        bufs["relic_mask"],
        bufs["map_ids"],
        bufs["map_feats"],
        bufs["map_mask"],
    )


def _buffers_to_tensors(
    bufs: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert numpy buffers to batched (B=1) torch tensors on device."""
    out: dict[str, torch.Tensor] = {}
    for key, arr in bufs.items():
        t = torch.from_numpy(arr.copy()).to(device)
        out[key] = t.unsqueeze(0)   # add batch dim → [1, ...]
    return out


def _get_obs(sim: Any) -> JsonDict:
    """Get obs_v1 dict from simulator with available_commands injected."""
    obs = sim.get_state_dict()
    if not isinstance(obs, dict):
        obs = {}
    if "available_commands" not in obs:
        # Synthesize minimal commands for combat / non-combat states
        if isinstance(obs.get("combat_state"), dict):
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

    Args:
        sim: lightspeed_core.Simulator instance
        model: PolicyValueNet (called as model(**tensor_dict))
        device: torch device
        snapshot_json: JSON string from CombatLibrary.sample()
        temperature: action sampling temperature (1.0 = standard softmax)

    Returns:
        CombatEpisode with all transitions and outcome metadata
    """
    episode = CombatEpisode()

    # Load combat state into the simulator
    sim.load_combat_state(snapshot_json)

    # Get obs for metadata (hp_start)
    obs = _get_obs(sim)
    combat = obs.get("combat_state") or {}
    player = combat.get("player") or {}
    episode.hp_start = int(player.get("current_hp") or obs.get("current_hp") or 80)

    # Allocate tensor buffers once per episode
    bufs = _alloc_buffers()

    model.eval()

    for step in range(MAX_COMBAT_STEPS):
        obs = _get_obs(sim)
        screen = str(obs.get("screen_type", "NONE")).upper()

        # Terminal detection
        if screen == "GAME_OVER":
            episode.win = False
            break

        # Combat resolved (transitioned away from combat)
        in_combat = isinstance(obs.get("combat_state"), dict) and screen == "NONE"
        if not in_combat:
            episode.win = True
            break

        combat = obs.get("combat_state") or {}
        player = combat.get("player") or {}
        cur_hp = int(player.get("current_hp") or obs.get("current_hp") or 0)

        if cur_hp <= 0:
            episode.win = False
            break

        # Build legal mask
        try:
            legal_mask = get_legal_action_mask(obs)
        except ValueError:
            obs["available_commands"] = ["play", "end", "state"]
            legal_mask = get_legal_action_mask(obs)

        legal_indices = np.flatnonzero(legal_mask)
        if len(legal_indices) == 0:
            break

        # Fill tensor buffers from current sim state
        _fill_buffers(sim, bufs)
        tensors = _buffers_to_tensors(bufs, device)

        # Network forward pass
        with torch.no_grad():
            policy_logits, value_pred = model(**tensors)

        # Mask illegal actions
        policy_logits = policy_logits.squeeze(0)   # [action_space_size]
        # Guard against NaN weights corrupting the run
        policy_logits = torch.nan_to_num(policy_logits, nan=0.0, posinf=10.0, neginf=-10.0)
        mask_tensor = torch.from_numpy(legal_mask).to(device)
        policy_logits = policy_logits.masked_fill(~mask_tensor, float("-inf"))

        # Sample action
        if temperature != 1.0:
            policy_logits = policy_logits / temperature
        probs = F.softmax(policy_logits, dim=-1)
        # Safety: if softmax still produces NaN, fall back to uniform over legal actions
        if not torch.isfinite(probs).all():
            probs = mask_tensor.float() / mask_tensor.float().sum()
        dist = torch.distributions.Categorical(probs)
        action_tensor = dist.sample()
        action = int(action_tensor.item())
        log_prob = float(dist.log_prob(action_tensor).item())
        value = float(value_pred.squeeze().item())

        # Heuristic BC target (uses obs dict)
        heuristic_act = get_heuristic_action(obs)

        # HP before step (for dense reward)
        hp_before = cur_hp
        max_hp = int(player.get("max_hp") or obs.get("max_hp") or 80)

        # Step the simulator
        try:
            sim.step(action)
        except Exception:
            # Invalid action — fallback to end turn
            try:
                sim.step(cfg.end_turn_index)
            except Exception:
                break

        # Get post-step obs for reward computation
        next_obs = _get_obs(sim)
        next_screen = str(next_obs.get("screen_type", "NONE")).upper()
        next_combat = next_obs.get("combat_state") or {}
        next_player = next_combat.get("player") or {}
        hp_after = int(next_player.get("current_hp") or next_obs.get("current_hp") or 0)

        hp_lost = max(0, hp_before - hp_after)
        hp_penalty = -0.01 * (hp_lost / max(max_hp, 1))

        next_in_combat = isinstance(next_obs.get("combat_state"), dict) and next_screen == "NONE"

        if next_screen == "GAME_OVER" or hp_after <= 0:
            reward = -1.0 + hp_penalty
            done = True
        elif not next_in_combat:
            reward = 1.0
            done = True
        else:
            reward = hp_penalty
            done = False

        episode.transitions.append(Transition(
            obs_tensors=tensors,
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

    # Final hp
    try:
        final_obs = _get_obs(sim)
        final_combat = final_obs.get("combat_state") or {}
        final_player = final_combat.get("player") or {}
        episode.hp_end = int(final_player.get("current_hp") or final_obs.get("current_hp") or 0)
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
