"""spirezero/heuristic.py

Stateless combat heuristic. Returns the best action index given obs_v1.
Used as a BC teacher signal during PPO warm-up — the network still acts,
but the loss nudges it toward these choices.

Priority:
  0. Survive: if incoming damage is lethal, block first
  1. Lethal:  if we can kill a monster this action, do it
  2. Attack:  play highest-damage attack on lowest-HP monster
  3. Block:   if monsters are attacking, play highest-block skill
  4. End turn
"""
from __future__ import annotations

from typing import Any

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg, get_legal_action_mask

JsonDict = dict[str, Any]


# ---------------------------------------------------------------------------
# Card damage / block estimation
# These are rough values derived from base card stats at cost 1.
# Good enough for a heuristic; the network will learn the exact values.
# ---------------------------------------------------------------------------
_ATTACK_DAMAGE: dict[str, int] = {
    "Strike_R": 6, "Strike_G": 6, "Strike_B": 6, "Strike_P": 6,
    "Bash": 8, "Anger": 6, "Clothesline": 12, "Headbutt": 9,
    "HeavyBlade": 14, "IronWave": 5, "PommelStrike": 9, "Rampage": 8,
    "SearingBlow": 12, "SwordBoomerang": 3, "Thunderclap": 4,
    "TwinStrike": 5, "WildStrike": 12, "Whirlwind": 5,
    # Silent
    "Bane": 7, "DaggerSpray": 4, "DaggerThrow": 9, "FlyingKnee": 8,
    "PoisonedStab": 6, "QuickSlash": 8, "RiddleWithHoles": 4,
    "Slice": 6, "SneakyStrike": 12, "Sucker_Punch": 7,
    # Defect
    "BallLightning": 7, "Barrage": 4, "BeamCell": 3, "ColdSnap": 6,
    "CompileDriver": 6, "GoForTheEyes": 3, "Rebound": 9,
    "Rip_And_Tear": 7, "Scrape": 9, "StreamLine": 15, "SteamBarrier": 6,
    # Watcher
    "CrushJoints": 8, "CutThroughFate": 9, "FlurryOfBlows": 4,
    "FlyingSleeves": 4, "JustLucky": 3, "SashWhip": 10,
}

_BLOCK_VALUE: dict[str, int] = {
    "Defend_R": 5, "Defend_G": 5, "Defend_B": 5, "Defend_P": 5,
    "Shrug_It_Off": 8, "TrueGrit": 7, "Warcry": 0,
    "Flex": 0, "Havoc": 0,
    "Bloodletting": 0, "SecondWind": 5,
    "Neutralize": 0, "Survivor": 8, "Escape_Plan": 8,
    "GhostlyArmor": 13, "Blur": 5, "Footwork": 0,
    "Backstab": 0,
    # Defect
    "Coolheaded": 6, "Glacier": 7, "Hologram": 3,
    "ReinforcedBody": 7, "Skim": 0, "Stack": 0,
    "StaticDischarge": 0, "Tempest": 0,
    # Watcher
    "Halt": 3, "Prostrate": 4, "Protect": 12, "Sanctity": 6,
    "Vigilance": 8,
}

_DEFAULT_ATTACK_DAMAGE = 4
_DEFAULT_BLOCK = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _alive_monsters(monsters: list[JsonDict]) -> list[JsonDict]:
    return [
        m for m in monsters
        if isinstance(m, dict)
        and not m.get("is_gone", False)
        and not m.get("half_dead", False)
        and not m.get("is_dead", False)
        and (m.get("current_hp", 1) or 0) > 0
    ]


def _monster_target_slot(monster_idx_in_alive: int) -> int:
    """Convert alive-monster list index to action-space target slot (1-based)."""
    return monster_idx_in_alive + 1


def _incoming_damage(monsters: list[JsonDict], player_powers: list[JsonDict]) -> int:
    """Estimate total damage arriving this turn from all monsters."""
    weak_active = any(
        str(p.get("id", "")).lower() == "weakened"
        for p in player_powers
        if isinstance(p, dict)
    )
    total = 0
    for m in monsters:
        if not isinstance(m, dict):
            continue
        if m.get("is_gone") or m.get("half_dead") or m.get("is_dead"):
            continue
        intent = str(m.get("intent", "")).upper()
        if "ATTACK" not in intent:
            continue
        base = int(m.get("move_adjusted_damage") or m.get("move_base_damage") or 0)
        hits = int(m.get("move_hits") or 1)
        if weak_active:
            base = int(base * 0.75)
        monster_block = int(m.get("block") or 0)
        total += max(0, base - monster_block) * hits
    return total


def _card_damage(card: JsonDict, target: JsonDict | None = None) -> int:
    cid = str(card.get("id", ""))
    return _ATTACK_DAMAGE.get(cid, _DEFAULT_ATTACK_DAMAGE)


def _card_block(card: JsonDict) -> int:
    cid = str(card.get("id", ""))
    return _BLOCK_VALUE.get(cid, _DEFAULT_BLOCK if card.get("type", "").upper() == "SKILL" else 0)


# ---------------------------------------------------------------------------
# Main heuristic
# ---------------------------------------------------------------------------

def get_heuristic_action(obs: JsonDict) -> int:
    """
    Return the integer action index of the best heuristic move.
    Falls back to end_turn_index if nothing is playable.
    """
    try:
        mask = get_legal_action_mask(obs)
    except ValueError:
        obs = dict(obs)
        obs["available_commands"] = ["end", "play", "state"]
        mask = get_legal_action_mask(obs)

    legal = set(int(a) for a in np.flatnonzero(mask))

    if not legal:
        return cfg.end_turn_index

    combat = obs.get("combat_state") or {}
    player = combat.get("player") or {}
    hand = combat.get("hand") or []
    all_monsters = combat.get("monsters") or []
    player_powers = player.get("powers") or []

    alive = _alive_monsters(all_monsters)
    if not alive:
        # Combat over — just end turn or proceed
        if cfg.end_turn_index in legal:
            return cfg.end_turn_index
        return min(legal)

    current_block = int(player.get("block") or 0)
    current_hp = int(player.get("current_hp") or player.get("hp") or 1)
    incoming = _incoming_damage(alive, player_powers)

    # Build playable card lists with decoded action indices
    attacks: list[tuple[int, int, int]] = []   # (action_idx, damage, target_slot)
    blocks: list[tuple[int, int]] = []          # (action_idx, block_value)

    max_hand = min(len(hand), cfg.max_hand)
    for hand_idx in range(max_hand):
        card = hand[hand_idx]
        if not isinstance(card, dict):
            continue
        ctype = str(card.get("type", "")).upper()
        has_target = bool(card.get("has_target", False))

        if ctype == "ATTACK":
            if has_target:
                # Target the lowest-HP alive monster
                target_monster = min(alive, key=lambda m: m.get("current_hp", 999))
                tidx = alive.index(target_monster)
                target_slot = _monster_target_slot(tidx)
                action_idx = cfg.play_card_index(hand_idx, target_slot)
                if action_idx in legal:
                    dmg = _card_damage(card, target_monster)
                    attacks.append((action_idx, dmg, target_slot))
            else:
                action_idx = cfg.play_card_index(hand_idx, cfg.NO_TARGET)
                if action_idx in legal:
                    dmg = _card_damage(card)
                    attacks.append((action_idx, dmg, cfg.NO_TARGET))

        elif ctype in ("SKILL", "POWER"):
            blk = _card_block(card)
            action_idx = cfg.play_card_index(hand_idx, cfg.NO_TARGET)
            if action_idx in legal and blk > 0:
                blocks.append((action_idx, blk))

    # -----------------------------------------------------------------------
    # RULE 0: Survive check
    # If incoming damage would kill us and we have block cards, block first.
    # -----------------------------------------------------------------------
    if incoming > 0 and (current_hp + current_block - incoming) <= 0:
        if blocks:
            blocks.sort(key=lambda x: x[1], reverse=True)
            return blocks[0][0]

    # -----------------------------------------------------------------------
    # RULE 1: Lethal check
    # If an attack kills a monster, play it.
    # -----------------------------------------------------------------------
    for action_idx, dmg, target_slot in attacks:
        if target_slot == cfg.NO_TARGET:
            continue
        tidx = target_slot - 1
        if tidx < len(alive):
            monster_block = int(alive[tidx].get("block") or 0)
            monster_hp = int(alive[tidx].get("current_hp") or 999)
            if (dmg - monster_block) >= monster_hp:
                return action_idx

    # -----------------------------------------------------------------------
    # RULE 2: Energy dump — highest damage attack on lowest HP monster
    # -----------------------------------------------------------------------
    if attacks:
        attacks.sort(key=lambda x: x[1], reverse=True)
        return attacks[0][0]

    # -----------------------------------------------------------------------
    # RULE 3: Leftover block — if monsters are attacking
    # -----------------------------------------------------------------------
    if incoming > current_block and blocks:
        blocks.sort(key=lambda x: x[1], reverse=True)
        return blocks[0][0]

    # -----------------------------------------------------------------------
    # RULE 4: End turn
    # -----------------------------------------------------------------------
    if cfg.end_turn_index in legal:
        return cfg.end_turn_index

    return min(legal)
