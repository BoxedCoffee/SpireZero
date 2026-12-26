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

def _alive_monsters_with_slots(monsters: list[JsonDict]) -> list[tuple[int, JsonDict]]:
    """Return list of (target_slot_1_based, monster_dict) preserving original monster indices."""
    out: list[tuple[int, JsonDict]] = []
    for orig_idx, m in enumerate(monsters[: cfg.max_monsters]):
        if not isinstance(m, dict):
            continue
        if m.get("is_gone", False) or m.get("half_dead", False) or m.get("is_dead", False):
            continue
        hp = m.get("current_hp")
        if isinstance(hp, int) and hp <= 0:
            continue
        out.append((orig_idx + 1, m))
    return out


def _incoming_damage(monsters: list[JsonDict]) -> int:
    """Estimate total incoming damage this turn from all alive attacking monsters."""
    total = 0
    for m in monsters:
        if not isinstance(m, dict):
            continue
        if m.get("is_gone") or m.get("half_dead") or m.get("is_dead"):
            continue
        intent = str(m.get("intent", "")).upper()
        if "ATTACK" not in intent:
            continue
        adj = m.get("move_adjusted_damage")
        base = m.get("move_base_damage")
        dmg = int(adj) if isinstance(adj, int) and adj >= 0 else (int(base) if isinstance(base, int) and base >= 0 else 0)
        hits = int(m.get("move_hits") or 1)
        total += max(0, dmg) * max(1, hits)
    return total


def _card_damage(card: JsonDict, target: JsonDict | None = None) -> int:
    cid = str(card.get("id", ""))
    return _ATTACK_DAMAGE.get(cid, _DEFAULT_ATTACK_DAMAGE)


def _card_block(card: JsonDict) -> int:
    cid = str(card.get("id", ""))
    return _BLOCK_VALUE.get(cid, _DEFAULT_BLOCK if str(card.get("type", "")).upper() == "SKILL" else 0)


# ---------------------------------------------------------------------------
# Main heuristic
# ---------------------------------------------------------------------------

def get_heuristic_action(obs: JsonDict) -> int:
    """
    Return the integer action index of the best heuristic move.
    Always returns a legal action index when at least one legal action exists.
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

    alive_with_slots = _alive_monsters_with_slots(all_monsters)
    if not alive_with_slots:
        if cfg.end_turn_index in legal:
            return cfg.end_turn_index
        return min(legal)

    slot_to_monster = {slot: m for slot, m in alive_with_slots}
    alive_monsters = [m for _, m in alive_with_slots]

    current_block = int(player.get("block") or 0)
    hp_raw = player.get("current_hp") if player.get("current_hp") is not None else player.get("hp")
    current_hp = int(hp_raw) if hp_raw is not None else 1
    incoming = _incoming_damage(alive_monsters)

    # Target the lowest-HP alive monster using its true original slot in all_monsters
    target_slot_best, target_monster = min(
        alive_with_slots,
        key=lambda sm: int(sm[1].get("current_hp") if sm[1].get("current_hp") is not None else 999),
    )

    attacks: list[tuple[int, int, int]] = []   # (action_idx, damage, target_slot)
    blocks: list[tuple[int, int]] = []         # (action_idx, block_value)

    max_hand = min(len(hand), cfg.max_hand)
    for hand_idx in range(max_hand):
        card = hand[hand_idx]
        if not isinstance(card, dict):
            continue
        ctype = str(card.get("type", "")).upper()
        has_target = bool(card.get("has_target", False))

        if ctype == "ATTACK":
            if has_target:
                action_idx = cfg.play_card_index(hand_idx, target_slot_best)
                if action_idx in legal:
                    dmg = _card_damage(card, target_monster)
                    attacks.append((action_idx, dmg, target_slot_best))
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

    # RULE 0: Survive check
    if incoming > 0 and (current_hp + current_block - incoming) <= 0:
        if blocks:
            blocks.sort(key=lambda x: x[1], reverse=True)
            return blocks[0][0]

    # RULE 1: Lethal check
    for action_idx, dmg, target_slot in attacks:
        if target_slot == cfg.NO_TARGET:
            continue
        monster = slot_to_monster.get(target_slot)
        if monster is not None:
            monster_block = int(monster.get("block") or 0)
            monster_hp = int(monster.get("current_hp") if monster.get("current_hp") is not None else 999)
            if (dmg - monster_block) >= monster_hp:
                return action_idx

    # RULE 2: Energy dump — highest damage attack on lowest HP monster
    if attacks:
        attacks.sort(key=lambda x: x[1], reverse=True)
        return attacks[0][0]

    # RULE 3: Leftover block — if monsters are attacking
    if incoming > current_block and blocks:
        blocks.sort(key=lambda x: x[1], reverse=True)
        return blocks[0][0]

    # RULE 4: End turn
    if cfg.end_turn_index in legal:
        return cfg.end_turn_index

    return min(legal)
