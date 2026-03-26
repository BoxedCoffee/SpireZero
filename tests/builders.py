from __future__ import annotations

from typing import Any


def make_card(
    *,
    id: str = "Strike_R",
    type: str = "ATTACK",
    cost: int = 1,
    has_target: bool = True,
    is_playable: bool | None = True,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": id,
        "type": type,
        "cost": cost,
        "has_target": has_target,
    }
    if is_playable is not None:
        d["is_playable"] = is_playable
    return d


def make_monster(
    *,
    id: str = "SpikeSlime_S",
    current_hp: int = 10,
    max_hp: int = 10,
    block: int = 0,
    is_gone: bool = False,
    half_dead: bool = False,
    is_dead: bool = False,
) -> dict[str, Any]:
    return {
        "id": id,
        "current_hp": current_hp,
        "max_hp": max_hp,
        "block": block,
        "is_gone": is_gone,
        "half_dead": half_dead,
        "is_dead": is_dead,
        "move_id": "ATTACK",
        "move_base_damage": 5,
        "move_adjusted_damage": 5,
        "move_hits": 1,
        "intent": "ATTACK",
        "name": "Monster",
        "powers": [],
    }


def make_power(*, id: str = "Strength", amount: int = 1) -> dict[str, Any]:
    return {"id": id, "amount": amount}


def make_relic(*, id: str = "Burning Blood", counter: int = -1) -> dict[str, Any]:
    return {"id": id, "counter": counter}


def make_potion(
    *,
    id: str = "FirePotion",
    can_use: bool = True,
    can_discard: bool = True,
    requires_target: bool = False,
) -> dict[str, Any]:
    return {
        "id": id,
        "can_use": can_use,
        "can_discard": can_discard,
        "requires_target": requires_target,
    }


def make_empty_potion_slot() -> dict[str, Any]:
    return {
        "id": "EmptyPotionSlot",
        "can_use": False,
        "can_discard": False,
        "requires_target": False,
    }


def make_combat_obs(
    *,
    hand: list[dict[str, Any]] | None = None,
    energy: int = 3,
    monsters: list[dict[str, Any]] | None = None,
    powers: list[dict[str, Any]] | None = None,
    potions: list[dict[str, Any]] | None = None,
    relics: list[dict[str, Any]] | None = None,
    cards_played_this_turn: int = 0,
    draw_pile: list[dict[str, Any]] | None = None,
    available_commands: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "screen_type": "NONE",
        "screen_state": {},
        "available_commands": available_commands or ["end", "play", "state"],
        "gold": 99,
        "current_hp": 70,
        "max_hp": 80,
        "keys": {"ruby": False, "emerald": False, "sapphire": False},
        "relics": relics or [],
        "potions": potions or [],
        "deck": [],
        "combat_state": {
            "turn": 1,
            "cards_played_this_turn": cards_played_this_turn,
            "player": {
                "energy": energy,
                "current_hp": 70,
                "max_hp": 80,
                "block": 0,
                "powers": powers or [],
            },
            "hand": hand or [],
            "draw_pile": draw_pile or [],
            "discard_pile": [],
            "exhaust_pile": [],
            "monsters": monsters or [make_monster()],
        },
    }
