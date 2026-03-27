from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class TransitionFixture:
    obs_v1: JsonDict
    legal_action_mask: list[int]
    action_index: int
    next_obs_hash: str
    category: str


_VOLATILE_KEYS: frozenset[str] = frozenset(
    {
        "uuid",
        "hovered_card",
        "hoveredCard",
        "hover",
        "animation",
        "timer",
        "timers",
        "hb",
        "hitbox",
        "just_clicked",
        "justClicked",
        "click",
        "clicked",
        "mouse",
        "seed_count_ai",
        "seed_count_card",
        "seed_count_card_random",
        "seed_count_event",
        "seed_count_merchant",
        "seed_count_misc",
        "seed_count_monster",
        "seed_count_monster_hp",
        "seed_count_neow",
        "seed_count_potion",
        "seed_count_relic",
        "seed_count_shuffle",
        "seed_count_treasure",
    }
)


def normalize_and_hash(obs_v1: JsonDict) -> str:
    normalized = filter_hash_obs_v1(obs_v1)
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def filter_hash_obs_v1(obs_v1: JsonDict) -> JsonDict:
    return _strip_volatile(filter_strict_obs_v1(obs_v1))


def filter_strict_obs_v1(obs_v1: JsonDict) -> JsonDict:
    if not isinstance(obs_v1, dict):
        return {}

    out: JsonDict = {}

    gold = obs_v1.get("gold")

    combat_in = obs_v1.get("combat_state")
    in_combat = isinstance(combat_in, dict)

    if in_combat:
        screen_type = obs_v1.get("screen_type")
        if isinstance(screen_type, str) and screen_type.upper() == "HAND_SELECT":
            out["screen_type"] = screen_type

    if not in_combat:
        screen_type = obs_v1.get("screen_type")
        if isinstance(screen_type, str):
            out["screen_type"] = screen_type

        st = str(screen_type or "").upper()

        screen_state_in = obs_v1.get("screen_state")
        screen_state_out: JsonDict = {}
        if isinstance(screen_state_in, dict):
            if st == "MAP":
                next_nodes = screen_state_in.get("next_nodes")
                if isinstance(next_nodes, list):
                    out_nodes: list[JsonDict] = []
                    for n in next_nodes:
                        if not isinstance(n, dict):
                            out_nodes.append({})
                            continue
                        x = n.get("x")
                        y = n.get("y")
                        if isinstance(x, int) and isinstance(y, int):
                            out_nodes.append({"x": x, "y": y})
                        else:
                            out_nodes.append({})
                    screen_state_out["next_nodes"] = out_nodes

            elif st == "EVENT":
                options = screen_state_in.get("options")
                if isinstance(options, list):
                    out_opts: list[JsonDict] = []
                    for opt in options:
                        if not isinstance(opt, dict):
                            continue
                        disabled = opt.get("disabled")
                        choice_index = opt.get("choice_index")
                        if not isinstance(disabled, bool) or not isinstance(choice_index, int):
                            continue
                        out_opts.append({"disabled": disabled, "choice_index": choice_index})
                    screen_state_out["options"] = out_opts

            elif st == "CARD_REWARD":
                cards = screen_state_in.get("cards")
                if isinstance(cards, list):
                    screen_state_out["cards"] = [{} for _ in range(len(cards))]
                skip_available = screen_state_in.get("skip_available")
                if isinstance(skip_available, bool):
                    screen_state_out["skip_available"] = skip_available
                bowl_available = screen_state_in.get("bowl_available")
                if isinstance(bowl_available, bool):
                    screen_state_out["bowl_available"] = bowl_available

            elif st == "BOSS_REWARD":
                relics_ss = screen_state_in.get("relics")
                if isinstance(relics_ss, list):
                    screen_state_out["relics"] = [{} for _ in range(len(relics_ss))]

            elif st in {"SHOP_SCREEN", "SHOP_ROOM"}:
                gold_for_shop = gold if isinstance(gold, int) else 0

                potions_inv = obs_v1.get("potions")
                has_empty_potion_slot = False
                if isinstance(potions_inv, list):
                    for p in potions_inv:
                        if not isinstance(p, dict):
                            continue
                        if (p.get("can_use") is False) and (p.get("can_discard") is False):
                            has_empty_potion_slot = True
                            break

                cards = screen_state_in.get("cards")
                if isinstance(cards, list):
                    shop_cards: list[JsonDict] = []
                    for it in cards:
                        if not isinstance(it, dict):
                            continue
                        price = it.get("price")
                        if not isinstance(price, int):
                            continue
                        shop_cards.append({"can_buy": price <= gold_for_shop})
                    screen_state_out["cards"] = shop_cards

                relics_ss = screen_state_in.get("relics")
                if isinstance(relics_ss, list):
                    shop_relics: list[JsonDict] = []
                    for it in relics_ss:
                        if not isinstance(it, dict):
                            continue
                        price = it.get("price")
                        if not isinstance(price, int):
                            continue
                        shop_relics.append({"can_buy": price <= gold_for_shop})
                    screen_state_out["relics"] = shop_relics

                potions_ss = screen_state_in.get("potions")
                if isinstance(potions_ss, list):
                    shop_potions: list[JsonDict] = []
                    for it in potions_ss:
                        if not isinstance(it, dict):
                            continue
                        price = it.get("price")
                        if not isinstance(price, int):
                            continue
                        shop_potions.append({"can_buy": has_empty_potion_slot and price <= gold_for_shop})
                    screen_state_out["potions"] = shop_potions

                purge_available = screen_state_in.get("purge_available")
                purge_cost = screen_state_in.get("purge_cost")
                if isinstance(purge_available, bool) and isinstance(purge_cost, int):
                    screen_state_out["can_purge"] = purge_available and purge_cost <= gold_for_shop

            elif st == "REST":
                rest_options = screen_state_in.get("rest_options")
                if isinstance(rest_options, list):
                    screen_state_out["rest_options"] = [str(x) for x in rest_options if isinstance(x, str)]

            elif st == "COMBAT_REWARD":
                rewards = screen_state_in.get("rewards")
                if isinstance(rewards, list):
                    out_rewards: list[JsonDict] = []
                    for r in rewards:
                        if not isinstance(r, dict):
                            continue
                        rt = r.get("reward_type")
                        if not isinstance(rt, str):
                            continue
                        out_rewards.append({"reward_type": rt})
                    screen_state_out["rewards"] = out_rewards

            elif st == "GRID":
                cards = screen_state_in.get("cards")
                if isinstance(cards, list):
                    screen_state_out["cards"] = [{} for _ in range(len(cards))]
                selected_cards = screen_state_in.get("selected_cards")
                if isinstance(selected_cards, list):
                    screen_state_out["selected_cards"] = [{} for _ in range(len(selected_cards))]
                for k in ("num_cards", "any_number", "confirm_up"):
                    v = screen_state_in.get(k)
                    if isinstance(v, (int, bool)):
                        screen_state_out[k] = v

        out["screen_state"] = screen_state_out

    if isinstance(gold, int):
        out["gold"] = gold

    for k in (
        "seed_count_neow",
        "seed_count_misc",
        "seed_count_card",
        "seed_count_card_random",
        "seed_count_shuffle",
        "seed_count_monster",
        "seed_count_monster_hp",
        "seed_count_ai",
        "seed_count_potion",
        "seed_count_event",
        "seed_count_relic",
        "seed_count_treasure",
        "seed_count_merchant",
    ):
        v = obs_v1.get(k)
        if isinstance(v, int):
            out[k] = v

    available_commands = obs_v1.get("available_commands")
    if isinstance(available_commands, list):
        keep_cmds = {"skip", "proceed", "confirm", "return", "leave", "cancel"}
        cmds: set[str] = set()
        for x in available_commands:
            if not isinstance(x, str):
                continue
            tok = x.strip().lower()
            if tok in keep_cmds:
                cmds.add(tok)
        out["available_commands"] = sorted(cmds)

    keys = obs_v1.get("keys")
    if isinstance(keys, dict):
        ruby = keys.get("ruby")
        if isinstance(ruby, bool):
            out["keys"] = {"ruby": ruby}

    relics = obs_v1.get("relics")
    if isinstance(relics, list):
        out_relics: list[JsonDict] = []
        for r in relics:
            if not isinstance(r, dict):
                continue
            rid = r.get("id")
            if not isinstance(rid, str):
                continue
            out_relics.append({"id": rid})
        out_relics.sort(key=lambda x: str(x.get("id", "")).lower())
        out["relics"] = out_relics

    potions = obs_v1.get("potions")
    if isinstance(potions, list):
        filtered_potions: list[JsonDict] = []
        for i in range(5):
            p = potions[i] if i < len(potions) else {}
            if not isinstance(p, dict):
                p = {}
            can_use = p.get("can_use")
            can_discard = p.get("can_discard")
            can_use_out = bool(can_use) if isinstance(can_use, bool) else False
            if not in_combat:
                can_use_out = False
            filtered_potions.append(
                {
                    "can_use": can_use_out,
                    "can_discard": bool(can_discard) if isinstance(can_discard, bool) else False,
                }
            )
        out["potions"] = filtered_potions

    if in_combat and isinstance(combat_in, dict):
        combat_out: JsonDict = {}

        turn = combat_in.get("turn")
        if isinstance(turn, int):
            combat_out["turn"] = turn

        cards_played = combat_in.get("cards_played_this_turn")
        if isinstance(cards_played, int):
            combat_out["cards_played_this_turn"] = cards_played

        player_in = combat_in.get("player")
        if isinstance(player_in, dict):
            player_out: JsonDict = {}
            energy = player_in.get("energy")
            if isinstance(energy, int):
                player_out["energy"] = energy
            powers = player_in.get("powers")
            if isinstance(powers, list):
                out_powers: list[JsonDict] = []
                for p in powers:
                    if not isinstance(p, dict):
                        continue
                    pid = p.get("id")
                    if not isinstance(pid, str):
                        continue
                    pd: JsonDict = {"id": pid}
                    amount = p.get("amount")
                    if isinstance(amount, int):
                        pd["amount"] = amount
                    out_powers.append(pd)
                out_powers.sort(
                    key=lambda p: (
                        str(p.get("id", "")),
                        p.get("amount") if isinstance(p.get("amount"), int) else 0,
                    )
                )
                player_out["powers"] = out_powers
            combat_out["player"] = player_out

        def filter_cards(cards_any: Any) -> list[JsonDict]:
            if not isinstance(cards_any, list):
                return []
            filtered_cards: list[JsonDict] = []
            for c in cards_any:
                if not isinstance(c, dict):
                    continue
                cid = c.get("id")
                ctype = c.get("type")
                cost = c.get("cost")
                has_target = c.get("has_target")
                if not isinstance(cid, str) or not isinstance(ctype, str) or not isinstance(cost, int):
                    continue
                if not isinstance(has_target, bool):
                    continue
                cd: JsonDict = {"id": cid, "type": ctype, "cost": cost, "has_target": has_target}
                filtered_cards.append(cd)
            return filtered_cards

        combat_out["hand"] = filter_cards(combat_in.get("hand"))

        for pile in ("draw_pile", "discard_pile", "exhaust_pile"):
            cards_any = combat_in.get(pile)
            combat_out[f"{pile}_len"] = len(cards_any) if isinstance(cards_any, list) else 0

        monsters_in = combat_in.get("monsters")
        if isinstance(monsters_in, list):
            out_monsters: list[JsonDict] = []
            for m in monsters_in:
                if not isinstance(m, dict):
                    continue
                is_gone = m.get("is_gone")
                half_dead = m.get("half_dead")
                if not isinstance(is_gone, bool) or not isinstance(half_dead, bool):
                    continue
                md: JsonDict = {"is_gone": is_gone, "half_dead": half_dead}
                current_hp = m.get("current_hp")
                if isinstance(current_hp, int):
                    md["current_hp"] = current_hp
                out_monsters.append(md)
            combat_out["monsters"] = out_monsters

        out["combat_state"] = combat_out

    return out


def filter_actionable_obs_v1(obs_v1: JsonDict) -> JsonDict:
    if not isinstance(obs_v1, dict):
        return {}

    out: JsonDict = {}

    screen_type = obs_v1.get("screen_type")

    combat_in = obs_v1.get("combat_state")
    in_combat = isinstance(combat_in, dict)

    if isinstance(screen_type, str) and (not in_combat):
        out["screen_type"] = screen_type

        st = str(screen_type or "").upper()

        choice_list = obs_v1.get("choice_list")
        if isinstance(choice_list, list) and st not in {
            "MAP",
            "EVENT",
            "CARD_REWARD",
            "BOSS_REWARD",
            "SHOP_SCREEN",
            "REST",
            "COMBAT_REWARD",
            "GRID",
            "NONE",
            "COMBAT",
        }:
            out["choice_list"] = [str(x) for x in choice_list if isinstance(x, str)]

    if st == "BOSS_REWARD":
        available_commands = obs_v1.get("available_commands")
        if isinstance(available_commands, list):
            out["available_commands"] = [str(x) for x in available_commands if isinstance(x, str)]

    if st == "COMBAT_REWARD":
        choice_list = obs_v1.get("choice_list")
        if isinstance(choice_list, list):
            out["choice_list"] = [str(x) for x in choice_list if isinstance(x, str)]

    keys = obs_v1.get("keys")
    if isinstance(keys, dict):
        ruby = keys.get("ruby")
        if isinstance(ruby, bool):
            out["keys"] = {"ruby": ruby}

    gold = obs_v1.get("gold")
    if isinstance(gold, int):
        out["gold"] = gold

    relics = obs_v1.get("relics")
    if isinstance(relics, list):
        keep = {"sozu", "medical kit", "blue candle"}
        out_relics: list[JsonDict] = []
        for r in relics:
            if not isinstance(r, dict):
                continue
            rid = r.get("id")
            if rid is None:
                continue
            rid_s = str(rid)
            if rid_s.strip().lower() not in keep:
                continue
            out_relics.append({"id": rid_s})
        out["relics"] = out_relics

    potions = obs_v1.get("potions")
    if isinstance(potions, list):
        filtered_potions: list[JsonDict] = []
        for i in range(5):
            p = potions[i] if i < len(potions) else {}
            if not isinstance(p, dict):
                p = {}
            can_use = p.get("can_use")
            can_discard = p.get("can_discard")
            requires_target = p.get("requires_target")
            filtered_potions.append(
                {
                    "can_use": bool(can_use) if isinstance(can_use, bool) else False,
                    "can_discard": bool(can_discard) if isinstance(can_discard, bool) else False,
                    "requires_target": bool(requires_target) if isinstance(requires_target, bool) else False,
                }
            )
        out["potions"] = filtered_potions

    screen_state_in = obs_v1.get("screen_state")
    screen_state_out: JsonDict = {}
    if (not in_combat) and isinstance(screen_state_in, dict):
        if st == "MAP":
            next_nodes = screen_state_in.get("next_nodes")
            if isinstance(next_nodes, list):
                screen_state_out["next_nodes"] = [{} for _ in range(len(next_nodes))]

        elif st == "EVENT":
            options = screen_state_in.get("options")
            if isinstance(options, list):
                out_opts: list[JsonDict] = []
                for opt in options:
                    if not isinstance(opt, dict):
                        continue
                    disabled = opt.get("disabled")
                    choice_index = opt.get("choice_index")
                    if not isinstance(disabled, bool) or not isinstance(choice_index, int):
                        continue
                    out_opts.append({"disabled": disabled, "choice_index": choice_index})
                screen_state_out["options"] = out_opts

        elif st == "CARD_REWARD":
            cards = screen_state_in.get("cards")
            if isinstance(cards, list):
                screen_state_out["cards"] = [{} for _ in range(len(cards))]
            skip_available = screen_state_in.get("skip_available")
            if isinstance(skip_available, bool):
                screen_state_out["skip_available"] = skip_available
            bowl_available = screen_state_in.get("bowl_available")
            if isinstance(bowl_available, bool):
                screen_state_out["bowl_available"] = bowl_available

        elif st == "BOSS_REWARD":
            relics_ss = screen_state_in.get("relics")
            if isinstance(relics_ss, list):
                screen_state_out["relics"] = [{} for _ in range(len(relics_ss))]

        elif st in {"SHOP_SCREEN", "SHOP_ROOM"}:
            for section in ("cards", "relics", "potions"):
                items = screen_state_in.get(section)
                if not isinstance(items, list):
                    continue
                out_items: list[JsonDict] = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    price = it.get("price")
                    if not isinstance(price, int):
                        continue
                    out_items.append({"price": price})
                screen_state_out[section] = out_items

            purge_available = screen_state_in.get("purge_available")
            if isinstance(purge_available, bool):
                screen_state_out["purge_available"] = purge_available
            purge_cost = screen_state_in.get("purge_cost")
            if isinstance(purge_cost, int):
                screen_state_out["purge_cost"] = purge_cost

        elif st == "REST":
            rest_options = screen_state_in.get("rest_options")
            if isinstance(rest_options, list):
                screen_state_out["rest_options"] = [str(x) for x in rest_options if isinstance(x, str)]

        elif st == "COMBAT_REWARD":
            rewards = screen_state_in.get("rewards")
            if isinstance(rewards, list):
                out_rewards: list[JsonDict] = []
                for r in rewards:
                    if not isinstance(r, dict):
                        continue
                    rt = r.get("reward_type")
                    if not isinstance(rt, str):
                        continue
                    out_rewards.append({"reward_type": rt})
                screen_state_out["rewards"] = out_rewards

        elif st == "GRID":
            cards = screen_state_in.get("cards")
            if isinstance(cards, list):
                screen_state_out["cards"] = [
                    {"uuid": str(c.get("uuid"))}
                    for c in cards
                    if isinstance(c, dict) and c.get("uuid") is not None
                ]
            selected_cards = screen_state_in.get("selected_cards")
            if isinstance(selected_cards, list):
                screen_state_out["selected_cards"] = [
                    {"uuid": str(c.get("uuid"))}
                    for c in selected_cards
                    if isinstance(c, dict) and c.get("uuid") is not None
                ]
            for k in ("num_cards", "any_number", "confirm_up"):
                v = screen_state_in.get(k)
                if isinstance(v, (int, bool)):
                    screen_state_out[k] = v

    if not in_combat:
        out["screen_state"] = screen_state_out

    if in_combat and isinstance(combat_in, dict):
        combat_out: JsonDict = {}

        turn = combat_in.get("turn")
        if isinstance(turn, int):
            combat_out["turn"] = turn

        cards_played = combat_in.get("cards_played_this_turn")
        if isinstance(cards_played, int):
            combat_out["cards_played_this_turn"] = cards_played

        player_in = combat_in.get("player")
        if isinstance(player_in, dict):
            player_out: JsonDict = {}
            energy = player_in.get("energy")
            if isinstance(energy, int):
                player_out["energy"] = energy
            powers = player_in.get("powers")
            if isinstance(powers, list):
                player_out["powers"] = [
                    {"id": str(p.get("id"))}
                    for p in powers
                    if isinstance(p, dict) and p.get("id") is not None
                ]
            combat_out["player"] = player_out

        def filter_cards(cards_any: Any) -> list[JsonDict]:
            if not isinstance(cards_any, list):
                return []
            out_cards: list[JsonDict] = []
            for c in cards_any:
                if not isinstance(c, dict):
                    continue
                cid = c.get("id")
                ctype = c.get("type")
                cost = c.get("cost")
                has_target = c.get("has_target")
                if not isinstance(cid, str) or not isinstance(ctype, str) or not isinstance(cost, int):
                    continue
                if not isinstance(has_target, bool):
                    continue
                cd: JsonDict = {"id": cid, "type": ctype, "cost": cost, "has_target": has_target}
                out_cards.append(cd)
            return out_cards

        for pile in ("hand", "draw_pile", "discard_pile", "exhaust_pile"):
            combat_out[pile] = filter_cards(combat_in.get(pile))

        monsters_in = combat_in.get("monsters")
        if isinstance(monsters_in, list):
            out_monsters: list[JsonDict] = []
            for m in monsters_in:
                if not isinstance(m, dict):
                    continue
                is_gone = m.get("is_gone")
                half_dead = m.get("half_dead")
                if not isinstance(is_gone, bool) or not isinstance(half_dead, bool):
                    continue
                md: JsonDict = {"is_gone": is_gone, "half_dead": half_dead}
                chp = m.get("current_hp")
                if isinstance(chp, int):
                    md["current_hp"] = chp
                out_monsters.append(md)
            combat_out["monsters"] = out_monsters

        out["combat_state"] = combat_out

    return out


def _strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _VOLATILE_KEYS:
                continue
            out[k] = _strip_volatile(v)
        return out
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def _derive_category(screen_type: str, obs_v1: JsonDict) -> str:
    if isinstance(obs_v1.get("combat_state"), dict):
        return "COMBAT"

    st = (screen_type or "").upper()

    if st in {"SHOP_SCREEN", "SHOP_ROOM"}:
        return "SHOP"
    if st == "MAP":
        return "MAP"
    if st == "EVENT":
        return "EVENT"
    if st == "REST":
        return "REST"
    if st == "CARD_REWARD":
        return "CARD_REWARD"
    if st == "COMBAT_REWARD":
        return "COMBAT_REWARD"
    if st == "BOSS_REWARD":
        return "BOSS_REWARD"
    if st == "GRID":
        return "GRID"
    if st == "HAND_SELECT":
        return "HAND_SELECT"

    return "OTHER"


def _is_bad_terminal_reason(terminal_reason: Any) -> bool:
    if terminal_reason is None:
        return False
    if isinstance(terminal_reason, bool):
        return terminal_reason
    if not isinstance(terminal_reason, str):
        return False
    lowered = terminal_reason.strip().lower()
    return any(tok in lowered for tok in ("crash", "desync", "exception", "invalid command", "timeout"))


def _mask_to_list(mask: Any) -> list[int]:
    if isinstance(mask, np.ndarray):
        return mask.astype(np.int8, copy=False).tolist()
    if isinstance(mask, list):
        if not mask:
            return []
        if isinstance(mask[0], bool):
            return [1 if v else 0 for v in mask]
        if isinstance(mask[0], int):
            return [int(v) for v in mask]
    raise TypeError("Unsupported legal_action_mask type")


class FixtureExtractor:
    def __init__(self, *, drop_bad_terminal: bool = True) -> None:
        self._drop_bad_terminal = drop_bad_terminal

    def iter_fixtures(self, path: str | Path) -> Iterator[TransitionFixture]:
        p = Path(path)
        with p.open("rb") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue

                terminal_reason = rec.get("terminal_reason")
                if self._drop_bad_terminal and _is_bad_terminal_reason(terminal_reason):
                    continue

                obs_v1 = rec.get("obs_v1")
                next_obs_v1 = rec.get("next_obs_v1")
                if not isinstance(obs_v1, dict) or not isinstance(next_obs_v1, dict):
                    continue

                legal_action_mask = rec.get("legal_action_mask")
                if legal_action_mask is None:
                    legal_action_mask = rec.get("mask")

                try:
                    mask_list = _mask_to_list(legal_action_mask)
                except TypeError:
                    continue

                action_index = rec.get("action_index")
                if action_index is None:
                    action_index = rec.get("action_v1")
                if not isinstance(action_index, int):
                    continue

                screen_type = rec.get("screen_type")
                if not isinstance(screen_type, str):
                    screen_type = str(obs_v1.get("screen_type", ""))

                category = _derive_category(screen_type, obs_v1)
                next_obs_hash = normalize_and_hash(next_obs_v1)

                yield TransitionFixture(
                    obs_v1=_strip_volatile(obs_v1),
                    legal_action_mask=mask_list,
                    action_index=action_index,
                    next_obs_hash=next_obs_hash,
                    category=category,
                )

    def extract(self, path: str | Path, *, limit: int | None = None) -> list[TransitionFixture]:
        out: list[TransitionFixture] = []
        for fx in self.iter_fixtures(path):
            out.append(fx)
            if limit is not None and len(out) >= limit:
                break
        return out

    def save_json_gz(self, fixtures: Iterable[TransitionFixture], path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for fx in fixtures:
                f.write(json.dumps(asdict(fx), sort_keys=True, separators=(",", ":"), ensure_ascii=False))
                f.write("\n")
