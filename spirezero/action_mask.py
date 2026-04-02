from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

try:
    import numpy as np
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "`spirezero.action_mask` requires NumPy. Install with `pip install numpy`."
    ) from e


@dataclass(frozen=True, slots=True)
class ActionSpaceConfig:
    """Defines a flat action index space for a hierarchical `action_v1`.

    This config is intentionally explicit and deterministic:
    - Every action type has a fixed segment.
    - Variable-length choices (hand size, number of monsters, etc.) are mapped
      into fixed maxima; anything out-of-range is always masked out.

    All indices returned by this config must be stable across runs.
    """

    max_hand: int = 20
    max_monsters: int = 6
    max_potions: int = 5

    max_map_nodes: int = 10
    max_event_options: int = 10
    max_card_reward: int = 5
    max_boss_relics: int = 3

    max_shop_cards: int = 20
    max_shop_relics: int = 20
    max_shop_potions: int = 10

    max_combat_rewards: int = 20

    max_grid_cards: int = 30

    max_generic_choices: int = 30

    NO_TARGET: int = 0

    play_card_offset: int = 0
    use_potion_offset: int = 0
    end_turn_index: int = 0

    map_offset: int = 0
    event_offset: int = 0

    card_reward_offset: int = 0
    card_reward_skip_index: int = 0
    card_reward_bowl_index: int = 0

    boss_relic_offset: int = 0
    boss_relic_skip_index: int = 0

    shop_buy_card_offset: int = 0
    shop_buy_relic_offset: int = 0
    shop_buy_potion_offset: int = 0
    shop_purge_index: int = 0

    campfire_offset: int = 0

    combat_reward_offset: int = 0
    combat_reward_proceed_index: int = 0

    grid_select_offset: int = 0
    grid_confirm_index: int = 0

    generic_choose_offset: int = 0

    generic_proceed_index: int = 0
    generic_cancel_index: int = 0

    size: int = 0

    @property
    def num_targets(self) -> int:
        return self.max_monsters + 1

    def __post_init__(self) -> None:
        play_card_size = self.max_hand * self.num_targets
        use_potion_size = self.max_potions * self.num_targets

        map_size = self.max_map_nodes
        event_size = self.max_event_options
        card_reward_size = self.max_card_reward + 2
        boss_relic_size = self.max_boss_relics + 1

        shop_buy_card_size = self.max_shop_cards
        shop_buy_relic_size = self.max_shop_relics
        shop_buy_potion_size = self.max_shop_potions
        shop_purge_size = 1

        campfire_size = 6

        combat_reward_size = self.max_combat_rewards + 1

        grid_size = self.max_grid_cards + 1

        generic_choose_size = self.max_generic_choices
        generic_buttons_size = 2

        offset = 0

        object.__setattr__(self, "play_card_offset", offset)
        offset += play_card_size

        object.__setattr__(self, "use_potion_offset", offset)
        offset += use_potion_size

        object.__setattr__(self, "end_turn_index", offset)
        offset += 1

        object.__setattr__(self, "map_offset", offset)
        offset += map_size

        object.__setattr__(self, "event_offset", offset)
        offset += event_size

        object.__setattr__(self, "card_reward_offset", offset)
        object.__setattr__(self, "card_reward_skip_index", offset + self.max_card_reward)
        object.__setattr__(self, "card_reward_bowl_index", offset + self.max_card_reward + 1)
        offset += card_reward_size

        object.__setattr__(self, "boss_relic_offset", offset)
        object.__setattr__(self, "boss_relic_skip_index", offset + self.max_boss_relics)
        offset += boss_relic_size

        object.__setattr__(self, "shop_buy_card_offset", offset)
        offset += shop_buy_card_size

        object.__setattr__(self, "shop_buy_relic_offset", offset)
        offset += shop_buy_relic_size

        object.__setattr__(self, "shop_buy_potion_offset", offset)
        offset += shop_buy_potion_size

        object.__setattr__(self, "shop_purge_index", offset)
        offset += shop_purge_size

        object.__setattr__(self, "campfire_offset", offset)
        offset += campfire_size

        object.__setattr__(self, "combat_reward_offset", offset)
        object.__setattr__(self, "combat_reward_proceed_index", offset + self.max_combat_rewards)
        offset += combat_reward_size

        object.__setattr__(self, "grid_select_offset", offset)
        object.__setattr__(self, "grid_confirm_index", offset + self.max_grid_cards)
        offset += grid_size

        object.__setattr__(self, "generic_choose_offset", offset)
        offset += generic_choose_size

        object.__setattr__(self, "generic_proceed_index", offset)
        object.__setattr__(self, "generic_cancel_index", offset + 1)
        offset += generic_buttons_size

        object.__setattr__(self, "size", offset)

    def play_card_index(self, hand_idx: int, target_idx: int) -> int:
        return self.play_card_offset + hand_idx * self.num_targets + target_idx

    def use_potion_index(self, potion_idx: int, target_idx: int) -> int:
        return self.use_potion_offset + potion_idx * self.num_targets + target_idx

    def map_index(self, node_choice_idx: int) -> int:
        return self.map_offset + node_choice_idx

    def event_index(self, option_idx: int) -> int:
        return self.event_offset + option_idx

    def card_reward_card_index(self, reward_card_idx: int) -> int:
        return self.card_reward_offset + reward_card_idx

    def boss_relic_index(self, relic_choice_idx: int) -> int:
        return self.boss_relic_offset + relic_choice_idx

    def boss_relic_skip(self) -> int:
        return self.boss_relic_skip_index

    def shop_buy_card_index(self, shop_card_idx: int) -> int:
        return self.shop_buy_card_offset + shop_card_idx

    def shop_buy_relic_index(self, shop_relic_idx: int) -> int:
        return self.shop_buy_relic_offset + shop_relic_idx

    def shop_buy_potion_index(self, shop_potion_idx: int) -> int:
        return self.shop_buy_potion_offset + shop_potion_idx

    def campfire_rest_index(self) -> int:
        return self.campfire_offset + 0

    def campfire_smith_index(self) -> int:
        return self.campfire_offset + 1

    def campfire_recall_index(self) -> int:
        return self.campfire_offset + 2

    def campfire_dig_index(self) -> int:
        return self.campfire_offset + 3

    def campfire_lift_index(self) -> int:
        return self.campfire_offset + 4

    def campfire_toke_index(self) -> int:
        return self.campfire_offset + 5

    def combat_reward_index(self, reward_idx: int) -> int:
        return self.combat_reward_offset + reward_idx

    def grid_select_index(self, grid_card_idx: int) -> int:
        return self.grid_select_offset + grid_card_idx

    def generic_choose_index(self, choice_idx: int) -> int:
        return self.generic_choose_offset + choice_idx

    def generic_proceed(self) -> int:
        return self.generic_proceed_index

    def generic_cancel(self) -> int:
        return self.generic_cancel_index


DEFAULT_ACTION_SPACE_CONFIG = ActionSpaceConfig()


def get_legal_action_mask(obs_v1: dict[str, Any]) -> np.ndarray:
    """Return a boolean mask of strictly legal `action_v1` actions.

    Fail-safe policy:
    - Anything unknown or out-of-range is illegal (False).
    - We never flip an engine-provided `is_playable=False` into True.

    `obs_v1` is expected to be derived from CommunicationMod's `game_state` JSON.
    This function is compatible with raw dicts (preferred for speed).
    """

    if "available_commands" not in obs_v1:
        raise ValueError(
            "obs_v1 missing 'available_commands'. Inject via CommModController.prepare_obs_v1() "
            "or set it explicitly."
        )

    cfg = DEFAULT_ACTION_SPACE_CONFIG
    mask = np.zeros(cfg.size, dtype=np.bool_)

    available_commands = obs_v1.get("available_commands")
    available_commands_set = (
        {str(c).strip().lower() for c in available_commands}
        if isinstance(available_commands, list)
        else set()
    )

    screen_type = str(obs_v1.get("screen_type", "NONE")).upper()
    screen_state = obs_v1.get("screen_state") or {}

    if screen_type == "HAND_SELECT" and isinstance(screen_state, dict):
        hand = screen_state.get("hand")
        n = len(hand) if isinstance(hand, list) else 0
        card_select_task = str(screen_state.get("card_select_task", "")).upper()
        max_choices = cfg.max_generic_choices
        selected_set: set[int] = set()
        selected_indices = screen_state.get("selected_indices")
        if isinstance(selected_indices, list):
            for x in selected_indices:
                if isinstance(x, int):
                    selected_set.add(int(x))
        if card_select_task in {"EXHAUST_MANY", "GAMBLE"}:
            max_choices = min(max_choices, 10)
        for i in range(min(n, max_choices)):
            if card_select_task in {"EXHAUST_MANY", "GAMBLE"} and i in selected_set:
                continue
            mask[cfg.generic_choose_offset + i] = True
        if available_commands_set.intersection({"proceed", "confirm"}):
            mask[cfg.generic_proceed()] = True
        if screen_state.get("can_pick_zero") is True:
            mask[cfg.generic_cancel_index] = True
        if available_commands_set.intersection({"skip", "leave", "return", "cancel"}):
            mask[cfg.generic_cancel()] = True
        return mask

    relic_ids = _collect_ids(obs_v1.get("relics"), key="id")
    power_ids = _collect_ids(_get_in(obs_v1, ("combat_state", "player", "powers")), key="id")

    in_combat = (
        isinstance(obs_v1.get("combat_state"), dict)
        and (not bool(obs_v1.get("is_screen_up", False)))
        and screen_type == "NONE"
    )

    if in_combat:
        if (
            available_commands_set.intersection({"wait", "click"})
            and ("play" not in available_commands_set)
            and ("end" not in available_commands_set)
        ):
            mask[cfg.end_turn_index] = True
            return mask
        _mask_combat(mask, cfg, obs_v1, relic_ids, power_ids)
        return mask

    if screen_type == "MAP":
        _mask_map(mask, cfg, screen_state)
        return mask

    if screen_type == "EVENT":
        _mask_event(mask, cfg, screen_state)
        return mask

    if screen_type == "CARD_REWARD":
        _mask_card_reward(mask, cfg, screen_state)
        return mask

    if screen_type == "BOSS_REWARD":
        _mask_boss_reward(mask, cfg, screen_state, available_commands_set)
        return mask

    if screen_type == "SHOP_SCREEN":
        _mask_shop(mask, cfg, obs_v1, screen_state)
        return mask

    if screen_type == "REST":
        _mask_rest(mask, cfg, obs_v1, screen_state, available_commands_set)
        return mask

    if screen_type == "COMBAT_REWARD":
        _mask_combat_reward(mask, cfg, obs_v1, screen_state, relic_ids, available_commands_set)
        return mask

    if screen_type == "GRID":
        _mask_grid(mask, cfg, screen_state, available_commands_set)
        return mask

    choice_list = obs_v1.get("choice_list")
    if isinstance(choice_list, list):
        _mask_generic_choose(mask, cfg, choice_list)

    if available_commands_set.intersection({"proceed", "confirm"}):
        mask[cfg.generic_proceed()] = True

    if available_commands_set.intersection({"skip", "leave", "return", "cancel"}):
        mask[cfg.generic_cancel()] = True

    return mask


def _mask_combat(
    mask: np.ndarray,
    cfg: ActionSpaceConfig,
    obs: dict[str, Any],
    relic_ids: set[str],
    power_ids: set[str],
) -> None:
    combat = obs.get("combat_state") or {}

    monsters = combat.get("monsters") or []
    alive_target_indices = _alive_target_indices(monsters, cfg.max_monsters)

    player = (combat.get("player") or {})
    player_energy = int(player.get("energy", 0) or 0)

    hand = combat.get("hand") or []
    normality_active = _has_id(power_ids, "Normality") or any(
        isinstance(c, dict) and str(c.get("id", "")) == "Normality" for c in hand
    )
    cards_played_this_turn = combat.get("cards_played_this_turn")
    if normality_active:
        if isinstance(cards_played_this_turn, int):
            normality_limit_reached = cards_played_this_turn >= 3
        else:
            normality_limit_reached = True
    else:
        normality_limit_reached = False

    entangled_active = _has_id(power_ids, "Entangled")
    medical_kit_active = _has_id(relic_ids, "Medical Kit")
    blue_candle_active = _has_id(relic_ids, "Blue Candle")

    draw_pile = combat.get("draw_pile") or []

    if not normality_limit_reached:
        max_hand = min(len(hand), cfg.max_hand)
        for hand_idx in range(max_hand):
            card = hand[hand_idx] or {}

            can_play = _card_can_play(
                card=card,
                hand=hand,
                player_energy=player_energy,
                entangled_active=entangled_active,
                medical_kit_active=medical_kit_active,
                blue_candle_active=blue_candle_active,
                draw_pile_size=len(draw_pile),
            )
            if not can_play:
                continue

            requires_target = bool(card.get("has_target", False))

            if requires_target:
                if not alive_target_indices:
                    continue
                for target_idx in alive_target_indices:
                    mask[cfg.play_card_index(hand_idx, target_idx)] = True
            else:
                mask[cfg.play_card_index(hand_idx, cfg.NO_TARGET)] = True

    potions = obs.get("potions") or []
    max_potions = min(len(potions), cfg.max_potions)

    for pot_idx in range(max_potions):
        potion = potions[pot_idx] or {}

        if not bool(potion.get("can_use", False)):
            continue

        requires_target = bool(potion.get("requires_target", False))
        if requires_target:
            if not alive_target_indices:
                continue
            for target_idx in alive_target_indices:
                mask[cfg.use_potion_index(pot_idx, target_idx)] = True
        else:
            mask[cfg.use_potion_index(pot_idx, cfg.NO_TARGET)] = True

    mask[cfg.end_turn_index] = True


def _mask_map(mask: np.ndarray, cfg: ActionSpaceConfig, screen_state: dict[str, Any]) -> None:
    if bool(screen_state.get("boss_available", False)):
        mask[cfg.map_index(0)] = True
        return
    next_nodes = screen_state.get("next_nodes") or []
    max_nodes = min(len(next_nodes), cfg.max_map_nodes)
    for i in range(max_nodes):
        mask[cfg.map_index(i)] = True


def _mask_event(mask: np.ndarray, cfg: ActionSpaceConfig, screen_state: dict[str, Any]) -> None:
    options = screen_state.get("options") or []
    for opt in options:
        if not isinstance(opt, dict):
            continue
        if bool(opt.get("disabled", False)):
            continue
        choice_index = opt.get("choice_index")
        if not isinstance(choice_index, int):
            continue
        if 0 <= choice_index < cfg.max_event_options:
            mask[cfg.event_index(choice_index)] = True


def _mask_card_reward(mask: np.ndarray, cfg: ActionSpaceConfig, screen_state: dict[str, Any]) -> None:
    cards = screen_state.get("cards") or []
    max_cards = min(len(cards), cfg.max_card_reward)
    for i in range(max_cards):
        mask[cfg.card_reward_card_index(i)] = True

    if bool(screen_state.get("skip_available", False)):
        mask[cfg.card_reward_skip_index] = True

    if bool(screen_state.get("bowl_available", False)):
        mask[cfg.card_reward_bowl_index] = True


def _mask_boss_reward(
    mask: np.ndarray,
    cfg: ActionSpaceConfig,
    screen_state: dict[str, Any],
    available_commands_set: set[str],
) -> None:
    relics = screen_state.get("relics") or []
    max_relics = min(len(relics), cfg.max_boss_relics)
    for i in range(max_relics):
        mask[cfg.boss_relic_index(i)] = True

    if "skip" in available_commands_set:
        mask[cfg.boss_relic_skip()] = True


def _mask_shop(mask: np.ndarray, cfg: ActionSpaceConfig, obs: dict[str, Any], screen_state: dict[str, Any]) -> None:
    gold = int(obs.get("gold", 0) or 0)

    cards = screen_state.get("cards") or []
    for i, card in enumerate(cards[: cfg.max_shop_cards]):
        if not isinstance(card, dict):
            continue
        price = card.get("price")
        if isinstance(price, int) and price <= gold:
            mask[cfg.shop_buy_card_index(i)] = True

    relics = screen_state.get("relics") or []
    for i, relic in enumerate(relics[: cfg.max_shop_relics]):
        if not isinstance(relic, dict):
            continue
        price = relic.get("price")
        if isinstance(price, int) and price <= gold:
            mask[cfg.shop_buy_relic_index(i)] = True

    potions = screen_state.get("potions") or []
    inventory_potions = obs.get("potions") or []
    has_empty_potion_slot = any(
        isinstance(p, dict) and (p.get("can_use") is False) and (p.get("can_discard") is False)
        for p in inventory_potions
    )

    if has_empty_potion_slot:
        for i, potion in enumerate(potions[: cfg.max_shop_potions]):
            if not isinstance(potion, dict):
                continue
            price = potion.get("price")
            if isinstance(price, int) and price <= gold:
                mask[cfg.shop_buy_potion_index(i)] = True

    if bool(screen_state.get("purge_available", False)):
        purge_cost = screen_state.get("purge_cost")
        if isinstance(purge_cost, int) and purge_cost <= gold:
            mask[cfg.shop_purge_index] = True


def _mask_rest(
    mask: np.ndarray,
    cfg: ActionSpaceConfig,
    obs: dict[str, Any],
    screen_state: dict[str, Any],
    available_commands_set: set[str],
) -> None:
    keys = obs.get("keys") or {}
    ruby_key_obtained = bool(keys.get("ruby", False))

    options = screen_state.get("rest_options") or []
    if not isinstance(options, list):
        return

    options_set = {str(o).strip().lower() for o in options}

    if "rest" in options_set:
        mask[cfg.campfire_rest_index()] = True
    if "smith" in options_set:
        mask[cfg.campfire_smith_index()] = True
    if "recall" in options_set and (not ruby_key_obtained):
        mask[cfg.campfire_recall_index()] = True
    if "dig" in options_set:
        mask[cfg.campfire_dig_index()] = True
    if "lift" in options_set:
        mask[cfg.campfire_lift_index()] = True
    if "toke" in options_set:
        mask[cfg.campfire_toke_index()] = True

    if available_commands_set.intersection({"proceed", "confirm"}):
        mask[cfg.generic_proceed()] = True


def _mask_combat_reward(
    mask: np.ndarray,
    cfg: ActionSpaceConfig,
    obs: dict[str, Any],
    screen_state: dict[str, Any],
    relic_ids: set[str],
    available_commands_set: set[str],
) -> None:
    rewards = screen_state.get("rewards") or []
    sozu_active = _has_id(relic_ids, "Sozu")

    for i, reward in enumerate(rewards[: cfg.max_combat_rewards]):
        if not isinstance(reward, dict):
            continue
        reward_type = str(reward.get("reward_type", "")).upper()
        if reward_type == "POTION" and sozu_active:
            continue
        mask[cfg.combat_reward_index(i)] = True

    if available_commands_set.intersection({"proceed", "confirm"}):
        mask[cfg.combat_reward_proceed_index] = True


def _mask_grid(
    mask: np.ndarray,
    cfg: ActionSpaceConfig,
    screen_state: dict[str, Any],
    available_commands_set: set[str],
) -> None:
    cards = screen_state.get("cards") or []
    selected_cards = screen_state.get("selected_cards") or []

    selected_uuids = {
        str(c.get("uuid"))
        for c in selected_cards
        if isinstance(c, dict) and "uuid" in c
    }

    num_cards = screen_state.get("num_cards")
    any_number = bool(screen_state.get("any_number", False))
    confirm_up = bool(screen_state.get("confirm_up", False))

    selected_count = len(selected_uuids)

    if not confirm_up:
        max_cards = min(len(cards), cfg.max_grid_cards)
        for i in range(max_cards):
            card = cards[i]
            if not isinstance(card, dict):
                continue
            uuid = card.get("uuid")
            if uuid is None:
                continue
            if str(uuid) in selected_uuids:
                continue
            if (not any_number) and isinstance(num_cards, int) and selected_count >= num_cards:
                continue
            mask[cfg.grid_select_index(i)] = True

    if confirm_up or available_commands_set.intersection({"proceed", "confirm"}):
        mask[cfg.grid_confirm_index] = True


def _mask_generic_choose(mask: np.ndarray, cfg: ActionSpaceConfig, choice_list: list[Any]) -> None:
    max_choices = min(len(choice_list), cfg.max_generic_choices)
    for i in range(max_choices):
        mask[cfg.generic_choose_index(i)] = True


def _card_can_play(
    *,
    card: dict[str, Any],
    hand: list[Any],
    player_energy: int,
    entangled_active: bool,
    medical_kit_active: bool,
    blue_candle_active: bool,
    draw_pile_size: int,
) -> bool:
    is_playable = card.get("is_playable")
    if isinstance(is_playable, bool):
        if not is_playable:
            return False
        if entangled_active and str(card.get("type", "")).upper() == "ATTACK":
            return False
        return True

    cost = card.get("cost")
    if not isinstance(cost, int):
        return False

    if cost == -2:
        return False

    card_type = str(card.get("type", "")).upper()

    if card_type == "STATUS" and (not medical_kit_active):
        return False

    if card_type == "CURSE" and (not blue_candle_active):
        return False

    if entangled_active and card_type == "ATTACK":
        return False

    if cost >= 0 and player_energy < cost:
        return False

    card_id = str(card.get("id", ""))
    if card_id == "Clash":
        for c in hand:
            if not isinstance(c, dict):
                return False
            if str(c.get("type", "")).upper() != "ATTACK":
                return False

    if card_id == "Grand Finale":
        if draw_pile_size != 0:
            return False

    if card_id == "SignatureMove":
        attack_count = 0
        for c in hand:
            if not isinstance(c, dict):
                continue
            if str(c.get("type", "")).upper() == "ATTACK":
                attack_count += 1
        if attack_count != 1:
            return False

    return True


def _alive_target_indices(monsters: list[Any], max_monsters: int) -> list[int]:
    alive = []
    for i, m in enumerate(monsters[:max_monsters]):
        if not isinstance(m, dict):
            continue
        if _monster_is_targetable(m):
            alive.append(i + 1)
    return alive


def _monster_is_targetable(monster: dict[str, Any]) -> bool:
    if bool(monster.get("is_gone", False)):
        return False
    if bool(monster.get("half_dead", False)):
        return False
    if bool(monster.get("is_dead", False)):
        return False
    hp = monster.get("current_hp")
    if isinstance(hp, int) and hp <= 0:
        return False
    return True


def _collect_ids(items: Any, *, key: str) -> set[str]:
    if not isinstance(items, list):
        return set()
    out = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        raw = it.get(key)
        if raw is None:
            continue
        out.add(str(raw).strip().lower())
    return out


def _has_id(id_set: set[str], raw_id: str) -> bool:
    return str(raw_id).strip().lower() in id_set


def _get_in(obj: Any, path: Iterable[str]) -> Any:
    cur = obj
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur
