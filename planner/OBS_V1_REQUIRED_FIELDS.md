# `obs_v1` Required Field Spec (for `get_legal_action_mask`)

This document defines the **minimum** `obs_v1` fields required by `spirezero/action_mask.py`.

`obs_v1` is a **plain Python dict** (no copies), derived from CommunicationMod `game_state`.

## Naming / Source
- CommunicationMod sends a JSON object with top-level keys `{ available_commands, ready_for_command, in_game, game_state }`.
- This spec refers to the inner `game_state` object as `obs_v1`.

## Top-Level Fields (always expected)
- `available_commands: list[str] | missing`
  - Source: outer CommunicationMod wrapper key `available_commands`.
  - Controller should inject into `obs_v1` for masking.
  - Required for: **Boss relic skip** (BOSS_REWARD exposes skip as a cancel command).
- `screen_type: str`
  - Source: `game_state["screen_type"]` (CommunicationMod `ChoiceScreenUtils.ChoiceType`).
- `screen_state: dict`
  - Source: `game_state["screen_state"]`.
- `relics: list[dict]`
  - Source: `game_state["relics"]`.
  - Required per item: `id: str`.
- `potions: list[dict]`
  - Source: `game_state["potions"]`.
  - Required per item:
    - `can_use: bool`
    - `can_discard: bool` (used to detect empty slots)
    - `requires_target: bool`
- `gold: int`
  - Source: `game_state["gold"]` (used only on SHOP screens).
- `keys: dict`
  - Source: `game_state["keys"]`.
  - Required: `ruby: bool` (campfire recall masking).
- `choice_list: list[str] | missing`
  - Source: `game_state["choice_list"]` (only present if choose-command available).
  - Used on COMBAT_REWARD to allow `proceed`.

## Combat Block (present iff in combat)
`combat_state: dict`
- Source: `game_state["combat_state"]`.
- Required:
  - `turn: int`
  - `hand: list[card]`
  - `draw_pile: list[card]` (only needed for Grand Finale rule)
  - `monsters: list[monster]`
  - `player: dict`
    - `energy: int`
    - `powers: list[power]`
  - `cards_played_this_turn: int` (**NOT provided by vanilla CommunicationMod; injected by controller**) 

### `card` required fields (combat hand/draw/discard/exhaust lists)
- `id: str` (e.g., `"Strike_R"`, `"Grand Finale"`, `"Normality"`)
- `type: str` (e.g., `"ATTACK"`, `"SKILL"`, `"POWER"`, `"STATUS"`, `"CURSE"`)
- `cost: int`
  - Dynamic, per-turn cost from CommMod: `costForTurn`
  - `-2` unplayable, `-1` X-cost
- `has_target: bool`
- `is_playable: bool` (strongly preferred)
  - CommMod sets this from `card.canUse(player, null)` during combat.

### `monster` required fields
The masker treats a target as legal only if all checks pass:
- `is_gone: bool` must be False
- `half_dead: bool` must be False
- optional: `is_dead: bool` must be False (if present)
- optional: `current_hp: int` must be > 0 (if present)

### `power` required fields (combat player powers)
- `id: str` (used for Entangled/Normality detection)
- (optional, for controller-side tracking): `amount: int`

## Screen-Specific `screen_state` Requirements

### MAP (`screen_type == "MAP"`)
- `next_nodes: list[dict]`
  - CommMod already filters to strictly choosable nodes (including Wing Boots logic).
  - Masker uses **only the list length**.

### EVENT (`screen_type == "EVENT"`)
- `options: list[dict]`
  - Required per option:
    - `disabled: bool`
    - `choice_index: int` (only present for enabled buttons in CommMod)

### CARD_REWARD (`screen_type == "CARD_REWARD"`)
- `cards: list[card]` (length is used; content not inspected)
- `skip_available: bool`
- `bowl_available: bool`

### BOSS_REWARD (`screen_type == "BOSS_REWARD"`)
- `relics: list[dict]` (length is used)

### SHOP_SCREEN (`screen_type == "SHOP_SCREEN"`)
- `cards: list[dict]` each requires `price: int`
- `relics: list[dict]` each requires `price: int`
- `potions: list[dict]` each requires `price: int`
- `purge_available: bool`
- `purge_cost: int` (CommMod already applies Smiling Mask etc via `ShopScreen.actualPurgeCost`)

### REST (`screen_type == "REST"`)
- `rest_options: list[str]`
  - CommMod derives usable campfire options and lowercases them.
  - Masker maps: `rest`, `smith`, `recall`, `dig`, `lift`, `toke`.

### COMBAT_REWARD (`screen_type == "COMBAT_REWARD"`)
- `rewards: list[dict]` each requires `reward_type: str`
  - If player has relic `Sozu`, `reward_type == "POTION"` is masked out.
- `choice_list` is used to detect `proceed`.

### GRID (`screen_type == "GRID"`)
- `cards: list[card]` each requires `uuid: str` (to avoid re-selecting selected cards)
- `selected_cards: list[card]` requires `uuid: str`
- `num_cards: int`
- `any_number: bool`
- `confirm_up: bool`

## Notes
- The masker intentionally **trusts CommMod-provided**:
  - `card.is_playable`
  - `potion.can_use` and `potion.requires_target`
  - shop prices (`price`) and purge cost (`purge_cost`)
  - map node choice list (`next_nodes`)
- Anything missing is treated conservatively (illegal).
