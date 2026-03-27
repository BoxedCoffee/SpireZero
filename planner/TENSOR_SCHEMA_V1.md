# Tensor Bridge Schema (v1)

This document defines the **ABI contract** for zero/low-allocation state extraction from `lightspeed_core` into **padded entity tensors** suitable for Transformer/DeepSets models.

Primary invariants:
- Shapes, dtypes, and feature indices are stable.
- Entity collections (hand, monsters) are padded with an explicit boolean mask.
- Discrete identifiers are exported as **int32** (for embedding layers), never floats.

## Constants (hard maxima)

These maxima must match the constants in `sim_build/lightspeed_core.cpp`.

- `kMaxHand = 20`
- `kMaxMonsters = 6`
- `kMaxPotions = 5` (not yet exported in v1 tensors)
- `ActionSpaceSize = 348` (not exported here; maintained by `ActionSpaceConfig`)

## Buffers

All buffers are **caller-allocated** and written in-place.

### Global

#### `global_feats` (float32)
Shape: `(GLOBAL_F,)` where `GLOBAL_F = 16`

Index mapping:
- `0`: `player_hp_frac` = `curHp / maxHp` (0 if `maxHp <= 0`)
- `1`: `player_block_norm` = `player_block / 200`
- `2`: `player_energy_norm` = `player_energy / 5`
- `3`: `turn_norm` = `turn / 20`
- `4`: `gold_norm` = `gold / 500`
- `5`: `act_norm` = `act / 4`
- `6`: `floor_norm` = `floorNum / 60`
- `7`: `ascension_norm` = `ascension / 20`
- `8`: `potion_count_norm` = `potionCount / 5`
- `9`: `potion_capacity_norm` = `potionCapacity / 5`
- `10`: `monsters_alive_norm` = `monstersAlive / 6` (0 outside combat)
- `11`: `in_combat` = `1` if in combat else `0`
- `12`: `screen_state_id` = numeric ID for screen state (float32 cast)
- `13`: `cards_in_draw_pile_norm` = `draw_pile_count / 60` (0 if unavailable)
- `14`: `cards_in_discard_pile_norm` = `discard_pile_count / 60` (0 if unavailable)
- `15`: `cards_in_exhaust_pile_norm` = `exhaust_pile_count / 60` (0 if unavailable)

### Hand (padded)

#### `hand_ids` (int32)
Shape: `(kMaxHand,)`

- For valid slots: engine `CardId` numeric value (`CardInstance.id` cast to int32).
- For padded slots (`hand_mask[i] == 0`): set to `0`.

#### `hand_feats` (float32)
Shape: `(kMaxHand, HAND_F)` where `HAND_F = 8`

Index mapping per card slot `i`:
- `0`: `cost_for_turn_norm` = `clip(costForTurn, -1..3) / 3`
- `1`: `base_cost_norm` = `clip(cost, -1..3) / 3`
- `2`: `upgraded` = `1` if upgraded else `0`
- `3`: `free_to_play_once` = `1` if free-to-play-once else `0`
- `4`: `retain` = `1` if retained else `0`
- `5`: `requires_target` = `1` if card requires a target else `0`
- `6`: `is_playable` = `1` if playable under current rules else `0`
- `7`: `card_type_id` = numeric card-type ID (float32 cast; stable enum ordering)

Notes:
- `cost` and `costForTurn` use `-1` for X-cost in the engine.

#### `hand_mask` (bool)
Shape: `(kMaxHand,)`

- `hand_mask[i] == 1` iff slot `i` is a real card.
- `hand_mask[i] == 0` for padded slots; `hand_ids[i]` and `hand_feats[i, :]` must be written as zeros.

### Monsters (padded)

#### `monster_ids` (int32)
Shape: `(kMaxMonsters,)`

- For valid slots: engine `MonsterId` numeric value.
- For padded slots (`monster_mask[i] == 0`): set to `0`.

#### `monster_feats` (float32)
Shape: `(kMaxMonsters, MONSTER_F)` where `MONSTER_F = 12`

Index mapping per monster slot `i`:
- `0`: `hp_frac` = `curHp / maxHp` (0 if `maxHp <= 0`)
- `1`: `block_norm` = `block / 200`
- `2`: `is_targetable` = `1` if targetable else `0`
- `3`: `intent_is_attack` = `1` if the current intent deals damage else `0`
- `4`: `intent_base_damage_norm` = `intent_base_damage / 40`
- `5`: `intent_adjusted_damage_norm` = `intent_adjusted_damage / 40`
- `6`: `intent_hits_norm` = `intent_hits / 5`
- `7`: `vulnerable_norm` = `vulnerable / 10`
- `8`: `weak_norm` = `weak / 10`
- `9`: `poison_norm` = `poison / 30`
- `10`: `strength_norm` = `clip(strength, -10..10) / 10`
- `11`: `artifact_norm` = `artifact / 5`

#### `monster_mask` (bool)
Shape: `(kMaxMonsters,)`

- `monster_mask[i] == 1` iff slot `i` is populated by an encounter monster.
- `monster_mask[i] == 0` for padded slots; `monster_ids[i]` and `monster_feats[i, :]` must be written as zeros.

## C++ API surface (pybind11)

The v1 writer is an in-place fill of caller-provided buffers.

### `Simulator.write_state_v1_into(...)`

Signature (Python):

- `write_state_v1_into(global_feats: np.ndarray, hand_ids: np.ndarray, hand_feats: np.ndarray, hand_mask: np.ndarray, monster_ids: np.ndarray, monster_feats: np.ndarray, monster_mask: np.ndarray) -> None`

Dtype/shape requirements:
- `global_feats`: `float32[16]`
- `hand_ids`: `int32[20]`
- `hand_feats`: `float32[20, 8]`
- `hand_mask`: `bool[20]`
- `monster_ids`: `int32[6]`
- `monster_feats`: `float32[6, 12]`
- `monster_mask`: `bool[6]`

Failure policy:
- Any dtype or shape mismatch must throw a `ValueError`/`invalid_argument`.

## Versioning

- v1 is additive relative to v0; `write_state_into(scalar_features, categorical_features)` remains supported.
- Any future changes that break shapes/indices require a new schema version (v2).
