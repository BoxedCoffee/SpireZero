# Tensor Bridge Schema (v2)

This document defines the **ABI contract** for zero/low-allocation state extraction into **padded entity tensors** suitable for Transformer/DeepSets models.

Primary invariants:
- Shapes, dtypes, and feature indices are stable.
- Entity collections (deck, relics, map lookahead) are padded with an explicit boolean mask.
- Discrete identifiers are exported as **int32** (for embedding layers), never floats.

## Constants (hard maxima)

- `kMaxDeck = 100`
- `kMaxRelics = 50`
- `kMaxMapNodes = 15`

## Buffers

All buffers are **caller-allocated** and written in-place.

This schema specifies the following out-of-combat strategic buffers:
- **Buffer C**: Master Deck
- **Buffer D**: Relics
- **Buffer E**: Map Lookahead

---

## Buffer C: Master Deck (padded)

### `deck_ids` (int32)
Shape: `(kMaxDeck,)`

- For valid slots: engine `CardId` numeric value.
- For padded slots (`deck_mask[i] == 0`): set to `-1`.

### `deck_feats` (float32)
Shape: `(kMaxDeck, DECK_F)` where `DECK_F = 4`

Index mapping per deck slot `i`:
- `0`: `base_cost_norm` = `clip(cost, -1..3) / 3`
- `1`: `upgraded` = `1` if upgraded else `0`
- `2`: `is_curse` = `1` if curse else `0`
- `3`: `card_type_id` = `card_type / 5.0`

### `deck_mask` (bool)
Shape: `(kMaxDeck,)`

- `deck_mask[i] == 1` iff slot `i` is a real deck card.
- `deck_mask[i] == 0` for padded slots; `deck_ids[i]` and `deck_feats[i, :]` must be written as zeros.

---

## Buffer D: Relics (padded)

### `relic_ids` (int32)
Shape: `(kMaxRelics,)`

- For valid slots: engine `RelicId` numeric value.
- For padded slots (`relic_mask[i] == 0`): set to `-1`.

### `relic_feats` (float32)
Shape: `(kMaxRelics, RELIC_F)` where `RELIC_F = 2`

Index mapping per relic slot `i`:
- `0`: `counter_value_norm` = `counter_value / 10.0`
- `1`: `is_active` = `1` if active else `0`

### `relic_mask` (bool)
Shape: `(kMaxRelics,)`

- `relic_mask[i] == 1` iff slot `i` is a real relic.
- `relic_mask[i] == 0` for padded slots; `relic_ids[i]` and `relic_feats[i, :]` must be written as zeros.

---

## Buffer E: Map Lookahead (padded)

### `map_ids` (int32)
Shape: `(kMaxMapNodes,)`

- For valid slots: room type enum numeric value.
- For padded slots (`map_mask[i] == 0`): set to `-1`.

### `map_feats` (float32)
Shape: `(kMaxMapNodes, MAP_F)` where `MAP_F = 3`

Index mapping per node slot `i`:
- `0`: `x_norm` = `x / 6.0`
- `1`: `y_norm` = `y / 15.0`
- `2`: `is_current_node` = `1` if this node is the current node else `0`

### `map_mask` (bool)
Shape: `(kMaxMapNodes,)`

- `map_mask[i] == 1` iff slot `i` is a real node in the lookahead set.
- `map_mask[i] == 0` for padded slots; `map_ids[i]` and `map_feats[i, :]` must be written as zeros.

## Dtype/shape summary

- `deck_ids`: `int32[100]`
- `deck_feats`: `float32[100, 4]`
- `deck_mask`: `bool[100]`

- `relic_ids`: `int32[50]`
- `relic_feats`: `float32[50, 2]`
- `relic_mask`: `bool[50]`

- `map_ids`: `int32[15]`
- `map_feats`: `float32[15, 3]`
- `map_mask`: `bool[15]`

## Versioning

- Any change that breaks shapes, dtypes, or feature indices requires a new schema version.
