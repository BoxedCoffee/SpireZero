# Tensor Bridge Schema (v0)

This is a schema-on-write prototype for zero/low-allocation state extraction from `lightspeed_core`.

## Buffers

### `scalar_features` (float32)
Shape: `(3,)`

Index mapping:
- `0`: `hp_frac` = `current_hp / max_hp` (0 if max_hp <= 0)
- `1`: `gold_norm` = `gold / 500`
- `2`: `block_norm` = `block / 200` (0 outside combat)

### `categorical_features` (int32)
Shape: `(0,)` for v0.

## Implementation

- C++: `lightspeed_core.Simulator.write_state_into(scalar_features, categorical_features)`
- Python wrapper: `spirezero.lightspeed_env.LightspeedSimEnv.reset_tensor()` / `step_tensor()`

## Next Expansion (v1)

Target structure:
- `scalar_features`: fixed-size, normalized continuous values.
- `categorical_features`: fixed-size int32 ID slots for enums (cards, relics, intents, powers).

Primary goal is to avoid per-step Python dict allocation and string-heavy marshalling.
