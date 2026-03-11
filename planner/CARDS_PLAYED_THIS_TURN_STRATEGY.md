# Strategy: `cards_played_this_turn` injection for Normality

## Why this is needed
- CommunicationMod’s combat state includes:
  - `turn`
  - `cards_discarded_this_turn`
  - but **does not include** "cards played this turn".
- The action masker enforces Normality safely only if `combat_state["cards_played_this_turn"]` is present.

## Preferred long-run solution (recommended)
Patch CommunicationMod to include an authoritative counter from the game engine:
- Add to `getCombatState()` in `GameStateConverter.java`:
  - `state.put("cards_played_this_turn", <engine_value>);`

Rationale:
- Normality correctness requires the **true** count (cards can be duplicated/auto-played).
- A controller-side counter cannot be perfectly correct in all cases.

## Controller-side fallback (works without mod patch, but conservative)
Maintain a local counter in `CommModController` and inject it into the incoming dict:
- Set `obs_v1["combat_state"]["cards_played_this_turn"] = local_count`.

### State machine
Maintain per-game-instance state:
- `in_combat: bool`
- `turn: int | None`
- `cards_played_this_turn: int`
- `pending_play_uuid: str | None` (optional)

#### Reset rules
- If `combat_state` missing: reset all.
- If `combat_state["turn"]` changes: set `cards_played_this_turn = 0`.

#### Increment rule (strict)
Only increment the counter when you have evidence the play occurred.
Recommended evidence check after issuing `PLAY` for a card with `uuid`:
- On the next stable state (same combat turn), confirm at least one:
  - the `uuid` is no longer in `combat_state["hand"]`, OR
  - `combat_state["card_in_play"].uuid == uuid` (if present)
If not confirmed:
- set `cards_played_this_turn = 3` (fail-safe, disables further plays under Normality)

### Fail-safe under uncertainty
If **Normality is active** (detected via player powers OR `Normality` card present in hand) and you cannot guarantee the count is exact:
- clamp to a conservative value (e.g., force to 3 once any ambiguity is detected)

Reason:
- Under-counting would mark illegal 4th+ plays as legal and can desync the run.

## Recommended workflow
1) Start with controller-side fallback to unblock progress.
2) Patch CommunicationMod as soon as possible for correctness and throughput.
3) Once patched, the controller should:
   - prefer the engine-provided `cards_played_this_turn`
   - fall back to local counting only if the field is missing.
