# CommunicationMod Required Patches (A20H project)

This project targets safe autonomous play at A20 Heart. Two capabilities are required:

1) **Authoritative cards-played-this-turn counter** (Normality safety)
2) **Boss relic skip** (required for optimal play)

## 1) Authoritative `cards_played_this_turn`

### Why
- Normality (curse) limits you to 3 card plays per turn.
- Controller-side counting is not fully reliable due to autoplay/duplication and potential command failures.
- The safest approach is to export an engine-backed counter in combat state.

### Implementation location
- File: `communicationmod/GameStateConverter.java`
- Method: `getCombatState()`

### Proposed JSON field
- `combat_state["cards_played_this_turn"]: int`

### Proposed implementation approach
Use reflection to read the underlying list and take `.size()`.
This avoids relying on public visibility of the field across game versions.

Pseudo-Java:
- Read `cardsPlayedThisTurn` from `AbstractDungeon.actionManager` (`GameActionManager`).
- If it’s an `ArrayList`, use `.size()`, else default to `0`.

Acceptance:
- Field present on every combat stable-state message.
- Value matches real engine behavior for Normality, Velvet Choker, Time Eater, etc.

## 2) Boss relic skip

### Status
- No patch required.

Why:
- CommunicationMod already exposes a cancel button command text of `"skip"` on `BOSS_REWARD`.
- `CommandExecutor` maps `"skip"` to `ChoiceScreenUtils.pressCancelButton()`.
- For `BOSS_REWARD`, `pressCancelButton()` clicks the boss relic screen cancel button.

Controller requirement:
- Carry outer wrapper `available_commands` into `obs_v1["available_commands"]` so the masker can expose `BOSS_REWARD_SKIP`.

## Notes
- Even with the engine-backed counter, a controller-side fallback can remain as a safety net if the field is missing.
