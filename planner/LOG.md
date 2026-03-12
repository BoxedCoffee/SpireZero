# Progress Log — STS A20H Project

Format:
- Date: YYYY-MM-DD
- Changes: brief bullets
- Decisions locked/unlocked
- Checkpoints reached
- Next actions

---

## 2026-03-11
- Created `planner/STS_A20H_MASTER_PLAN.md`.
- Locked decisions:
  - Goal: ≥5% A20 Heart winrate per character in real StS.
  - Separate models per character.
  - Faithful simulator with differential fixtures against real StS.
  - Recommended simulator base: `conquer-the-spire`.
  - Eval protocol: one pass per seed, no resets.
- Implemented action masking module:
  - `spirezero/action_mask.py` with `ActionSpaceConfig` and `get_legal_action_mask(obs_v1)`.
  - Normality detection tightened (power OR `Normality` curse in hand).
  - Added `BOSS_REWARD` skip action (masked via `available_commands` containing `skip`).
- Wrote specs:
  - `planner/OBS_V1_REQUIRED_FIELDS.md`
  - `planner/CARDS_PLAYED_THIS_TURN_STRATEGY.md`
- Next actions (not started):
  - Decide whether to patch CommunicationMod to export `cards_played_this_turn`.
  - Define final `obs_v1/action_v1` schemas beyond what the masker needs.
  - Stand up CommMod controller + logging.

## 2026-03-12
- CommunicationMod patched and deployed:
  - `combat_state.cards_played_this_turn` exported from engine.
- Controller stability improvements:
  - Handles shop flows, death screen, menu restarts, and Neow non-skip.
- Added data tooling:
  - `scripts/make_fixtures.py` + `spirezero/fixtures.py` + report.
  - Seeded trajectory extraction: `scripts/make_trajectories.py` + `spirezero/seeded_trajectories.py`.
