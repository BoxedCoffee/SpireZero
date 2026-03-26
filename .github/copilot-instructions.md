# Copilot instructions — SpireZero

## Project snapshot
- SpireZero is a Slay the Spire A20 Heart agent toolkit: a Python package (`spirezero/`) plus an optional C++/pybind11 simulator backend (`lightspeed_core`).
- Primary entrypoint (CommunicationMod external process): `python -m spirezero.commmod_controller <max_steps>`.
- Key areas:
  - Action masking: `spirezero/action_mask.py`
  - Controller: `spirezero/commmod_controller.py`
  - Simulator factory: `spirezero/sim_factory.py` (default lightspeed backend)
  - Native build: `setup.py`, `sim_build/`

## How to run (common)
- Install deps: `python -m pip install -r requirements.txt`
- Build native extension (optional, for lightspeed backend):
  - `python -m pip install pybind11`
  - `python setup.py build_ext --inplace` (or `pip install -e .`)
- Smoke test controller: `python -m spirezero.commmod_controller 1000`

## Tests
- Unit tests live in `tests/` (unittest).
- Run: `python -m unittest` (or `python -m unittest discover -s tests`).

## Environment variables & local setup
- Slay the Spire install:
  - `STS_GAME_DIR` (default expected by scripts: `<repo>\\GOG\\SlayTheSpire`)
  - `STS_MODS_DIR` (defaults to `%STS_GAME_DIR%\mods`)
- CommunicationMod config file:
  - `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`
  - Configure via: `python scripts\configure_communicationmod.py`
- Simulator selection for verification scripts:
  - `STS_SIM_FACTORY=module:factory` (recommended: `spirezero.sim_factory:make_sim`)
- Trajectory size control:
  - `STS_TRAJ_INCLUDE_NEXT=0` disables embedding `next_obs_v1` snapshots
- Neow auto-resolve (lightspeed backend):
  - `STS_AUTO_RESOLVE_NEOW` (see `spirezero/lightspeed_env.py`)

## Repo conventions (important)
- Prefer small, surgical changes; keep behavior parity with Slay the Spire / CommunicationMod.
- Many `_tmp_*.py` files at repo root are one-off analysis scripts; avoid refactoring them unless explicitly requested.
- `external/` is vendored third-party code; do not modify it unless the task explicitly targets it.
- When changing simulator behavior, also consider updating/adding parity/fixture verification scripts in `scripts/`.

## When you make changes
- If you touch action masking or controller logic, run `python -m unittest` and (when relevant) a quick smoke run: `python -m spirezero.commmod_controller 1000`.
- If you touch fixture/trajectory formats, run the corresponding scripts:
  - `python scripts\make_fixtures.py`
  - `python scripts\make_trajectories.py`
  - `python scripts\verify_fixtures.py <fixtures.gz>` (with `STS_SIM_FACTORY` set)

## Suggested prompts
- “Add a unit test for <behavior> in `spirezero/action_mask.py`.”
- “Why does `setup.py` require `pybind11` before building, and how can we make the error clearer?”
- “Trace how `python -m spirezero.commmod_controller 1000` flows through the code and where actions are masked.”
