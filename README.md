# SpireZero

Research-grade tooling for a **Slay the Spire (A20 Heart) agent**: action masking, planning/evaluation scripts, and a high-performance simulator backend.

This repo is designed to support fast iteration on agent policies while staying grounded in strict game-state contracts and reproducible, seeded trajectories.

## What I Built (resume-friendly)

- End-to-end agent “lab” for Slay the Spire: data capture → masking/planning → evaluation → parity checks
- Contract-driven `obs_v1` interface to decouple game I/O (CommunicationMod) from agent logic
- Robust **action masking** to enforce legality and reduce policy search space (`spirezero/action_mask.py`)
- C++ “lightspeed” sim backend (pybind11 + CMake) to enable faster-than-real-time stepping for training/eval
- Tooling for fixtures and seeded trajectories to validate sim parity and regression-test decision logic

## Repository Map

- `spirezero/` — core Python package (masking, MCTS, PPO scaffolding, self-play, fixtures, parity tooling)
- `sim_build/` + `external/sts_lightspeed/` — C++ simulator backend and build system
- `scripts/` — training/eval utilities, parity runners, data/fixture builders
- `planner/` — architecture notes, contracts, schemas, and project log
- `tests/` — unit tests for contracts, masking, fixtures, and controllers

## Quickstart

### Python environment

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Build the simulator extension (optional, faster eval)

```bat
pip install -e .\sim_build
```

### Run unit tests

```bat
python -m pytest
```

## Run: CommunicationMod controller (smoke test)

Run as the CommunicationMod external process entrypoint:

```bat
python -m spirezero.commmod_controller 1000
```

## Workflow: Mods + preflight

Update mods (optional):

```bat
python scripts\update_sts_mods.py
```

Update only one mod:

```bat
set STS_UPDATE_ONLY=SuperFastMode
python scripts\update_sts_mods.py
```

Enable mods in ModTheSpire:

```bat
python scripts\enable_mods.py
```

Preflight checks:

```bat
python scripts\check_sts_install.py
```

Configure CommunicationMod command:

```bat
python scripts\configure_communicationmod.py
```

## Reproducible Data: Fixtures and Seeded Trajectories

Build fixtures:

```bat
python scripts\make_fixtures.py
```

Build seeded trajectories (recommended for sim parity):

```bat
python scripts\make_trajectories.py
```

Control size (disable embedding `next_obs_v1` snapshots):

```bat
set STS_TRAJ_INCLUDE_NEXT=0
python scripts\make_trajectories.py
```

## Parity / Verification

Verify fixtures against a simulator.

Provide a simulator factory that returns an object implementing:

- `reset_to_obs(obs_v1: dict) -> None`
- `step_action_index(action_index: int) -> dict`

Then run:

```bat
set STS_SIM_FACTORY=your_sim_module:make_sim
python scripts\verify_fixtures.py fixtures\fixtures_YYYYMMDD_HHMMSS.json.gz
```

Default sim factory for the included C++ backend:

```bat
set STS_SIM_FACTORY=spirezero.sim_factory:make_sim
```

## Project Docs

- Start here: `planner/README.md`
- Master plan: `planner/STS_A20H_MASTER_PLAN.md`
- Contracts: `planner/OBS_V1_REQUIRED_FIELDS.md`
