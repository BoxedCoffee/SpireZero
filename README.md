# SpireZero

Planner + core action-masking utilities for a Slay the Spire A20 Heart agent.

- Planning docs: `planner/`
- Action masking: `spirezero/action_mask.py`

## Smoke test controller

Run as the CommunicationMod external process entrypoint:

```bash
python -m spirezero.commmod_controller 1000
```

## Update mods (optional)

Updates `ModTheSpire`, `BaseMod`, and `SuperFastMode` from GitHub Releases:

```bat
python scripts\update_sts_mods.py
```

Update only one mod:

```bat
set STS_UPDATE_ONLY=SuperFastMode
python scripts\update_sts_mods.py
```

## Enable mods in ModTheSpire

```bat
python scripts\enable_mods.py
```

## Preflight checks

```bat
python scripts\check_sts_install.py
```

## Configure CommunicationMod command

```bat
python scripts\configure_communicationmod.py
```

## Build fixtures

```bat
python scripts\make_fixtures.py
```

## Verify fixtures against a simulator

Provide a simulator factory that returns an object implementing:
- `reset_to_obs(obs_v1: dict) -> None`
- `step_action_index(action_index: int) -> dict`

Then run:

```bat
set STS_SIM_FACTORY=your_sim_module:make_sim
python scripts\verify_fixtures.py fixtures\fixtures_YYYYMMDD_HHMMSS.json.gz
```

## Build seeded trajectory fixtures (recommended for sim parity)

```bat
python scripts\make_trajectories.py
```

Control size (disable embedding `next_obs_v1` snapshots):

```bat
set STS_TRAJ_INCLUDE_NEXT=0
python scripts\make_trajectories.py

## Default sim factory

If you're using the included C++ lightspeed backend, use:

```bat
set STS_SIM_FACTORY=spirezero.sim_factory:make_sim
```
```
