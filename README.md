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
