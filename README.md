# SpireZero

Research-grade tooling for a **Slay the Spire (A20 Heart) RL + MCTS agent**: strict `obs_v1` action masking, PPO combat/Act-1 curriculum + AlphaZero MCTS self-play, parity verification against CommunicationMod, and a pybind11/C++ `sts_lightspeed` simulator backend.

## Architecture

- **`spirezero/`** — core Python package:
  - `action_mask.py` — deterministic 348-action flat action space and legality mask
  - `network.py` — `PolicyValueNet` (Transformer set encoders for hand/monsters/deck + relic/map MLPs + dedicated card-reward heads)
  - `mcts.py` — `NeuralMCTS` with lazy child expansion, C++ `clone()` fast path, and exact win/loss terminal evaluation
  - `learner.py` & `ppo_learner.py` — AlphaZero and PPO learners with true legal-mask policy loss, GAE, and annealed BC teacher
  - `tensor_bridge.py` & `checkpoint.py` — unified V1/V2/card-reward buffer bridge and schema-compatible atomic checkpointing
  - `self_play*.py` & `distributed.py` — isolated combat, full Act 1, and distributed multi-actor self-play workers
  - `commmod_controller.py`, `parity_controller.py`, `fixtures.py` — CommunicationMod I/O and Golden-50 trajectory parity verification
- **`sim_build/` + `external/sts_lightspeed/`** — C++17 `lightspeed_core` pybind11 extension with in-memory `Simulator::clone()` and parallel `SimulatorGroup`
- **`scripts/`** — training (`train_combat.py`, `train_act1.py`, `train_async*.py`), evaluation (`eval_*.py`), harvesting, and parity runners
- **`tests/`** — unit and regression tests (automated via GitHub Actions CI)

## Quickstart

### Python environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[train,dev]"
```

Or install all requirements:

```bash
pip install -r requirements.txt
pip install -e .
```

### Build the C++ simulator extension (optional, required for fast training/eval)

Initialize the `sts_lightspeed` submodule first, then build `lightspeed_core`:

```bash
git submodule update --init --recursive
pip install -e ./sim_build
```

### Run unit tests

```bash
python -m pytest -v
# or without pytest:
python -m unittest discover -s tests -v
```

## Training & Evaluation

- **Stage 1–2 (Combat Curriculum PPO):** `python scripts/train_combat.py`
- **Stage 3 (Full Act 1 PPO):** `python scripts/train_act1.py --num-workers 8 --init-from checkpoints/combat_final.pt`
- **Stage 4 (Distributed AlphaZero MCTS):** `python scripts/train_async.py` / `python scripts/train_async_split.py`
- **Greedy / Split / MCTS Evaluation:** `python scripts/eval_greedy.py`, `python scripts/eval_split_policy.py`, `python scripts/eval_split_mcts.py`

## Parity & CommunicationMod

- Smoke-test CommunicationMod controller: `python -m spirezero.commmod_controller 1000`
- Build seeded trajectories: `python scripts/make_trajectories.py`
- Verify simulator parity: `STS_SIM_FACTORY=spirezero.sim_factory:make_sim python scripts/verify_fixtures.py fixtures/<file>.json.gz`

## Project Docs

- Start here: `planner/README.md`
- Master plan: `planner/STS_A20H_MASTER_PLAN.md`
- Contracts: `planner/OBS_V1_REQUIRED_FIELDS.md`
- Audit & fixes changelog: `AUDIT_CHANGELOG.md`
