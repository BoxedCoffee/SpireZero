# Slay the Spire A20 Heart (All Characters) — Master Plan

## Goal (Locked)
- Train **separate models per character** (Ironclad, Silent, Defect, Watcher).
- Achieve **≥5% A20 + Heart winrate per character** in **real Slay the Spire**.
- Final system plays **autonomously** through **CommunicationMod**.

## Guiding Principles (Locked)
- **Real StS via CommunicationMod is the source of truth.**
- Build a **faithful, high-throughput simulator** and use it for scale.
- Use **differential fixtures** generated from real StS to prevent simulator drift.
- **No training on features that are not validated** by fixtures.

## Primary Resources
- Real-game control/truth:
  - CommunicationMod: https://github.com/ForgottenArbiter/CommunicationMod
  - spirecomm: https://github.com/ForgottenArbiter/spirecomm
- Baseline/coverage reference:
  - bottled_ai: https://github.com/xaved88/bottled_ai
- Training + curriculum reference:
  - SlayTheSpireSolve: https://github.com/greamy/SlayTheSpireSolve
- Simulator base (recommended long-run):
  - conquer-the-spire: https://github.com/utilForever/conquer-the-spire
- Alternate Python clone (secondary/optional):
  - decapitate-the-spire: https://github.com/jahabrewer/decapitate-the-spire
- Speed mod:
  - SuperFastMode: https://github.com/Skrelpoid/SuperFastMode

## Hardware
- Desktop: i9-9900k + RTX 4090 (primary learner + simulator rollouts)
- Laptop: Ryzen 7 5825u + RTX 3050 Ti (real-game trace generation + evaluation)
- OS: Windows primary; WSL2 available.

## Success Metric (Locked)
### Authoritative evaluation
- Run policy in **real Slay the Spire** through **CommunicationMod**.
- Target: **A20 + Heart enabled**.

### Evaluation protocol (recommended, locked)
- **One pass per seed**, no reloads, no retries.
- **Fixed game version** and **fixed modlist** during evaluation.
- If controller desync/crashes: count as a failure and log as infra-failure.

### Frozen seed sets per character
- `quick_200`: daily sanity check
- `gate_500`: promotion checks
- `milestone_1000`: milestone claim (“≥5%”) set

### Reporting
- Primary: Heart winrate.
- Secondary: Heart reach, Act reach rates (Act1/2/3/4), key completion rate, death attribution.

## System Architecture
### 1) Truth Loop (Real StS)
- `CommModController` (Windows):
  - Receives stable-state JSON.
  - Converts to `obs_v1`.
  - Builds `legal_action_mask`.
  - Converts `action_v1` to CommMod commands.
  - Logs transitions.

### 2) Parity Loop (Fixtures)
- Two fixture types:
  - **Transition fixtures** (local debugging): `(obs_v1, mask, action_index, next_obs_hash)`.
  - **Seeded trajectory fixtures** (recommended parity gate): `START(class, asc, seed) + [action_index...] + expected state hashes`.
- Why seeded trajectories:
  - Implementing `reset_to_obs(obs_v1)` for a full StS simulator is high-effort and brittle (hidden state, RNG streams, queued actions).
  - Seeded replays let both real StS and the simulator start from the same seed and compare step-by-step hashes at decision points.
- `Comparator`:
  - Compares **observable-only** fields (what CommMod exposes), normalized.

### 3) Scale Loop (Simulator)
- Simulator wrapped in a Gym-like env:
  - `reset(seed)` / `step(action)`
  - deterministic seeding
  - action masking
  - vectorized rollouts (multiprocessing)
- Learner:
  - consumes rollouts
  - trains models
  - exports snapshots

### 4) Deployment
- `Autoplayer`:
  - `CommMod JSON → obs_v1 → model → action_v1 → CommMod commands`

## Canonical Schemas (Must Version)
### Observation `obs_v1`
- Must cover:
  - Combat: HP/energy/block, draw/hand/discard/exhaust, powers, enemy intents/stats/powers, potions, relic counters.
  - Non-combat: screen type + options (map nodes, shop items/prices, event choices, rewards, campfire choices), key state.
  - Metadata: seed, act, floor, ascension, character, screen_type.

### Action `action_v1` (hierarchical)
- Combat: `PLAY(card_idx, target_idx?)`, `END_TURN`, `USE_POTION(potion_idx, target_idx?)`, etc.
- Rewards: pick/skip card, potion, relic, boss relic.
- Map: choose next node.
- Shop: buy/remove/leave.
- Event: choose option.
- Campfire: rest/smith/recall (ruby key).

### Legal action masking
- Mandatory for every screen type.

## Work Phases (Executable)

### Phase 0 — Contracts + Real-game Controller (Week 1–2)
Deliverables:
- `obs_v1` + `action_v1` + action masking.
- Robust CommMod controller + logger.
- Add speed mods (SuperFastMode) and confirm stability.

Checkpoint P0:
- 200 automated real-game runs without desync.
- Logs contain: `(obs_v1, mask, action_v1, next_obs_v1, screen_type, seed, floor, terminal_reason)`.

### Phase 1 — Fixture System (Week 2–4)
Deliverables:
- Fixture extractor from real logs (category tagged).
- Comparator (normalize + hash).
- Simulator fixture runner.

Checkpoint P1:
- 10k+ combat fixtures replayed with pass/fail diffs.
- Regression gating: fixture suite run is required before training on a subsystem.

### Phase 2 — Simulator Integration (Week 3–6)
Recommendation:
- Use `conquer-the-spire` as simulator base; wrap with Python API + Gym env.

Checkpoint P2:
- Deterministic reset/step; high-throughput vectorized rollouts on i9.
- `obs_v1/action_v1` adapters complete.

### Phase 3 — Parity Implementation Roadmap (Months; gated by fixtures)
Priority order (to avoid rework and unblock A20H training):
1) Keys + Act 4 routing (early)
2) Heart fight parity (early)
3) Combat parity breadth (Acts 1–3 content)
4) Macro parity (map/events/shops/rewards/campfires)
5) Watcher (stance + card library + interactions)

Suggested parity gates before training depends on the subsystem:
- Combat: ≥95% fixture pass
- Keys/Act4/Heart: ≥95% fixture pass
- Macro overall: ≥90% (critical paths ≥95%)

### Phase 4 — Training Plan (Per Character; starts when subsystem is fixture-green)

Stage T0 — Imitation bootstrap
- Generate heuristic trajectories (BottledAI-style) for combat + macro.
- Train BC to stabilize actions and reduce exploration chaos.

Checkpoint T0:
- In sim: A0 runs reach Act2+ reliably.
- In real StS: runs complete autonomously without illegal-action stalls.

Stage T1 — Combat RL curriculum (include Heart early)
- Curriculum: Act1 hallway → elites → boss → Act2/3 → Heart scenarios.
- Freeze macro decisions initially.

Checkpoint T1:
- Combat winrates increase on fixed combat eval suite.
- Heart scenario winrate becomes non-trivial.

Stage T2 — Macro RL + keying
- Train drafting/routing/shop/event/campfire heads.
- Explicit key decision training.

Checkpoint T2:
- Key completion rate becomes high; Heart reach increases.

Stage T3 — End-to-end A20H ladder
- Promote ascension only when frozen-eval thresholds met.
- Keep best snapshot per character.
- Continuous sim-to-real validation.

Checkpoint T3 (Milestone):
- For each character: ≥5% A20 Heart wins on `milestone_1000` frozen seeds in real StS.

## Operations / Execution Notes
- Keep evaluation modlist and versions fixed.
- Real-game throughput is limited; use laptop for parallel eval + fixture generation.
- Simulator training runs at scale on desktop.

## Resume Protocol (for future agentic sessions)
1) Read `planner/STS_A20H_MASTER_PLAN.md` and `planner/LOG.md`.
2) Confirm which repo(s) are being used for:
   - real-game control (CommMod)
   - simulator (conquer-the-spire / decapitate)
3) Confirm the current locked schemas (`obs_v1`, `action_v1`) and eval protocol.
4) Confirm latest checkpoints achieved from `planner/LOG.md`.
5) Only then start implementation work.
