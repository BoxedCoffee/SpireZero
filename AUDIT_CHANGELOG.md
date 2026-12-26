# SpireZero Audit & Improvement Changelog

## P0 — Critical Correctness & Training-Breaking Fixes
1. **MCTS terminal evaluation (`spirezero/mcts.py`)**: Replaced hardcoded `0.0` terminal backup with `_evaluate_terminal_outcome(obs)` (`+1.0` victory / combat clear, `-1.0` death / `GAME_OVER`, `None` for mid-combat `HAND_SELECT`/`GRID`).
2. **PPO combat reward-hacking fix (`spirezero/self_play_combat.py`)**: Kept `HAND_SELECT` and `GRID` as in-combat screens so playing cards like Armaments, True Grit+, Burning Pact, or Survivor no longer awards an instant `+1.0` win.
3. **AlphaZero policy loss masking (`spirezero/learner.py`, `spirezero/buffer.py`, `spirezero/trajectory.py`, `spirezero/self_play.py`, `spirezero/self_play_mcts_combat.py`)**: Stored true `legal_mask` on `Transition`/`Batch` and masked `pred_pi_logits` with `legal_mask` instead of `target_pi > 0`, penalizing unvisited legal moves properly.
4. **Act 1 PPO death penalty (`spirezero/self_play_act1.py`)**: Restored `-1.0` terminal death penalty so dying no longer outranks `-0.2` truncation.
5. **Heuristic BC teacher (`spirezero/heuristic.py`)**: Mapped monster target slots from original `all_monsters` indices (fixing dead-slot-0 targeting) and fixed `_incoming_damage` (stopped subtracting `monster_block` and player `Weakened`).
6. **`NameError` crash in `spirezero/self_play.py`**: Imported `DEFAULT_ACTION_SPACE_CONFIG` used in the combat fallback path.
7. **C++ `GameContext` preservation & `Simulator::clone()` (`sim_build/lightspeed_core.cpp`)**: Preserved `gc_.curRoom` in `save/load_state_to_bytes`, reset all bridge flags in `load_combat_state`, and added direct in-memory `Simulator::clone()` (deep-copying `gc_.map` as well as `bc_`) bound to Python.

## P1 — RL/ML Stability & Evaluation Fixes
8. **`PolicyValueNet` (`spirezero/network.py`)**: Added all-pad NaN guard on `deck_encoder`, froze portable vocab capacities (`2048/512/512/16`), and added automatic legacy embedding table resizing in `load_policy_value_net_state_dict` (including tied `deck_id_embed.weight`).
9. **PPO & GAE (`spirezero/ppo_learner.py`, `spirezero/self_play_combat.py`, `spirezero/self_play_act1.py`, `scripts/train_combat.py`, `scripts/train_act1.py`)**: Fixed `n == 1` NaN advantage std (`unbiased=False`), stored true `V(s_T)` `last_value` on truncated episodes (without overwriting `done=True` in `self_play_act1.py`), guarded illegal BC targets, computed exact masked entropy, recomputed `log_prob` on fallback actions, fixed `current_hp == 0` falsy-`or` extraction, and added `set_win_history`/`record_outcome` so resumed checkpoints keep bounded rolling windows.
10. **Evaluation scripts (`scripts/train_act1.py`, `scripts/eval_greedy.py`, `scripts/eval_mcts.py`, `scripts/eval_split_policy.py`, `scripts/eval_split_mcts.py`)**: Fixed `_greedy_eval` to use `argmax` instead of `multinomial`, properly wired `reward_card_ids`/`reward_card_mask` through `_policy_action` in split evaluators, and standardized checkpoint loading via `load_checkpoint_compat`.
11. **MCTS combat self-play (`spirezero/self_play_mcts_combat.py`)**: Penalized `max_steps` timeouts (`-0.2`) instead of rewarding `+1.0`, and used seeded `rng.choice` for deterministic snapshot selection.
12. **Distributed learner (`spirezero/distributed.py`)**: Added `lock` around initial `copy_weights_to_shared`, routed checkpoint loading through `load_checkpoint_compat` (handling `weights_only=False`, `model`/`model_state`, `optimizer`/`optimizer_state`, and `sanitize_optimizer_state`), replaced silent checkpoint failure swallows with warnings, and deduplicated worker helpers.

## P2 — Performance Optimizations
13. **Lazy MCTS expansion + C++ `clone()` (`spirezero/mcts.py`, `spirezero/self_play.py`, `spirezero/self_play_mcts_combat.py`, `scripts/eval_mcts.py`, `scripts/eval_split_mcts.py`, `scripts/train_strategy_mcts.py`, `sim_build/lightspeed_core.cpp`)**: Eliminated eager expansion of unvisited children and JSON double-serialization across MCTS callers when `sim.clone()` is available; fixed `RandomState` int32 seed compatibility on Windows.
14. **$O(B)$ `ReplayBuffer.sample()` (`spirezero/buffer.py`)**: Replaced `deque` → `list` full-buffer copy with a fixed-capacity ring-buffer list.
15. **CPU transition storage (`spirezero/self_play_combat.py`)**: Stored transition observations as CPU NumPy arrays via `StateBuffers` instead of retaining GPU tensors across episodes.
16. **C++ `SimulatorGroup` hot path (`sim_build/lightspeed_core.cpp`)**: Cached `idxs_` and `use_parallel_` on `SimulatorGroup` for both `step_batch` and `step_batch_into`.

## P3 — Architecture, Packaging, CI & Tests
17. **Unified modules**: Added and wired `spirezero/tensor_bridge.py` (`StateBuffers`, used by `mcts.py` and `self_play_combat.py`) and `spirezero/checkpoint.py` (`save_checkpoint_atomic`, `load_checkpoint_compat`, used by `learner.py`, `distributed.py`, and `eval_*.py`).
18. **Packaging**: Fixed `pyproject.toml`, root `setup.py`, `sim_build/pyproject.toml`, `sim_build/setup.py`, `requirements.txt`, and `README.md`.
19. **CI & Tests**: Added `.github/workflows/ci.yml` (Python 3.10–3.12) and `tests/test_audit_fixes.py`.
