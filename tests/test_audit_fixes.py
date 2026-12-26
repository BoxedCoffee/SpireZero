from __future__ import annotations

import ast
import builtins
import pathlib
import random
import tempfile
import unittest

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg, get_legal_action_mask
from spirezero.buffer import ReplayBuffer
from spirezero.heuristic import _incoming_damage, get_heuristic_action
from spirezero.lightspeed_env import LightspeedSimEnv, _synthesize_available_commands
from spirezero.mcts import ACTION_SPACE_SIZE, NeuralMCTS, _evaluate_terminal_outcome
from spirezero.tensor_bridge import StateBuffers
from spirezero.trajectory import Transition

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class _MockCloneSim:
    """Minimal deterministic combat simulator supporting clone() for MCTS tests."""

    def __init__(self, *, win_action: int, lose_action: int, state: str = "START") -> None:
        self.win_action = win_action
        self.lose_action = lose_action
        self.state = state
        self.step_calls = 0

    def clone(self) -> "_MockCloneSim":
        return _MockCloneSim(
            win_action=self.win_action,
            lose_action=self.lose_action,
            state=self.state,
        )

    def step(self, action: int) -> None:
        self.step_calls += 1
        if action == self.win_action:
            self.state = "WIN"
        elif action == self.lose_action:
            self.state = "LOSE"

    def get_state_dict(self) -> dict:
        if self.state == "WIN":
            return {
                "screen_type": "COMBAT_REWARD",
                "current_hp": 50,
                "available_commands": ["proceed", "state"],
            }
        if self.state == "LOSE":
            return {
                "screen_type": "GAME_OVER",
                "current_hp": 0,
                "available_commands": ["proceed", "state"],
            }
        return {
            "screen_type": "NONE",
            "current_hp": 50,
            "available_commands": ["play", "end", "state"],
            "combat_state": {
                "player": {"current_hp": 50, "max_hp": 80, "energy": 3, "block": 0, "powers": []},
                "hand": [
                    {"id": "Strike_R", "type": "ATTACK", "cost": 1, "has_target": True, "is_playable": True},
                    {"id": "Defend_R", "type": "SKILL", "cost": 1, "has_target": False, "is_playable": True},
                ],
                "monsters": [
                    {"current_hp": 10, "max_hp": 10, "block": 0, "is_gone": False, "is_dead": False, "half_dead": False},
                ],
                "draw_pile": [],
            },
            "potions": [],
            "relics": [],
        }

    def write_state_v1_into(self, *args) -> None:
        pass

    def write_state_v2_into(self, *args) -> None:
        pass


class _MockBytesSim:
    """Minimal combat simulator WITHOUT clone() — exercises save/load_state_to_bytes fallback."""

    def __init__(self, *, win_action: int, lose_action: int) -> None:
        self.win_action = win_action
        self.lose_action = lose_action
        self.state = "START"

    def save_state_to_bytes(self) -> bytes:
        if self.state != "START":
            raise RuntimeError("not in battle")
        return self.state.encode("utf-8")

    def load_state_from_bytes(self, data: bytes) -> None:
        self.state = data.decode("utf-8")

    def step(self, action: int) -> None:
        if action == self.win_action:
            self.state = "WIN"
        elif action == self.lose_action:
            self.state = "LOSE"

    def get_state_dict(self) -> dict:
        return _MockCloneSim(
            win_action=self.win_action,
            lose_action=self.lose_action,
            state=self.state,
        ).get_state_dict()

    def write_state_v1_into(self, *args) -> None:
        pass

    def write_state_v2_into(self, *args) -> None:
        pass


class TestMCTSAuditFixes(unittest.TestCase):
    def test_terminal_outcome_distinguishes_win_and_loss(self) -> None:
        self.assertEqual(_evaluate_terminal_outcome({"screen_type": "GAME_OVER", "current_hp": 0}), -1.0)
        self.assertEqual(_evaluate_terminal_outcome({"screen_type": "COMBAT_REWARD", "current_hp": 40}), 1.0)
        self.assertEqual(_evaluate_terminal_outcome({"screen_type": "VICTORY", "current_hp": 10}), 1.0)
        hand_select_obs = {
            "screen_type": "HAND_SELECT",
            "current_hp": 40,
            "combat_state": {
                "player": {"current_hp": 40},
                "monsters": [{"current_hp": 15, "is_gone": False, "is_dead": False, "half_dead": False}],
            },
        }
        self.assertIsNone(_evaluate_terminal_outcome(hand_select_obs))

    def test_mcts_clone_prefers_winning_action_over_losing_action(self) -> None:
        win_action = cfg.play_card_index(0, 1)
        lose_action = cfg.end_turn_index
        sim = _MockCloneSim(win_action=win_action, lose_action=lose_action)
        mcts = NeuralMCTS(sim=sim, model=None, c_puct=1.5, dirichlet_epsilon=0.0, rng=random.Random(42))
        root = mcts.run(num_simulations=24)

        self.assertGreater(root.children[win_action].q_value, 0.5)
        self.assertLess(root.children[lose_action].q_value, -0.5)
        self.assertEqual(mcts.select_action(root), win_action)

    def test_mcts_bytes_fallback_prefers_winning_action_over_losing_action(self) -> None:
        win_action = cfg.play_card_index(0, 1)
        lose_action = cfg.end_turn_index
        sim = _MockBytesSim(win_action=win_action, lose_action=lose_action)
        root_bytes = sim.save_state_to_bytes()
        mcts = NeuralMCTS(sim=sim, model=None, c_puct=1.5, dirichlet_epsilon=0.0, rng=random.Random(42))
        root = mcts.run(root_state_bytes=root_bytes, num_simulations=24)

        self.assertGreater(root.children[win_action].q_value, 0.5)
        self.assertLess(root.children[lose_action].q_value, -0.5)
        self.assertEqual(mcts.select_action(root), win_action)

    def test_mcts_accepts_numpy_random_state_rng(self) -> None:
        win_action = cfg.play_card_index(0, 1)
        lose_action = cfg.end_turn_index
        sim = _MockCloneSim(win_action=win_action, lose_action=lose_action)
        mcts = NeuralMCTS(sim=sim, model=None, c_puct=1.5, dirichlet_epsilon=0.25, rng=np.random.RandomState(123))
        root = mcts.run(num_simulations=8)
        self.assertTrue(root.is_expanded)
        self.assertIn(mcts.select_action(root), root.children)

    def test_mcts_lazy_expansion_does_not_step_all_children_on_sim_1(self) -> None:
        win_action = cfg.play_card_index(0, 1)
        lose_action = cfg.end_turn_index
        sim = _MockCloneSim(win_action=win_action, lose_action=lose_action)
        mcts = NeuralMCTS(sim=sim, model=None, c_puct=1.5, dirichlet_epsilon=0.0, rng=random.Random(7))
        root = mcts.run(num_simulations=1)
        self.assertTrue(root.is_expanded)
        self.assertTrue(all(not c.is_materialized and not c.is_terminal for c in root.children.values()))

    def test_mcts_dirichlet_priors_sum_to_one(self) -> None:
        win_action = cfg.play_card_index(0, 1)
        lose_action = cfg.end_turn_index
        sim = _MockCloneSim(win_action=win_action, lose_action=lose_action)
        mcts = NeuralMCTS(sim=sim, model=None, c_puct=1.5, dirichlet_alpha=0.3, dirichlet_epsilon=0.25, rng=random.Random(99))
        root = mcts.run(num_simulations=1)
        total_prior = sum(c.prior_probability for c in root.children.values())
        self.assertAlmostEqual(total_prior, 1.0, places=5)


class TestHeuristicAuditFixes(unittest.TestCase):
    def _combat_obs(self, *, player_hp: int = 50, block: int = 0, hand: list[dict], monsters: list[dict]) -> dict:
        return {
            "screen_type": "NONE",
            "available_commands": ["play", "end", "state"],
            "combat_state": {
                "player": {"current_hp": player_hp, "max_hp": 80, "energy": 3, "block": block, "powers": []},
                "hand": hand,
                "monsters": monsters,
                "draw_pile": [],
            },
            "potions": [],
            "relics": [],
        }

    def test_targets_original_monster_slot_when_slot_0_is_dead(self) -> None:
        obs = self._combat_obs(
            hand=[{"id": "Strike_R", "type": "ATTACK", "cost": 1, "has_target": True, "is_playable": True}],
            monsters=[
                {"current_hp": 0, "is_dead": True, "is_gone": False, "half_dead": False, "intent": "NONE"},
                {"current_hp": 12, "is_dead": False, "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_adjusted_damage": 6, "move_hits": 1},
            ],
        )
        self.assertEqual(get_heuristic_action(obs), cfg.play_card_index(0, 2))

    def test_survive_rule_blocks_before_attacking_when_incoming_is_lethal(self) -> None:
        obs = self._combat_obs(
            player_hp=10,
            block=0,
            hand=[
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "has_target": True, "is_playable": True},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "has_target": False, "is_playable": True},
            ],
            monsters=[
                {"current_hp": 40, "is_dead": False, "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_adjusted_damage": 12, "move_hits": 1},
            ],
        )
        self.assertEqual(get_heuristic_action(obs), cfg.play_card_index(1, cfg.NO_TARGET))

    def test_lethal_rule_finishes_low_hp_monster_over_higher_damage_card(self) -> None:
        obs = self._combat_obs(
            player_hp=50,
            hand=[
                {"id": "Strike_R", "type": "ATTACK", "cost": 1, "has_target": True, "is_playable": True},
                {"id": "Defend_R", "type": "SKILL", "cost": 1, "has_target": False, "is_playable": True},
            ],
            monsters=[
                {"current_hp": 5, "block": 0, "is_dead": False, "is_gone": False, "half_dead": False, "intent": "ATTACK", "move_adjusted_damage": 8, "move_hits": 1},
            ],
        )
        self.assertEqual(get_heuristic_action(obs), cfg.play_card_index(0, 1))

    def test_incoming_damage_ignores_monster_block_and_counts_multihit(self) -> None:
        monsters = [
            {
                "is_gone": False,
                "half_dead": False,
                "is_dead": False,
                "intent": "ATTACK_DEFEND",
                "move_adjusted_damage": 10,
                "move_hits": 3,
                "block": 15,
            }
        ]
        self.assertEqual(_incoming_damage(monsters), 30)


class TestTensorBridgeAndBuffer(unittest.TestCase):
    def test_state_buffers_shapes_and_isolation(self) -> None:
        bufs = StateBuffers.allocate()
        bufs.global_feats[0] = 0.75
        bufs.hand_ids[0] = 42
        snap = bufs.to_cpu_numpy()
        self.assertEqual(snap["global_feats"].shape, (1, 16))
        self.assertEqual(snap["hand_ids"].dtype, np.int64)
        self.assertEqual(snap["reward_card_ids"].shape, (1, 5))
        bufs.global_feats[0] = 0.0
        self.assertAlmostEqual(float(snap["global_feats"][0, 0]), 0.75)

    def test_ring_buffer_overwrites_oldest_and_preserves_legal_mask(self) -> None:
        buf = ReplayBuffer(max_size=3, seed=0)
        dummy_pi = np.zeros((ACTION_SPACE_SIZE,), dtype=np.float32)
        dummy_pi[0] = 1.0
        mask = np.zeros((ACTION_SPACE_SIZE,), dtype=np.bool_)
        mask[0] = True
        mask[1] = True
        for i in range(5):
            buf.add(Transition(state_v1={}, state_v2={}, search_type="mcts", pi=dummy_pi, reward=float(i), legal_mask=mask))
        self.assertEqual(len(buf), 3)
        rewards = sorted(t.reward for t in buf._data)
        self.assertEqual(rewards, [2.0, 3.0, 4.0])
        self.assertTrue(bool(buf._data[0].legal_mask[1]))


class TestLightspeedEnvSynthesisAndActionMaskEdgeCases(unittest.TestCase):
    def test_synthesize_available_commands_for_key_screens(self) -> None:
        self.assertIn("proceed", _synthesize_available_commands({"screen_type": "GAME_OVER"}))
        self.assertIn("cancel", _synthesize_available_commands({"screen_type": "HAND_SELECT", "screen_state": {"can_pick_zero": True}}))
        self.assertIn("choose", _synthesize_available_commands({"screen_type": "MAP"}))
        self.assertIn("skip", _synthesize_available_commands({"screen_type": "CARD_REWARD", "screen_state": {"skip_available": True}}))
        self.assertIn("leave", _synthesize_available_commands({"screen_type": "SHOP_SCREEN", "gold": 0, "screen_state": {}}))

    def test_is_terminal_recognizes_game_over_and_victory(self) -> None:
        env = LightspeedSimEnv()
        self.assertTrue(env.is_terminal({"screen_type": "GAME_OVER"}))
        self.assertTrue(env.is_terminal({"screen_type": "VICTORY"}))
        self.assertTrue(env.is_terminal({"screen_type": "COMPLETE"}))
        self.assertFalse(env.is_terminal({"screen_type": "NONE"}))

    def test_shop_mask_gates_potions_on_empty_slot(self) -> None:
        obs = {
            "screen_type": "SHOP_SCREEN",
            "available_commands": ["choose", "leave", "state"],
            "gold": 200,
            "potions": [
                {"can_use": True, "can_discard": True},
                {"can_use": True, "can_discard": True},
            ],
            "screen_state": {
                "cards": [{"price": 50}],
                "relics": [{"price": 250}],
                "potions": [{"price": 50}],
                "purge_available": True,
                "purge_cost": 75,
            },
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.shop_buy_card_index(0)]))
        self.assertFalse(bool(mask[cfg.shop_buy_relic_index(0)]))
        self.assertFalse(bool(mask[cfg.shop_buy_potion_index(0)]))
        self.assertTrue(bool(mask[cfg.shop_purge_index]))


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for network/checkpoint/PPO tests")
class TestPyTorchAuditFixes(unittest.TestCase):
    def test_legacy_checkpoint_embedding_resize_handles_tied_deck_embed(self) -> None:
        from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict

        legacy = PolicyValueNet(max_card_id=371, max_monster_id=66, max_relic_id=181, max_room_id=10)
        sd = legacy.state_dict()
        current = PolicyValueNet()
        load_policy_value_net_state_dict(current, sd, strict=True)
        self.assertTrue(torch.equal(current.hand_id_embed.weight[:371], sd["hand_id_embed.weight"]))
        self.assertIs(current.deck_id_embed, current.hand_id_embed)

    def test_all_pad_deck_encoder_produces_finite_outputs(self) -> None:
        from spirezero.network import PolicyValueNet

        model = PolicyValueNet()
        model.eval()
        with torch.no_grad():
            logits, val = model(
                global_feats=torch.zeros((2, 16), dtype=torch.float32),
                hand_ids=torch.zeros((2, 20), dtype=torch.long),
                hand_feats=torch.zeros((2, 20, 9), dtype=torch.float32),
                hand_mask=torch.zeros((2, 20), dtype=torch.bool),
                monster_ids=torch.zeros((2, 6), dtype=torch.long),
                monster_feats=torch.zeros((2, 6, 12), dtype=torch.float32),
                monster_mask=torch.zeros((2, 6), dtype=torch.bool),
                deck_ids=torch.zeros((2, 100), dtype=torch.long),
                deck_feats=torch.zeros((2, 100, 4), dtype=torch.float32),
                deck_mask=torch.zeros((2, 100), dtype=torch.bool),
                relic_ids=torch.zeros((2, 50), dtype=torch.long),
                relic_feats=torch.zeros((2, 50, 2), dtype=torch.float32),
                relic_mask=torch.zeros((2, 50), dtype=torch.bool),
                map_ids=torch.zeros((2, 15), dtype=torch.long),
                map_feats=torch.zeros((2, 15, 3), dtype=torch.float32),
                map_mask=torch.zeros((2, 15), dtype=torch.bool),
            )
        self.assertTrue(bool(torch.isfinite(logits).all().item()))
        self.assertTrue(bool(torch.isfinite(val).all().item()))

    def test_checkpoint_atomic_roundtrip_and_compat(self) -> None:
        from spirezero.checkpoint import load_checkpoint_compat, save_checkpoint_atomic
        from spirezero.network import PolicyValueNet

        model = PolicyValueNet()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as tmpdir:
            p = pathlib.Path(tmpdir) / "ckpt.pt"
            save_checkpoint_atomic(p, model=model, optimizer=opt, extra={"version": 7, "step": 42})
            model2 = PolicyValueNet()
            opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            ckpt = load_checkpoint_compat(p, model=model2, optimizer=opt2, lr_override=2e-4)
            self.assertEqual(ckpt["version"], 7)
            self.assertEqual(ckpt["step"], 42)
            self.assertAlmostEqual(opt2.param_groups[0]["lr"], 2e-4)
            self.assertTrue(torch.equal(model.policy_head[0].weight, model2.policy_head[0].weight))

    def test_ppo_win_history_bounded_after_resume_from_list(self) -> None:
        from spirezero.network import PolicyValueNet
        from spirezero.ppo_learner import PPOConfig, PPOLearner

        model = PolicyValueNet()
        learner = PPOLearner(model=model, config=PPOConfig(win_rate_window=4), device=torch.device("cpu"))
        learner.set_win_history([0, 0, 0, 0, 1, 1])
        self.assertEqual(len(learner._win_history), 4)
        self.assertAlmostEqual(learner.win_rate, 0.5)
        learner.record_outcome(True)
        self.assertEqual(len(learner._win_history), 4)
        self.assertAlmostEqual(learner.win_rate, 0.75)

    def test_ppo_update_from_transitions_sparse_legal_mask_finite_grads(self) -> None:
        from spirezero.network import PolicyValueNet
        from spirezero.ppo_learner import PPOConfig, PPOLearner
        from spirezero.self_play_combat import Transition as PPOTransition

        torch.manual_seed(0)
        model = PolicyValueNet()
        learner = PPOLearner(
            model=model,
            config=PPOConfig(epochs_per_batch=1, minibatch_size=2, c_entropy=0.01, c_bc_max=0.1),
            device=torch.device("cpu"),
        )
        before = model.policy_head[0].weight.detach().clone()

        def _make_obs() -> dict[str, torch.Tensor]:
            return {
                "global_feats": torch.zeros((1, 16), dtype=torch.float32),
                "hand_ids": torch.tensor([[1] + [0] * 19], dtype=torch.long),
                "hand_feats": torch.zeros((1, 20, 9), dtype=torch.float32),
                "hand_mask": torch.tensor([[True] + [False] * 19], dtype=torch.bool),
                "monster_ids": torch.tensor([[1] + [0] * 5], dtype=torch.long),
                "monster_feats": torch.zeros((1, 6, 12), dtype=torch.float32),
                "monster_mask": torch.tensor([[True] + [False] * 5], dtype=torch.bool),
                "deck_ids": torch.tensor([[1] + [0] * 99], dtype=torch.long),
                "deck_feats": torch.zeros((1, 100, 4), dtype=torch.float32),
                "deck_mask": torch.tensor([[True] + [False] * 99], dtype=torch.bool),
                "relic_ids": torch.zeros((1, 50), dtype=torch.long),
                "relic_feats": torch.zeros((1, 50, 2), dtype=torch.float32),
                "relic_mask": torch.zeros((1, 50), dtype=torch.bool),
                "map_ids": torch.zeros((1, 15), dtype=torch.long),
                "map_feats": torch.zeros((1, 15, 3), dtype=torch.float32),
                "map_mask": torch.zeros((1, 15), dtype=torch.bool),
            }

        sparse_mask = torch.zeros((ACTION_SPACE_SIZE,), dtype=torch.bool)
        sparse_mask[0] = True
        sparse_mask[5] = True

        transitions = [
            PPOTransition(
                obs_tensors=_make_obs(),
                action=0,
                log_prob=-0.7,
                value=0.1,
                reward=1.0,
                done=True,
                legal_mask=sparse_mask.clone(),
                heuristic_action=0,
            ),
            PPOTransition(
                obs_tensors=_make_obs(),
                action=5,
                log_prob=-0.7,
                value=0.2,
                reward=-1.0,
                done=True,
                legal_mask=sparse_mask.clone(),
                heuristic_action=999,  # invalid/illegal BC target must be skipped cleanly
            ),
        ]
        stats = learner.update_from_transitions(
            transitions=transitions, advantages=[0.9, -1.2], returns=[1.0, -1.0]
        )
        self.assertGreater(learner.step, 0)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))
        self.assertTrue(bool(torch.isfinite(model.policy_head[0].weight).all().item()))
        self.assertFalse(torch.equal(before, model.policy_head[0].weight))

    def test_act1_returns_bootstrap_uses_last_value_when_truncated(self) -> None:
        from spirezero.self_play_act1 import Act1Episode, compute_act1_returns
        from spirezero.self_play_combat import Transition as PPOTransition

        ep = Act1Episode(
            transitions=[
                PPOTransition(
                    obs_tensors={},
                    action=0,
                    log_prob=-0.5,
                    value=0.1,
                    reward=-0.2,
                    done=False,
                    legal_mask=np.ones((ACTION_SPACE_SIZE,), dtype=np.bool_),
                    heuristic_action=0,
                )
            ],
            truncated=True,
            last_value=0.6,
        )
        advs, rets = compute_act1_returns(ep, gamma=0.99, lam=0.97)
        expected_ret = -0.2 + 0.99 * 0.6
        self.assertAlmostEqual(rets[0], expected_ret, places=5)
        self.assertAlmostEqual(advs[0], expected_ret - 0.1, places=5)


class TestStaticAndContractAuditFixes(unittest.TestCase):
    def test_self_play_imports_default_action_space_config(self) -> None:
        src = pathlib.Path("spirezero/self_play.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = any(
            isinstance(n, ast.ImportFrom) and any(a.name == "DEFAULT_ACTION_SPACE_CONFIG" for a in n.names)
            for n in ast.walk(tree)
        )
        self.assertTrue(imported)

    def test_train_act1_greedy_eval_uses_argmax(self) -> None:
        src = pathlib.Path("scripts/train_act1.py").read_text(encoding="utf-8")
        self.assertIn("torch.argmax(logits, dim=-1)", src)
        self.assertNotIn("torch.multinomial(probs, 1)", src)

    def test_eval_scripts_wire_reward_card_ids_and_compat_loader(self) -> None:
        for fname in ("scripts/eval_split_policy.py", "scripts/eval_split_mcts.py"):
            src = pathlib.Path(fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_policy_action")
            kw_names = {a.arg for a in fn.args.kwonlyargs}
            self.assertIn("reward_card_ids", kw_names, f"{fname} missing reward_card_ids param")
            self.assertIn("reward_card_mask", kw_names, f"{fname} missing reward_card_mask param")
        eg = pathlib.Path("scripts/eval_greedy.py").read_text(encoding="utf-8")
        self.assertIn("load_checkpoint_compat", eg)

    def test_modified_modules_have_no_undefined_names(self) -> None:
        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
        targets = (
            "scripts/eval_greedy.py",
            "scripts/eval_mcts.py",
            "scripts/eval_split_mcts.py",
            "scripts/eval_split_policy.py",
            "spirezero/checkpoint.py",
            "spirezero/distributed.py",
            "spirezero/heuristic.py",
            "spirezero/learner.py",
            "spirezero/mcts.py",
            "spirezero/network.py",
            "spirezero/ppo_learner.py",
            "spirezero/self_play.py",
            "spirezero/self_play_act1.py",
            "spirezero/self_play_combat.py",
            "spirezero/self_play_mcts_combat.py",
            "spirezero/tensor_bridge.py",
        )
        for rel in targets:
            src = pathlib.Path(rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            mod_defined = set(builtin_names)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    mod_defined.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for a in node.names:
                        mod_defined.add(a.asname or a.name.split(".")[0])
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        for sub in ast.walk(t):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                mod_defined.add(sub.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    mod_defined.add(node.target.id)
                elif isinstance(node, ast.Try):
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            for a in sub.names:
                                mod_defined.add(a.asname or a.name.split(".")[0])
                        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            mod_defined.add(sub.id)

            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                local = set(mod_defined)
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    local.add(a.arg)
                if node.args.vararg:
                    local.add(node.args.vararg.arg)
                if node.args.kwarg:
                    local.add(node.args.kwarg.arg)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        local.add(sub.id)
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for a in sub.names:
                            local.add(a.asname or a.name.split(".")[0])
                    elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)) and sub is not node:
                        local.add(sub.name)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        local.add(sub.name)
                    elif isinstance(sub, ast.arg):
                        local.add(sub.arg)

                undef: list[tuple[str, int]] = []

                def _visit(n: ast.AST, in_ann: bool = False) -> None:
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and not in_ann:
                        if n.id not in local:
                            undef.append((n.id, n.lineno))
                    for field, val in ast.iter_fields(n):
                        child_ann = in_ann or field in ("annotation", "returns")
                        if isinstance(val, list):
                            for item in val:
                                if isinstance(item, ast.AST):
                                    _visit(item, child_ann)
                        elif isinstance(val, ast.AST):
                            _visit(val, child_ann)

                _visit(node)
                self.assertEqual(undef, [], f"Undefined names in {rel}::{node.name}: {undef}")

    def test_cpp_exposes_clone_and_caches_group_indices(self) -> None:
        cpp = pathlib.Path("sim_build/lightspeed_core.cpp").read_text(encoding="utf-8")
        self.assertIn('.def("clone", &Simulator::clone)', cpp)
        self.assertIn("std::vector<std::size_t> idxs_;", cpp)
        self.assertIn("std::make_shared<sts::Map>(*gc_.map)", cpp)
        self.assertEqual(cpp.count('std::getenv("STS_GROUP_PAR")'), 1)


if __name__ == "__main__":
    unittest.main()
