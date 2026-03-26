from __future__ import annotations

import unittest

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg
from spirezero.action_mask import get_legal_action_mask

from tests.builders import make_card, make_combat_obs, make_monster, make_power, make_relic


class TestActionMaskCombat(unittest.TestCase):
    def test_missing_available_commands_raises(self) -> None:
        obs = make_combat_obs()
        del obs["available_commands"]
        with self.assertRaises(ValueError):
            get_legal_action_mask(obs)

    def test_attack_card_legal_against_alive_monster(self) -> None:
        obs = make_combat_obs(hand=[make_card(has_target=True)])
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.play_card_index(0, 1)]))

    def test_no_target_card_uses_no_target(self) -> None:
        obs = make_combat_obs(hand=[make_card(has_target=False, type="SKILL")])
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.play_card_index(0, cfg.NO_TARGET)]))
        self.assertFalse(bool(mask[cfg.play_card_index(0, 1)]))

    def test_unplayable_card_is_illegal(self) -> None:
        obs = make_combat_obs(hand=[make_card(is_playable=False)])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_end_turn_always_legal(self) -> None:
        mask = get_legal_action_mask(make_combat_obs())
        self.assertTrue(bool(mask[cfg.end_turn_index]))

    def test_dead_monster_not_targetable(self) -> None:
        obs = make_combat_obs(hand=[make_card(has_target=True)], monsters=[make_monster(is_gone=True)])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_half_dead_monster_not_targetable(self) -> None:
        obs = make_combat_obs(hand=[make_card(has_target=True)], monsters=[make_monster(half_dead=True)])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_multi_monster_targeting(self) -> None:
        obs = make_combat_obs(
            hand=[make_card(has_target=True)],
            monsters=[make_monster(id="A"), make_monster(id="B")],
        )
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.play_card_index(0, 1)]))
        self.assertTrue(bool(mask[cfg.play_card_index(0, 2)]))

    def test_entangled_blocks_attack_cards(self) -> None:
        obs = make_combat_obs(hand=[make_card(type="ATTACK")], powers=[make_power(id="Entangled")])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_clash_requires_all_attacks(self) -> None:
        obs = make_combat_obs(
            hand=[
                make_card(id="Clash", is_playable=None),
                make_card(type="SKILL", is_playable=None),
            ]
        )
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_grand_finale_requires_empty_draw_pile(self) -> None:
        obs = make_combat_obs(
            hand=[make_card(id="Grand Finale", has_target=False, is_playable=None)],
            draw_pile=[make_card(is_playable=None)],
        )
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_status_card_requires_medical_kit(self) -> None:
        obs = make_combat_obs(hand=[make_card(type="STATUS", has_target=False, is_playable=None)])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

        obs2 = make_combat_obs(
            hand=[make_card(type="STATUS", has_target=False, is_playable=None)],
            relics=[make_relic(id="Medical Kit")],
        )
        mask2 = get_legal_action_mask(obs2)
        self.assertTrue(bool(mask2[cfg.play_card_index(0, cfg.NO_TARGET)]))

    def test_curse_card_requires_blue_candle(self) -> None:
        obs = make_combat_obs(hand=[make_card(type="CURSE", has_target=False, is_playable=None)])
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

        obs2 = make_combat_obs(
            hand=[make_card(type="CURSE", has_target=False, is_playable=None)],
            relics=[make_relic(id="Blue Candle")],
        )
        mask2 = get_legal_action_mask(obs2)
        self.assertTrue(bool(mask2[cfg.play_card_index(0, cfg.NO_TARGET)]))

    def test_potion_targeting(self) -> None:
        from tests.builders import make_potion

        obs = make_combat_obs(
            potions=[make_potion(requires_target=True)],
            monsters=[make_monster(id="A"), make_monster(id="B")],
        )
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.use_potion_index(0, 1)]))
        self.assertTrue(bool(mask[cfg.use_potion_index(0, 2)]))
        self.assertFalse(bool(mask[cfg.use_potion_index(0, cfg.NO_TARGET)]))


class TestActionMaskNormality(unittest.TestCase):
    def test_normality_blocks_4th_play(self) -> None:
        obs = make_combat_obs(
            hand=[make_card()],
            powers=[make_power(id="Normality")],
            cards_played_this_turn=3,
        )
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)

    def test_normality_allows_3rd_play(self) -> None:
        obs = make_combat_obs(
            hand=[make_card()],
            powers=[make_power(id="Normality")],
            cards_played_this_turn=2,
        )
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.play_card_index(0, 1)]))

    def test_normality_missing_field_is_fail_safe(self) -> None:
        obs = make_combat_obs(hand=[make_card()], powers=[make_power(id="Normality")])
        del obs["combat_state"]["cards_played_this_turn"]
        mask = get_legal_action_mask(obs)
        legal = any(bool(mask[cfg.play_card_index(0, t)]) for t in range(cfg.num_targets))
        self.assertFalse(legal)


class TestActionMaskRelics(unittest.TestCase):
    def test_sozu_blocks_potion_reward(self) -> None:
        obs = {
            "screen_type": "COMBAT_REWARD",
            "screen_state": {
                "rewards": [
                    {"reward_type": "GOLD"},
                    {"reward_type": "POTION"},
                    {"reward_type": "CARD"},
                ]
            },
            "available_commands": ["choose", "proceed", "state"],
            "gold": 99,
            "keys": {"ruby": False},
            "relics": [make_relic(id="Sozu")],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.combat_reward_index(0)]))
        self.assertFalse(bool(mask[cfg.combat_reward_index(1)]))
        self.assertTrue(bool(mask[cfg.combat_reward_index(2)]))


class TestActionMaskCampfire(unittest.TestCase):
    def test_recall_requires_missing_ruby_key(self) -> None:
        obs = {
            "screen_type": "REST",
            "screen_state": {"rest_options": ["rest", "recall"]},
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.campfire_recall_index()]))

        obs2 = dict(obs)
        obs2["keys"] = {"ruby": True}
        mask2 = get_legal_action_mask(obs2)
        self.assertFalse(bool(mask2[cfg.campfire_recall_index()]))


class TestActionMaskBossRelic(unittest.TestCase):
    def test_boss_relic_skip_requires_command(self) -> None:
        obs = {
            "screen_type": "BOSS_REWARD",
            "screen_state": {"relics": [{"id": "A"}, {"id": "B"}]},
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertFalse(bool(mask[cfg.boss_relic_skip()]))

        obs2 = dict(obs)
        obs2["available_commands"] = ["choose", "skip", "state"]
        mask2 = get_legal_action_mask(obs2)
        self.assertTrue(bool(mask2[cfg.boss_relic_skip()]))


class TestActionMaskHandSelect(unittest.TestCase):
    def test_hand_select_enables_choose_slots(self) -> None:
        obs = {
            "screen_type": "HAND_SELECT",
            "screen_state": {
                "hand": [{"id": "Strike_R"}, {"id": "Defend_R"}, {"id": "Bash"}],
                "can_pick_zero": False,
            },
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.generic_choose_index(0)]))
        self.assertTrue(bool(mask[cfg.generic_choose_index(1)]))
        self.assertTrue(bool(mask[cfg.generic_choose_index(2)]))
        self.assertFalse(bool(mask[cfg.generic_proceed()]))

    def test_hand_select_can_pick_zero_enables_cancel(self) -> None:
        obs = {
            "screen_type": "HAND_SELECT",
            "screen_state": {
                "hand": [{"id": "Strike_R"}],
                "can_pick_zero": True,
            },
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.generic_cancel()]))

    def test_hand_select_confirm_command_enables_proceed(self) -> None:
        obs = {
            "screen_type": "HAND_SELECT",
            "screen_state": {
                "hand": [{"id": "Strike_R"}],
                "can_pick_zero": False,
            },
            "available_commands": ["choose", "confirm", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.generic_proceed()]))


class TestActionMaskGrid(unittest.TestCase):
    def test_grid_select_available_when_under_limit(self) -> None:
        obs = {
            "screen_type": "GRID",
            "screen_state": {
                "cards": [{"uuid": 10}, {"uuid": 20}, {"uuid": 30}],
                "selected_cards": [{"uuid": 10}],
                "num_cards": 2,
                "any_number": False,
                "confirm_up": False,
            },
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertFalse(bool(mask[cfg.grid_select_index(0)]))
        self.assertTrue(bool(mask[cfg.grid_select_index(1)]))
        self.assertTrue(bool(mask[cfg.grid_select_index(2)]))

    def test_grid_blocks_new_selection_when_limit_reached(self) -> None:
        obs = {
            "screen_type": "GRID",
            "screen_state": {
                "cards": [{"uuid": 10}, {"uuid": 20}, {"uuid": 30}],
                "selected_cards": [{"uuid": 10}, {"uuid": 20}],
                "num_cards": 2,
                "any_number": False,
                "confirm_up": False,
            },
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertFalse(bool(mask[cfg.grid_select_index(2)]))

    def test_grid_confirm_enabled_when_confirm_up(self) -> None:
        obs = {
            "screen_type": "GRID",
            "screen_state": {
                "cards": [{"uuid": 10}],
                "selected_cards": [{"uuid": 10}],
                "num_cards": 1,
                "any_number": False,
                "confirm_up": True,
            },
            "available_commands": ["choose", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.grid_confirm_index]))

    def test_grid_confirm_enabled_by_command(self) -> None:
        obs = {
            "screen_type": "GRID",
            "screen_state": {
                "cards": [{"uuid": 10}],
                "selected_cards": [],
                "num_cards": 1,
                "any_number": False,
                "confirm_up": False,
            },
            "available_commands": ["choose", "confirm", "state"],
            "gold": 0,
            "keys": {"ruby": False},
            "relics": [],
            "potions": [],
        }
        mask = get_legal_action_mask(obs)
        self.assertTrue(bool(mask[cfg.grid_confirm_index]))


if __name__ == "__main__":
    unittest.main()
