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


if __name__ == "__main__":
    unittest.main()
