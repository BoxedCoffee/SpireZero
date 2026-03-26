from __future__ import annotations

import unittest

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg
from spirezero.commmod_controller import CommModController

from tests.builders import make_combat_obs


class TestCommModControllerPrepareObs(unittest.TestCase):
    def test_prepare_obs_injects_available_commands(self) -> None:
        controller = CommModController()
        state = make_combat_obs()
        msg = {"in_game": True, "game_state": state, "available_commands": ["end", "play", "state"]}
        out = controller.prepare_obs_v1(msg)
        self.assertIsInstance(out, dict)
        self.assertEqual(out["available_commands"], ["end", "play", "state"])

    def test_prepare_obs_does_not_force_cards_played_to_3_when_missing(self) -> None:
        controller = CommModController()
        state = make_combat_obs()
        del state["combat_state"]["cards_played_this_turn"]
        msg = {"in_game": True, "game_state": state, "available_commands": ["end", "play", "state"]}
        out = controller.prepare_obs_v1(msg)
        self.assertIsInstance(out, dict)
        cps = out["combat_state"].get("cards_played_this_turn")
        self.assertEqual(cps, 0)

    def test_prepare_obs_returns_none_and_resets_when_not_in_game(self) -> None:
        controller = CommModController()
        out = controller.prepare_obs_v1({"in_game": False})
        self.assertIsNone(out)


class TestCommModControllerMapping(unittest.TestCase):
    def test_end_turn_maps_to_end_when_available(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["end", "state"]}
        cmd = controller.action_index_to_command(cfg.end_turn_index, obs)
        self.assertEqual(cmd, "END")

    def test_end_turn_maps_to_cancel_priority_when_end_missing(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["leave", "return", "state"]}
        cmd = controller.action_index_to_command(cfg.end_turn_index, obs)
        self.assertEqual(cmd, "LEAVE")

    def test_boss_skip_maps_to_skip_when_available(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["skip", "state"]}
        cmd = controller.action_index_to_command(cfg.boss_relic_skip_index, obs)
        self.assertEqual(cmd, "SKIP")

    def test_boss_skip_maps_to_return_when_no_cancel_variants(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["choose", "state"]}
        cmd = controller.action_index_to_command(cfg.boss_relic_skip_index, obs)
        self.assertEqual(cmd, "RETURN")

    def test_campfire_maps_to_correct_choice_index(self) -> None:
        controller = CommModController()
        obs = {
            "screen_state": {"rest_options": ["rest", "smith", "recall"]},
            "available_commands": ["choose", "state"],
        }
        cmd = controller.action_index_to_command(cfg.campfire_recall_index(), obs)
        self.assertEqual(cmd, "CHOOSE 2")

    def test_campfire_returns_state_if_option_missing(self) -> None:
        controller = CommModController()
        obs = {
            "screen_state": {"rest_options": ["rest", "smith"]},
            "available_commands": ["choose", "state"],
        }
        cmd = controller.action_index_to_command(cfg.campfire_recall_index(), obs)
        self.assertEqual(cmd, "STATE")

    def test_shop_affordable_card_maps_to_choose_index(self) -> None:
        controller = CommModController()
        obs = {
            "gold": 100,
            "screen_state": {
                "purge_available": False,
                "purge_cost": 75,
                "cards": [{"price": 50}],
                "relics": [],
                "potions": [],
            },
            "available_commands": ["choose", "state"],
        }
        cmd = controller.action_index_to_command(cfg.shop_buy_card_index(0), obs)
        self.assertEqual(cmd, "CHOOSE 0")

    def test_shop_unaffordable_card_maps_to_state(self) -> None:
        controller = CommModController()
        obs = {
            "gold": 10,
            "screen_state": {
                "purge_available": False,
                "purge_cost": 75,
                "cards": [{"price": 50}],
                "relics": [],
                "potions": [],
            },
            "available_commands": ["choose", "state"],
        }
        cmd = controller.action_index_to_command(cfg.shop_buy_card_index(0), obs)
        self.assertEqual(cmd, "STATE")


class TestCommModControllerRecovery(unittest.TestCase):
    def test_recovery_prefers_proceed(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["confirm", "cancel", "state"]}
        self.assertEqual(controller._recovery_command(obs), "PROCEED")

    def test_recovery_falls_back_to_cancel_chain(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["cancel", "state"]}
        self.assertEqual(controller._recovery_command(obs), "CANCEL")

    def test_recovery_returns_state_if_no_known_commands(self) -> None:
        controller = CommModController()
        obs = {"available_commands": ["choose", "state"]}
        self.assertEqual(controller._recovery_command(obs), "STATE")


if __name__ == "__main__":
    unittest.main()
