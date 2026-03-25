from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
