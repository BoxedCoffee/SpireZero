from __future__ import annotations

import unittest

from spirezero.lightspeed_env import LightspeedSimEnv


class TestSimEnvTerminal(unittest.TestCase):
    def test_is_terminal_game_over(self) -> None:
        env = LightspeedSimEnv()
        self.assertTrue(env.is_terminal({"screen_type": "GAME_OVER"}))

    def test_is_terminal_false_in_combat(self) -> None:
        env = LightspeedSimEnv()
        self.assertFalse(env.is_terminal({"screen_type": "NONE", "combat_state": {}}))

    def test_is_terminal_false_on_map(self) -> None:
        env = LightspeedSimEnv()
        self.assertFalse(env.is_terminal({"screen_type": "MAP"}))


if __name__ == "__main__":
    unittest.main()
