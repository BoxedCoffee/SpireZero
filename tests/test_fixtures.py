from __future__ import annotations

import unittest

from spirezero.fixtures import normalize_and_hash

from tests.builders import make_card, make_combat_obs


class TestNormalizeAndHash(unittest.TestCase):
    def test_same_obs_same_hash(self) -> None:
        obs = make_combat_obs()
        self.assertEqual(normalize_and_hash(obs), normalize_and_hash(obs))

    def test_different_energy_different_hash(self) -> None:
        self.assertNotEqual(
            normalize_and_hash(make_combat_obs(energy=3)),
            normalize_and_hash(make_combat_obs(energy=2)),
        )

    def test_seed_count_does_not_affect_hash(self) -> None:
        obs1 = make_combat_obs()
        obs2 = {**make_combat_obs(), "seed_count_card": 9999}
        self.assertEqual(normalize_and_hash(obs1), normalize_and_hash(obs2))

    def test_uuid_in_hand_does_not_affect_hash(self) -> None:
        obs1 = make_combat_obs(hand=[make_card()])
        obs2 = make_combat_obs(hand=[{**make_card(), "uuid": "abc-123"}])
        self.assertEqual(normalize_and_hash(obs1), normalize_and_hash(obs2))

    def test_relic_order_does_not_affect_hash(self) -> None:
        obs1 = make_combat_obs(relics=[{"id": "Burning Blood", "counter": -1}, {"id": "Akabeko", "counter": -1}])
        obs2 = make_combat_obs(relics=[{"id": "Akabeko", "counter": -1}, {"id": "Burning Blood", "counter": -1}])
        self.assertEqual(normalize_and_hash(obs1), normalize_and_hash(obs2))

    def test_available_command_order_does_not_affect_hash(self) -> None:
        obs1 = make_combat_obs(available_commands=["state", "play", "end"])
        obs2 = make_combat_obs(available_commands=["end", "state", "play"])
        self.assertEqual(normalize_and_hash(obs1), normalize_and_hash(obs2))


if __name__ == "__main__":
    unittest.main()
