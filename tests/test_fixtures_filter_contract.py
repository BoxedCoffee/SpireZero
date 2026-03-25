from __future__ import annotations

import unittest

from spirezero.fixtures import filter_hash_obs_v1, filter_strict_obs_v1

from tests.builders import make_combat_obs


class TestFixturesFilterContract(unittest.TestCase):
    def test_seed_count_preserved_in_strict_filter(self) -> None:
        obs = {**make_combat_obs(), "seed_count_card": 7}
        out = filter_strict_obs_v1(obs)
        self.assertEqual(out.get("seed_count_card"), 7)

    def test_seed_count_stripped_in_hash_filter(self) -> None:
        obs = {**make_combat_obs(), "seed_count_card": 7}
        out = filter_hash_obs_v1(obs)
        self.assertNotIn("seed_count_card", out)


if __name__ == "__main__":
    unittest.main()
