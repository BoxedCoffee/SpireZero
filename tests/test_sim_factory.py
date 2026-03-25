from __future__ import annotations

import unittest


class TestSimFactory(unittest.TestCase):
    def test_imports(self) -> None:
        from spirezero.sim_factory import make_sim

        self.assertIsNotNone(make_sim)

    def test_conquer_env_backcompat(self) -> None:
        from spirezero.conquer_env import make_sim

        self.assertIsNotNone(make_sim)


if __name__ == "__main__":
    unittest.main()
