from __future__ import annotations

import unittest

from spirezero.cards_played_tracker import CardsPlayedTracker

from tests.builders import make_card, make_combat_obs


class TestCardsPlayedTracker(unittest.TestCase):
    def test_increments_when_hand_shrinks(self) -> None:
        t = CardsPlayedTracker()
        t.update(make_combat_obs(hand=[make_card()] * 3), action_was_play=False)
        t.update(make_combat_obs(hand=[make_card()] * 2), action_was_play=True)
        self.assertEqual(t.get_count(normality_active=False), 1)

    def test_resets_on_turn_change(self) -> None:
        t = CardsPlayedTracker()
        obs1 = make_combat_obs(hand=[make_card()] * 3)
        obs1["combat_state"]["turn"] = 1
        t.update(obs1, action_was_play=False)

        obs2 = make_combat_obs(hand=[make_card()] * 2)
        obs2["combat_state"]["turn"] = 1
        t.update(obs2, action_was_play=True)
        self.assertEqual(t.get_count(normality_active=False), 1)

        obs3 = make_combat_obs(hand=[make_card()] * 5)
        obs3["combat_state"]["turn"] = 2
        t.update(obs3, action_was_play=False)
        self.assertEqual(t.get_count(normality_active=False), 0)

    def test_uncertain_clamps_under_normality(self) -> None:
        t = CardsPlayedTracker()
        t.update(make_combat_obs(hand=[make_card()] * 2), action_was_play=False)
        t.update(make_combat_obs(hand=[make_card()] * 2), action_was_play=True)
        self.assertEqual(t.get_count(normality_active=True), 3)
        self.assertEqual(t.get_count(normality_active=False), 0)


if __name__ == "__main__":
    unittest.main()
