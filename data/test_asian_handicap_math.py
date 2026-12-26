import math
import unittest

from asian_handicap_math import (
    expected_value,
    kelly_fraction,
    settle_bet,
    settlement_probabilities,
    settlement_state,
    split_line,
)


class AsianHandicapMathTests(unittest.TestCase):
    def test_quarter_lines_split_into_adjacent_integer_and_half_lines(self) -> None:
        self.assertEqual(split_line(-0.25), (-0.5, 0.0))
        self.assertEqual(split_line(0.25), (0.0, 0.5))
        self.assertEqual(split_line(-0.75), (-1.0, -0.5))
        self.assertEqual(split_line(0.75), (0.5, 1.0))
        self.assertEqual(split_line(-0.5), (-0.5,))

    def test_settlement_covers_all_five_states(self) -> None:
        self.assertEqual(settlement_state(2, 0, -0.5, "home"), "full_win")
        self.assertEqual(settlement_state(1, 0, -0.75, "home"), "half_win")
        self.assertEqual(settlement_state(1, 0, -1.0, "home"), "push")
        self.assertEqual(settlement_state(1, 0, -1.25, "home"), "half_loss")
        self.assertEqual(settlement_state(0, 1, -0.5, "home"), "full_loss")

    def test_home_and_away_settlement_are_complements(self) -> None:
        self.assertEqual(settlement_state(0, 0, -0.25, "home"), "half_loss")
        self.assertEqual(settlement_state(0, 0, -0.25, "away"), "half_win")

    def test_settle_bet_returns_profit_multiplier(self) -> None:
        state, payoff = settle_bet(1, 0, -0.75, "home", 1.90)
        self.assertEqual(state, "half_win")
        self.assertAlmostEqual(payoff, 0.45)
        self.assertEqual(settle_bet(1, 0, -1.25, "home", 1.90), ("half_loss", -0.5))

    def test_expected_value_includes_push_and_half_results(self) -> None:
        probabilities = {
            "full_win": 0.30,
            "half_win": 0.10,
            "push": 0.20,
            "half_loss": 0.10,
            "full_loss": 0.30,
        }
        self.assertAlmostEqual(expected_value(probabilities, 2.0), 0.0, places=9)

    def test_multi_outcome_kelly_matches_binary_formula(self) -> None:
        probabilities = {
            "full_win": 0.52,
            "half_win": 0.0,
            "push": 0.0,
            "half_loss": 0.0,
            "full_loss": 0.48,
        }
        expected = (0.52 * 2.10 - 1.0) / (2.10 - 1.0)
        self.assertAlmostEqual(kelly_fraction(probabilities, 2.10), expected, places=8)

    def test_probability_distribution_is_normalized(self) -> None:
        probabilities = settlement_probabilities(1.4, 1.1, -0.25, "home")
        self.assertTrue(math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-9))
        self.assertGreater(probabilities["half_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
