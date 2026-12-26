import unittest

import handicap_independent_diverse_model_probe as probe


class DiverseModelProbeTests(unittest.TestCase):
    def test_time_parts_supports_full_and_short_match_times(self) -> None:
        self.assertEqual(probe._time_parts({"match_time": "2026-07-25 21:00:00"}), (7, 21))
        self.assertEqual(probe._time_parts({"match_time": "07-25 21:00"}), (7, 21))

    def test_feature_payload_excludes_settlement_and_final_strategy_fields(self) -> None:
        row = {
            "match_time": "07-25 21:00",
            "league": "Test",
            "home_team": "Home",
            "away_team": "Away",
            "handicap_line": -0.5,
            "handicap_initial_line": -0.25,
            "handicap_home_odds": 1.91,
            "handicap_away_odds": 1.95,
            "handicap_actual_result": "home",
            "actual_score": "2:0",
            "handicap_recommendation": "主推",
            "recommended_outcome": "home",
        }
        features = probe.categorical_features(row)
        serialized = " ".join(str(value) for value in features.values())
        self.assertNotIn("2:0", serialized)
        self.assertNotIn("主推", serialized)
        self.assertNotIn("handicap_actual_result", features)
        self.assertNotIn("recommended_outcome", features)

    def test_action_specs_have_no_warmup_or_current_issue_quota(self) -> None:
        specs = probe.action_specs(probe.model_specs())
        self.assertTrue(specs)
        self.assertTrue(all(spec.target_share >= 0.70 for spec in specs))
        self.assertTrue(all(not hasattr(spec, "warmup") for spec in specs))
        self.assertTrue(all(not hasattr(spec, "quota") for spec in specs))


if __name__ == "__main__":
    unittest.main()
