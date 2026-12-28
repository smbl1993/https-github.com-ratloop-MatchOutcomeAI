import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_scraper.open_data import load_matches
from predictor import CLASSES, build_features, likely_score, predict_matches


class PredictorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matches = load_matches()

    def test_features_ignore_the_match_itself_and_later_ones(self):
        matches = self.matches[self.matches["season"] >= 2025].reset_index(drop=True)
        cut = matches["Date"].iloc[300]
        changed = matches.copy()
        later = changed["Date"] >= cut
        changed.loc[later, ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]] = [9, 0, 50, 0, 40, 0]
        before, _ = build_features(matches)
        after, _ = build_features(changed)
        upto = matches["Date"] <= cut
        pd.testing.assert_frame_equal(before[upto], after[upto])
        self.assertFalse(before[~upto].equals(after[~upto]))

    def test_no_duplicate_matches_and_full_seasons(self):
        self.assertFalse(self.matches.duplicated(["season", "HomeTeam", "AwayTeam"]).any())
        sizes = self.matches.groupby("season").size()
        self.assertTrue((sizes.iloc[:-1] == 380).all(), sizes)

    def test_likely_score_agrees_with_outcome(self):
        for outcome in CLASSES:
            home, away = likely_score(1.4, 1.2, outcome)
            self.assertEqual(np.sign(home - away), outcome)

    def test_predictions_are_probabilities(self):
        prediction = predict_matches([("Arsenal", "Chelsea")], self.matches)[0]
        self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1)

    def test_unknown_team_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_matches([("Arsenal", "Nowhere")], self.matches)


if __name__ == "__main__":
    unittest.main()
