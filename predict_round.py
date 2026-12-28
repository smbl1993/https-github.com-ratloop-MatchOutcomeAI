"""Predict every match of a fixtures file: python predict_round.py data/fixtures/2026_round_18.csv"""
import sys

import pandas as pd

from predictor import predict_matches


def predict_round(path):
    fixtures = pd.read_csv(path)
    rows = []
    for p in predict_matches(list(zip(fixtures["home_team"], fixtures["away_team"]))):
        chances = p["probabilities"]
        rows.append({
            "home_team": p["home_team"], "away_team": p["away_team"],
            "home_win": round(chances["home_win"] * 100, 1),
            "draw": round(chances["draw"] * 100, 1),
            "away_win": round(chances["away_win"] * 100, 1),
            "home_xg": round(p["expected_goals"][0], 2), "away_xg": round(p["expected_goals"][1], 2),
            "score": "-".join(map(str, p["score"])),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(predict_round(sys.argv[1]).to_string(index=False))
