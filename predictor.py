import math
from collections import defaultdict, deque

import numpy as np
import ujson as json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

from data_scraper.open_data import load_matches

ELO_START = 1500
ELO_PROMOTED = 1400      # clubs with no recent top-flight rating
ELO_K = 20
ELO_HOME = 60
ELO_SEASON_CARRY = 0.8   # ratings shrink towards the mean between seasons
WINDOWS = (5, 15)
STATS = ("points", "goals_for", "goals_against", "sot_for", "sot_against", "shots_for", "shots_against")

FEATURES = ["elo_diff"] + [
    f"{side}_{stat}_{window}" for side in ("home", "away") for window in WINDOWS for stat in STATS
]
CLASSES = [-1, 0, 1]     # away win, draw, home win


class TeamState:
    """What is known about every team before the next match is played."""

    def __init__(self):
        self.elo = {}
        self.history = defaultdict(lambda: deque(maxlen=max(WINDOWS)))
        self.season = None

    def start_season(self, season):
        if self.season is not None and season != self.season:
            self.elo = {t: ELO_START + ELO_SEASON_CARRY * (e - ELO_START) for t, e in self.elo.items()}
        self.season = season

    def rating(self, team):
        return self.elo.get(team, ELO_PROMOTED)

    def features(self, home, away):
        row = {"elo_diff": self.rating(home) + ELO_HOME - self.rating(away)}
        for side, team in (("home", home), ("away", away)):
            for window in WINDOWS:
                matches = list(self.history[team])[-window:]
                for i, stat in enumerate(STATS):
                    values = [m[i] for m in matches if not math.isnan(m[i])]
                    row[f"{side}_{stat}_{window}"] = sum(values) / len(values) if values else np.nan
        return row

    def update(self, m):
        goals = m.FTHG - m.FTAG
        expected = 1 / (1 + 10 ** (-(self.rating(m.HomeTeam) + ELO_HOME - self.rating(m.AwayTeam)) / 400))
        change = ELO_K * math.log(abs(goals) + math.e - 1) * ((np.sign(goals) + 1) / 2 - expected)
        self.elo[m.HomeTeam], self.elo[m.AwayTeam] = (
            self.rating(m.HomeTeam) + change, self.rating(m.AwayTeam) - change)
        points = {1: (3, 0), 0: (1, 1), -1: (0, 3)}[int(np.sign(goals))]
        self.history[m.HomeTeam].append((points[0], m.FTHG, m.FTAG, m.HST, m.AST, m.HS, m.AS))
        self.history[m.AwayTeam].append((points[1], m.FTAG, m.FTHG, m.AST, m.HST, m.AS, m.HS))


def build_features(matches):
    """One row per match, using only matches from earlier dates. Returns the rows and the final state."""
    state = TeamState()
    rows = []
    for _, day in matches.groupby("Date", sort=True):
        state.start_season(day["season"].iloc[0])
        played = list(day.itertuples(index=False))
        rows += [state.features(m.HomeTeam, m.AwayTeam) for m in played]
        for m in played:
            state.update(m)
    return pd.DataFrame(rows, columns=FEATURES, index=matches.index), state


class MatchModel:
    """Result probabilities (gradient boosting blended with logistic regression) and expected goals."""

    def __init__(self):
        self.boosting = GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.03, max_depth=2, min_samples_leaf=40, subsample=0.7, random_state=42)
        self.logistic = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
        self.home_goals = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0))
        self.away_goals = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0))

    def fit(self, X, matches):
        self.fill = X.mean()
        X = X.fillna(self.fill)
        result = np.sign(matches["FTHG"] - matches["FTAG"]).astype(int)
        self.boosting.fit(X, result)
        self.logistic.fit(X, result)
        self.home_goals.fit(X, matches["FTHG"])
        self.away_goals.fit(X, matches["FTAG"])
        return self

    def predict_proba(self, X):
        X = X.fillna(self.fill)
        return (self.boosting.predict_proba(X) + self.logistic.predict_proba(X)) / 2

    def expected_goals(self, X):
        X = X.fillna(self.fill)
        return self.home_goals.predict(X), self.away_goals.predict(X)


def likely_score(home_xg, away_xg, outcome, max_goals=6):
    """Most likely exact score that agrees with the predicted outcome."""
    def poisson(k, mean):
        return math.exp(-mean) * mean ** k / math.factorial(k)
    scores = [(poisson(h, home_xg) * poisson(a, away_xg), h, a)
              for h in range(max_goals + 1) for a in range(max_goals + 1) if np.sign(h - a) == outcome]
    return max(scores)[1:]


def training_rows(matches):
    # The first season only warms up the ratings and rolling averages.
    return matches["season"] > matches["season"].min()


def evaluate(matches, test_seasons):
    """Train on the seasons before each test season and score that season."""
    X, _ = build_features(matches)
    usable = training_rows(matches)
    truth, probs, base = [], [], []
    for season in test_seasons:
        train = usable & (matches["season"] < season)
        test = matches["season"] == season
        model = MatchModel().fit(X[train], matches[train])
        probs.append(model.predict_proba(X[test]))
        truth.append(np.sign(matches[test]["FTHG"] - matches[test]["FTAG"]).astype(int))
        past = np.sign(matches[train]["FTHG"] - matches[train]["FTAG"])
        base.append(np.tile([(past == c).mean() for c in CLASSES], (int(test.sum()), 1)))
    truth, probs, base = np.concatenate(truth), np.vstack(probs), np.vstack(base)
    return {
        "matches": len(truth),
        "accuracy": accuracy_score(truth, np.array(CLASSES)[probs.argmax(axis=1)]),
        "always_home": float((truth == 1).mean()),
        "log_loss": log_loss(truth, probs, labels=CLASSES),
        "base_log_loss": log_loss(truth, base, labels=CLASSES),
    }


def predict_matches(fixtures, matches=None):
    """Predict a list of (home, away) pairs from everything played so far."""
    matches = load_matches() if matches is None else matches
    X, state = build_features(matches)
    known = set(get_teams_from_season(matches["season"].max(), matches))
    unknown = {team for pair in fixtures for team in pair} - known
    if unknown:
        raise ValueError(f"Unknown teams: {sorted(unknown)}")

    usable = training_rows(matches)
    model = MatchModel().fit(X[usable], matches[usable])
    X_new = pd.DataFrame([state.features(home, away) for home, away in fixtures], columns=FEATURES)
    probs = model.predict_proba(X_new)
    home_xg, away_xg = model.expected_goals(X_new)

    predictions = []
    for (home, away), p, hx, ax in zip(fixtures, probs, home_xg, away_xg):
        outcome = CLASSES[int(p.argmax())]
        predictions.append({
            "home_team": home,
            "away_team": away,
            "prediction": outcome,
            "probabilities": {"home_win": float(p[2]), "away_win": float(p[0]), "draw": float(p[1])},
            "expected_goals": [float(hx), float(ax)],
            "score": list(likely_score(hx, ax, outcome)),
        })
    return predictions


def get_teams_from_season(season=None, matches=None):
    matches = load_matches() if matches is None else matches
    season = matches["season"].max() if season is None else season
    season_data = matches[matches["season"] == season]
    return np.union1d(season_data["HomeTeam"].unique(), season_data["AwayTeam"].unique())


def print_prediction(data):
    print(f"{data['home_team']} (Home) Win - {data['probabilities']['home_win'] * 100:.2f}%")
    print(f"{data['away_team']} (Away) Win - {data['probabilities']['away_win'] * 100:.2f}%")
    print(f"Draw - {data['probabilities']['draw'] * 100:.2f}%")
    if "score" in data:
        print(f"Likely score - {data['score'][0]}-{data['score'][1]}")
    print("")


def predictor(home_team, away_team):
    prediction = predict_matches([(home_team, away_team)])[0]
    print("")
    print_prediction(prediction)
    with open("previous_prediction.json", "w+") as file:
        json.dump(prediction, file)


def output_previous_prediction():
    try:
        with open("previous_prediction.json", "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        print("No previous prediction found.")
        return
    print("\nPrevious Prediction:")
    print_prediction(data)
