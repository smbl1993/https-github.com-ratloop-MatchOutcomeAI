"""Premier League results from the public football-datasets repository (PDDL licence, no API key)."""
import glob
import os

import pandas as pd
import requests

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "open_datasets", "epl")
SOURCE = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/premier-league"
KEY = ["season", "HomeTeam", "AwayTeam"]


def season_of(date):
    """Year in which the season of a match started."""
    return date.year if date.month >= 8 else date.year - 1


def update_season(start_year):
    """Download the latest file of one season, e.g. 2026 for 2026/27."""
    name = f"season-{start_year % 100:02d}{(start_year + 1) % 100:02d}.csv"
    response = requests.get(f"{SOURCE}/{name}", timeout=30)
    response.raise_for_status()
    if not response.text.startswith("Date,HomeTeam"):
        raise ValueError(f"Unexpected content for {name}")
    with open(os.path.join(DATA_DIR, name), "w", newline="") as file:
        file.write(response.text)


def load_matches(data_dir=DATA_DIR):
    """All matches, oldest first.

    recent_results.csv holds results the public source does not have yet; once
    the source has a match, its row (which includes shots) wins.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "season-*.csv")))
    recent = os.path.join(data_dir, "recent_results.csv")
    if os.path.exists(recent):
        files.append(recent)
    data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"])
    data["season"] = data["Date"].apply(season_of)
    data = data.dropna(subset=["FTHG", "FTAG"]).drop_duplicates(KEY, keep="first")
    return data.sort_values(["Date", "HomeTeam"], kind="stable").reset_index(drop=True)
