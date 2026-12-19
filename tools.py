"""Shared data preparation and models for the app and the Keras notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss

DATA = Path(__file__).parent / "data"
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
ODDS = ["AvgCH", "AvgCD", "AvgCA"]
COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + ODDS
FEATURES = {
    "Odds only": ["MarketLogit"],
    "Form only": ["FormGap"],
    "Odds + form": ["MarketLogit", "FormGap"],
}


def market_probability(home, draw, away):
    """Convert decimal odds to probabilities and remove the margin proportionally."""
    return (1 / home) / (1 / home + 1 / draw + 1 / away)


def add_form(season):
    """Average points from up to five earlier league games, home and away."""
    history = {}
    home_form, away_form = [], []
    home_results, away_results = [], []
    letter = {3: "W", 1: "D", 0: "L"}
    for match in season.itertuples():
        home = history.setdefault(match.HomeTeam, [])
        away = history.setdefault(match.AwayTeam, [])
        # With no previous games, use one point (a draw) for either team.
        home_form.append(np.mean(home[-5:]) if home else 1.0)
        away_form.append(np.mean(away[-5:]) if away else 1.0)
        # Show exactly the same games in the replay, oldest first.
        home_results.append("".join(letter[p] for p in home[-5:]))
        away_results.append("".join(letter[p] for p in away[-5:]))

        # Only now can the result enter the history for future matches.
        home.append({"H": 3, "D": 1, "A": 0}[match.FTR])
        away.append({"H": 0, "D": 1, "A": 3}[match.FTR])
    season["HomeForm"] = home_form
    season["AwayForm"] = away_form
    season["FormGap"] = season.HomeForm - season.AwayForm
    season["HomeResults"] = home_results
    season["AwayResults"] = away_results
    return season


def load_data():
    seasons = []
    for code in SEASONS:
        # Keep the same columns across files, ignoring unused bookmaker fields.
        df = pd.read_csv(DATA / f"E0_{code}.csv", usecols=COLUMNS)
        df["Season"] = f"20{code[:2]}/{code[2:]}"
        # Parse day-first dates and sort before taking the previous five games.
        df["Date"] = pd.to_datetime(df.Date, format="%d/%m/%Y")
        df = df.sort_values("Date", kind="stable").reset_index(drop=True)
        # Strip spaces so labels for the same club or result match across rows.
        for column in ["HomeTeam", "AwayTeam", "FTR"]:
            df[column] = df[column].str.strip()

        # Stop on bad records instead of quietly losing games or inventing prices.
        if df.isna().any().any() or (df[ODDS] <= 1).any().any():
            raise ValueError(f"{code}: missing value or invalid decimal odds")
        if len(df) != 380 or df.duplicated(["HomeTeam", "AwayTeam"]).any():
            raise ValueError(f"{code}: incomplete or duplicate fixtures")
        goals = df[["FTHG", "FTAG"]]
        if (goals < 0).any().any() or (goals % 1 != 0).any().any():
            raise ValueError(f"{code}: invalid goal count")

        # Check the result against the score before creating the binary target.
        df["GoalDiff"] = df.FTHG - df.FTAG
        expected = np.sign(df.GoalDiff).map({1: "H", 0: "D", -1: "A"})
        if not expected.eq(df.FTR).all():
            raise ValueError(f"{code}: score and result disagree")
        df["HomeWin"] = (df.FTR == "H").astype(int)
        df["Market"] = market_probability(df.AvgCH, df.AvgCD, df.AvgCA)
        # Logistic regression works on log odds. A value of zero means 50%.
        df["MarketLogit"] = np.log(df.Market / (1 - df.Market))
        seasons.append(add_form(df))
    return pd.concat(seasons, ignore_index=True)


def split_data(data):
    newest = data.Season == "2025/26"
    return data[~newest], data[newest]


def score(actual, probability):
    return {
        "Brier": brier_score_loss(actual, probability),
        "Accuracy": accuracy_score(actual, probability >= 0.5),
    }


def train_models(train):
    # Choose the logistic model on the last training season, before the final test.
    validation = train.Season == "2024/25"
    earlier, valid = train[~validation], train[validation]
    errors, models = {}, {}
    for name, columns in FEATURES.items():
        model = LogisticRegression()
        model.fit(earlier[columns], earlier.HomeWin)
        p = model.predict_proba(valid[columns])[:, 1]
        errors[name] = brier_score_loss(valid.HomeWin, p)
        # Refit on six seasons for the forecast.
        models[name] = model.fit(train[columns], train.HomeWin)
    best = min(errors, key=errors.get)
    return models, best, errors


def evaluate(train, test, models):
    dummy = DummyClassifier(strategy="prior").fit(train[["Market"]], train.HomeWin)
    probabilities = {
        "Constant baseline": dummy.predict_proba(test[["Market"]])[:, 1],
        "Market average": test.Market.to_numpy(),
    }
    for name, model in models.items():
        probabilities[name] = model.predict_proba(test[FEATURES[name]])[:, 1]
    return pd.DataFrame({name: score(test.HomeWin, p)
                         for name, p in probabilities.items()}).T
