"""Two short demos using the models already fitted in tools.py."""
import numpy as np
import pandas as pd
import streamlit as st

from tools import FEATURES, market_probability


def show_prediction(probability, market):
    left, right = st.columns(2)
    left.metric("Model · home win", f"{probability:.2%}")
    right.metric("Market · home win", f"{market:.2%}")
    st.progress(float(probability))
    call = "a home win" if probability >= 0.5 else "a draw or an away win"
    st.write(f"At a 50% threshold the model predicts **{call}**.")


def show_form(results, points):
    if not results:
        st.caption("First game · starting value of 1 point per game")
        return
    colours = {"W": "green", "D": "orange", "L": "red"}
    badges = " ".join(f":{colours[r]}-badge[{r}]" for r in results)
    st.markdown(badges)
    st.caption(f"{points:.2f} points per game")


def replay(test, model):
    st.write("Choose two clubs to replay a real match from the test season. "
             "The model uses closing odds and each team’s form before kick-off.")
    teams = sorted(test.HomeTeam.unique())
    left, right = st.columns(2)
    home = left.selectbox("Home team", teams, index=teams.index("Man City"))
    visitors = [team for team in teams if team != home]
    default = visitors.index("Liverpool") if "Liverpool" in visitors else 0
    away = right.selectbox("Away team", visitors, index=default)

    # Every home and away pairing occurs exactly once in the test season.
    fixture = test[(test.HomeTeam == home) & (test.AwayTeam == away)]
    game = fixture.iloc[0]
    with left:
        show_form(game.HomeResults, game.HomeForm)
    with right:
        show_form(game.AwayResults, game.AwayForm)
    st.caption("Up to five earlier league games, oldest first · W win · D draw · L loss")
    st.write(f"**{game.Date:%d %b %Y}**  ·  Home {game.AvgCH:.2f}  ·  "
             f"Draw {game.AvgCD:.2f}  ·  Away {game.AvgCA:.2f}")
    inputs = fixture[FEATURES["Odds + form"]]
    forecast = model.predict_proba(inputs)[0, 1]
    show_prediction(forecast, game.Market)
    if st.button("Reveal the final score", type="primary"):
        st.subheader(f"{home}  {game.FTHG} – {game.FTAG}  {away}")
        correct = (forecast >= 0.5) == bool(game.HomeWin)
        st.write("The model got this call right." if correct else "The model missed this one.")


def calculator(model):
    st.write("Enter decimal odds for one match. This model uses odds alone.")
    a, b, c = st.columns(3)
    home = a.number_input("Home win", 1.01, 100.0, 2.10, 0.10)
    draw = b.number_input("Draw", 1.01, 100.0, 3.50, 0.10)
    away = c.number_input("Away win", 1.01, 100.0, 3.60, 0.10)
    p = market_probability(home, draw, away)
    row = pd.DataFrame({"MarketLogit": [np.log(p / (1 - p))]})
    forecast = model.predict_proba(row)[0, 1]
    show_prediction(forecast, p)
    if not 1 <= (1 / home + 1 / draw + 1 / away) <= 1.15:
        st.warning("These prices imply an unusual margin. Check that they belong to the same market.")


def show_demo(test, models):
    match_tab, odds_tab = st.tabs(["Replay a match", "Enter your own odds"])
    with match_tab:
        replay(test, models["Odds + form"])
    with odds_tab:
        calculator(models["Odds only"])
