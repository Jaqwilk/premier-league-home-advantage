"""Run with streamlit run app.py. The six sections follow the presentation."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from tools import evaluate, load_data, market_probability, split_data, train_models

ROOT = Path(__file__).parent
GREEN, GOLD, BLUE = "#00765E", "#BA671F", "#31588B"
st.set_page_config(page_title="Home advantage | Premier League", page_icon="⚽", layout="wide")
st.html(ROOT / "style.css")


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def fit(train):
    return train_models(train)


def show_chart(fig, ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", weight="bold", color="#122F38", pad=16)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


data = get_data()
train, test = split_data(data)
models, best, errors = fit(train)
scores = evaluate(train, test, models)
counts = data.FTR.value_counts().reindex(["H", "D", "A"])

st.html("""
<div class="banner">
<small>PREMIER LEAGUE &nbsp; / &nbsp; 2019–2026</small>
<h1>How much does<br><em>home</em> matter?</h1>
Natan, Yehor &amp; Adam &nbsp; · &nbsp; Topic 9
<div class="pitch" aria-hidden="true"><i></i><b></b><span></span></div>
</div>
""")
st.header("01   Our question")
st.write("Do home teams win more often than visitors? Can a team's last five results "
         "help us predict a home win better than the betting market?")
st.markdown("**Our prediction before analysis**  ·  Home teams would win more and score more. "
            "We expected the market to beat recent form because prices can reflect injuries, "
            "line-ups and long-term team strength.")
a, b, c = st.columns(3)
a.metric("Home wins", f"{counts.H / len(data):.1%}", f"{counts.H:,} matches", delta_color="off")
b.metric("Draws", f"{counts.D / len(data):.1%}", f"{counts.D:,} matches", delta_color="off")
c.metric("Away wins", f"{counts.A / len(data):.1%}", f"{counts.A:,} matches", delta_color="off")

st.header("02   Our data")
st.write("We joined seven complete [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) "
         "Premier League files. Each season contains 380 fixtures, with every pair of clubs "
         "playing once at each ground. All 2,660 matches passed the checks.")
st.caption("We cross-checked the clubs, dates and scores against [OpenFootball](https://github.com/openfootball/football.json). "
           "All 2,660 fixtures matched. Prices come from Football-Data alone.")
with st.expander("Inspect the data and cleaning steps"):
    st.write("The files have different bookmaker columns. We kept nine common fields, "
             "parsed day-first dates and sorted matches before calculating form. We checked "
             "for duplicate fixtures, missing values, invalid prices and results that disagree "
             "with the goals. No matches needed removal or imputation.")
    st.write("FTHG and FTAG are full-time goals. FTR is the result. AvgCH, AvgCD and AvgCA "
             "are market-average closing prices for home, draw and away.")
    st.dataframe(data[["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
                       "AvgCH", "AvgCD", "AvgCA", "HomeForm", "AwayForm"]], hide_index=True, height=235)
    st.download_button("Download all prepared matches", data.to_csv(index=False),
                       "premier_league.csv", "text/csv")

st.header("03   What the data shows")
choice = st.selectbox("Explore a season", ["All seasons"] + list(data.Season.unique()))
sample = data if choice == "All seasons" else data[data.Season == choice]
st.caption(f"The two charts and summary table below cover {len(sample):,} matches.")
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    totals = sample.FTR.value_counts().reindex(["H", "D", "A"])
    bars = ax.bar(["Home", "Draw", "Away"], totals, color=[GREEN, GOLD, BLUE], width=0.6)
    ax.bar_label(bars, padding=4)
    ax.set_ylim(0, totals.max() * 1.22)
    show_chart(fig, ax, "Who won?", "Full-time result", "Matches")
with right:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    means = [sample.FTHG.mean(), sample.FTAG.mean()]
    bars = ax.bar(["Home", "Away"], means, color=[GREEN, BLUE], width=0.48)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_ylim(0, 2.15)
    show_chart(fig, ax, "Who scored more?", "Team", "Goals per match")
summary = sample[["FTHG", "FTAG", "GoalDiff"]].agg(["mean", "median", "std"]).T
summary.index = ["Home goals", "Away goals", "Home minus away"]
summary.columns = ["Mean", "Median", "Standard deviation"]
st.table(summary.style.format("{:.2f}"))

season_gap = data.groupby("Season").GoalDiff.mean()
fig, ax = plt.subplots(figsize=(10, 3.1))
colors = [GOLD if s == "2020/21" else GREEN for s in season_gap.index]
bars = ax.bar(season_gap.index, season_gap, color=colors, width=0.58)
ax.bar_label(bars, fmt="%.2f", padding=4)
ax.set_ylim(0, 0.51)
show_chart(fig, ax, "Home scoring advantage across all seven seasons", "Season", "Extra goals per match")
st.write("**2020/21 stands out.** Home teams scored only four more goals in total and lost "
         "153 matches while winning 144. Crowd restrictions coincided with this dip. "
         "Other changes that season make it hard to isolate the effect of supporters.")

st.subheader("Two tests across all 2,660 matches")
chi = stats.chisquare(counts)
paired = stats.ttest_rel(data.FTHG, data.FTAG)
st.markdown(f"**Chi-square test**  ·  H₀ says home wins, draws and away wins are equally likely. "
            f"χ² = {chi.statistic:.2f}, p = {chi.pvalue:.2e}. At 5% we reject equal shares. "
            "This test alone cannot tell us which two outcomes differ.")
st.markdown(f"**Paired t-test**  ·  H₀ says the average home minus away goal difference is zero. "
            f"t = {paired.statistic:.2f}, p = {paired.pvalue:.2e}. At 5% we reject zero. "
            f"Home teams scored {data.GoalDiff.mean():.3f} more goals per match on average. "
            "We pair the two scores because they come from the same game.")

st.header("04   Can we beat the market?")
st.write("We trained on 2,280 games through 2024/25, then tested on all 380 games of 2025/26. "
         "Our target is a home win. Draws and away wins both count as zero.")
st.write("**Brier score** is the average squared difference between a forecast and the actual "
         "0 or 1. Lower is better. **Accuracy** counts correct calls using a 50% threshold.")
with st.expander("How the forecasts work and how we chose a model"):
    st.write("The dummy model always predicts the training home-win rate. The market converts "
             "each price to 1 / odds, then divides by the sum of all three values to remove the margin.")
    st.write("Logistic regression learns a probability from the market log odds, the form gap, "
             "or both. Form is points per match over up to five previous league games this season. "
             "We start at one point when a club has no history. We update form after each match. "
             "Current goals, shots and cards would reveal information unavailable at kick-off.")
    st.write("We first fitted on five seasons and chose the smallest 2024/25 validation Brier score. "
             "We then refitted on all six seasons.")
    st.table(pd.DataFrame({"Validation Brier": errors}).style.format("{:.6f}"))
    st.write(f"Selected before the final test: **{best}**.")
result_file = ROOT / "results/keras_results.json"
if result_file.exists():
    network = json.loads(result_file.read_text())
    scores.loc["Keras"] = [network["keras_score"], network["keras_accuracy"]]
st.table(scores.style.format({"Brier": "{:.6f}", "Accuracy": "{:.2%}"}))
st.write("The selected odds-only model called **241 games** correctly against the market's **240**. "
         "Its probability error was slightly higher. Adding form edged the market by just 0.000056 "
         "on Brier score. One season gives us little evidence of a repeatable advantage.")
if result_file.exists():
    with st.expander("Keras learning curve and comparison", expanded=True):
        st.image(str(ROOT / "results/keras_learning_curve.png"))
        difference = network["keras_score"] - network["sklearn_score"]
        st.write(f"Eight hidden units and a sigmoid output used the same input as {best.lower()}. "
                 f"We refitted for {network['epochs']} epochs. The network's Brier score was "
                 f"{abs(difference):.6f} {'higher' if difference > 0 else 'lower'} than the selected "
                 "logistic model's. Both had the same market information. Extra flexibility brought little gain.")
        st.caption("The points show training loss. The validation line shows no sustained rise. "
                   "We see no clear sign of overfitting in this run.")
else:
    st.info("Run keras_part.ipynb to generate the comparison.")

st.header("05   Try it yourself")
st.write("Enter three decimal odds for the same match. Lower home odds suggest a stronger favourite.")
with st.container(border=True):
    a, b, c = st.columns(3)
    home = a.number_input("Home win", 1.01, 100.0, 2.10, 0.10)
    draw = b.number_input("Draw", 1.01, 100.0, 3.50, 0.10)
    away = c.number_input("Away win", 1.01, 100.0, 3.60, 0.10)
    p = market_probability(home, draw, away)
    row = pd.DataFrame({"MarketLogit": [np.log(p / (1 - p))]})
    prediction = models["Odds only"].predict_proba(row)[0, 1]
    a, b = st.columns(2)
    a.metric("Model · home win", f"{prediction:.2%}")
    b.metric("Market · home win", f"{p:.2%}")
    st.progress(float(prediction))
    st.write("At a 50% threshold the model predicts **" +
             ("a home win." if prediction >= 0.5 else "a draw or an away win.") + "**")
    if not 1 <= (1 / home + 1 / draw + 1 / away) <= 1.15:
        st.warning("These prices imply an unusual margin. Check that they belong to the same market.")

st.header("06   How far can we trust this result?")
st.markdown("""
- **Data limits.** We followed one league. Teams play repeatedly, so the independence assumption behind the tests is an approximation.
- **Model limits.** Five games ignore opponent strength. Market prices can change right up to kick-off. One held-out season cannot establish profitability.
- **Surprise.** In 2020/21 home teams scored more goals overall but won fewer matches than visitors.
- **AI check.** Our AI-assisted cross-check expected an `ft` field in every score. It failed on a 2025/26 draw stored as `[0, 0]`. We inspected the record, handled both formats and ran the check again.
- **Next step.** Repeat the forecast on several successive test seasons and compare the size and direction of the errors.
""")
st.caption("Educational analysis only · Natan, Yehor and Adam · Introduction to Python and Machine Learning")
st.markdown("[Source data](https://www.football-data.co.uk/englandm.php)  ·  "
            "[Code and notebook](https://github.com/Jaqwilk/premier-league-home-advantage)")
