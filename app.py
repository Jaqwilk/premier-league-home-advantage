"""Run with streamlit run app.py. The six sections follow the presentation."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from demo import show_demo
from tools import evaluate, load_data, split_data, train_models

ROOT = Path(__file__).parent
GREEN, GOLD, BLUE = "#00765E", "#BA671F", "#31588B"
st.set_page_config(page_title="Home advantage | Premier League", page_icon="⚽", layout="wide")
st.html(ROOT / "style.css")


def decision(p):
    """Use the same 5% rule in every test."""
    return "Reject H₀" if p < 0.05 else "Do not reject H₀"


def comparison(value, reference):
    gap = round(value - reference, 6)
    if gap == 0:
        return "equal to"
    direction = "higher" if gap > 0 else "lower"
    return f"{abs(gap):.6f} {direction} than"


def show_chart(fig, ax, title, xlabel, ylabel, grid_axis="y"):
    ax.set_title(title, loc="left", weight="bold", color="#122F38", pad=16)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, alpha=0.18)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Rebuild this small table on each run so a deployment cannot reuse an old
# table without the recent results needed by the match replay.
data = load_data()
train, test = split_data(data)
models, best, errors = train_models(train)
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
a.metric(f"Home wins · {counts.H:,} matches", f"{counts.H / len(data):.1%}")
b.metric(f"Draws · {counts.D:,} matches", f"{counts.D / len(data):.1%}")
c.metric(f"Away wins · {counts.A:,} matches", f"{counts.A / len(data):.1%}")

st.header("02   Our data")
st.write(f"We joined {data.Season.nunique()} complete [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) "
         "Premier League files. Each season contains 380 fixtures, with every pair of clubs "
         f"playing once at each ground. All {len(data):,} matches passed the checks.")
st.caption("We cross-checked the clubs, dates and scores against [OpenFootball](https://github.com/openfootball/football.json). "
           "All fixtures matched. Prices come from Football-Data alone.")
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
with st.expander("Mean, median and standard deviation"):
    st.table(summary.style.format("{:.2f}"))

st.subheader("What changed during the 2020/21 COVID season?")
st.caption("From here on, we use the full dataset. The goal gap is home goals minus away goals.")
season_gap = data.groupby("Season").GoalDiff.mean()
covid = data[data.Season == "2020/21"]
other = data[data.Season != "2020/21"]
left, right = st.columns([3, 2])
with left:
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    colors = [GOLD if s == "2020/21" else GREEN for s in season_gap.index]
    bars = ax.bar(season_gap.index, season_gap, color=colors, width=0.62)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylim(0, season_gap.max() * 1.25)
    show_chart(fig, ax, "Home scoring advantage", "Season", "Goal gap per match")
with right:
    fig, ax = plt.subplots(figsize=(4, 3.5))
    gaps = [covid.GoalDiff.mean(), other.GoalDiff.mean()]
    bars = ax.bar(["2020/21", "Other six"], gaps, color=[GOLD, GREEN], width=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_ylim(0, season_gap.max() * 1.25)
    show_chart(fig, ax, "One season vs the rest", "Seasons", "Goal gap per match")

st.write(f"In 2020/21 the average home goal gap was **{gaps[0]:.3f} goals per game**, "
         f"compared with **{gaps[1]:.3f}** across the other seasons. "
         "Crowd restrictions coincided with this dip. These data cannot isolate the effect of fans.")
with st.expander("How unusual was the 2020/21 gap?"):
    welch = stats.ttest_ind(covid.GoalDiff, other.GoalDiff, equal_var=False)
    st.write("**Welch’s t-test** compares the average goal gap in two separate groups of games. "
             "H₀ says both groups have the same mean gap. "
             f"t = {welch.statistic:.2f}, p = {welch.pvalue:.4f}. {decision(welch.pvalue)} at 5%.")
    st.caption("We explored this season after seeing the chart. The same clubs play repeatedly, "
               "and the other seasons also include some restricted games. Treat the result as exploratory.")

st.subheader("Do hosts win more often?")
decisive = int(counts.H + counts.A)
wins = stats.binomtest(int(counts.H), decisive, p=0.5)
interval = wins.proportion_ci()
st.write(f"Home teams won **{counts.H:,} of {decisive:,} games with a winner "
         f"({wins.statistic:.1%})**. The share falls to {counts.H / len(data):.1%} when we include draws.")
st.caption(f"95% confidence interval for the home share of decisive games "
           f"· {interval.low:.1%} to {interval.high:.1%}")
chi = stats.chisquare(counts)
paired = stats.ttest_rel(data.FTHG, data.FTAG)
with st.expander("Three tests across the seven seasons", expanded=True):
    st.markdown(f"**Binomial test** · Excluding draws, H₀ says each side has a 50% chance of winning. "
                f"p = {wins.pvalue:.2e}. {decision(wins.pvalue)} at 5%.")
    st.markdown(f"**Chi-square test** · H₀ says home wins, draws and away wins are equally common. "
                f"χ² = {chi.statistic:.2f}, p = {chi.pvalue:.2e}. {decision(chi.pvalue)} at 5%. "
                "The three outcomes occurred at different rates. Home wins were the most common.")
    st.markdown(f"**Paired t-test** · H₀ says the average goal gap is zero. "
                f"t = {paired.statistic:.2f}, p = {paired.pvalue:.2e}. {decision(paired.pvalue)} at 5%. "
                f"Hosts scored {data.GoalDiff.mean():.3f} more goals per game on average. We pair the two scores from each match.")

st.header("04   Can we beat the market?")
st.write(f"We trained on {len(train):,} games through {train.Season.iloc[-1]}, then tested on "
         f"all {len(test)} games of {test.Season.iloc[0]}. Our target is a home win. "
         "Draws and away wins both count as zero.")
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

# Calculate the chart and the explanation from the same table.
accuracy = scores.Accuracy.sort_values() * 100
fig, ax = plt.subplots(figsize=(5.6, 3.1))
colors = [GOLD if name == "Market average" else GREEN for name in accuracy.index]
bars = ax.barh(accuracy.index, accuracy, color=colors, height=0.62)
ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.set_xlim(0, 100)
show_chart(fig, ax, "Correct forecasts", "Accuracy (%)", "Forecast", grid_axis="x")
correct = (scores.Accuracy * len(test)).round().astype(int)
market = scores.loc["Market average", "Brier"]
gap = comparison(scores.loc[best, "Brier"], market)
combined_gap = comparison(scores.loc["Odds + form", "Brier"], market)
st.write(f"**{best}** was selected before the test. It got **{correct[best]} of {len(test)}** "
         f"calls right. The market got **{correct['Market average']}**. "
         f"The selected model’s Brier score was {gap} the market’s. "
         f"The combined model’s score was {combined_gap} the market’s.")
st.caption(f"The lowest test Brier score was {scores.Brier.min():.6f} ({scores.Brier.idxmin()}). "
           "A correct call counts the same at 51% and 95%. Brier score also considers confidence. "
           "One season gives limited evidence about a lasting advantage.")
with st.expander("Exact scores for every forecast"):
    st.table(scores.style.format({"Brier": "{:.6f}", "Accuracy": "{:.2%}"}))

if result_file.exists():
    with st.expander("Keras learning curve and comparison", expanded=True):
        st.image(str(ROOT / "results/keras_learning_curve.png"))
        reference = network["sklearn_model"]
        difference = comparison(network["keras_score"], scores.loc[reference, "Brier"])
        # Keep the validation choice separate from the best score seen after testing.
        test_leader = scores.loc[list(models), "Brier"].idxmin()
        leader_score = scores.loc[test_leader, "Brier"]
        st.write(f"**{network['network']}** · {network['epochs']} training passes. "
                 f"Keras scored {network['keras_score']:.6f} on Brier, {difference} "
                 f"the {reference.lower()} model ({scores.loc[reference, 'Brier']:.6f}). "
                 "Both used the same inputs. The market already captures much of the available information.")
        st.write(f"The lowest test error among logistic models came from **{test_leader}** "
                 f"({leader_score:.6f}). Keras scored {comparison(network['keras_score'], leader_score)} "
                 "that model. We kept the model chosen before testing for our main comparison.")
        st.caption("Dots show training loss. The line shows validation loss. "
                   "A sustained rise in the line while the dots fall would suggest overfitting. "
                   f"Validation loss was lowest at epoch {np.argmin(network['validation_loss']) + 1}.")
else:
    st.info("Run keras_part.ipynb to generate the comparison.")

st.header("05   Try it yourself")
show_demo(test, models)

st.header("06   How far can we trust this result?")
st.markdown(f"""
- **Data limits.** We followed one league. Teams play repeatedly, so the independence assumption behind the tests is an approximation.
- **Model limits.** Five games ignore opponent strength. Market prices can change right up to kick-off. One held-out season cannot establish profitability.
- **Surprise.** In 2020/21 the home goal gap was {covid.GoalDiff.sum():+d} in total, yet hosts won {covid.HomeWin.sum()} games and visitors won {(covid.FTR == 'A').sum()}.
- **AI check.** Our AI-assisted cross-check expected an `ft` field in every score. It failed on a 2025/26 draw stored as `[0, 0]`. We inspected the record, handled both formats and ran the check again.
- **Next step.** Repeat the forecast on several successive test seasons and compare the size and direction of the errors.
""")
st.caption("Educational analysis only · Natan, Yehor and Adam · Introduction to Python and Machine Learning")
st.markdown("[Season statistics](https://github.com/Jaqwilk/premier-league-home-advantage/blob/main/STATISTICS.md)  ·  "
            "[Source data](https://www.football-data.co.uk/englandm.php)  ·  "
            "[Code and notebook](https://github.com/Jaqwilk/premier-league-home-advantage)")
