# Ten-minute presentation guide

[Open the live app](https://premier-league-home-advantage.streamlit.app/) ten minutes early. Wake it if needed. Keep a working local copy and the executed notebook open. Start with **All seasons**. Use these as speaking notes and adapt the wording.

## Natan · 0 to 3 minutes

**0–1 | Question.** “If I tell you which team is playing at home, how much do you already know? We expected home teams to score and win more. We also expected a market with access to squad news to beat a forecast based on just five matches.”

Point to the percentages. Home sides won 43.4% of games. That is more than away sides at 32.9%, yet still below half because 23.6% were draws.

**1–3 | Data.** Open the data panel. Show one row. Explain that each team plays the other 19 at home once. That gives 20 × 19 = 380 games per season. Seven seasons give 2,660. Show the difference between goals, results and closing prices. Explain why sorting day-first dates matters for recent form. A file with 380 rows could still have a duplicate. We checked every home–away pairing and compared the dates and scores to a second archive.

## Yehor · 3 to 6 minutes

**3–5 | Evidence.** Change the season to 2020/21. Point out the 144 home wins and 153 away wins. Home teams still scored four more goals in total. Winning by a large margin counts as just one win. The crowd restrictions make this season interesting, but several things changed at once. Switch back to all seasons.

Explain that the chi-square test checks three equal shares. The paired t-test checks a zero mean difference in goals within the same matches. Both p-values are below 0.05. Home sides scored 0.237 extra goals per game on average. Repeated teams limit independence.

**5–6 | Forecasts.** Show the model table. Explain the baseline, training seasons and the untouched final season. If the predicted probability is 0.7 and the home side wins, the Brier contribution is (0.7 − 1)² = 0.09. If the team fails to win, it is 0.49. Lower average error is better.

## Adam · 6 to 10 minutes

**6–7 | Keras.** The selected logistic model beat the market by one correct call but had slightly worse Brier error. The combined model had the lowest test Brier by a tiny margin. We chose the odds-only model earlier, on validation data. The neural network saw the same market input and scored 0.215810 against 0.215201 for the selected logistic model. It also trailed the combined model at 0.215084. Show the curve. Validation loss stayed nearly flat after an early drop, with no sustained deterioration.

**7–8:30 | Live demo.** Keep draw at 3.50 and away at 3.60. Change home from **2.10 to 1.75** and press Enter. The model moves from **45.78% to 50.52%** and crosses the decision threshold. A lower price implies a stronger home favourite. It is still close to a coin toss. Restore 2.10.

**8:30–10 | Limits.** Cover one league, a single test season and the missing opponent strength in the form model. Explain why the initial AI cross-check failed. It expected a full-time field in every score, but OpenFootball also stores some results as a simple list. The amended check passes all seven seasons. Close with “Home advantage was visible in the scores. Recent form alone did not beat market prices, and a one-game difference is too small to claim a reliable edge.”

## Questions everyone should be able to answer

**Where is the split?** In `tools.py`, `split_data()` selects 2025/26 for testing. A random split could use future seasons to predict earlier games. Our first five seasons train the candidates, the sixth selects one, then all six train the final models.

**Is using earlier test results cheating?** Our forecast is made before each match. Past results are then known. The coefficients stay fixed. In `add_form()` we read each club's previous results before adding the current one. We could not use this method to forecast the entire season on opening day.

**How does form work?** A win earns 3 points, a draw 1 and a loss 0. For W–D–L–W–W the mean is 10/5 = 2. We subtract the visitor's mean from the home team's mean. Use fewer games early in a season and one point before the first game.

**Why divide by the sum of the three implied probabilities?** Each raw probability is 1 divided by the decimal price. The three usually sum to more than one. Dividing by their sum removes this excess proportionally. The market logit is log(p/(1−p)). Logistic regression learns how much to adjust it.

**Why a dummy model?** It predicts the training home-win rate of 43.55% for everyone. At 50% it always picks no home win and still gets 57.37% correct. This shows why we also check probability error.

**What does a p-value mean?** Assuming the null hypothesis and test assumptions hold, it is the probability of a test statistic at least as extreme as what we observed. It does not give the probability that the hypothesis is true.

**Why pair goals?** The two goal counts belong to the same fixture and share conditions. The paired t-test works on one difference per match.

**Why sigmoid and binary cross-entropy?** One sigmoid unit outputs a number between zero and one for the two possible labels. The loss penalises confident wrong predictions. Validation loss helps choose how long to train. We use Brier score to compare final probabilities.

**What would you change live?** In a copy of the notebook change 8 hidden units to 4, run all cells and compare the curve and score. More units increase flexibility and can overfit. In the app, raising the 50% cutoff reduces the number of positive calls without changing the probabilities.

**Why keep Keras outside Streamlit?** The notebook trains and saves a model, a chart and JSON scores. The app reads only the chart and scores. The live prediction uses scikit-learn.
