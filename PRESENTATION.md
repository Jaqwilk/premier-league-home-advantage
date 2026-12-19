# Ten-minute presentation guide

[Open the live app](https://premier-league-home-advantage.streamlit.app/) ten minutes early. Wake it if needed. Keep a working local copy and the executed notebook open. Start with **All seasons**. Use these as speaking notes and adapt the wording.

## Natan · 0 to 3 minutes

**0–1 | Question.** “If I tell you which team is playing at home, how much do you already know? We expected home teams to score and win more. We also expected a market with access to squad news to beat a forecast based on just five matches.”

Point to the percentages. Home sides won 43.4% of games. That is more than away sides at 32.9%, yet still below half because 23.6% were draws.

**1–3 | Data.** Open the data panel. Show one row. Explain that each team plays the other 19 at home once. That gives 20 × 19 = 380 games per season. Seven seasons give 2,660. Show the difference between goals, results and closing prices. Explain why sorting day-first dates matters for recent form. A file with 380 rows could still have a duplicate. We checked every home–away pairing and compared the dates and scores to a second archive.

## Yehor · 3 to 6 minutes

**3–5 | Evidence.** Change the season to 2020/21. Home sides won 144 games and visitors won 153. Hosts still scored four more goals in total. Winning by a large margin counts as just one win. Return to **All seasons**.

Point to the two bars comparing 2020/21 with the rest. “The home scoring gap shrank from 0.275 goals per game in the other seasons to 0.011. Crowd restrictions may be part of the story. We cannot tell how much they mattered from these scores alone.”

“Across the seven seasons, home teams won 43.4% of all games. Exclude draws and the home share rises to 56.9%. The binomial test checks that against 50%. The chi-square test checks all three outcome shares together. The paired t-test compares goals in each match. All three p-values are below 0.05.”

**5–6 | Forecasts.** Show the accuracy chart, then open **Exact scores**. “The baseline always uses the training home-win rate. The other models use odds, form or both. We picked a model before seeing the final season. Accuracy counts correct decisions. Brier score measures how close each probability came to the outcome. Lower is better.”

## Adam · 6 to 10 minutes

**6–7 | Keras.** “The selected odds-only model got 241 right against 240 for the market. Its probability error was slightly higher. Combining odds and form gave the smallest test error by a tiny margin. Keras scored 0.215810 against 0.215201 for the selected logistic model. Extra flexibility did little with the same single input.” Show the learning curve. The validation line shows no sustained rise.

**7–8:30 | Live demo.** Use **Replay a match**. Keep Man City at home and Liverpool away. Point to the five previous results for each side. “City averaged 2.4 points per game and Liverpool 0.6. Our combined forecast was 49.74%, just below the cutoff. What do you think happened?” Press **Reveal the final score**. City won 3–0. “A model can miss one game. That is why we evaluated 380.”

If time allows, open **Enter your own odds**. Keep draw at 3.50 and away at 3.60. Change home from **2.10 to 1.75** and press Enter. The odds-only forecast rises from **45.78% to 50.52%** and crosses the decision threshold. A lower price implies a stronger home favourite.

**8:30–10 | Limits.** Mention one league, a single test season and the missing opponent strength in the form model. The AI cross-check expected every result to have a full-time field. Some scores were simple lists. We added support for both formats and checked all 2,660 matches again. Close with “Home advantage was visible in the scores. Recent form alone did not beat the market, and one extra correct call is too little to claim a reliable edge.”

## Where to look in the code

| If asked about | Open | What to show |
|---|---|---|
| Raw data | `tools.py` → `load_data` | Read a season, sort dates and check scores. |
| Previous matches | `tools.py` → `add_form` | Read the last five scores before adding the current one. |
| Training | `tools.py` → `split_data` and `train_models` | Reserve the last season and select a model on the season before it. |
| Results | `tools.py` → `score` and `evaluate` | Turn probabilities into Brier scores and correct calls. |
| Tests and charts | `app.py` → sections 03 and 04 | Each test uses a different question. The text and charts use the same results. |
| Match replay | `demo.py` → `replay` | Team names select a row. Only market log odds and the form gap go into the model. |
| Neural network | `keras_part.ipynb` → `build_network` | The last sigmoid unit returns a probability. |

## Questions everyone should be able to answer

**Why use two different t-tests?** We pair the two scores inside each game. To compare 2020/21 with the other seasons, we use one goal gap per game and two separate groups. Welch’s test allows different group sizes and variances. We saw the dip before choosing this comparison, so it is exploratory.

**Why did form barely move the forecast?** The market already reflects much of what is known about the teams. The combined model learned a small negative weight for the form gap once odds were included. This does not mean winning past games causes a team to lose.

**Can you show the Brier score by hand?** With a 70% forecast and a home win, the squared error is (0.7 − 1)² = 0.09. With a draw or away win it is (0.7 − 0)² = 0.49. Average these errors over the test matches.

**Where is the split?** In `tools.py`, `split_data()` selects 2025/26 for testing. A random split could use future seasons to predict earlier games. Our first five seasons train the candidates, the sixth selects one, then all six train the final models.

**Is using earlier test results cheating?** Our forecast is made before each match. Past results are then known. The coefficients stay fixed. In `add_form()` we read each club's previous results before adding the current one. We could not use this method to forecast the entire season on opening day.

**How does form work?** A win earns 3 points, a draw 1 and a loss 0. For W–D–L–W–W the mean is 10/5 = 2. We subtract the visitor's mean from the home team's mean. Use fewer games early in a season and one point before the first game.

**Why divide by the sum of the three implied probabilities?** Each raw probability is 1 divided by the decimal price. The three usually sum to more than one. Dividing by their sum removes this excess proportionally. The market logit is log(p/(1−p)). Logistic regression learns how much to adjust it.

**Why a dummy model?** It predicts the training home-win rate of 43.55% for everyone. At 50% it always picks no home win and still gets 57.37% correct. This shows why we also check probability error.

**What does a p-value mean?** Assuming the null hypothesis and test assumptions hold, it is the probability of a test statistic at least as extreme as what we observed. It does not give the probability that the hypothesis is true.

**Why pair goals?** The two goal counts belong to the same fixture and share conditions. The paired t-test works on one difference per match.

**Why sigmoid and binary cross-entropy?** One sigmoid unit outputs a number between zero and one for the two possible labels. The loss penalises confident wrong predictions. Validation loss helps choose how long to train. We use Brier score to compare final probabilities.

**What would you change live?** In a copy of the notebook change `hidden_units = 8` to `hidden_units = 4`, run all cells and compare the curve and score. More units increase flexibility and can overfit. In the app, raising the 50% cutoff reduces the number of positive calls without changing the probabilities.

**Why keep Keras outside Streamlit?** The notebook trains and saves a model, a chart and JSON scores. The app reads only the chart and scores. The live prediction uses scikit-learn.
