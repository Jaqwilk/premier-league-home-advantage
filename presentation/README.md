# Ten-minute presentation guide

[Browser version](Home-Advantage.html) · [PowerPoint with video](Home-Advantage.pptx) · [Slides (PDF)](Home-Advantage.pdf) · [Speaking script, one page per person](Speaking-Script.pdf) · [14-second match replay](Match-Replay.mp4)

To view the slides and video without PowerPoint, download **Home-Advantage.html** and open it in your browser. The file works offline.

Present from the [Streamlit website](https://premier-league-home-advantage.streamlit.app/) in order. Open it ten minutes early and wake it if needed. Start with **All seasons**. Keep the local app and the executed Keras notebook ready. The slides follow the same order and include the script in the speaker notes. The green instructions in the speaking script are cues for the presenter.

**Demo.** In class, change the home odds live in section 05. For the match replay, use the app or click the video on slide 10 in PowerPoint slide show mode. The recording is silent so Adam can speak over it. If needed, play the MP4 separately. The score appears just after the ten-second mark.

## Natan

### 01 The two questions (0:00–1:00)

*Open the website and start with All seasons.*

Imagine that two teams are about to play. I tell you only one thing. One of them is playing at home. Would you pick that team to win? We are Natan, Yehor and Adam. We asked two questions. Do home teams win more often than away teams? And can we predict a home win better than the betting market? We expected a home advantage. We also expected the market to be hard to beat with just five recent results.

### 02 Our match data (1:00–2:10)

*Show one match in section 02. Point to the date, teams and score.*

We used seven full Premier League seasons, from 2019/20 to 2025/26. Each season has twenty teams. Each one plays nineteen games at home. That gives us 380 games per season and 2,660 in total. We downloaded one file per season from Football-Data. The dates use the day first. Reading them the wrong way could put a later game before an earlier one. We fixed the order in Python and removed extra spaces from team names. Then we checked that each home and away pair appeared once per season. Why check this? A file can have 380 rows and still have a missing game if another game appears twice. We also checked every date and score against a second source, OpenFootball. All of them matched.

### 03 What we knew before kick-off (2:10–3:00)

*Use City’s last five games as an example. Hand over to Yehor.*

We used only information available before kick-off. We divided one by each of the three closing odds. We then adjusted the results to add up to one hundred percent. That gives the market forecast. For form, a win gives three points, a draw one and a loss zero. Four wins and a loss give twelve points in five games. That is 2.4 points per game. We compared the two teams using the difference between their averages. Now over to Yehor.

## Yehor

### 04 Home wins and away wins (3:00–4:00)

*In section 03, show the results for All seasons.*

Home teams won 43.4 percent of all games. Away teams won 32.9 percent. How can there be a home advantage if the home side wins less than half the time? The answer is draws. About one game in four ended in a draw. Our chi-square test showed that the three results were not equally common. To compare home and away wins directly, we left out draws. Home teams won 56.9 percent of the remaining games. Our starting idea, the null hypothesis, was that each side wins half of these games. The binomial test gave a p-value below 0.001. A gap this large would be very unlikely if both sides had equal chances.

### 05 The unusual season (4:00–5:00)

*Choose 2020/21, then return to All seasons.*

We also compared the goals in each game. We took the home goals and subtracted the away goals. Across all seven seasons, the home team scored about a quarter of a goal more per match. We tested whether the average gap was zero. The paired t-test gave a p-value below 0.001. That supports a home advantage. But look at 2020/21. Across 380 matches, the home teams scored just four more goals in total. Away teams actually won more games that year. COVID restrictions meant fewer fans could attend. That might be one reason, but the scores alone cannot tell us what caused the change.

### 06 A fair test (5:00–6:00)

*Open section 04. Show which season we kept for testing.*

Will the home team win? We chose logistic regression because it gives a probability for a yes or no question. At fifty percent or more we say yes. A draw or an away win counts as no. Our baseline gives every game the same chance, the home win rate in training. We trained three models on five seasons using odds, form or both. Odds alone gave the lowest error in season six. We trained again on all six seasons and saved the last one for testing. Here is Adam with the results.

## Adam

### 07 The final scores (6:00–6:35)

*Expand Exact scores. Compare the market with Odds only.*

The market got 240 games right. Our odds-only model got 241. That is one extra game. Our main measure, the Brier score, checks how close each probability was to the result. Lower is better. Our chosen model did slightly worse than the market. Adding form gave the lowest error, but only by a tiny amount.

### 08 The neural network (6:35–7:00)

*Point to the two lines on the Keras chart.*

Our Keras network used the same odds. Both training and validation error fell overall. We saw no lasting rise in validation error, so there was no clear sign of overfitting. Keras got 240 right, one fewer than logistic regression.

### 09 A real match (7:00–7:15)

*Ask the audience before starting the video.*

City won four of their last five games. Liverpool won one. Would you pick City at home? This replay uses both odds and form.

### 10 Match replay and live demo (7:15–8:30)

*Click the video on slide 10. Ask the question before the score appears at 0:10. Then open Enter your own odds in section 05. Change Home win from 2.10 to 1.75 and press Enter. Keep draw at 3.50 and away at 3.60.*

City looked stronger. Our model gave them just under fifty percent. Did they win? Yes, three nil.

The model gave City 49.74 percent. The market gave them 50.20 percent. Those numbers are close, but they lead to opposite calls.

Now I will change only the home price in the odds calculator. A lower price means the market sees a home win as more likely. The odds-only forecast rises from 45.78 to 50.52 percent. It now predicts a home win.

### 11 Our answer (8:30–10:00)

*Return to section 06. Leave time for questions.*

So, did home teams have an advantage? Yes. They won more often and scored more goals. Did we beat the market? We have no clear evidence of that. The biggest surprise was 2020/21. Home teams scored more goals in total but won fewer games. We tested our forecasts on one season in one league. Our form measure also ignores how strong the opponents were. Next time we would test more seasons. We also learned to check AI suggestions. One piece of code expected all scores in the same format. Some scores were simple lists. We fixed the code to read both formats and checked all 2,660 games again. Thank you. What would you like to ask us?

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
