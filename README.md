# Home advantage in the Premier League

**Topic 9 · Introduction to Python and Machine Learning · Natan, Yehor and Adam**

[Open the live Streamlit app](https://premier-league-home-advantage.streamlit.app/) · [Presentation materials](presentation/) · [Season statistics](STATISTICS.md) · [Model tests](MODEL_TESTS.md) · [Keras notebook](keras_part.ipynb)

Across 2,660 games the home side won 43.4% and the away side won 32.9%. In the final season, the selected logistic model got one more call right than the market but had slightly larger probability error. We found no convincing advantage over market prices.

[Browser version](presentation/Home-Advantage.html) · [PowerPoint with embedded demo](presentation/Home-Advantage.pptx) · [Slides (PDF)](presentation/Home-Advantage.pdf) · [Speaking script (PDF)](presentation/Speaking-Script.pdf) · [Match replay (MP4)](presentation/Match-Replay.mp4)

## Try it in one minute

1. In section 03 choose **2020/21**. Compare the home and away win counts. The season selector changes the first two charts and summary table. The other charts compare seasons or use the full test set.
2. In section 04 compare the accuracy bars. Expand **Exact scores** to see how much the probability errors differ.
3. In section 05 choose **Replay a match**. Pick a home club and a different visitor, read the forecast and press **Reveal the final score**. All 380 fixtures are real 2025/26 games. Each pairing has its own date, closing prices and previous results. The model uses odds and form together.
4. For a hypothetical match choose **Enter your own odds**. This option uses the odds-only model. Try changing the home price from 2.10 to 1.75.

## Research plan before analysis

The [initial plan](https://github.com/Jaqwilk/premier-league-home-advantage/commit/0f81a80e11a411132417b3859e5badddc019d68c) was committed locally on 18 December 2026 before the data analysis.

**Question.** Do home teams win more often than away teams? Can a simple model using recent form forecast a home win more accurately than the pre-match betting market?

**Hypotheses.** We expect more home wins than away wins and a positive average home goal difference. We expect market probabilities to beat recent form alone because prices can reflect more information than the last five games. We will also check whether adding form to market information helps.

**Data plan.** Use the English Premier League (E0) season files from Football-Data.co.uk. Aim for 2019/20 through 2025/26, including the disrupted 2020/21 season. Check fixture counts, dates, duplicates, scores, results and three-way pre-match prices. Use the latest complete season for testing and all earlier seasons for training.

**Evaluation.** Compare a constant baseline, implied market probabilities adjusted for margin, and logistic regression using odds, form or both. Use Brier score as the primary measure of probability error and accuracy at 50% as a secondary measure. Keep test matches out of model selection. Use a chi-square test for three equally common outcomes and a paired t-test for goals at a 5% significance level.

## Run the project

On Windows with Python 3.12, extract the ZIP and double-click **Start project.cmd**. The first run installs the web packages in a local virtual environment. For a manual start, run these commands from the project folder in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses local CSV files and saved results. No account or API key is needed to run it. Community Cloud uses the main branch, app.py and Python 3.12.

To reproduce the network locally, install TensorFlow and a notebook kernel in the same environment with `python -m pip install tensorflow==2.22.0 keras==3.16.0 ipykernel`. Open the notebook in VS Code or Jupyter, select that environment and run all cells from the project root. Alternatively, upload the notebook, tools.py and data folder to Colab. The notebook saves the curve, JSON scores and model in results/. Small numerical differences are possible across machines. The app never imports TensorFlow.

## Data and checks

We downloaded the original E0 files from [Football-Data](https://www.football-data.co.uk/englandm.php) on 18 December 2026. Each link below retrieves one season. The data folder keeps the original files unchanged, including unused columns. The provider's [field definitions](https://www.football-data.co.uk/notes.txt) and [coverage notes](https://www.football-data.co.uk/data.php) explain closing odds and changes in bookmaker coverage.

- [2019/20](https://www.football-data.co.uk/mmz4281/1920/E0.csv) · data/E0_1920.csv · 380 games
- [2020/21](https://www.football-data.co.uk/mmz4281/2021/E0.csv) · data/E0_2021.csv · 380 games
- [2021/22](https://www.football-data.co.uk/mmz4281/2122/E0.csv) · data/E0_2122.csv · 380 games
- [2022/23](https://www.football-data.co.uk/mmz4281/2223/E0.csv) · data/E0_2223.csv · 380 games
- [2023/24](https://www.football-data.co.uk/mmz4281/2324/E0.csv) · data/E0_2324.csv · 380 games
- [2024/25](https://www.football-data.co.uk/mmz4281/2425/E0.csv) · data/E0_2425.csv · 380 games
- [2025/26](https://www.football-data.co.uk/mmz4281/2526/E0.csv) · data/E0_2526.csv · 380 games

The nine fields used are date, home and away club, full-time goals for each side, result and three average closing prices (AvgCH, AvgCD, AvgCA). We chose market averages to avoid relying on a single bookmaker. The panel of bookmakers can change. In particular, the provider reports a change in Pinnacle coverage in 2025.

The shared load_data function in tools.py parses dates, trims text, sorts each season and checks duplicates, missing fields, prices, goals and results. All rows passed. The test suite checks every possible home–away pairing. The optional [OpenFootball](https://github.com/openfootball/football.json) comparison matched all dates, clubs and full-time scores. It does not check odds. During this check an AI-generated script failed because some 2025/26 scores are lists, while others are objects containing a full-time field. The revised check handles both.

- Run `python -m unittest -v` for schedule, information leakage, model and app tests.
- Run `python check_data.py` for the independent online comparison.

## What we found

Home teams won 1,155 games, visitors won 876 and 629 ended level. A chi-square test rejects equal proportions (χ² = 156.21, p = 1.20e-34). A paired t-test rejects zero mean goal difference (t = 6.43, p = 1.54e-10). The mean was 1.551 home goals versus 1.314 away. Teams appear repeatedly, so match independence is an approximation. In 2020/21 visitors won nine more games even though hosts scored four more goals. The [Premier League's discussion of crowd restrictions](https://www.premierleague.com/en/news/2165807) provides context. All counts here come from individual CSV results.

### Two follow-up questions

**Who won when the game ended without a draw?** Home sides won 1,155 of 2,031 decisive games, or 56.9%. An exact two-sided binomial test against 50% gives p = 6.49e-10. The 95% interval is 54.7% to 59.0%. The 43.4% figure above includes all draws.

**Was the home goal gap smaller in 2020/21?** Home goals minus away goals averaged 0.011 per game that season and 0.275 in the other six seasons. A two-sided Welch test of equal means gives t = −2.52 and p = 0.0119. We chose this comparison after inspecting the chart. The same teams play repeatedly, some other games also had restrictions, and other factors changed. This exploratory result cannot establish what fans alone contributed.

## How we forecast

A home win is 1. A draw or an away win is 0. For a match with prices H, D and A, the market home probability is (1/H) divided by (1/H + 1/D + 1/A). We use its log odds as the input to logistic regression. Recent form is the difference in points per game over each club's previous five league fixtures in that season. Use all prior matches if fewer than five exist and one point before the first game. Results update form only after the prediction. Current goals, shots and cards are excluded.

The first five seasons train the three candidates. The 2024/25 validation Brier scores were 0.202964 for odds, 0.231612 for form and 0.203115 for both. We selected odds only, then refitted all models through 2024/25. The final test uses the 380 matches of 2025/26. The Keras notebook uses eight tanh units and one sigmoid unit, selects the epoch on validation loss and refits on the same 2,280 games. The app reads its saved results.

| Forecast | Brier ↓ | Accuracy at 50% |
|---|---:|---:|
| Dummy training rate | 0.244655 | 57.37% |
| Average closing market | 0.215140 | 63.16% |
| Logistic, odds only | 0.215201 | 63.42% |
| Logistic, form only | 0.240569 | 58.16% |
| Logistic, odds and form | 0.215084 | 62.63% |
| Keras, odds only | 0.215810 | 63.16% |

The combined model had the lowest test error, just 0.000056 below the market. The selected logistic model and the combined model both outperformed Keras on Brier score. A more flexible network had only the market forecast to work with. Five-game form ignores opponent quality. One league and one test season limit generalisation. Forecast quality alone cannot establish betting profits.

## Team contributions

| Team member | Work recorded in the repository | Presentation |
|---|---|---|
| Natan | Coordinated the project and published the data preparation, models, notebook, app and tests with AI assistance. Deployed the Streamlit app. | Question, sources and cleaning |
| Yehor | Compiled the [season table](STATISTICS.md), compared 2020/21 with the other seasons and explained the four statistical tests. | Charts, statistical tests and forecast evaluation |
| Adam | Documented [ten match replays and three odds calculator tests](MODEL_TESTS.md), compared Keras with logistic regression and explained the limits of the results. | Keras, live demo and limitations |

AI assisted with retrieving data, writing code, training models, testing, documentation and presentation materials. The [presentation guide](presentation/README.md) includes a ten-minute walkthrough and practice questions for everyone.
