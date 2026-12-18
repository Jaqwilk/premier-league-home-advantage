# Home advantage in the Premier League

## Research plan before analysis

**Question.** Do home teams win more often than away teams? Can a simple model using recent form forecast a home win more accurately than the pre-match betting market?

**Hypotheses.** We expect more home wins than away wins and a positive average home goal difference. We expect market probabilities to beat recent form alone because prices can reflect more information than the last five games. We will also check whether adding form to market information helps.

**Data plan.** Use the English Premier League (E0) season files from Football-Data.co.uk. Aim for 2019/20 through 2025/26, including the disrupted 2020/21 season. Check fixture counts, dates, duplicates, scores, results and three-way pre-match prices. Use the latest complete season for testing and all earlier seasons for training.

**Evaluation.** Compare a constant baseline, implied market probabilities adjusted for margin, and logistic regression using odds, form or both. Use Brier score as the primary measure of probability error and accuracy at 50% as a secondary measure. Keep test matches out of model selection. Use a chi-square test for three equally common outcomes and a paired t-test for goals at a 5% significance level.
