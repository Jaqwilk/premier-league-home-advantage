# Machine Learning Model Tests

## 1. Match Prediction Tests

Ten matches were tested using Replay a match. Scores show the home team's goals first. At 50% or above, the prediction is a home win; below 50%, it is a draw or an away win.

| Match | Predicted home win probability | Actual score | Correct prediction (Yes/No) |
| --- | --- | --- | --- |
| Man City vs Liverpool | 49.74% | 3-0 | No |
| Arsenal vs Chelsea | 63.64% | 2-1 | Yes |
| Liverpool vs Bournemouth | 74.55% | 4-2 | Yes |
| Arsenal vs Man City | 46.15% | 1-1 | Yes |
| Chelsea vs Arsenal | 30.81% | 1-1 | Yes |
| Man United vs Liverpool | 39.85% | 3-2 | No |
| Tottenham vs Arsenal | 12.34% | 1-4 | Yes |
| Newcastle vs Chelsea | 33.21% | 2-2 | Yes |
| Everton vs Man United | 26.18% | 0-1 | Yes |
| Aston Villa vs Tottenham | 41.63% | 1-2 | Yes |

The model made 8 correct predictions out of 10 (80%). The incorrect predictions were Man City vs Liverpool and Man United vs Liverpool. Ten selected matches are a small sample. These results cannot show how well the model performs across all matches.
