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

## 2. Neural Network Results

Our Keras neural network predicts the probability that the home team wins. It uses information from pre-match odds. The learning curve shows training and validation loss over 40 epochs, or training rounds. Training loss measures prediction errors on the training data. Validation loss measures errors on separate data used to check learning. Both losses generally decreased, although validation loss rose slightly at the start. Validation loss was lowest at epoch 40. There is no clear sign of overfitting in these 40 epochs because validation loss did not keep rising while training loss fell. Keras reached 63.16% test accuracy, compared with 63.42% for odds-only logistic regression. Its Brier score was also slightly worse: 0.215810 versus 0.215201, where lower is better. A more complicated model is not always better when it uses the same limited information.

## 3. Odds Calculator and Model Limitations

The calculator uses odds only. With home/draw/away odds of 2.10/3.50/3.60, it displayed a 45.78% home win probability. Changing only the home odds to 1.75 increased this to 50.52%. With odds of 3.50/3.40/2.10, the probability was 26.37%. Lower home odds usually mean the market considers a home win more likely. At 50% or above, the model predicts a home win; below 50%, it predicts a draw or an away win. Therefore, only the second example predicted a home win. Football predictions cannot be guaranteed because unexpected events affect results. Two limitations are that the calculator uses only odds and the final evaluation covers only one Premier League season.
