# GUI test examples

Run `streamlit run gui/app.py` from the main folder and try these inputs.

## Insurance cost (KNN, k=3)

| Age | Sex | BMI | Children | Smoker | Region | Prediction |
|---|---|---|---|---|---|---|
| 19 | female | 27.9 | 0 | no | northwest | $2,412.20 |
| 45 | male | 25.0 | 2 | no | southeast | $7,590.22 |
| 60 | male | 32.0 | 1 | no | northeast | $10,815.74 |
| 30 | male | 24.0 | 0 | yes | southwest | $17,031.47 |
| 30 | female | 35.0 | 0 | yes | northeast | $41,004.77 |
| 55 | female | 38.0 | 3 | yes | southeast | $32,021.47 |

- Changing smoker from no to yes increases the prediction a lot.
- For smokers, BMI above 30 gives a much higher prediction.
- The last prediction is lower than it should be. Smokers in the data with similar age and BMI pay around $44,000 to $48,000, but some of the nearest neighbors have a lower BMI.

## Fruit image (Logistic Regression)

Upload the images from `gui/sample_images/`. All of them come from our test set (the half of the Test folder used only for the final evaluation), so the model never saw them during training or tuning.

| Image | Prediction | Probability |
|---|---|---|
| apple.jpg | Apple Red 1 | 70.2% |
| apple_2.jpg | Apple Red 1 | 72.0% |
| apple_3.jpg | Apple Red 1 | 51.7% |
| banana.jpg | Banana 1 | 79.3% |
| banana_2.jpg | Banana 1 | 92.7% |
| banana_3.jpg | Banana 1 | 93.9% |
| orange.jpg | Orange 1 | 68.3% |
| orange_2.jpg | Orange 1 | 71.6% |
| orange_3.jpg | Orange 1 | 65.5% |

- The probabilities are not near 100% because C = 0.0001 is strong regularization, but all predictions are correct.
- Real photos with a different background may be predicted wrong, because the model only saw fruits on a white background.

## SMS spam (Linear SVM)

| Message | Prediction |
|---|---|
| WINNER!! You have won a 1000 prize. Call 09061701461 to claim now | SPAM |
| URGENT! Your mobile number has been selected for a free gift. Reply YES to claim | SPAM |
| Free entry to win a new iPhone. Text WIN to 80086 now | SPAM |
| Hey, are we still meeting for lunch tomorrow? | HAM |
| I'll be home late tonight, can you buy some bread? | HAM |
| Ok, see you at the station at 7 | HAM |
| Latest News! Police station toilet stolen, cops have nothing to go on! | HAM (wrong, it is spam in the dataset) |

The last message is from the test set. Both models miss it because it has none of the common spam words.
