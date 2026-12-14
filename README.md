# Machine Learning Project

| Part | Data | Task | Models |
|---|---|---|---|
| A | Medical Insurance Cost ([Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)) | Regression: predict charges | Linear Regression, KNN, Voting (bonus) |
| B | Fruits-360 ([Kaggle](https://www.kaggle.com/datasets/moltean/fruits)) | Image classification: apple / banana / orange | Logistic Regression, KNN, K-Means |
| C | SMS Spam Collection ([UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)) | Text classification: spam / ham | Logistic Regression, Linear SVM |
| D | | GUI | Streamlit |

## Results (test set)

| Part | Model | Result |
|---|---|---|
| A | Linear Regression | MAE 4041.91, RMSE 6162.78, R2 0.7774 |
| A | KNN (k=3) | MAE 3270.54, RMSE 5451.26, R2 0.8259 |
| A | Voting | MAE 3334.08, RMSE 5428.22, R2 0.8273 |
| B | Logistic Regression (C=0.0001) | accuracy 1.0000 |
| B | KNN (k=1) | accuracy 0.9796 |
| B | K-Means | accuracy 0.6735, silhouette 0.5684 |
| C | Logistic Regression (C=100) | accuracy 0.9845, spam F1 0.9355 |
| C | Linear SVM (C=10) | accuracy 0.9820, spam F1 0.9255 |

The full report is in [report/report.md](report/report.md).

## Folders

```
part_a_numerical/   notebook + data/insurance.csv
part_b_images/      notebook + data/fruits-360 (only the 3 classes we used)
part_c_text/        notebook + data/SMSSpamCollection
gui/                app.py (Streamlit), test_examples.md, sample_images/
models/             saved models (made by the notebooks)
report/             report + GUI screenshots
```

All datasets are small, so they are included in the repository.

## How to run

```
pip install -r requirements.txt
```

Open each notebook and run all cells (run A, B and C before the GUI because they save the models).

Then from the main folder:

```
streamlit run gui/app.py
```

Inputs to try in each tab and their expected predictions are in [gui/test_examples.md](gui/test_examples.md).

## Team

| Name | ID | Work |
|---|---|---|
| سيف الدين وائل محمود محمد | 212400510 | Team leader, GitHub repository, GUI (Streamlit) |
| أحمد أشرف عبد الفتاح أحمد | 212231109 | Part A: EDA, preprocessing, Linear Regression, KNN, Voting |
| زياد محمد عبدالرحيم سالم | 212400927 | Part B: image loading, preprocessing, Logistic Regression, KNN |
| احمد جميل يحي توفيق | 212130038 | Part B: K-Means, results and discussion |
| محمود هيثم محمود | 212400767 | Part C: text cleaning, TF-IDF, Logistic Regression, Linear SVM |
| أدهم سامر هيثم والي | 212401940 | Report, GUI test examples |
