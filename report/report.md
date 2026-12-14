# Machine Learning Project Report

Team number: 52

We used random_state = 42 in all splits and models so the results can be repeated.

---

## Part A: Numerical Data (Regression)

### 1. Dataset

- Name: Medical Insurance Cost
- Source: https://www.kaggle.com/datasets/mirichoi0218/insurance
- Samples: 1338 (1337 after removing 1 duplicate)
- Features: age, sex, bmi, children, smoker, region
- Target: charges (yearly medical cost)
- Split: 70% train, 15% validation, 15% test (935 / 201 / 201)

### 2. EDA and preprocessing

We used describe(), histograms, a correlation heatmap and scatter plots.

- charges is skewed to the right. Most people pay less than 15,000 but some pay more than 60,000.
- smoker is the most important feature (correlation 0.79 with charges).
- From the bmi vs charges plot, high bmi increases the charges only for smokers.

Preprocessing steps:

- There are no missing values.
- We removed 1 duplicated row, because it adds no new information.
- sex and smoker were changed to 0 and 1, because each has only two values.
- region was one-hot encoded with drop_first=True, because it has 4 values and they have no order. drop_first removes one column because it can be known from the other three.
- We used StandardScaler (fit on train only), because KNN depends on distances and age and bmi have bigger ranges than the other columns.

After preprocessing we have 8 features: age, sex, bmi, children, smoker, region_northwest, region_southeast, region_southwest.

### 3. Models

- Linear Regression (no hyperparameters).
- KNN Regressor: we tried k from 1 to 30 and chose the k with the lowest validation RMSE. Best k = 3.
- Voting Regressor (bonus): average of Linear Regression and KNN (k=3).

![KNN tuning](../part_a_numerical/figures/knn_tuning.png)

When k = 1 the training error is 0 but the validation error is high (overfitting). When k is large both errors increase (underfitting).

### 4. Test results

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 4041.91 | 6162.78 | 0.7774 |
| KNN (k=3) | 3270.54 | 5451.26 | 0.8259 |
| Voting | 3334.08 | 5428.22 | 0.8273 |

![Predicted vs Actual](../part_a_numerical/figures/predicted_vs_actual.png)

### 5. Discussion

KNN is better than Linear Regression in MAE, RMSE and R2.

We checked the mean error of each model for 3 groups in the test set:

| Group | Count | Mean charges | Linear error | KNN error |
|---|---|---|---|---|
| non smokers | 162 | 8091 | +130 | +384 |
| smokers, bmi <= 30 | 15 | 22065 | +6700 | +3083 |
| smokers, bmi > 30 | 24 | 43405 | -9751 | -3656 |

Linear Regression uses one weight for bmi for all people, but bmi only affects smokers. So it predicts too high for smokers with low bmi and too low for smokers with high bmi. It also gave 4 negative predictions. KNN uses the 3 closest people, so it handles this better.

The Voting model is very close to KNN (a bit lower RMSE, a bit higher MAE). It did not improve much because it averages KNN with a weaker model.

---

## Part B: Image Data (Classification)

### 1. Dataset

- Name: Fruits-360
- Source: https://www.kaggle.com/datasets/moltean/fruits
- We used 3 classes only: Apple Red 1, Banana 1, Orange 1
- Image size: 100x100, resized to 32x32
- Total images: 1951

| Class | Train | Validation | Test |
|---|---|---|---|
| Apple Red 1 | 492 | 82 | 82 |
| Banana 1 | 490 | 83 | 83 |
| Orange 1 | 479 | 80 | 80 |
| Total | 1461 | 245 | 245 |

The images of each fruit are taken from a video of the fruit rotating, so images next to each other are almost the same. At first we mixed all the images and split them randomly, and KNN got 100%, because the test set had images very similar to the training images. So we used the Training folder for training, and we split the Test folder 50/50 into validation and test (stratified).

### 2. Preprocessing

- Convert images to RGB and resize to 32x32 so all images have the same number of features.
- Divide pixels by 255 so the values are between 0 and 1. This puts all features on the same scale, which matters for KNN distances.
- Flatten each image to one row: 32 x 32 x 3 = 3072 features.

### 3. Models

- Logistic Regression: we tried C = 0.00001, 0.0001, 0.001, 0.01, 0.1, 1. Best C = 0.0001.
- KNN: we tried k = 1, 3, 5, 7, 9, 15, 25, 51. Best k = 1.
- K-Means with 3 clusters.

![Tuning](../part_b_images/figures/tuning.png)

Many values gave the same validation accuracy (C >= 0.0001 gave 100% and k from 1 to 15 gave 98.8%), and argmax chose the first one.

### 4. Test results

| Model | Accuracy |
|---|---|
| Logistic Regression (C=0.0001) | 1.0000 |
| KNN (k=1) | 0.9796 |
| K-Means | 0.6735 |

Precision / Recall / F1 for each class:

| Class | Logistic Regression | KNN | K-Means |
|---|---|---|---|
| Apple Red 1 | 1.00 / 1.00 / 1.00 | 1.00 / 0.94 / 0.97 | 0.51 / 1.00 / 0.67 |
| Banana 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Orange 1 | 1.00 / 1.00 / 1.00 | 0.94 / 1.00 / 0.97 | 0.00 / 0.00 / 0.00 |

![Confusion matrices](../part_b_images/figures/confusion_matrices.png)

K-Means clusters on the training set:

| Cluster | Apple | Banana | Orange | Label |
|---|---|---|---|---|
| 0 | 492 | 0 | 479 | Apple Red 1 |
| 1 | 0 | 245 | 0 | Banana 1 |
| 2 | 0 | 245 | 0 | Banana 1 |

Silhouette score (test): 0.5684

![K-Means centers](../part_b_images/figures/kmeans_centers.png)

### 5. Discussion

Logistic Regression got 100% on the test set. KNN made 5 mistakes, all of them apples predicted as oranges, because they have similar shape and color.

The task is easy because every image has one fruit on a white background and the 3 fruits have different colors and shapes.

Logistic Regression and KNN are supervised: they learn from the labels. K-Means is unsupervised: it does not use the labels and only groups images that look similar. It put apples and oranges in the same cluster and divided the bananas into 2 clusters. No cluster was labeled orange, so all oranges were wrong and the accuracy was 67%. The silhouette score (0.57) means the clusters are separated, but they are not the same as the classes.

We used Logistic Regression in the GUI because it had the best accuracy and it gives a probability for each class.

---

## Part C: Text Data (Classification)

### 1. Dataset

- Name: SMS Spam Collection
- Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Samples: 5574 (5171 after removing 403 duplicates)
- Classes: ham 4518 (87%), spam 653 (13%)
- Split: 70 / 15 / 15 stratified (3619 / 776 / 776)
- Spam messages in train / val / test: 457 / 98 / 98

### 2. Preprocessing

- We read the file with quoting=csv.QUOTE_NONE, because some messages have " and pandas joined some lines together.
- Removed 403 duplicated messages, so the same message can't be in train and test.
- 240 messages had HTML codes like `&lt;#&gt;`, so we used html.unescape and removed anything between < and >.
- Lowercase, because "Free" and "free" are the same word.
- Kept letters only, to remove punctuation and numbers.
- Removed English stopwords (like "the" and "to"), because they appear in almost every message and don't help.
- TF-IDF (fit on train only). It gives a high value to words that are common in one message but rare in the other messages.

The vocabulary size is 6044 words.

### 3. Models

The data is imbalanced (a model that always says ham gets 87% accuracy), so we chose C using the spam F1-score on the validation set.

| C | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.0000 | 0.0000 | 0.7143 | 0.8715 | 0.9189 | 0.9043 |
| Linear SVM | 0.0000 | 0.8000 | 0.9130 | 0.9206 | 0.9158 | 0.9158 |

![Tuning](../part_c_text/figures/tuning.png)

Best C: 100 for Logistic Regression and 10 for Linear SVM. With small C the models predict ham for all messages, so F1 = 0.

### 4. Test results

| Model | Accuracy | Class | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (C=100) | 0.9845 | ham | 0.9840 | 0.9985 | 0.9912 |
| | | spam | 0.9886 | 0.8878 | 0.9355 |
| Linear SVM (C=10) | 0.9820 | ham | 0.9840 | 0.9956 | 0.9897 |
| | | spam | 0.9667 | 0.8878 | 0.9255 |

![Confusion matrices](../part_c_text/figures/confusion_matrices.png)

### 5. Discussion

The two models give very close results because both are linear and use the same TF-IDF features. Both found 87 of the 98 spam messages. Logistic Regression predicted 1 ham message as spam and the SVM predicted 3.

The words with the highest spam weights are: txt, uk, claim, www, text, service, reply, mobile, prize, video.

10 of the 11 missed spam messages were missed by both models. Some of them depend on phone numbers and prices, and we removed all numbers in cleaning. So the problem is in the features, not in the models.

We used the SVM in the GUI because it had the higher validation F1 (0.9206 vs 0.9189). Logistic Regression was a little better on the test set, but we did not use the test set to choose the model.

---

## GUI (Streamlit)

The GUI loads the saved models from the models folder and uses the same preprocessing as the notebooks (the same scaler, image size, text cleaning and TF-IDF vectorizer).

| Insurance cost (KNN) | Fruit image (Logistic Regression) | SMS spam (Linear SVM) |
|---|---|---|
| ![](screenshots/tab_insurance.png) | ![](screenshots/tab_fruit.png) | ![](screenshots/tab_sms.png) |
