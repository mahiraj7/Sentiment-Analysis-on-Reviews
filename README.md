# Sentiment Analysis on Reviews

A machine learning project that classifies text reviews as **positive** or **negative** using **TF-IDF** feature extraction and a **Multinomial Naive Bayes** classifier. The trained model and vectorizer are saved with `joblib` so they can be reused for predictions without retraining.

---

## Overview

Customer reviews are a rich source of feedback, but reading them at scale is impractical. This project automates the process by training a classifier that predicts the sentiment of a review from its text.

The pipeline covers:

1. Loading and cleaning review data
2. Text preprocessing (lowercasing, punctuation removal)
3. Converting text to numerical features with TF-IDF
4. Training a Multinomial Naive Bayes model
5. Evaluating with accuracy, a confusion matrix, and a classification report
6. Saving the trained model and vectorizer for later use

---

## Tech Stack

| Library | Purpose |
|---|---|
| **pandas** | Loading and handling the dataset |
| **string** | Removing punctuation during text cleaning |
| **scikit-learn** | TF-IDF vectorization, train/test split, Naive Bayes model, evaluation metrics |
| **joblib** | Saving and loading the trained model and vectorizer |

---

## Project Workflow

```
Raw Reviews -> Text Cleaning -> TF-IDF Vectorization -> Train/Test Split
                                                              |
                                        Multinomial Naive Bayes Training
                                                              |
                                  Evaluation (Accuracy, Confusion Matrix, Report)
                                                              |
                                       Save Model + Vectorizer (joblib)
```

**1. Data loading** - Reviews and their sentiment labels are read into a pandas DataFrame.

**2. Preprocessing** - Text is lowercased and punctuation is stripped using `string.punctuation`.

**3. Feature extraction** - `TfidfVectorizer` converts each review into a weighted vector that reflects how important each word is within the review relative to the whole dataset.

**4. Train/test split** - `train_test_split` divides the data so the model is evaluated on reviews it has never seen.

**5. Model training** - `MultinomialNB` is trained on the TF-IDF vectors. Naive Bayes is fast, works well on sparse text data, and is a strong baseline for sentiment tasks.

**6. Evaluation** - Performance is measured using:
- `accuracy_score` - overall fraction of correct predictions
- `confusion_matrix` - breakdown of true/false positives and negatives
- `classification_report` - precision, recall, and F1-score per class

**7. Model persistence** - The trained model and fitted vectorizer are saved with `joblib`.
**Mahiraj Singh Baghela**

Feel free to open an issue or submit a pull request if you have suggestions for improving this project.
