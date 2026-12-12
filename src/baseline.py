'''
baseline.py

Classic baseline TRAINED on GoEmotions, to compare with the LLMs (which are not trained):
TF-IDF (words and pairs of words) + logistic regression (scikit-learn).

1. Trains on the GoEmotions TRAINING set (~40k comments), with the same
   emotion -> sentiment mapping as the samples (mixed comments are removed).
2. Chooses the regularization strength C on the VALIDATION sample (200 comments).
3. Evaluates once on the TEST sample (600 comments), the same comments as the LLMs.

Runs on the CPU in a few seconds. Saves the predictions to results_baseline/.

Run from the project root:  python src/baseline.py
'''

import os
from math import sqrt

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Project root = one level above src/
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results_baseline")  # outside results/, so it is not mixed with the LLMs

SENTIMENTS = ["positive", "negative", "ambiguous", "neutral"]

# Official GoEmotions mapping: emotion -> sentiment
POSITIVE = {"admiration", "amusement", "approval", "caring", "desire", "excitement",
            "gratitude", "joy", "love", "optimism", "pride", "relief"}
NEGATIVE = {"anger", "annoyance", "disappointment", "disapproval", "disgust",
            "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness"}
AMBIGUOUS = {"confusion", "curiosity", "realization", "surprise"}


def to_sentiment(emotions):
    """'joy;love' -> 'positive'. Comments with emotions of different sentiments -> 'mixed'."""
    sentiments = set()
    for emotion in emotions.split(";"):
        if emotion in POSITIVE:
            sentiments.add("positive")
        elif emotion in NEGATIVE:
            sentiments.add("negative")
        elif emotion in AMBIGUOUS:
            sentiments.add("ambiguous")
        else:
            sentiments.add("neutral")
    return sentiments.pop() if len(sentiments) == 1 else "mixed"


def show_results(df, title):
    """Accuracy (with 95% confidence interval), F1 macro, accuracy per sentiment and confusion table."""
    correct = df["prediction"] == df["sentiment"]
    acc = correct.mean()
    margin = 1.96 * sqrt(acc * (1 - acc) / len(df))
    print(f"\n{title}")
    print(f"Accuracy: {acc:.1%} ({correct.sum()}/{len(df)})  "
          f"IC 95%: {acc - margin:.1%} - {acc + margin:.1%}")
    print(f"F1 macro: {f1_score(df['sentiment'], df['prediction'], average='macro'):.2f}")
    print("\nCorrect answers per sentiment:")
    for s in SENTIMENTS:
        part = correct[df["sentiment"] == s]
        print(f"  {s:<10} {part.sum():>3}/{len(part)}  ({part.mean():.0%})")
    print("\nTrue sentiment (rows) vs model's answer (columns):")
    print(pd.crosstab(df["sentiment"], df["prediction"]))


# 1) Training data: the whole GoEmotions training set, without mixed comments
train = pd.read_csv(os.path.join(DATA_DIR, "go_emotions_train.csv"))
train["sentiment"] = train["emotions"].apply(to_sentiment)
train = train[train["sentiment"] != "mixed"]
print(f"Training comments: {len(train)}")
print(train["sentiment"].value_counts().to_string())

validation = pd.read_csv(os.path.join(DATA_DIR, "sample_validation.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "sample_test.csv"))

# TF-IDF: each comment becomes a vector with the weight of each word (and pair of words)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_train = tfidf.fit_transform(train["text"])
X_validation = tfidf.transform(validation["text"])
X_test = tfidf.transform(test["text"])


def train_model(C):
    # class_weight="balanced": the training set has many more neutral comments,
    # but the samples have the same number of comments per sentiment
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return model.fit(X_train, train["sentiment"])


# 2) Choose C on the validation sample (never on the test)
print("\nChoosing C on the validation sample (F1 macro):")
best_C, best_f1 = None, -1
for C in [0.1, 0.3, 1, 3, 10]:
    f1 = f1_score(validation["sentiment"], train_model(C).predict(X_validation), average="macro")
    print(f"  C = {C:<4} F1 macro = {f1:.3f}")
    if f1 > best_f1:
        best_C, best_f1 = C, f1
print(f"Best: C = {best_C}")

# 3) Final model: validation results and the single evaluation on the test sample
model = train_model(best_C)
os.makedirs(RESULTS_DIR, exist_ok=True)
for name, df, X in [("validation", validation, X_validation), ("test", test, X_test)]:
    df["prediction"] = model.predict(X)
    df.to_csv(os.path.join(RESULTS_DIR, f"tfidf_{name}.csv"), index=False)
    show_results(df, f"===== TF-IDF + logistic regression | Sample: {name.upper()} =====")

print(f"\nSaved results_baseline/tfidf_validation.csv and tfidf_test.csv")