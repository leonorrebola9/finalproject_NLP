'''
baseline.py

Classic baseline TRAINED on GoEmotions, to compare with the LLMs (which are not trained):
Naive Bayes with word counts (scikit-learn).

Naive Bayes counts how often each word appears in the comments of each sentiment
(training set). For a new comment, it chooses the sentiment in which its words are
most frequent.

1. Trains on the GoEmotions TRAINING set (~40k comments), with the same
   emotion -> sentiment mapping as the samples (mixed comments are removed).
2. Evaluates on the validation sample and once on the TEST sample
   (600 comments), the same comments as the LLMs.

No parameter is tuned. The only option: fit_prior=False, so that no sentiment is
favored from the start (the samples have the same number of comments per sentiment).

Runs on the CPU in a few seconds. Saves the predictions to results_baseline/.

Run from the project root:  python src/baseline.py
'''

import os

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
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
    """Accuracy, F1 macro, accuracy per sentiment and confusion table."""
    correct = df["prediction"] == df["sentiment"]
    print(f"\n{title}")
    print(f"Accuracy: {correct.mean():.1%} ({correct.sum()}/{len(df)})")
    print(f"F1 macro: {f1_score(df['sentiment'], df['prediction'], average='macro'):.2f}")
    print("\nCorrect answers per sentiment:")
    for s in SENTIMENTS:
        part = correct[df["sentiment"] == s]
        print(f"  {s:<10} {part.sum():>3}/{len(part)}  ({part.mean():.0%})")
    print("\nTrue sentiment (rows) vs model's answer (columns):")
    print(pd.crosstab(df["sentiment"], df["prediction"]))


# 1) Training data: the whole GoEmotions training set, without mixed comments
train = pd.read_csv(os.path.join(DATA_DIR, "goemotions", "go_emotions_train.csv"))
train["sentiment"] = train["emotions"].apply(to_sentiment)
train = train[train["sentiment"] != "mixed"]
print(f"Training comments: {len(train)}")

# Each comment becomes the count of each word; Naive Bayes learns which words go with each sentiment
vectorizer = CountVectorizer()
model = MultinomialNB(fit_prior=False)  # no sentiment is favored from the start
model.fit(vectorizer.fit_transform(train["text"]), train["sentiment"])

# 2) Evaluation on the validation and test samples (the same comments as the LLMs)
os.makedirs(RESULTS_DIR, exist_ok=True)
for sample in ["validation", "test"]:
    df = pd.read_csv(os.path.join(DATA_DIR, "samples", f"sample_{sample}.csv"))
    df["prediction"] = model.predict(vectorizer.transform(df["text"]))
    df.to_csv(os.path.join(RESULTS_DIR, f"naive_bayes_{sample}.csv"), index=False)
    show_results(df, f"===== Naive Bayes | Sample: {sample.upper()} =====")

print("\nSaved results_baseline/naive_bayes_validation.csv and naive_bayes_test.csv")