'''
mistral/few_shot.py

Few-shot prompt (version 2): the definitions prompt plus 3 real examples per
label, taken from the GoEmotions TRAINING set (never from validation or test).
The prompt text is in src/prompts.py (the same for every model).

Saves the predictions to results/mistral/few_shot_validation.csv and shows
the accuracy (overall and per sentiment).
'''

import ollama
import pandas as pd
import os
import sys

# Project root = two levels above src/mistral/
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results", "mistral")  # each model has its own folder

sys.path.append(os.path.join(ROOT, "src"))
from prompts import PROMPTS, parse_answer

MODEL = "mistral:7b"  # Mistral 7B (Mistral AI), runs locally with Ollama

df = pd.read_csv(os.path.join(DATA_DIR, "sample_validation.csv"))
STRATEGY = "few_shot"
PROMPT = PROMPTS[STRATEGY]


def classify(comment):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(comment=comment)}],
        options={"temperature": 0, "num_predict": 10},  # same answer every time; short answer
    )
    return parse_answer(response["message"]["content"])  # "Negative." -> "negative"


print(f"Model: {MODEL} | Prompt: {STRATEGY}\n")

predictions = []  # keep the answers
for i, (_, row) in enumerate(df.iterrows(), start=1):
    print(f"[{i}/{len(df)}] Sending...")
    prediction = classify(row["text"])
    predictions.append(prediction)
    print(f"  Ollama: {prediction}  |  True: {row['sentiment']}")

# Save the results
df["prediction"] = predictions
os.makedirs(RESULTS_DIR, exist_ok=True)
df.to_csv(os.path.join(RESULTS_DIR, f"{STRATEGY}_validation.csv"), index=False)

# Overall accuracy
correct = df["prediction"] == df["sentiment"]
print(f"\nModel: {MODEL} | Prompt: {STRATEGY}")
print(f"Accuracy: {correct.mean():.1%} ({correct.sum()}/{len(df)})")

# Accuracy per sentiment
print("\nCorrect answers per sentiment:")
for sentiment in ["positive", "negative", "ambiguous", "neutral"]:
    part = correct[df["sentiment"] == sentiment]
    print(f"  {sentiment:<10} {part.sum():>3}/{len(part)}  ({part.mean():.0%})")

# Confusion table: rows = true sentiment, columns = model's answer
print("\nTrue sentiment (rows) vs model's answer (columns):")
print(pd.crosstab(df["sentiment"], df["prediction"]))
