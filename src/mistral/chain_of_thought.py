'''
mistral/chain_of_thought.py

Chain-of-thought prompt (version 2): definitions + examples, but the model
first reasons in two steps (is an emotion clearly expressed? which one?)
and only then gives the final label. The reasoning is saved in the CSV.
The prompt text is in src/prompts.py (the same for every model).

Saves the predictions to results/mistral/chain_of_thought_validation.csv and shows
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
from prompts import PROMPTS, parse_reasoning

MODEL = "mistral:7b"  # Mistral 7B (Mistral AI), runs locally with Ollama

df = pd.read_csv(os.path.join(DATA_DIR, "sample_validation.csv"))
STRATEGY = "chain_of_thought"
PROMPT = PROMPTS[STRATEGY]


def classify(comment):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(comment=comment)}],
        options={"temperature": 0, "num_predict": 300},  # same answer every time; room for the reasoning
    )
    return parse_reasoning(response["message"]["content"])  # (prediction, reasoning)


print(f"Model: {MODEL} | Prompt: {STRATEGY}\n")

predictions = []  # keep the answers
reasonings = []   # keep the explanations
for i, (_, row) in enumerate(df.iterrows(), start=1):
    print(f"[{i}/{len(df)}] Sending...")
    prediction, reasoning = classify(row["text"])
    predictions.append(prediction)
    reasonings.append(reasoning)
    print(f"  Ollama: {prediction}  |  True: {row['sentiment']}")

# Save the results
df["prediction"] = predictions
df["reasoning"] = reasonings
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
