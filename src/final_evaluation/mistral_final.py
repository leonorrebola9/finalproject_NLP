'''
final_evaluation/mistral_final.py

FINAL EVALUATION of Mistral 7B (Mistral AI) on the TEST sample (600 comments), run only once.
Uses the prompt chosen on the validation sample (STRATEGY below).
The prompt text is in src/prompts.py (the same for every model).

Saves the predictions to results/mistral/<strategy>_test.csv and shows
the accuracy (overall and per sentiment).
'''

import ollama
import pandas as pd
import os
import sys

# Project root = two levels above src/final_evaluation/
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results", "mistral")

sys.path.append(os.path.join(ROOT, "src"))
from llm_scripts.prompts import PROMPTS, parse_answer, parse_reasoning

MODEL = "mistral:7b"  # Mistral 7B (Mistral AI), runs locally with Ollama

# Best prompt on the validation sample (change it only after comparing the prompts on validation)
STRATEGY = "chain_of_thought"
PROMPT = PROMPTS[STRATEGY]

df = pd.read_csv(os.path.join(DATA_DIR, "sample_test.csv"))


def classify(comment):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(comment=comment)}],
        options={"temperature": 0, "num_predict": 300 if STRATEGY == "chain_of_thought" else 10},
    )
    text = response["message"]["content"]
    if STRATEGY == "chain_of_thought":
        return parse_reasoning(text)[0]
    return parse_answer(text)


print(f"Model: {MODEL} | Prompt: {STRATEGY} | Sample: TEST\n")

predictions = []  # keep the answers
for i, (_, row) in enumerate(df.iterrows(), start=1):
    print(f"[{i}/{len(df)}] Sending...")
    prediction = classify(row["text"])
    predictions.append(prediction)
    print(f"  Ollama: {prediction}  |  True: {row['sentiment']}")

# Save the results
df["prediction"] = predictions
os.makedirs(RESULTS_DIR, exist_ok=True)
df.to_csv(os.path.join(RESULTS_DIR, f"{STRATEGY}_test.csv"), index=False)

# Overall accuracy
correct = df["prediction"] == df["sentiment"]
print(f"\nModel: {MODEL} | Prompt: {STRATEGY} | Sample: TEST")
print(f"Accuracy: {correct.mean():.1%} ({correct.sum()}/{len(df)})")

# Accuracy per sentiment
print("\nCorrect answers per sentiment:")
for sentiment in ["positive", "negative", "ambiguous", "neutral"]:
    part = correct[df["sentiment"] == sentiment]
    print(f"  {sentiment:<10} {part.sum():>3}/{len(part)}  ({part.mean():.0%})")

# Confusion table: rows = true sentiment, columns = model's answer
print("\nTrue sentiment (rows) vs model's answer (columns):")
print(pd.crosstab(df["sentiment"], df["prediction"]))
