'''
evaluation.py

Code shared by the experiments of every LLM (llama.py, mistral.py, gemma.py):
sends each comment of a sample to the model, saves the answers and shows the results.

The prompts are in prompts.py (the same for every model).
'''

import os
import ollama
import pandas as pd
from prompts import PROMPTS, parse_answer, parse_reasoning

# Project root = two levels above src/llm_scripts/
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")

STRATEGIES = ["zero_shot", "definitions", "few_shot", "chain_of_thought"]
SENTIMENTS = ["positive", "negative", "ambiguous", "neutral"]


def classify(model, strategy, comment):
    """Ask the model for the sentiment of one comment. Returns (prediction, reasoning)."""
    cot = strategy == "chain_of_thought"
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPTS[strategy].format(comment=comment)}],
        # temperature 0: same answer every time; num_predict: maximum length of the answer
        options={"temperature": 0, "num_predict": 300 if cot else 10},
    )
    text = response["message"]["content"]
    if cot:
        return parse_reasoning(text)  # the reasoning is kept for the error analysis
    return parse_answer(text), None   # "Negative." -> "negative"


def show_results(df, title):
    """Accuracy (overall and per sentiment) and the confusion table."""
    correct = df["prediction"] == df["sentiment"]
    print(f"\n{title}")
    print(f"Accuracy: {correct.mean():.1%} ({correct.sum()}/{len(df)})")

    print("\nCorrect answers per sentiment:")
    for sentiment in SENTIMENTS:
        part = correct[df["sentiment"] == sentiment]
        print(f"  {sentiment:<10} {part.sum():>3}/{len(part)}  ({part.mean():.0%})")

    print("\nTrue sentiment (rows) vs model's answer (columns):")
    print(pd.crosstab(df["sentiment"], df["prediction"]))


def run(model, folder, strategy, sample):
    """
    Runs one prompt (strategy) with one model on one sample ("validation" or "test").
    Saves the answers to results/<folder>/<sample>/<strategy>.csv
    """
    df = pd.read_csv(os.path.join(DATA_DIR, "samples", f"sample_{sample}.csv"))
    title = f"Model: {model} | Prompt: {strategy} | Sample: {sample.upper()}"
    print(f"\n===== {title} =====\n")

    predictions, reasonings = [], []
    for i, text in enumerate(df["text"], start=1):
        prediction, reasoning = classify(model, strategy, text)
        predictions.append(prediction)
        reasonings.append(reasoning)
        print(f"[{i}/{len(df)}] Ollama: {prediction}  |  True: {df['sentiment'].iloc[i - 1]}")

    # Save the results (the reasoning column only for chain-of-thought)
    df["prediction"] = predictions
    if strategy == "chain_of_thought":
        df["reasoning"] = reasonings
    sample_dir = os.path.join(RESULTS_DIR, folder, sample)  # e.g. results/mistral/test/
    os.makedirs(sample_dir, exist_ok=True)
    df.to_csv(os.path.join(sample_dir, f"{strategy}.csv"), index=False)

    show_results(df, title)