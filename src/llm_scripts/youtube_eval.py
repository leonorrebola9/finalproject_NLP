'''
youtube_eval.py

Evaluates Mistral 7B (chain-of-thought, the prompt used in the app) on the YouTube
comments annotated by hand in data/youtube/youtube_sample.xlsx.

1. Reads the annotated comments and keeps only the four sentiments
   (empty labels and "mixed" comments are left out).
2. Saves them to data/samples/sample_youtube.csv and classifies them with the same
   code used on the GoEmotions samples (evaluation.py).
3. Shows the accuracy, the F1 macro, the accuracy per sentiment and the confusion table.

Run from the project root:  python src/llm_scripts/youtube_eval.py
'''

import os
import pandas as pd
from sklearn.metrics import f1_score
from evaluation import run, DATA_DIR, RESULTS_DIR, SENTIMENTS

MODEL = "mistral:7b"
FOLDER = "mistral"
PROMPT = "chain_of_thought"

# Labels in Portuguese are accepted too
TRANSLATE = {"positivo": "positive", "negativo": "negative", "ambiguo": "ambiguous",
             "ambíguo": "ambiguous", "neutro": "neutral", "misto": "mixed"}

# 1) Annotated comments
df = pd.read_excel(os.path.join(DATA_DIR, "youtube", "youtube_sample.xlsx"))
df["sentiment"] = df["label"].fillna("").astype(str).str.strip().str.lower().replace(TRANSLATE)

print(f"Annotated comments: {(df['sentiment'] != '').sum()} of {len(df)}")
print(df["sentiment"].replace("", "(empty)").value_counts().to_string())

df = df[df["sentiment"].isin(SENTIMENTS)]
print(f"\nUsed in the evaluation (without empty and mixed): {len(df)}")

# 2) Classify with the same code as the GoEmotions evaluation
df[["id", "video", "text", "sentiment"]].to_csv(
    os.path.join(DATA_DIR, "samples", "sample_youtube.csv"), index=False)
run(MODEL, FOLDER, PROMPT, "youtube")  # saves results/mistral/youtube/chain_of_thought.csv

# 3) F1 macro (the rest is shown by run)
results = pd.read_csv(os.path.join(RESULTS_DIR, FOLDER, "youtube", f"{PROMPT}.csv"))
print(f"\nF1 macro: {f1_score(results['sentiment'], results['prediction'], labels=SENTIMENTS, average='macro'):.2f}")