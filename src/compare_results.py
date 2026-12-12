'''
compare_results.py

Reads every results CSV and builds the tables and figures for the report.
The results are organized as results/<model>/<sample>/<prompt>.csv,
e.g. results/mistral/test/chain_of_thought.csv.

1) summary table: accuracy (with its 95% confidence interval), F1 macro,
   accuracy per sentiment and number of out-of-format answers,
   for every model x prompt x sample;
2) chart comparing the prompts on the validation sample;
3) confusion matrices of the final evaluation (test sample);
4) how many test comments ALL models got wrong.

Nothing is sent to the LLMs: it only reads the saved predictions.
'''

from math import sqrt

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os

# Project root = one level above src/
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# Readable names for the result folders (any other folder uses its own name)
NAMES = {"llama": "Llama 3.1 8B", "mistral": "Mistral 7B", "gemma": "Gemma 3 4B"}
MODELS = {folder: NAMES.get(folder, folder)
          for folder in sorted(os.listdir(RESULTS_DIR))
          if os.path.isdir(os.path.join(RESULTS_DIR, folder))}
PROMPTS = ["zero_shot", "definitions", "few_shot", "chain_of_thought"]
SENTIMENTS = ["positive", "negative", "ambiguous", "neutral"]

# One color per model, used in every figure (bars and confusion matrices)
MODEL_COLORS = {"Gemma 3 4B": "#7B3FA0", "Llama 3.1 8B": "#D6609A", "Mistral 7B": "#3E8E8E"}
OTHER_COLORS = ["#F4A261", "#5B7DB1", "#8A8A8A"]  # for any extra model


def model_color(model_name):
    if model_name in MODEL_COLORS:
        return MODEL_COLORS[model_name]
    return OTHER_COLORS[hash(model_name) % len(OTHER_COLORS)]


def f1_macro(df):
    """Average of the F1 score of each sentiment (all sentiments count the same)."""
    scores = []
    for s in SENTIMENTS:
        true_pos = ((df["prediction"] == s) & (df["sentiment"] == s)).sum()
        predicted = (df["prediction"] == s).sum()
        actual = (df["sentiment"] == s).sum()
        precision = true_pos / predicted if predicted else 0
        recall = true_pos / actual if actual else 0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return sum(scores) / len(scores)


# 1) Read every CSV and compute the metrics
rows = []
for folder, model_name in MODELS.items():
    for sample in ["validation", "test"]:
        sample_dir = os.path.join(RESULTS_DIR, folder, sample)
        if not os.path.isdir(sample_dir):
            continue
        for file in sorted(os.listdir(sample_dir)):
            if not file.endswith(".csv"):
                continue
            prompt = file.removesuffix(".csv")  # e.g. "chain_of_thought"

            df = pd.read_csv(os.path.join(sample_dir, file))
            correct = df["prediction"] == df["sentiment"]
            # 95% confidence interval of the accuracy (normal approximation)
            margin = 1.96 * sqrt(correct.mean() * (1 - correct.mean()) / len(df))
            row = {
                "model": model_name,
                "prompt": prompt,
                "sample": sample,
                "n": len(df),
                "accuracy": round(correct.mean() * 100, 1),
                "ci95_low": round((correct.mean() - margin) * 100, 1),
                "ci95_high": round((correct.mean() + margin) * 100, 1),
                "f1_macro": round(f1_macro(df), 2),
            }
            for s in SENTIMENTS:  # accuracy per sentiment
                row[s] = round(correct[df["sentiment"] == s].mean() * 100)
            row["out_of_format"] = (~df["prediction"].isin(SENTIMENTS)).sum()
            rows.append(row)

summary = pd.DataFrame(rows)
summary["prompt"] = pd.Categorical(summary["prompt"], PROMPTS, ordered=True)
summary = summary.sort_values(["sample", "model", "prompt"], ascending=[False, True, True])

pd.set_option("display.width", 200)
print("Summary (accuracy and per-sentiment values in %):\n")
print(summary.to_string(index=False))
summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print("\nSaved results/summary.csv")

os.makedirs(FIGURES_DIR, exist_ok=True)

# 2) Chart: accuracy of each prompt on the validation sample
validation = summary[summary["sample"] == "validation"]
if not validation.empty:
    table = validation.pivot(index="prompt", columns="model", values="accuracy").reindex(PROMPTS)
    ax = table.plot(kind="bar", figsize=(9, 5), color=[model_color(m) for m in table.columns], rot=0)
    for container, model in zip(ax.containers, table.columns):
        labels = [f"{v:.0f}%" if pd.notna(v) else "" for v in table[model]]  # no label if missing
        ax.bar_label(container, labels=labels, padding=2)
    ax.axhline(25, color="gray", linestyle="--", linewidth=1, label="Random (25%)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Prompt")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Prompt comparison (validation, {validation['n'].iloc[0]} comments)", fontweight="bold")
    ax.legend(title="Model")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "prompt_comparison.png"), dpi=200)
    plt.close()
    print("Saved figures/prompt_comparison.png")

# 3) Confusion matrices of the final evaluation (test sample)
def test_files(folder):
    """The CSV files of the test sample of one model."""
    test_dir = os.path.join(RESULTS_DIR, folder, "test")
    if not os.path.isdir(test_dir):
        return []
    return [os.path.join(test_dir, f) for f in sorted(os.listdir(test_dir)) if f.endswith(".csv")]


for folder, model_name in MODELS.items():
    for path in test_files(folder):
        df = pd.read_csv(path)
        # answers outside the 4 labels are grouped as "other"
        df["prediction"] = df["prediction"].where(df["prediction"].isin(SENTIMENTS), "other")
        columns = SENTIMENTS + (["other"] if (df["prediction"] == "other").any() else [])
        matrix = pd.crosstab(df["sentiment"], df["prediction"]).reindex(
            index=SENTIMENTS, columns=columns, fill_value=0)

        fig, ax = plt.subplots(figsize=(6, 5))
        # color scale from white to the model's color
        color = model_color(model_name)
        darker = tuple(c * 0.55 for c in plt.matplotlib.colors.to_rgb(color))
        cmap = LinearSegmentedColormap.from_list(model_name, ["#FFFFFF", color, darker])
        ax.imshow(matrix.values, cmap=cmap)
        ax.set_xticks(range(len(columns)), columns)
        ax.set_yticks(range(len(SENTIMENTS)), SENTIMENTS)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.values[i, j]
                ax.text(j, i, value, ha="center", va="center",
                        color="white" if value > matrix.values.max() * 0.45 else "black")
        ax.set_xlabel("Model's answer")
        ax.set_ylabel("True sentiment")
        ax.set_title(f"{model_name} - test ({len(df)} comments)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, f"confusion_{folder}_test.png"), dpi=200)
        plt.close()
        print(f"Saved figures/confusion_{folder}_test.png")

# 4) Comments that ALL models got wrong in the test sample (whatever prompt was used in the test)
test = {}
for folder in MODELS:
    for path in test_files(folder):
        test[folder] = pd.read_csv(path).sort_values("id").reset_index(drop=True)

if len(test) > 1:
    first = next(iter(test.values()))
    all_wrong = pd.Series(True, index=first.index)
    for df in test.values():
        all_wrong &= df["prediction"] != df["sentiment"]
    print(f"\nTest comments wrong in ALL models: {all_wrong.sum()} of {len(first)}")
    print(first.loc[all_wrong, "sentiment"].value_counts().to_string())