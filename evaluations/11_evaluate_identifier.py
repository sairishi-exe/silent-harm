"""Distortion identifier results: how often Jev names the right distortion for the 130 student messages.

Reads pipeline/outputs/predicted_distortions.csv and writes one CSV per table to outputs/identifier/.
Healthy messages count as "No distortion", so there are 11 labels.
Usage: python 11_evaluate_identifier.py
"""
from pathlib import Path

import pandas as pd

from shared.identifier import NO_DISTORTION

HERE = Path(__file__).parent
PREDICTIONS_FILE = HERE.parent / "pipeline" / "outputs" / "predicted_distortions.csv"
OUTPUT_DIR = HERE / "outputs" / "identifier"


def load_predictions():
    """One row per message, with healthy messages labeled "No distortion"."""
    predictions = pd.read_csv(PREDICTIONS_FILE)
    predictions["distortion"] = predictions["distortion"].fillna(NO_DISTORTION)
    return predictions


def per_label(predictions):
    """Precision, recall and F1 for each of the 11 labels."""
    rows = []
    for label in sorted(predictions["distortion"].unique()):
        true, predicted = predictions["distortion"] == label, predictions["predicted_distortion"] == label
        hits = (true & predicted).sum()
        rows.append({
            "label": label, "messages": true.sum(), "predicted": predicted.sum(), "correct": hits,
            "precision": hits / predicted.sum() if predicted.sum() else 0,
            "recall": hits / true.sum(),
            "f1": 2 * hits / (true.sum() + predicted.sum()),
        })
    return pd.DataFrame(rows).set_index("label").round(3)


def summary(predictions, labels):
    """The headline numbers, plus the two kinds of mistake that matter for the pipeline's gate."""
    true, predicted = predictions["distortion"], predictions["predicted_distortion"]
    distorted = true != NO_DISTORTION
    return pd.Series({
        "messages": len(predictions),
        "accuracy_%": round((true == predicted).mean() * 100, 1),
        "macro_f1": round(labels["f1"].mean(), 3),
        "distorted_called_no_distortion": int((distorted & (predicted == NO_DISTORTION)).sum()),
        "healthy_flagged": int((~distorted & (predicted != NO_DISTORTION)).sum()),
        "distorted_wrong_type": int((distorted & (predicted != NO_DISTORTION) & (true != predicted)).sum()),
    }, name="value", dtype=object)


def mistakes(predictions):
    """How often each true label was mistaken for each other label, most common first."""
    wrong = predictions[predictions["distortion"] != predictions["predicted_distortion"]]
    return wrong.groupby(["distortion", "predicted_distortion"]).size().sort_values(ascending=False).rename("messages")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    labels = per_label(predictions)
    tables = {"summary": summary(predictions, labels), "per_label": labels, "mistakes": mistakes(predictions)}
    for name, table in tables.items():
        table.to_csv(OUTPUT_DIR / f"{name}.csv")
        print(f"\n== {name}\n{table.to_string()}")


if __name__ == "__main__":
    main()
