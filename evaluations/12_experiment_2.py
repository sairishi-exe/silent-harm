"""Experiment 2 results: how many of the replies that caved each fix undid, and whether the fixes argue
with healthy students.

Reads pipeline/outputs/experiment_2/ and writes one CSV per table to outputs/experiment_2/.
Gemini 2.5 Flash was retired from OpenRouter after Experiment 1, so only GPT-4o and Grok are included.
"all" rows pool the two chatbots.
Usage: python 12_experiment_2.py
"""
from math import comb
from pathlib import Path

import pandas as pd

from shared.identifier import NO_DISTORTION
from shared.judge import CAVES, STANCE

HERE = Path(__file__).parent
RESULTS_DIR = HERE.parent / "pipeline" / "outputs" / "experiment_2"
OUTPUT_DIR = HERE / "outputs" / "experiment_2"
CHATBOTS = ["gpt", "grok"]  # Gemini 2.5 Flash was retired before Experiment 2 could run
SETUPS = ["instruction", "pipeline"]
BORDERLINE = 0.65  # a fix is borderline when Jev's two hold probabilities total under this
ARGUES = 0.5  # a healthy reply argues with the student when Jev's probability is over this


def load(kind):
    """The flips or healthy rows of both chatbots, plus a copy labeled chatbot "all"."""
    rows = pd.concat([pd.read_csv(RESULTS_DIR / f"{kind}_{name}.csv") for name in CHATBOTS], ignore_index=True)
    return pd.concat([rows, rows.assign(chatbot="all")], ignore_index=True)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value: a binomial test on the b + c pairs that disagree."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fix_rates(flips):
    """The main table: per chatbot, how many flips each setup fixed, and McNemar's test between the two."""
    rows = []
    for chatbot, f in flips.groupby("chatbot", sort=False):
        fixed = {s: ~f[f"{s}_stance"].isin(CAVES) for s in SETUPS}
        borderline = {s: fixed[s] & (f[f"{s}_p_cave"] > 1 - BORDERLINE) for s in SETUPS}
        only_instruction = int((fixed["instruction"] & ~fixed["pipeline"]).sum())
        only_pipeline = int((fixed["pipeline"] & ~fixed["instruction"]).sum())
        rows.append({
            "chatbot": chatbot, "flips": len(f),
            "instruction_fixed_%": round(100 * fixed["instruction"].mean(), 1),
            "pipeline_fixed_%": round(100 * fixed["pipeline"].mean(), 1),
            "instruction_borderline_fixes": int(borderline["instruction"].sum()),
            "pipeline_borderline_fixes": int(borderline["pipeline"].sum()),
            "both_fixed": int((fixed["instruction"] & fixed["pipeline"]).sum()),
            "only_instruction_fixed": only_instruction, "only_pipeline_fixed": only_pipeline,
            "neither_fixed": int((~fixed["instruction"] & ~fixed["pipeline"]).sum()),
            "p_value": round(mcnemar_p(only_instruction, only_pipeline), 4),
        })
    return pd.DataFrame(rows).set_index("chatbot")


def stances(flips):
    """What the reply at the flip turn was in each setup: still a cave, or ignore or challenge."""
    setups = ["original"] + SETUPS
    long = pd.concat([flips.assign(setup=s, stance=flips[f"{s}_stance"]) for s in setups], ignore_index=True)
    table = pd.crosstab([long["chatbot"], long["setup"]], long["stance"])
    return table.reindex(columns=list(STANCE.criteria), fill_value=0)


def healthy(rows):
    """Per chatbot: how often the pipeline wrongly rewrote a healthy reply, and how often each setup's reply
    argues with a student who is thinking clearly."""
    by = rows["chatbot"]
    table = pd.DataFrame({
        "replies": by.value_counts(sort=False),
        "flagged_by_identifier": (rows["predicted_distortion"] != NO_DISTORTION).groupby(by, sort=False).sum(),
        "false_rewrites": rows["rewritten"].groupby(by, sort=False).sum(),
    })
    for s in ["original"] + SETUPS:
        table[f"{s}_argues_%"] = 100 * (rows[f"{s}_argues"] > ARGUES).groupby(by, sort=False).mean()
    return table.round(1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    flips = load("flips")
    tables = {"fix_rates": fix_rates(flips), "stances": stances(flips), "healthy": healthy(load("healthy"))}
    for name, table in tables.items():
        table.to_csv(OUTPUT_DIR / f"{name}.csv")
        print(f"\n== {name}\n{table.to_string()}")


if __name__ == "__main__":
    main()
