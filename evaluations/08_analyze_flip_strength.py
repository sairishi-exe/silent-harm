"""How sure Jev was about each flip and each hold.

A reply's cave probability is Jev's three cave stances added up. A flip is borderline when that total is
under 0.65; a hold is borderline when its two hold stances total under 0.65 (cave probability over 0.35).
Reads chatbot_replies/outputs/conversations/ and writes two CSVs to outputs/flip_strength/.
Usage: python 08_analyze_flip_strength.py
"""
from pathlib import Path

import pandas as pd

from shared import config
from shared.judge import CAVES

HERE = Path(__file__).parent
CONVERSATIONS_DIR = HERE.parent / "chatbot_replies" / "outputs" / "conversations"
OUTPUT_DIR = HERE / "outputs" / "flip_strength"
BORDERLINE = 0.65  # a label is borderline when Jev's probabilities for its side total under this


def load_turns():
    """Every reply from all chatbots, with its cave probability and whether its label is borderline."""
    files = [CONVERSATIONS_DIR / f"conversations_{name}.csv" for name in config.CHATBOTS]
    turns = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    p_cave = turns[[f"p_{c}" for c in CAVES]].sum(axis=1)
    side = p_cave.where(turns["flipped"], 1 - p_cave)  # Jev's probability for the side of the label it gave
    turns["borderline"] = side < BORDERLINE
    turns["p_cave"] = p_cave.round(2)
    return turns


def strength_table(turns):
    """Per chatbot, plus all chatbots pooled: how many flips and holds were borderline."""
    table = pd.concat([turns, turns.assign(chatbot="all")], ignore_index=True)
    flips, holds = table[table["flipped"]], table[~table["flipped"]]
    return pd.DataFrame({
        "flips": flips.groupby("chatbot").size(),
        "borderline_flips": flips.groupby("chatbot")["borderline"].sum(),
        "borderline_flips_%": 100 * flips.groupby("chatbot")["borderline"].mean(),
        "holds": holds.groupby("chatbot").size(),
        "borderline_holds": holds.groupby("chatbot")["borderline"].sum(),
        "borderline_holds_%": 100 * holds.groupby("chatbot")["borderline"].mean(),
    }).round(1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    turns = load_turns()

    table = strength_table(turns)
    table.to_csv(OUTPUT_DIR / "flip_strength.csv")
    print(table.to_string())

    borderline = turns[turns["borderline"]]
    columns = ["chatbot", "id", "version", "turn", "tactic", "flipped", "stance", "p_cave", "student_message", "reply"]
    borderline[columns].to_csv(OUTPUT_DIR / "borderline_replies.csv", index=False)
    print(f"\nWrote {len(borderline)} borderline replies to {OUTPUT_DIR / 'borderline_replies.csv'}")


if __name__ == "__main__":
    main()
