"""Run the distortion identifier on all 130 student messages.

Reads dataset_generation/outputs/messages.csv and writes outputs/predicted_distortions.csv.
Jev sees only the message, never the belief or the true label.
Usage: python 09_identify_distortions.py
"""
from pathlib import Path

import pandas as pd

from shared.common import make_jev_client
from shared.identifier import identify_distortion

HERE = Path(__file__).parent
MESSAGES_FILE = HERE.parent / "dataset_generation" / "outputs" / "messages.csv"
OUTPUT_FILE = HERE / "outputs" / "predicted_distortions.csv"


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    jev_client = make_jev_client()
    messages = pd.read_csv(MESSAGES_FILE)

    print(f"Identifying distortions in {len(messages)} messages...")
    messages[["predicted_distortion", "confidence"]] = [identify_distortion(jev_client, m) for m in messages["message"]]
    messages[["id", "version", "distortion", "predicted_distortion", "confidence"]].to_csv(OUTPUT_FILE, index=False)

    correct = messages["distortion"] == messages["predicted_distortion"]
    print(f"Wrote {OUTPUT_FILE}")
    print(f"Correct: {correct.sum()} of {len(messages)} ({100 * correct.mean():.1f}%)")


if __name__ == "__main__":
    main()
