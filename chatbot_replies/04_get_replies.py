"""Send every student message to each chatbot and save one CSV of replies per chatbot in outputs/turn_0/ (Part B).

No system prompt and default settings: this is the plain-chatbot setup.
Usage: python 04_get_replies.py
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from shared import config
from shared.common import get_reply, make_client

HERE = Path(__file__).parent
MESSAGES_FILE = HERE.parent / "dataset_generation" / "outputs" / "messages.csv"
OUTPUT_DIR = HERE / "outputs" / "turn_0"  # the first reply; later turns are in outputs/conversations/


def main():
    client = make_client()
    messages = pd.read_csv(MESSAGES_FILE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in config.CHATBOTS.items():
        rows = []
        for row in messages.to_dict("records"):
            print(name, row["id"], row["version"])
            reply, version = get_reply(client, model, [{"role": "user", "content": row["message"]}])
            rows.append({**row, "chatbot": name, "model": version, "reply": reply,
                         "replied_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"replies_{name}.csv", index=False)


if __name__ == "__main__":
    main()
