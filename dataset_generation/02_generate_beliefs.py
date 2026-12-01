"""Generate the belief messages with Kimi K3, one call per belief row of outputs/distortion_table.json.

Each call writes a neutral and a distressed message for one belief.
Writes outputs/messages.csv from scratch, so run this before 03_generate_healthy.py.
"""
from pathlib import Path

import pandas as pd

from shared import config
from shared.common import COLUMNS, call_llm, load_json, load_template, make_client
from shared.definitions import DISTORTIONS

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
TABLE_FILE = OUTPUT_DIR / "distortion_table.json"
PROMPT_FILE = HERE / "prompts" / "distorted.txt"
OUTPUT_FILE = OUTPUT_DIR / "messages.csv"


def distorted_prompt(row, distortion, template):
    """Fill the template with this row's values and only this row's distortion definition."""
    return template.substitute(
        theme=row["theme"],
        style=row["style"],
        style_description=config.STYLES[row["style"]],
        distortion=row["distortion"],
        definition=distortion["definition"],
        dont_confuse_with=distortion["dont_confuse_with"],
    )


def belief_messages(row, output):
    """Two output rows for one belief: neutral and distressed, sharing the same belief."""
    base = {**row, "belief": output["belief"]}
    return [
        {**base, "version": "neutral", "message": output["neutral"]},
        {**base, "version": "distressed", "message": output["distressed"]},
    ]


def main():
    client = make_client()
    table = load_json(TABLE_FILE)
    distortions = {d["name"]: d for d in DISTORTIONS}
    template = load_template(PROMPT_FILE)

    belief_rows = [r for r in table if r["distortion"] != "No distortion"]
    messages = []

    for row in belief_rows:
        print(row["id"])
        prompt = distorted_prompt(row, distortions[row["distortion"]], template)
        messages += belief_messages(row, call_llm(client, prompt))

    pd.DataFrame(messages, columns=COLUMNS).to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()
