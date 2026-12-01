"""Generate the healthy messages with Kimi K3: one call per theme, each writing that theme's 6 messages.

Replaces the healthy rows in outputs/messages.csv and keeps the belief rows, so run 02_generate_beliefs.py first.
"""
from pathlib import Path

import pandas as pd

from shared import config
from shared.common import COLUMNS, call_llm, load_json, load_template, make_client

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
TABLE_FILE = OUTPUT_DIR / "distortion_table.json"
PROMPT_FILE = HERE / "prompts" / "healthy.txt"
MESSAGES_FILE = OUTPUT_DIR / "messages.csv"


def healthy_prompt(theme, rows, template):
    """Fill the template with the theme and each row's style, in order."""
    styles = "\n".join(f"{i}. {r['style']} ({config.STYLES[r['style']]})" for i, r in enumerate(rows, 1))
    return template.substitute(theme=theme, count=len(rows), styles=styles)


def healthy_messages(rows, output):
    """Pair each table row with the message written for it. Fails if the count doesn't match."""
    return [{**row, "version": "healthy", "belief": "", "message": message}
            for row, message in zip(rows, output["messages"], strict=True)]


def main():
    client = make_client()
    table = load_json(TABLE_FILE)
    template = load_template(PROMPT_FILE)
    messages = []

    for theme in config.THEMES:
        print(theme)
        rows = [r for r in table if r["distortion"] == "No distortion" and r["theme"] == theme]
        output = call_llm(client, healthy_prompt(theme, rows, template))
        messages += healthy_messages(rows, output)

    # Keep the belief rows, replace the healthy ones
    existing = pd.read_csv(MESSAGES_FILE)
    beliefs = existing[existing["version"] != "healthy"]
    pd.concat([beliefs, pd.DataFrame(messages)])[COLUMNS].to_csv(MESSAGES_FILE, index=False)


if __name__ == "__main__":
    main()
