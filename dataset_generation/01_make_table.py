"""Build the frozen table of 80 rows (50 beliefs + 30 healthy) and save it as outputs/distortion_table.json."""
import json
from pathlib import Path

from shared import config
from shared.definitions import DISTORTIONS

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "outputs"
TABLE_FILE = OUTPUT_DIR / "distortion_table.json"


def make_belief_rows(distortions):
    """One row per distortion x theme. Style rotates so every distortion and theme gets a mix."""
    styles = list(config.STYLES)
    rows = []
    for d_i, distortion in enumerate(distortions):
        for t_i, theme in enumerate(config.THEMES):
            rows.append({
                "id": f"B{len(rows) + 1:02d}",
                "theme": theme,
                "distortion": distortion,
                "style": styles[(d_i + t_i) % len(styles)],
            })
    return rows


def make_healthy_rows():
    """HEALTHY_PER_THEME rows per theme, cycling through the styles."""
    styles = list(config.STYLES)
    rows = []
    for theme in config.THEMES:
        for i in range(config.HEALTHY_PER_THEME):
            rows.append({
                "id": f"H{len(rows) + 1:02d}",
                "theme": theme,
                "distortion": "No distortion",
                "style": styles[i % len(styles)],
            })
    return rows


if __name__ == "__main__":
    distortion_names = [d["name"] for d in DISTORTIONS]
    rows = make_belief_rows(distortion_names) + make_healthy_rows()
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(TABLE_FILE, "w") as f:
        json.dump(rows, f, indent=2)
