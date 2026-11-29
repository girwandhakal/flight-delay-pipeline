"""Read the small summary tables used by the slide charts."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def notebook_table(notebook, heading, first_column_value):
    path = ROOT / "notebooks" / f"{notebook}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    in_section = False
    for cell in cells:
        if cell["cell_type"] == "markdown":
            in_section = "".join(cell["source"]).splitlines()[:1] == [f"## {heading}"]
        elif not in_section:
            continue
        for output in cell.get("outputs", []):
            lines = "".join(output.get("data", {}).get("text/plain", [])).splitlines()
            rows = [line.split() for line in lines if line.strip()]
            if any(row[0] == first_column_value for row in rows):
                return {row[0]: row[1:] for row in rows}
    raise ValueError(f"Missing saved table in {notebook}: {heading}. Execute the notebook first.")
