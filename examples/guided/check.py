"""Check both Guided examples against the repository's canonical row rules."""

import json
import runpy
from pathlib import Path

folder = Path(__file__).resolve().parent
rules = runpy.run_path(str(folder.parents[1] / "tests/fixtures/test_datasets.py"))
for name in ("sft.prompt_completion.v1", "rl.prompt.v1"):
    rows = (folder / f"{name}.jsonl").read_bytes().splitlines()
    assert rows
    for index, line in enumerate(rows, 1):
        assert not rules["defects"](name, line), (name, index)
    print(name, len(rows), "rows")
    if name.startswith("rl"):
        assert [int(json.loads(row)["reference"]) for row in rows] == [7 + 5, 10 - 4]
    else:
        labels = {json.loads(row)["completion"] for row in rows}
        assert labels == {"Account", "Billing", "Delivery"}
