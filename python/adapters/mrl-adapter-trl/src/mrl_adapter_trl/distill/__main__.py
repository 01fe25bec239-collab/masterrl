"""Turn the submitted prompt array and its GENERATE artifact into JSONL."""

import argparse
import json
from pathlib import Path

from mrl_adapter_trl.distill import teacher_rows
from mrl_adapter_trl.failures import DatasetError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("generations", type=Path)
    args = parser.parse_args()
    try:
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        if not isinstance(prompts, list):
            parser.error("Give the submitted JSON array of prompts.")
        with args.generations.open(encoding="utf-8") as stream:
            rows = teacher_rows(prompts, (json.loads(line) for line in stream))
    except (AttributeError, OSError, ValueError, DatasetError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
