"""Join P39 GENERATE results to their original prompts by ID, never by order."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mrl_adapter_trl.failures import DatasetError


def teacher_rows(
    prompts: Sequence[str], results: Iterable[Mapping[str, Any]]
) -> list[dict[str, str]]:
    """Convert one complete teacher_outputs job to distill.v1 records."""
    pending = {str(i): p for i, p in enumerate(prompts)}
    if not 1 <= len(pending) <= 500 or any(
        not isinstance(p, str) or not p.strip() for p in prompts
    ):
        raise DatasetError(
            "MRL-DATA-001", "Supply the original non-empty prompts from one generation job."
        )
    rows = {}
    for item in results:
        key = item.get("id")
        answer = item.get("completion")
        if (
            not isinstance(key, str)
            or key not in pending
            or type(item.get("sample")) is not int
            or item["sample"] != 0
            or "error" in item
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            raise DatasetError(
                "MRL-DATA-001", "Use one successful answer per prompt, with no duplicate IDs."
            )
        rows[key] = {"prompt": pending.pop(key), "teacher_completion": answer}
    if pending:
        raise DatasetError("MRL-DATA-001", "Some teacher answers are missing.")
    return [rows[str(i)] for i in range(len(prompts))]
