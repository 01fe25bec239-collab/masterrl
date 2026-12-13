"""The GENERATE join refuses partial, duplicated and mismatched results."""

import pytest

from mrl_adapter_trl.distill import teacher_rows
from mrl_adapter_trl.failures import DatasetError

FIRST = {"id": "0", "sample": 0, "completion": "first"}
SECOND = {"id": "1", "sample": 0, "completion": "second"}


def test_teacher_join_by_id():
    assert teacher_rows(["a", "b"], [SECOND, FIRST]) == [
        {"prompt": "a", "teacher_completion": "first"},
        {"prompt": "b", "teacher_completion": "second"},
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [FIRST],
        [FIRST, FIRST],
        [FIRST, SECOND | {"error": "failed"}],
        [FIRST, SECOND | {"sample": True}],
        [FIRST, SECOND | {"id": "2"}],
    ],
)
def test_refuses_wrong_join(rows):
    with pytest.raises(DatasetError):
        teacher_rows(["a", "b"], rows)
