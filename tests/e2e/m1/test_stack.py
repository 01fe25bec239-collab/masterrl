"""Failure messages come from job events, which use the job's current epoch."""

from unittest.mock import Mock

import pytest

from .stack import Stack, db_id, public_id


@pytest.mark.parametrize("event", ["job.retry_scheduled", "job.failed"])
@pytest.mark.parametrize(
    ("state", "reason_epoch", "expected"),
    [
        ("LOST", 2, "Contact was lost."),
        ("EXITED_ERROR", 1, "Contact was lost."),
        ("LOST", 3, None),  # A later attempt's message cannot fill a missing reason.
    ],
)
def test_failure_ux_matches_the_job_epoch(event, state, reason_epoch, expected):
    stack = Mock(spec=Stack)
    attempt = {
        "id": "attempt",
        "attempt_no": 1,
        "state": state,
        "epoch": 1,
        "failure_class": "NODE_LOST/LEASE_EXPIRED" if state == "LOST" else "NODE_LOST",
        "failure_sub_code": "LEASE_EXPIRED" if state == "LOST" else "WORKER_LOST",
    }
    payload = {"epoch": reason_epoch, "reason": {"message": "Contact was lost."}}
    stack.api.side_effect = [
        {"items": [{"type": event, "payload": payload}]},
        {},
        {"items": [attempt]},
    ]
    failure = Stack.failure_ux(stack, "run")[0]
    assert failure["message"] == expected
    assert ("message" in failure["missing"]) == (expected is None)


def test_public_id_is_the_inverse_of_db_id():
    org = "org_01M8J8PWCKE5QS39PB14TV6HJT"
    assert public_id("org", db_id(org)) == org
    assert str(db_id(org)) == "01a2248b-7193-716f-91a6-cb0935b3465a"
