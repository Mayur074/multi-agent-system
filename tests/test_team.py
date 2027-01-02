"""TaskState invariants and the default board."""

import pytest
from pydantic import ValidationError

from mas.plan import Plan
from mas.team import Evidence, TaskState, default_policy, new_board


def test_question_is_required_and_fixed():
    with pytest.raises(ValidationError):
        TaskState(question="")
    board = new_board("Q?")
    assert default_policy().rule("question") is None
    assert board.state.question == "Q?"


def test_verdict_needs_a_draft():
    with pytest.raises(ValidationError, match="needs a draft answer"):
        TaskState(question="Q?", verdict="accept")
    assert TaskState(question="Q?", draft_answer="a", verdict="accept").verdict == "accept"


@pytest.mark.parametrize("verdict", ["revise", "reject"])
def test_negative_verdicts_need_a_critique(verdict):
    with pytest.raises(ValidationError, match="needs a critique"):
        TaskState(question="Q?", draft_answer="a", verdict=verdict)
    TaskState(question="Q?", draft_answer="a", verdict=verdict, critique="wrong year")


def test_evidence_limits():
    Evidence(source="python", quote="47", note="difference of the two years")
    for bad in (
        {"source": "", "quote": "x"},
        {"source": "s", "quote": ""},
        {"source": "s", "quote": "x" * 2001},
        {"source": "s", "quote": "x", "n": 1},
    ):
        with pytest.raises(ValidationError):
            Evidence(**bad)  # fmt: skip


def test_state_is_frozen_and_strict():
    s = TaskState(question="Q?")
    with pytest.raises(ValidationError):
        s.question = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        TaskState(question="Q?", surprise=1)  # type: ignore[call-arg]


def test_new_board_passes_options_through():
    board = new_board("Q?", clock=lambda: 42.0)
    assert board.set("planner", "plan", Plan.chain(("coder", "a"))).time == 42.0
