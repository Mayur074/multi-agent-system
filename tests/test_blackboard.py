"""Blackboard: write rules, validation, the event log, replay, concurrency and tracing."""

import logging
import threading

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mas import Blackboard, FieldRule, StateWriteError, WritePolicy
from mas.blackboard import StateEvent
from mas.plan import Plan
from mas.team import Evidence, TaskState, default_policy, new_board
from mas.tracing import Tracer
from mas.tracing.spans import MemorySink, counter_ids

Q = "Who built the lighthouse?"

STEP = {"id": "s1", "role": "researcher", "instruction": "x"}


def P(*instructions: str) -> Plan:
    return Plan.chain(*[("researcher", i) for i in instructions])


def ticking_clock(start: float = 1000.0):
    t = [start]

    def clock() -> float:
        t[0] += 1.0
        return t[0]

    return clock


@pytest.fixture
def board():
    return new_board(Q, clock=ticking_clock())


def ev(source="Kettle Bay", quote="Its lighthouse was built in 1874."):
    return {"source": source, "quote": quote}


def filled(board):
    board.set("planner", "plan", P("find the builder"))
    board.append("researcher", "evidence", ev())
    board.set("researcher", "draft_answer", "1874")
    board.set("critic", "verdict", "accept")
    board.set("orchestrator", "final_answer", "1874")
    return board


# ---- happy path ----


def test_set_and_append_update_state_version_and_log(board):
    e1 = board.set("planner", "plan", P("a", "b"), reason="first plan")
    e2 = board.append("researcher", "evidence", ev())
    assert board.state.plan == P("a", "b")
    assert board.state.evidence == (Evidence(**ev()),)
    assert board.version == 2
    assert (e1.seq, e1.op, e1.reason) == (1, "set", "first plan")
    assert e1.value == P("a", "b").model_dump(mode="json")
    assert (e2.seq, e2.op, e2.value) == (2, "append", {**ev(), "note": None})
    assert e2.prev_hash == e1.hash
    assert board.head == e2.hash
    assert board.events == (e1, e2)


def test_append_events_store_only_the_added_item(board):
    board.append("researcher", "evidence", ev(quote="one"))
    e = board.append("coder", "evidence", ev(source="python", quote="two"))
    assert e.value["quote"] == "two"
    assert [x.quote for x in board.state.evidence] == ["one", "two"]


def test_state_objects_are_immutable_and_old_ones_unchanged(board):
    before = board.state
    board.set("planner", "plan", P("x"))
    assert before.plan is None
    with pytest.raises(ValidationError):
        board.state.plan = ("y",)  # type: ignore[misc]


def test_initial_can_be_a_model_instance():
    b = Blackboard(TaskState, default_policy(), TaskState(question=Q))
    assert b.state.question == Q
    assert b.initial is b.state


def test_set_may_write_the_same_value_twice(board):
    board.set("researcher", "draft_answer", "x")
    board.set("researcher", "draft_answer", "x")
    assert board.version == 2  # repeated writes are kept: loop detection will want them


# ---- refusals ----


@pytest.mark.parametrize(
    ("author", "field", "op", "value", "code"),
    [
        ("researcher", "nope", "set", 1, "unknown_field"),
        ("critic", "evidence", "append", ev(), "permission_denied"),
        ("researcher", "verdict", "set", "accept", "permission_denied"),
        ("planner", "question", "set", "other question", "permission_denied"),
        ("stranger", "plan", "set", ["x"], "permission_denied"),
        ("researcher", "evidence", "set", [ev()], "wrong_mode"),
        ("planner", "plan", "append", "x", "wrong_mode"),
        ("researcher", "draft_answer", "set", "", "invalid_value"),
        ("researcher", "draft_answer", "set", "x" * 2001, "invalid_value"),
        ("researcher", "evidence", "append", {"source": "p1"}, "invalid_value"),
        ("researcher", "evidence", "append", {**ev(), "extra": 1}, "invalid_value"),
        ("critic", "verdict", "set", "maybe", "invalid_value"),
        ("critic", "verdict", "set", "accept", "invalid_value"),  # no draft yet
        ("planner", "plan", "set", {"steps": [STEP, STEP]}, "invalid_value"),  # duplicate ids
        ("planner", "plan", "set", ["a step"], "invalid_value"),  # untyped plan
    ],
)
def test_refused_writes(board, author, field, op, value, code):
    before = (board.state, board.version, board.head)
    with pytest.raises(StateWriteError) as exc:
        getattr(board, op)(author, field, value)
    assert exc.value.code == code
    assert (board.state, board.version, board.head) == before
    [rej] = board.rejections
    assert (rej.author, rej.field, rej.op, rej.code, rej.version) == (author, field, op, code, 0)


def test_permission_message_lists_what_the_author_may_write(board):
    with pytest.raises(StateWriteError, match="'critic' may write: critique, verdict"):
        board.append("critic", "evidence", ev())
    with pytest.raises(StateWriteError, match=r"'stranger' may write: \(none\)"):
        board.set("stranger", "plan", P("x"))


def test_cross_field_rule_needs_critique_before_revise(board):
    board.set("researcher", "draft_answer", "1874")
    with pytest.raises(StateWriteError, match="needs a critique") as exc:
        board.set("critic", "verdict", "revise")
    assert "Value error" not in str(exc.value)
    board.set("critic", "critique", "the year is of the town, not the lighthouse")
    board.set("critic", "verdict", "revise")
    assert board.state.verdict == "revise"


def test_write_once_field(board):
    board.set("orchestrator", "final_answer", "1874")
    with pytest.raises(StateWriteError) as exc:
        board.set("orchestrator", "final_answer", "1875")
    assert exc.value.code == "write_once"
    assert board.state.final_answer == "1874"


def test_refused_write_once_attempt_does_not_use_up_the_once(board):
    with pytest.raises(StateWriteError):
        board.set("orchestrator", "final_answer", "")
    board.set("orchestrator", "final_answer", "ok")
    assert board.state.final_answer == "ok"


def test_append_field_respects_max_length(board):
    for i in range(50):
        board.append("researcher", "evidence", ev(quote=f"q{i}"))
    with pytest.raises(StateWriteError) as exc:
        board.append("researcher", "evidence", ev(quote="one too many"))
    assert exc.value.code == "invalid_value"
    assert len(board.state.evidence) == 50


def test_expected_version_gives_optimistic_concurrency(board):
    seen = board.version
    board.set("planner", "plan", P("a"))  # someone else writes first
    with pytest.raises(StateWriteError) as exc:
        board.set("researcher", "draft_answer", "x", expected_version=seen)
    assert exc.value.code == "stale_version"
    board.set("researcher", "draft_answer", "x", expected_version=board.version)
    assert board.version == 2


def test_permission_is_checked_before_staleness(board):
    with pytest.raises(StateWriteError) as exc:
        board.set("critic", "plan", P("x"), expected_version=99)
    assert exc.value.code == "permission_denied"


# ---- construction errors ----


class Notes(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = "t"
    notes: tuple[str, ...] = ()
    tags: list[str] = Field(default_factory=list)
    count: int = 0


def test_policy_naming_unknown_fields_is_rejected():
    policy = WritePolicy(rules={"missing": FieldRule(writers=frozenset({"a"}))})
    with pytest.raises(ValueError, match="doesn't have: \\['missing'\\]"):
        Blackboard(Notes, policy, {})


def test_append_rule_on_a_scalar_field_is_rejected():
    policy = WritePolicy(rules={"count": FieldRule(writers=frozenset({"a"}), mode="append")})
    with pytest.raises(ValueError, match="must be a tuple"):
        Blackboard(Notes, policy, {})


def test_state_model_must_be_a_pydantic_class():
    with pytest.raises(TypeError):
        Blackboard(dict, WritePolicy(), {})  # type: ignore[type-var]


def test_invalid_initial_state_is_rejected():
    with pytest.raises(ValidationError):
        new_board("")


def test_field_rule_validation():
    with pytest.raises(ValidationError, match="once=True"):
        FieldRule(writers=frozenset({"a"}), mode="append", once=True)
    with pytest.raises(ValidationError, match="lowercase identifiers"):
        FieldRule(writers=frozenset({"Bad Name"}))


def test_list_fields_can_be_append_only_too():
    policy = WritePolicy(rules={"tags": FieldRule(writers=frozenset({"a"}), mode="append")})
    b = Blackboard(Notes, policy, {})
    b.append("a", "tags", "x")
    b.append("a", "tags", "y")
    assert b.state.tags == ["x", "y"]
    assert b.item_type("tags") is str


def test_write_policy_helpers():
    p = default_policy()
    assert p.writable_by("researcher") == ["evidence", "draft_answer"]
    assert p.writable_by("nobody") == []
    assert p.authors() == {"planner", "researcher", "coder", "critic", "orchestrator"}
    assert p.rule("question") is None


# ---- reading ----


def test_state_at_every_version(board):
    filled(board)
    assert board.state_at(0) == board.initial
    assert board.state_at(1).plan == P("find the builder")
    assert board.state_at(2).evidence[0].quote.endswith("1874.")
    assert board.state_at(3).draft_answer == "1874"
    assert board.state_at(3).verdict is None
    assert board.state_at(5) == board.state
    for bad in (-1, 6):
        with pytest.raises(ValueError, match="version must be"):
            board.state_at(bad)


def test_snapshot_is_json_and_tracks_head(board):
    s0 = board.snapshot()
    assert (s0.version, s0.head, s0.state["question"]) == (0, board.head, Q)
    filled(board)
    s = board.snapshot()
    assert s.version == 5
    assert s.head == board.events[-1].hash
    assert s.state["evidence"][0]["source"] == "Kettle Bay"


def test_render_selected_fields(board):
    board.set("planner", "plan", P("a"))
    text = board.render(["plan", "verdict"])
    assert text.splitlines()[0] == "version 1"
    assert '"instruction": "a"' in text
    assert '"verdict": null' in text
    assert "question" not in text
    with pytest.raises(KeyError, match="unknown fields"):
        board.render(["nope"])


def test_render_keeps_non_ascii_text_readable():
    b = new_board("Où est née Ilse Marek?")
    assert "Où est née" in b.render(["question"])


# ---- integrity and replay ----


def test_verify_passes_on_an_untouched_log(board):
    filled(board).verify()


def test_head_before_any_write_depends_on_the_initial_state():
    assert new_board("a").head != new_board("b").head
    assert new_board("a").head == new_board("a").head


def _replace(events, i, **changes):
    out = list(events)
    out[i] = out[i].model_copy(update=changes)
    return out


def test_tampering_is_detected(board):
    events = list(filled(board).events)
    cases = {
        "edited value": _replace(events, 2, value="1875"),
        "dropped event": events[:1] + events[2:],
        "reordered": [events[1], events[0], *events[2:]],
        "renumbered": _replace(events, 0, seq=7),
    }
    for name, log in cases.items():
        with pytest.raises(StateWriteError) as exc:
            Blackboard.replay(TaskState, default_policy(), board.initial, log)
        assert exc.value.code == "log_integrity", name


def test_rehashing_an_edited_event_still_breaks_the_next_link(board):
    events = list(filled(board).events)
    edited = events[2].model_copy(update={"value": "1875"})
    edited = edited.model_copy(update={"hash": edited.expected_hash()})
    with pytest.raises(StateWriteError, match="event 4 does not follow event 3"):
        Blackboard.replay(
            TaskState, default_policy(), board.initial, [*events[:2], edited, *events[3:]]
        )


def test_replay_reproduces_state_and_head(board):
    filled(board)
    again = Blackboard.replay(TaskState, default_policy(), {"question": Q}, board.events)
    assert again.state == board.state
    assert again.head == board.head
    assert again.events == board.events


def test_replay_against_another_question_fails_at_the_first_event(board):
    filled(board)
    with pytest.raises(StateWriteError, match="event 1 does not follow the initial state"):
        Blackboard.replay(TaskState, default_policy(), {"question": "other"}, board.events)


def test_replay_rechecks_permissions_under_the_given_policy(board):
    filled(board)
    stricter = WritePolicy(
        rules={**default_policy().rules, "plan": FieldRule(writers=frozenset({"orchestrator"}))}
    )
    with pytest.raises(StateWriteError) as exc:
        Blackboard.replay(TaskState, stricter, board.initial, board.events)
    assert exc.value.code == "permission_denied"


def test_replay_of_an_empty_log_is_the_initial_state():
    b = Blackboard.replay(TaskState, default_policy(), {"question": Q}, [])
    assert b.version == 0
    assert b.state == TaskState(question=Q)


def test_replayed_board_accepts_new_writes_with_the_given_clock(board):
    board.set("planner", "plan", P("a"))
    again = Blackboard.replay(
        TaskState, default_policy(), board.initial, board.events, clock=lambda: 5.0
    )
    e = again.set("researcher", "draft_answer", "x")
    assert (e.seq, e.time, e.prev_hash) == (2, 5.0, board.head)


def test_events_round_trip_through_json(board):
    filled(board)
    lines = [e.model_dump_json() for e in board.events]
    events = [StateEvent.model_validate_json(line) for line in lines]
    again = Blackboard.replay(TaskState, default_policy(), board.initial, events)
    assert again.head == board.head


# ---- subscribers and concurrency ----


def test_subscribers_see_each_event_and_failures_are_contained(board, caplog):
    seen = []

    def boom(event):
        raise RuntimeError("subscriber bug")

    board.subscribe(seen.append)
    board.subscribe(boom)
    with caplog.at_level(logging.ERROR, logger="mas.blackboard"):
        e = board.set("planner", "plan", P("a"))
    assert seen == [e]
    assert board.version == 1
    assert "subscriber" in caplog.text


def test_subscribers_not_called_for_refused_writes(board):
    seen = []
    board.subscribe(seen.append)
    with pytest.raises(StateWriteError):
        board.set("critic", "plan", P("a"))
    assert seen == []


def test_concurrent_appends_keep_a_consistent_log():
    policy = WritePolicy(
        rules={"notes": FieldRule(writers=frozenset({f"w{i}" for i in range(8)}), mode="append")}
    )
    b = Blackboard(Notes, policy, {})
    barrier = threading.Barrier(8)

    def worker(i: int) -> None:
        barrier.wait()
        for j in range(50):
            b.append(f"w{i}", "notes", f"{i}-{j}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.version == 400
    assert [e.seq for e in b.events] == list(range(1, 401))
    assert sorted(b.state.notes) == sorted(f"{i}-{j}" for i in range(8) for j in range(50))
    b.verify()
    for i in range(8):  # each writer's items stay in its own order
        mine = [n for n in b.state.notes if n.startswith(f"{i}-")]
        assert mine == [f"{i}-{j}" for j in range(50)]


# ---- tracing ----


def traced_board(capture: bool = True):
    sink = MemorySink()
    tracer = Tracer([sink], id_factory=counter_ids(), capture_content=capture)
    return new_board(Q, tracer=tracer), tracer, sink


def test_writes_and_refusals_become_events_on_the_current_span():
    board, tracer, sink = traced_board()
    with tracer.span("agent", "researcher"):
        board.append("researcher", "evidence", ev())
        with pytest.raises(StateWriteError):
            board.set("researcher", "verdict", "accept")
    [span] = sink.spans
    write, refused = span.events
    assert write.name == "state_write"
    assert write.attributes == {
        "seq": 1,
        "author": "researcher",
        "field": "evidence",
        "op": "append",
        "value": {**ev(), "note": None},
    }
    assert refused.name == "state_write_rejected"
    assert refused.attributes["code"] == "permission_denied"


def test_write_values_are_dropped_when_content_capture_is_off():
    board, tracer, sink = traced_board(capture=False)
    with tracer.span("agent", "planner"):
        board.set("planner", "plan", P("secret step"))
        board.trace_snapshot("x")
    snap, agent = sink.spans
    assert agent.events[0].attributes["value"] is None
    assert snap.attributes["state"] is None
    assert snap.attributes["version"] == 1


def test_writes_outside_any_span_are_not_traced_and_do_not_fail():
    board, _tracer, sink = traced_board()
    board.set("planner", "plan", P("a"))
    assert sink.spans == []


def test_trace_snapshot_writes_a_custom_span_with_the_state():
    board, tracer, sink = traced_board()
    with tracer.span("run", "r"):
        board.set("planner", "plan", P("a"))
        with pytest.raises(StateWriteError):
            board.set("critic", "plan", P("b"))
        snap = board.trace_snapshot("after_planner")
    span = next(s for s in sink.spans if s.kind == "custom")
    assert span.name == "state:after_planner"
    assert span.parent_id == next(s for s in sink.spans if s.kind == "run").span_id
    assert span.attributes["state"]["plan"]["steps"][0]["instruction"] == "a"
    assert span.attributes["version"] == snap.version == 1
    assert span.attributes["head"] == snap.head
    assert span.attributes["rejections"] == 1


def test_trace_snapshot_uses_the_current_span_tracer_when_board_has_none():
    sink = MemorySink()
    tracer = Tracer([sink])
    board = new_board(Q)
    with tracer.span("run", "r"):
        board.trace_snapshot()
    assert [s.name for s in sink.spans] == ["state:snapshot", "r"]


def test_trace_snapshot_without_any_tracer_just_returns_the_snapshot():
    board = new_board(Q)
    assert board.trace_snapshot().version == 0
