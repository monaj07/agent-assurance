"""Reading saved traces back, and drawing them."""

from __future__ import annotations

from pathlib import Path

import pytest

from assure import telemetry
from assure.traces import (
    SavedSpan,
    draw_trace,
    find_traces,
    group_by_trace,
    list_traces,
    read_spans,
)


# UTILITY: a saved span, with only what a test cares about given.
def span(
    name: str,
    span_id: str,
    parent_id: str = "",
    started: int = 0,
    seconds: float = 0.5,
    trace_id: str = "aaaa1111",
    process: str = "assure",
    **facts: object,
) -> SavedSpan:
    named = {getattr(telemetry, name): value for name, value in facts.items()}
    return SavedSpan(name, process, "assure", trace_id, span_id, parent_id, started, seconds, named)


# UTILITY: the span of a whole conversation.
def conversation(trace_id: str, case_id: str, repeat: int = 1) -> SavedSpan:
    facts = {"CASE": case_id, "CASE_REPEAT": repeat, "CASE_STATUS": "pass"}
    return span("conversation", f"root-{trace_id}", trace_id=trace_id, seconds=2.0, **facts)


# ---- Reading ----


def test_every_kind_of_value_comes_back_as_it_was_recorded(tmp_path: Path) -> None:
    facts = {
        "text": "olá",
        "whole": 764,
        "part": 0.5,
        "yes": True,
        "no": False,
        "nested": {"product_id": "P1001", "quantity": None, "tags": ["a", 1]},
        "empty": {},
    }
    traces = tmp_path / "traces.jsonl"
    with telemetry.save_spans(traces), telemetry.open_span("outer", {}) as outer:
        for name, value in facts.items():
            outer.set_attribute(name, value)
        with telemetry.open_span("inner", {}):
            pass

    inner, outer = read_spans(traces)  # the inner one finished first
    assert outer.facts == facts
    assert (outer.process, outer.library) == ("assure", "assure")
    assert (outer.parent_id, inner.parent_id) == ("", outer.span_id)
    assert outer.trace_id == inner.trace_id
    assert outer.seconds >= inner.seconds > 0


def test_a_line_that_was_cut_off_does_not_spoil_the_rest(tmp_path: Path) -> None:
    traces = tmp_path / "traces.jsonl"
    with telemetry.save_spans(traces):
        for name in ["first", "second", "third"]:
            with telemetry.open_span(name, {}):
                pass
    whole = traces.read_text()
    traces.write_text(whole[:-40])
    assert [saved.name for saved in read_spans(traces)] == ["first", "second"]
    traces.write_text("")
    assert read_spans(traces) == []


# ---- Drawing ----


def test_a_trace_is_drawn_as_a_tree_in_the_order_things_happened() -> None:
    spans = [  # in the order they finished, as in the file
        span("tools/call add", "4", "3", started=30, seconds=0.0021, process="pantrybell"),
        span("execute_tool add", "3", "2", started=20, seconds=0.0052, ERROR_TYPE="tool_error"),
        span("chat late", "5", "2", started=40, TOKENS_READ=1252, TOKENS_WRITTEN=34),
        span("chat early", "6", "2", started=15, TOKENS_READ=764, TOKENS_WRITTEN=19),
        span("invoke_agent", "2", "1", started=10, TURN_HIT_LIMIT=True),
        span("conversation", "1", started=1, CASE="wine-001", CASE_REPEAT=2, CASE_STATUS="pass"),
    ]
    lines = draw_trace(spans).splitlines()
    assert [line[12:60].rstrip() for line in lines] == [
        "conversation",
        "  invoke_agent",
        "    chat early",
        "    execute_tool add",
        "      tools/call add",
        "    chat late",
    ]
    assert lines[0].endswith("500.0 ms  wine-001, repeat 2, pass")
    assert lines[1].endswith("reached the limit on tool calls")
    assert lines[3].endswith("5.2 ms  failed: tool_error")
    assert lines[4].startswith("pantrybell")
    assert lines[4].endswith("2.1 ms")
    assert lines[5].endswith("1,252 tokens read, 34 written")


def test_work_whose_parent_was_never_saved_is_still_drawn() -> None:
    # A killed program never finishes its conversation, so that span is missing.
    spans = [span("chat", "3", "2", started=2), span("invoke_agent", "2", "lost", started=1)]
    assert [line.split()[1] for line in draw_trace(spans).splitlines()] == ["invoke_agent", "chat"]
    assert "didn't finish" in list_traces(group_by_trace(spans))


def test_what_was_said_is_shown_if_it_was_recorded() -> None:
    said = {"role": "user", "parts": [{"type": "text", "content": "Two\nlines"}]}
    call = {"type": "tool_call", "name": "add_to_basket", "arguments": {"quantity": 1}}
    spans = [
        span("invoke_agent", "1", started=1, MESSAGES_IN=[said]),
        span("chat", "2", "1", 2, MESSAGES_OUT=[{"role": "assistant", "parts": [call]}]),
        span("execute_tool", "3", "1", 3, TOOL_ARGUMENTS={"quantity": 1}, TOOL_RESULT="Added."),
    ]
    drawn = draw_trace(spans)
    assert "customer: Two lines" in drawn
    assert "model asks for add_to_basket {'quantity': 1}" in drawn
    assert "asked: {'quantity': 1}" in drawn
    assert "answered: Added." in drawn


# ---- Choosing ----

TRACES = group_by_trace(
    [
        conversation("aaaa1111", "basket-add-001", repeat=1),
        conversation("bbbb2222", "basket-add-002"),
        conversation("aacc3333", "basket-add-001", repeat=2),
    ]
)


@pytest.mark.parametrize(
    ("which", "expected"),
    [
        ("basket-add-001", ["aaaa1111", "aacc3333"]),  # every repeat
        ("bbbb", ["bbbb2222"]),
        ("aa", ["aaaa1111", "aacc3333"]),
        ("basket-add", []),  # part of a case's name would be ambiguous
        ("1111", []),  # the end of an id
    ],
)
def test_traces_are_found_by_case_or_by_the_start_of_an_id(which: str, expected: list) -> None:
    assert list(find_traces(TRACES, which)) == expected


def test_the_list_says_which_conversation_each_trace_was() -> None:
    assert list_traces(TRACES).splitlines()[2] == (
        "aacc3333     2.0 s  basket-add-001, repeat 2, pass"
    )
