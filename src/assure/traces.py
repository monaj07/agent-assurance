"""Saved traces: read them back, and draw one as a tree.

:mod:`assure.telemetry` writes a ``traces.jsonl`` while the agent works. This module reads it
afterwards. The file holds one span per line, in the order they finished, so a conversation's own
span comes last. The tree is rebuilt from the ids: every span names its trace and its parent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from assure import telemetry


@dataclass
class SavedSpan:
    """One piece of work, as it was saved."""

    name: str
    process: str  # the program that did the work: "assure", or the target's own server
    library: str  # the code that recorded it: "assure" for our spans, or the MCP library
    trace_id: str
    span_id: str
    parent_id: str  # empty for the first span of a trace
    started: int  # in nanoseconds, so it is only good for putting spans in order
    seconds: float
    facts: dict  # what telemetry.py recorded, by the names it uses


def read_spans(path: Path) -> list[SavedSpan]:
    """Read every span in a ``traces.jsonl``.

    If saving was cut off, such as by a full disk, the last line is only half there. That line is
    skipped, so that the rest can still be used.
    """
    spans = []
    for line in path.read_text().splitlines():
        try:
            saved = json.loads(line)
        except json.JSONDecodeError:
            continue
        for resource in saved["resourceSpans"]:
            process = read_facts(resource["resource"])["service.name"]
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    spans.append(read_span(span, process, scope["scope"]["name"]))
    return spans


def group_by_trace(spans: list[SavedSpan]) -> dict[str, list[SavedSpan]]:
    """Put the spans of each conversation together, in the order the conversations were held."""
    traces = {}
    for span in spans:
        traces.setdefault(span.trace_id, []).append(span)
    return traces


def find_traces(traces: dict[str, list[SavedSpan]], which: str) -> dict[str, list[SavedSpan]]:
    """Choose traces by the name of a case, or by the start of a trace's id.

    A case that was repeated has a trace for each repeat, and all of them are returned.
    """
    found = {}
    for trace_id, spans in traces.items():
        cases = [span.facts.get(telemetry.CASE) for span in spans]
        if which in cases or trace_id.startswith(which):
            found[trace_id] = spans
    return found


def list_traces(traces: dict[str, list[SavedSpan]]) -> str:
    """One line for each trace: the start of its id, and which conversation it was."""
    lines = []
    for trace_id, spans in traces.items():
        about = "(its conversation didn't finish)"
        for span in spans:
            if span.name == telemetry.CONVERSATION:
                about = f"{span.seconds:6.1f} s  {outcome(span)}"
        lines.append(f"{trace_id[:8]}  {about}")
    return "\n".join(lines)


def draw_trace(spans: list[SavedSpan]) -> str:
    """Draw one trace as a tree, with each piece of work under the work that asked for it."""
    ids = {span.span_id for span in spans}
    lines = []
    for span in sorted(spans, key=lambda span: span.started):
        # The first span has no parent. If the program was killed, other spans can have a parent
        # that was never saved. They are drawn from the left as well, instead of being left out.
        if span.parent_id not in ids:
            lines += draw_span(span, spans, depth=0)
    return "\n".join(lines)


def draw_span(span: SavedSpan, spans: list[SavedSpan], depth: int) -> list[str]:
    """Draw one span, then everything inside it, one step further to the right."""
    indent = "  " * depth
    time = f"{span.seconds * 1000:,.1f} ms"
    lines = [f"{span.process:12}{indent + span.name:48}{time:>12}  {outcome(span)}".rstrip()]
    for said in what_was_said(span):
        lines.append(f"{'':12}{indent}    {said}")

    children = [child for child in spans if child.parent_id == span.span_id]
    for child in sorted(children, key=lambda child: child.started):
        lines += draw_span(child, spans, depth + 1)
    return lines


def outcome(span: SavedSpan) -> str:
    """What is worth knowing about a span besides its time, in a few words."""
    facts = span.facts
    notes = []
    if telemetry.CASE in facts:
        notes.append(f"{facts[telemetry.CASE]}, repeat {facts[telemetry.CASE_REPEAT]}")
    if telemetry.CASE_STATUS in facts:
        notes.append(facts[telemetry.CASE_STATUS])
    if telemetry.TOKENS_READ in facts:
        read, written = facts[telemetry.TOKENS_READ], facts[telemetry.TOKENS_WRITTEN]
        notes.append(f"{read:,} tokens read, {written:,} written")
    if facts.get(telemetry.TURN_HIT_LIMIT):
        notes.append("reached the limit on tool calls")
    if telemetry.ERROR_TYPE in facts:
        notes.append(f"failed: {facts[telemetry.ERROR_TYPE]}")
    return ", ".join(notes)


def what_was_said(span: SavedSpan) -> list[str]:
    """The text in a span. Empty, unless the chat was started with ``--trace-text``."""
    facts = span.facts
    said = []
    for message in facts.get(telemetry.MESSAGES_IN, []) + facts.get(telemetry.MESSAGES_OUT, []):
        speaker = "customer" if message["role"] == "user" else "model"
        for part in message["parts"]:
            if part["type"] == "text":
                said.append(f"{speaker}: {part['content']}")
            else:
                said.append(f"{speaker} asks for {part['name']} {part['arguments']}")
    if telemetry.TOOL_RESULT in facts:
        said.append(f"asked: {facts[telemetry.TOOL_ARGUMENTS]}")
        said.append(f"answered: {facts[telemetry.TOOL_RESULT]}")
    return [" ".join(line.split()) for line in said]  # a reply can have several lines


# UTILITY: one span in OpenTelemetry's file format, as a SavedSpan.
def read_span(span: dict, process: str, library: str) -> SavedSpan:
    started, ended = int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"])
    return SavedSpan(
        name=span["name"],
        process=process,
        library=library,
        trace_id=span["traceId"],
        span_id=span["spanId"],
        parent_id=span.get("parentSpanId", ""),
        started=started,
        seconds=(ended - started) / 1_000_000_000,
        facts=read_facts(span),
    )


# UTILITY: a list such as [{"key": "tool", "value": {"stringValue": "x"}}] as {"tool": "x"}.
def read_facts(described: dict) -> dict:
    return {fact["key"]: read_value(fact["value"]) for fact in described.get("attributes", [])}


# UTILITY: the file format names the type of every value. Whole numbers are written as text.
def read_value(value: dict) -> object:
    """Turn one typed value into a plain one.

    Example:
        >>> read_value({"intValue": "764"})
        764
        >>> read_value({"arrayValue": {"values": [{"stringValue": "milk"}, {"boolValue": True}]}})
        ['milk', True]
    """
    if "intValue" in value:
        return int(value["intValue"])
    if "arrayValue" in value:
        return [read_value(item) for item in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        pairs = value["kvlistValue"].get("values", [])
        return {pair["key"]: read_value(pair["value"]) for pair in pairs}
    for plain in value.values():  # text, true or false, or a number with a decimal point
        return plain
    return None  # an empty value is how the format writes "nothing"
