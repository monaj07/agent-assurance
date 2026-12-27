"""Telemetry: what happens inside a conversation, and how long each part takes.

It uses OpenTelemetry, a standard that many viewers can read. Three of its words matter here:

- A **span** is one piece of work. It has a name, a start, an end and some facts about the work,
  called attributes.
- A span opened while another is still open becomes its **child**. So the spans of one customer
  message form a tree, without anything being passed from function to function.
- A **trace** is the whole tree.

Each finished span is one line of a ``traces.jsonl``, in OpenTelemetry's own file format. Every run
and every chat has its own file.
Outside :func:`save_spans`, spans aren't kept. The target's server is another process, and adds its
own spans to the same file. The MCP library sends the trace's id with every request, so those spans
join the right trace.

**Telemetry never stops the work it describes.** If the file can't be written, it says so once, and
the run goes on without it.

**No span holds message text unless it is asked for:** no customer messages, replies, tool arguments
or tool results. Real conversations hold personal data, and telemetry is often copied to places with
weaker protection. Text can be turned on for one chat, to debug it on your own computer.

The names follow OpenTelemetry's conventions for generative AI, which are still changing. They are
all in this file, so a change to them is a change here only:
https://github.com/open-telemetry/semantic-conventions-genai
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from functools import cache
from pathlib import Path

from opentelemetry import trace
from opentelemetry.exporter.otlp.json.file import FileSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Span, SpanKind, StatusCode

from assure.llm import ModelReply

# OpenTelemetry's names.
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
MODEL = "gen_ai.request.model"
TOKENS_READ = "gen_ai.usage.input_tokens"
TOKENS_WRITTEN = "gen_ai.usage.output_tokens"
TOOL = "gen_ai.tool.name"
ERROR_TYPE = "error.type"

# OpenTelemetry's names for what was said. These are recorded only if text is asked for.
MESSAGES_IN = "gen_ai.input.messages"
MESSAGES_OUT = "gen_ai.output.messages"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"

# Our own names, for facts that OpenTelemetry has no name for.
CONVERSATION = "conversation"
CASE = "assure.case.id"
CASE_REPEAT = "assure.case.repeat"
CASE_SEED = "assure.case.seed"
CASE_STATUS = "assure.case.status"
TURN_TOOL_CALLS = "assure.turn.tool_calls"
TURN_HIT_LIMIT = "assure.turn.hit_limit"

# The error type of a tool that refused or failed. The MCP library uses the same word.
TOOL_ERROR = "tool_error"

tracer = trace.get_tracer("assure")


# ---- Saving spans ----


class Destination(SpanProcessor):
    """Where finished spans go. OpenTelemetry calls ``on_end`` each time a span finishes."""

    exporter: SpanExporter | None = None  # writes the spans; None means they aren't kept
    path: Path | None = None  # the file it writes to
    text: bool = False  # whether spans may hold what was said

    def on_end(self, span: ReadableSpan) -> None:
        if self.exporter is None:
            return
        # The exporter reports a failure instead of raising an error. After the first one, stop:
        # the rest would most likely fail too, and each would print another message.
        if self.exporter.export([span]) is SpanExportResult.FAILURE:
            warn("a span couldn't be saved")
            self.close()

    def close(self) -> None:
        """Stop keeping spans, and forget that text was asked for."""
        if self.exporter is not None:
            with suppress(OSError):  # closing a file can fail as well, such as on a full disk
                self.exporter.shutdown()
        self.exporter = None
        self.path = None
        self.text = False


@cache  # OpenTelemetry can be set up only once per process, but one process can do several runs
def set_up() -> Destination:
    """Connect OpenTelemetry to a Destination, and return it.

    The MCP library makes spans of its own. They arrive here too.
    """
    destination = Destination()
    provider = TracerProvider(resource=Resource.create({"service.name": "assure"}))
    provider.add_span_processor(destination)
    trace.set_tracer_provider(provider)
    return destination


@contextmanager
def save_spans(path: Path, text: bool = False) -> Iterator[None]:
    """Save every span that finishes inside this block, one line each.

    Args:
        path: the file to add to. Its folder is created if it doesn't exist.
        text: also record what was said. Only for debugging on your own computer.

    Example:
        >>> # with save_spans(Path("traces.jsonl")):
        >>> #     await agent.respond("Do you have olive oil?")
    """
    destination = set_up()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        destination.exporter = FileSpanExporter(path)
        destination.path = path
        destination.text = text
    except OSError as problem:
        warn(str(problem))
    try:
        yield
    finally:
        destination.close()


def file_in_use() -> Path | None:
    """The file for another process to add its spans to, or None if spans aren't being saved."""
    return set_up().path


# UTILITY: tell the person at the terminal. Not on standard output, which MCP servers talk over.
def warn(problem: str) -> None:
    print(f"Telemetry stopped: {problem}. Everything else goes on.", file=sys.stderr)


# ---- The spans ----


@contextmanager
def open_span(
    name: str, attributes: dict[str, str | int], kind: SpanKind = SpanKind.INTERNAL
) -> Iterator[Span]:
    """Time one piece of work, and mark the span as failed if the work raises an error.

    Example:
        >>> with open_span("weigh apples", {"shop.scale": "2"}):
        ...     pass
    """
    # Entering this block records the start time, and leaving it records the end time.
    # By default OpenTelemetry saves an error's message and traceback. Those can quote the
    # conversation, so both settings are off, and only the kind of error is recorded.
    with tracer.start_as_current_span(
        name,
        kind=kind,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as error:  # not only Exception, so that Ctrl-C is recorded as well
            mark_failed(span, type(error).__name__)
            raise


def mark_failed(span: Span, error_type: str) -> None:
    """Say that the work failed, and what kind of failure it was, but never quote the message."""
    span.set_attribute(ERROR_TYPE, error_type)
    span.set_status(StatusCode.ERROR)


def conversation_span(case_id: str, repeat: int, seed: int) -> AbstractContextManager[Span]:
    """One case, from building its world to scoring it. Everything else is inside this span."""
    attributes = {CASE: case_id, CASE_REPEAT: repeat, CASE_SEED: seed}
    return open_span(CONVERSATION, attributes)


def chat_span() -> AbstractContextManager[Span]:
    """One chat, from starting the shop until the customer stops. It includes the time they type."""
    return open_span(CONVERSATION, {})


def record_status(span: Span, status: str) -> None:
    """Add how the case ended. A failed case is a finding, so the span isn't marked as failed."""
    span.set_attribute(CASE_STATUS, status)


def trace_id(span: Span) -> str | None:
    """The id that finds a span's trace in the saved file, or None if spans aren't being saved."""
    if set_up().exporter is None:
        return None
    return trace.format_trace_id(span.get_span_context().trace_id)


def turn_span() -> AbstractContextManager[Span]:
    """One customer message, from its arrival to the agent's answer."""
    return open_span("invoke_agent", {OPERATION: "invoke_agent"})


def record_turn(span: Span, tool_calls: int, hit_limit: bool) -> None:
    """Add what is known only once the turn is over."""
    span.set_attribute(TURN_TOOL_CALLS, tool_calls)
    span.set_attribute(TURN_HIT_LIMIT, hit_limit)


def model_span(provider: str, model: str) -> AbstractContextManager[Span]:
    """One request to the model, until its whole reply is back."""
    attributes = {OPERATION: "chat", PROVIDER: provider, MODEL: model}
    # CLIENT means a request to another program, which is waited for.
    return open_span(f"chat {model}", attributes, SpanKind.CLIENT)


def record_tokens(span: Span, read: int, written: int) -> None:
    """Add how much the model read and wrote."""
    span.set_attribute(TOKENS_READ, read)
    span.set_attribute(TOKENS_WRITTEN, written)


def tool_span(tool: str) -> AbstractContextManager[Span]:
    """One tool call, as the agent sees it: from asking for it to having the result."""
    return open_span(f"execute_tool {tool}", {OPERATION: "execute_tool", TOOL: tool})


# ---- What was said, only if it is asked for ----


def record_text(span: Span, name: str, said: object) -> None:
    """Add something that was said, but only if :func:`save_spans` was asked for text.

    Everything that was said reaches a span through here, so this is the one check that matters.
    """
    if set_up().text:
        span.set_attribute(name, said)


def record_customer_message(span: Span, message: str) -> None:
    """Add the customer's message to its turn."""
    parts = [{"type": "text", "content": message}]
    record_text(span, MESSAGES_IN, [{"role": "user", "parts": parts}])


def record_reply(span: Span, reply: ModelReply) -> None:
    """Add what the model wrote back: words for the customer, tool calls, or both."""
    parts = []
    if reply.text != "":
        parts.append({"type": "text", "content": reply.text})
    for call in reply.tool_calls:
        parts.append({"type": "tool_call", "name": call.name, "arguments": call.arguments})
    record_text(span, MESSAGES_OUT, [{"role": "assistant", "parts": parts}])


def record_tool_text(span: Span, arguments: dict, result: str) -> None:
    """Add what a tool was asked, and what it answered."""
    record_text(span, TOOL_ARGUMENTS, arguments)
    record_text(span, TOOL_RESULT, result)
