"""Telemetry: what happens inside a conversation, and how long each part takes.

It uses OpenTelemetry, a standard that many viewers can read. Three of its words matter here:

- A **span** is one piece of work. It has a name, a start, an end and some facts about the work,
  called attributes.
- A span opened while another is still open becomes its **child**. So the spans of one customer
  message form a tree, without anything being passed from function to function.
- A **trace** is the whole tree.

The spans go nowhere until a program says where to send them. Until then, opening one does nothing.

**No span holds message text:** no customer messages, replies, tool arguments or tool results. Real
conversations hold personal data, and telemetry is often copied to places with weaker protection.

The names follow OpenTelemetry's conventions for generative AI, which are still changing. They are
all in this file, so a change to them is a change here only:
https://github.com/open-telemetry/semantic-conventions-genai
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, StatusCode

# OpenTelemetry's names.
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
MODEL = "gen_ai.request.model"
TOKENS_READ = "gen_ai.usage.input_tokens"
TOKENS_WRITTEN = "gen_ai.usage.output_tokens"
TOOL = "gen_ai.tool.name"
ERROR_TYPE = "error.type"

# Our own names, for facts that OpenTelemetry has no name for.
TURN_TOOL_CALLS = "assure.turn.tool_calls"
TURN_HIT_LIMIT = "assure.turn.hit_limit"

# The error type of a tool that refused or failed. The MCP library uses the same word.
TOOL_ERROR = "tool_error"

tracer = trace.get_tracer("assure")


@contextmanager
def open_span(
    name: str, attributes: dict[str, str], kind: SpanKind = SpanKind.INTERNAL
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
        except Exception as error:
            mark_failed(span, type(error).__name__)
            raise


def mark_failed(span: Span, error_type: str) -> None:
    """Say that the work failed, and what kind of failure it was, but never quote the message."""
    span.set_attribute(ERROR_TYPE, error_type)
    span.set_status(StatusCode.ERROR)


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
