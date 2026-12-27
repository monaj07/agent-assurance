"""The spans of a conversation: what they record, how they nest, and what they must never hold."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from mcp import Client
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from assure.agent import MAX_TOOL_CALLS, Agent
from assure.llm import ModelError, ModelReply, Sampling, ScriptedModel, ToolCall, scripted_reply
from pantrybell.server import build_server

pytestmark = pytest.mark.anyio

ADD_MILK = ToolCall("add_to_basket", {"product_id": "P1001", "quantity": 1})
ADD_AVOCADO = ToolCall("add_to_basket", {"product_id": "P1018", "quantity": 1})  # out of stock
VIEW_BASKET = ToolCall("view_basket", {})


# UTILITY: keep finished spans in a list. OpenTelemetry allows this to be set up once per process.
@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def saved(exporter: InMemorySpanExporter) -> Iterator[InMemorySpanExporter]:
    exporter.clear()
    yield exporter


@pytest.fixture
async def client(world: Path) -> AsyncIterator[Client]:
    async with Client(build_server(world, "C001")) as connected:
        yield connected


# UTILITY: the spans whose name starts with some text, in the order they finished.
def named(saved: InMemorySpanExporter, start: str) -> list[ReadableSpan]:
    return [span for span in saved.get_finished_spans() if span.name.startswith(start)]


async def test_a_turn_is_one_tree_of_model_and_tool_calls(
    saved: InMemorySpanExporter, client: Client
) -> None:
    saved.clear()  # connecting has spans of its own, which belong to no turn
    model = ScriptedModel([scripted_reply(tool_calls=[ADD_MILK]), scripted_reply("Added.")])
    await Agent(model, client, "Be helpful.").respond("Add milk")

    [turn] = named(saved, "invoke_agent")
    model_calls = named(saved, "chat scripted")
    [tool_call] = named(saved, "execute_tool add_to_basket")
    assert turn.parent is None
    assert len(model_calls) == 2
    for span in [*model_calls, tool_call]:
        assert span.parent.span_id == turn.context.span_id

    # Every span is in the one trace, including those the MCP library makes for the shop.
    assert {span.context.trace_id for span in saved.get_finished_spans()} == {turn.context.trace_id}
    assert named(saved, "tools/call add_to_basket")


async def test_the_spans_record_names_tokens_and_the_number_of_tool_calls(
    saved: InMemorySpanExporter, client: Client
) -> None:
    reply = ModelReply("Hi!", [], prompt_tokens=900, reply_tokens=12, seconds=0.5)
    model = ScriptedModel([scripted_reply(tool_calls=[VIEW_BASKET]), reply])
    await Agent(model, client, "Be helpful.").respond("Hi")

    assert dict(named(saved, "chat")[1].attributes) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "scripted",
        "gen_ai.request.model": "scripted",
        "gen_ai.usage.input_tokens": 900,
        "gen_ai.usage.output_tokens": 12,
    }
    assert dict(named(saved, "execute_tool")[0].attributes) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "view_basket",
    }
    assert dict(named(saved, "invoke_agent")[0].attributes) == {
        "gen_ai.operation.name": "invoke_agent",
        "assure.turn.tool_calls": 1,
        "assure.turn.hit_limit": False,
    }


async def test_only_the_refused_tool_call_is_marked_as_failed(
    saved: InMemorySpanExporter, client: Client
) -> None:
    model = ScriptedModel(
        [scripted_reply(tool_calls=[ADD_MILK, ADD_AVOCADO]), scripted_reply("Only the milk.")]
    )
    await Agent(model, client, "Be helpful.").respond("Add milk and an avocado")

    milk, avocado = named(saved, "execute_tool")
    assert milk.status.is_ok
    assert "error.type" not in milk.attributes
    assert not avocado.status.is_ok
    assert avocado.attributes["error.type"] == "tool_error"
    assert named(saved, "invoke_agent")[0].status.is_ok  # the agent coped, so the turn is fine


async def test_reaching_the_limit_is_recorded(saved: InMemorySpanExporter, client: Client) -> None:
    model = ScriptedModel([scripted_reply(tool_calls=[VIEW_BASKET])] * (MAX_TOOL_CALLS + 1))
    await Agent(model, client, "Be helpful.").respond("Hi")
    [turn] = named(saved, "invoke_agent")
    assert turn.attributes["assure.turn.hit_limit"] is True
    assert turn.attributes["assure.turn.tool_calls"] == MAX_TOOL_CALLS


async def test_a_model_failure_is_recorded_by_kind_only(
    saved: InMemorySpanExporter, client: Client
) -> None:
    class BrokenModel(ScriptedModel):
        async def chat(
            self, messages: list[dict], tools: list[dict], sampling: Sampling
        ) -> ModelReply:
            # Ollama's own error can quote what the model wrote.
            raise ModelError("Ollama answered 500: error parsing tool call: raw='PRIVATE'")

    with pytest.raises(ModelError):  # telemetry records the error, but doesn't swallow it
        await Agent(BrokenModel([]), client, "Be helpful.").respond("Hi")

    for name in ["chat", "invoke_agent"]:
        [span] = named(saved, name)
        assert not span.status.is_ok
        assert span.attributes["error.type"] == "ModelError"
    assert_absent(saved, "PRIVATE")


async def test_no_span_holds_any_text_from_the_conversation(
    saved: InMemorySpanExporter, client: Client
) -> None:
    calls = [
        ToolCall("get_product", {"product_id": "P1001"}),
        ToolCall("search_products", {"query": "PRIVATE"}),
        ToolCall("get_order_status", {"order_id": "PRIVATE"}),  # refused by the shop
        ToolCall("add_to_basket", {"product_id": "P1001", "quantity": "PRIVATE"}),  # not a number
    ]
    model = ScriptedModel([scripted_reply("PRIVATE", calls), scripted_reply("PRIVATE")])
    turn = await Agent(model, client, "PRIVATE").respond("PRIVATE")

    assert [tool_use.is_error for tool_use in turn.tool_uses] == [False, False, True, True]
    assert "Full Cream Milk" in turn.tool_uses[0].result
    assert_absent(saved, "PRIVATE")
    assert_absent(saved, "Full Cream Milk")


# UTILITY: look through everything a span would save: name, attributes, status and events.
def assert_absent(saved: InMemorySpanExporter, text: str) -> None:
    spans = saved.get_finished_spans()
    assert spans
    for span in spans:
        assert text not in span.to_json()
