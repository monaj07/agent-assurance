"""The spans of a conversation: what they record, how they nest, and what they must never hold."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from conftest import read_spans
from mcp import Client
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from assure import telemetry
from assure.agent import MAX_TOOL_CALLS, Agent
from assure.llm import ModelError, ModelReply, Sampling, ScriptedModel, ToolCall, scripted_reply
from pantrybell.server import build_server

pytestmark = pytest.mark.anyio

ADD_MILK = ToolCall("add_to_basket", {"product_id": "P1001", "quantity": 1})
ADD_AVOCADO = ToolCall("add_to_basket", {"product_id": "P1018", "quantity": 1})  # out of stock
VIEW_BASKET = ToolCall("view_basket", {})


# UTILITY: keep finished spans in a list instead of a file.
@pytest.fixture
def saved() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    telemetry.set_up().exporter = exporter
    yield exporter
    telemetry.set_up().close()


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


async def test_work_that_is_stopped_halfway_is_marked_as_failed(
    saved: InMemorySpanExporter, client: Client
) -> None:
    class SlowModel(ScriptedModel):
        async def chat(
            self, messages: list[dict], tools: list[dict], sampling: Sampling
        ) -> ModelReply:
            started.set()
            await asyncio.sleep(60)

    started = asyncio.Event()
    waiting = asyncio.create_task(Agent(SlowModel([]), client, "Be helpful.").respond("Hi"))
    await started.wait()
    waiting.cancel()  # what Ctrl-C does
    with pytest.raises(asyncio.CancelledError):
        await waiting
    for name in ["chat", "invoke_agent"]:
        assert named(saved, name)[0].attributes["error.type"] == "CancelledError"


# ---- Text, when it is asked for ----


async def test_text_is_recorded_where_it_was_said(
    saved: InMemorySpanExporter, client: Client
) -> None:
    telemetry.set_up().text = True
    model = ScriptedModel(
        [scripted_reply("Let me see.", [ADD_AVOCADO]), scripted_reply("Sorry, none left.")]
    )
    await Agent(model, client, "Be helpful.").respond("Add an avocado")

    [turn] = named(saved, "invoke_agent")
    asked, answered = named(saved, "chat")
    [tool_call] = named(saved, "execute_tool")
    # The SDK stores lists as tuples.
    assert turn.attributes["gen_ai.input.messages"] == (
        {"role": "user", "parts": ({"type": "text", "content": "Add an avocado"},)},
    )
    arguments = {"product_id": "P1018", "quantity": 1}
    assert asked.attributes["gen_ai.output.messages"][0]["parts"] == (
        {"type": "text", "content": "Let me see."},
        {"type": "tool_call", "name": "add_to_basket", "arguments": arguments},
    )
    assert answered.attributes["gen_ai.output.messages"][0]["parts"] == (
        {"type": "text", "content": "Sorry, none left."},
    )
    assert tool_call.attributes["gen_ai.tool.call.arguments"] == arguments
    assert "out of stock" in tool_call.attributes["gen_ai.tool.call.result"]


async def test_asking_for_text_once_does_not_leave_it_on(client: Client, tmp_path: Path) -> None:
    async def talk() -> None:
        await Agent(ScriptedModel([scripted_reply("SECRET")]), client, "Hi.").respond("SECRET")

    a_file = tmp_path / "a-file"
    a_file.write_text("")
    with telemetry.save_spans(tmp_path / "with.jsonl", text=True):
        await talk()
    assert not telemetry.set_up().text  # off again as soon as the chat is over
    with telemetry.save_spans(tmp_path / "without.jsonl"):
        await talk()
    with telemetry.save_spans(a_file / "traces.jsonl", text=True):  # can't be opened
        await talk()
        assert not telemetry.set_up().text
    with telemetry.save_spans(tmp_path / "after-a-fault.jsonl"):
        await talk()

    assert (tmp_path / "with.jsonl").read_text().count("SECRET") == 2  # the message and the reply
    for name in ["without.jsonl", "after-a-fault.jsonl"]:
        assert read_spans(tmp_path / name)
        assert "SECRET" not in (tmp_path / name).read_text()
