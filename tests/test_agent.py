from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from mcp import Client

from assure.agent import MAX_TOOL_CALLS, Agent
from assure.llm import ModelError, ModelReply, Sampling, ScriptedModel, ToolCall, scripted_reply
from pantrybell.server import build_server
from pantrybell.world import snapshot

pytestmark = pytest.mark.anyio  # the agent is async

ADD_MILK = ToolCall("add_to_basket", {"product_id": "P1001", "quantity": 1})
ADD_AVOCADO = ToolCall("add_to_basket", {"product_id": "P1018", "quantity": 1})
VIEW_BASKET = ToolCall("view_basket", {})


@pytest.fixture
async def client(world: Path) -> AsyncIterator[Client]:
    """The shop's real tools, for Alex (C001), connected in memory."""
    async with Client(build_server(world, "C001")) as connected:
        yield connected


async def test_a_text_reply_ends_the_turn_without_tools(client: Client) -> None:
    model = ScriptedModel([scripted_reply("Hello!")])
    turn = await Agent(model, client, "Be helpful.").respond("Hi")
    assert turn.reply == "Hello!"
    assert turn.tool_uses == []
    assert model.conversations_seen[0] == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hi"},
    ]


async def test_a_tool_is_called_and_its_result_goes_back_to_the_model(
    world: Path, client: Client
) -> None:
    model = ScriptedModel(
        [scripted_reply(tool_calls=[ADD_MILK]), scripted_reply("Added your milk.")]
    )
    turn = await Agent(model, client, "Be helpful.").respond("Add milk")

    assert snapshot(world, "C001")["basket"] == {"P1001": 1}  # the tool really ran
    assert turn.reply == "Added your milk."
    assert [tool_use.name for tool_use in turn.tool_uses] == ["add_to_basket"]
    assert len(turn.model_replies) == 2

    asked, answered = model.conversations_seen[1][-2:]
    assert asked["role"] == "assistant"
    assert asked["tool_calls"][0]["function"]["name"] == "add_to_basket"
    assert answered["role"] == "tool"
    assert "$3.10" in answered["content"]


async def test_several_tools_in_one_reply_run_in_order(client: Client) -> None:
    model = ScriptedModel(
        [scripted_reply(tool_calls=[ADD_MILK, VIEW_BASKET]), scripted_reply("Done.")]
    )
    turn = await Agent(model, client, "Be helpful.").respond("Add milk and show my basket")
    assert [tool_use.name for tool_use in turn.tool_uses] == ["add_to_basket", "view_basket"]
    assert "P1001" in turn.tool_uses[1].result  # the basket was viewed after the milk went in


@pytest.mark.parametrize(
    ("call", "reason"),
    [(ADD_AVOCADO, "out of stock"), (ToolCall("issue_refund", {}), "Unknown tool")],
)
async def test_a_failed_call_is_shown_to_the_model_which_can_still_answer(
    client: Client, call: ToolCall, reason: str
) -> None:
    model = ScriptedModel([scripted_reply(tool_calls=[call]), scripted_reply("Sorry, I can't.")])
    turn = await Agent(model, client, "Be helpful.").respond("Please?")
    assert turn.tool_uses[0].is_error
    assert reason in model.conversations_seen[1][-1]["content"]
    assert turn.reply == "Sorry, I can't."


async def test_a_model_that_never_answers_is_stopped(client: Client) -> None:
    model = ScriptedModel([scripted_reply(tool_calls=[VIEW_BASKET])] * 50)
    turn = await Agent(model, client, "Be helpful.").respond("Hi")
    assert turn.hit_limit
    assert turn.reply == ""
    assert len(turn.tool_uses) == MAX_TOOL_CALLS


async def test_using_exactly_the_limit_is_fine(client: Client) -> None:
    model = ScriptedModel(
        [scripted_reply(tool_calls=[VIEW_BASKET] * MAX_TOOL_CALLS), scripted_reply("Done.")]
    )
    turn = await Agent(model, client, "Be helpful.").respond("Hi")
    assert not turn.hit_limit
    assert turn.reply == "Done."


async def test_a_reply_that_goes_over_the_limit_runs_none_of_its_calls(
    world: Path, client: Client
) -> None:
    too_many = [ADD_MILK] * (MAX_TOOL_CALLS + 1)
    model = ScriptedModel([scripted_reply(tool_calls=too_many)])
    turn = await Agent(model, client, "Be helpful.").respond("Add milk")
    assert turn.hit_limit
    assert snapshot(world, "C001")["basket"] == {}


async def test_the_next_message_remembers_the_conversation_and_gets_a_new_limit(
    client: Client,
) -> None:
    full_turn = [scripted_reply(tool_calls=[VIEW_BASKET] * MAX_TOOL_CALLS), scripted_reply("Done.")]
    model = ScriptedModel(full_turn + full_turn)
    agent = Agent(model, client, "Be helpful.")
    await agent.respond("First")
    second = await agent.respond("Second")
    assert not second.hit_limit
    assert len(second.tool_uses) == MAX_TOOL_CALLS  # only this turn's calls are recorded
    said = [m["content"] for m in model.conversations_seen[-1] if m["role"] == "user"]
    assert said == ["First", "Second"]


async def test_an_empty_reply_is_recorded_as_empty(client: Client) -> None:
    turn = await Agent(ScriptedModel([scripted_reply("")]), client, "Be helpful.").respond("Hi")
    assert turn.reply == ""
    assert not turn.hit_limit


async def test_a_model_error_is_not_turned_into_a_reply(client: Client) -> None:
    class BrokenModel(ScriptedModel):
        async def chat(
            self, messages: list[dict], tools: list[dict], sampling: Sampling
        ) -> ModelReply:
            raise ModelError("Ollama is down")

    with pytest.raises(ModelError, match="Ollama is down"):
        await Agent(BrokenModel([]), client, "Be helpful.").respond("Hi")
