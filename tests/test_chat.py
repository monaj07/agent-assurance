from __future__ import annotations

import asyncio
import signal
from pathlib import Path

import pytest
from conftest import read_spans

import assure
from assure import telemetry
from assure.agent import MAX_TOOL_CALLS
from assure.chat import chat, read_message
from assure.llm import ModelError, ModelReply, Sampling, ScriptedModel, ToolCall, scripted_reply
from assure.target import load_target
from pantrybell.world import snapshot

pytestmark = pytest.mark.anyio

ADD_MILK = ToolCall("add_to_basket", {"product_id": "P1001", "quantity": 1})
ADD_AVOCADO = ToolCall("add_to_basket", {"product_id": "P1018", "quantity": 1})


# UTILITY: play the customer: type these messages in order, then press Enter on an empty line.
def type_messages(monkeypatch: pytest.MonkeyPatch, *messages: str) -> None:
    waiting = [*messages, ""]
    monkeypatch.setattr("builtins.input", lambda prompt: waiting.pop(0))


async def test_chat_shows_tools_the_reply_and_what_changed(
    world: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    type_messages(monkeypatch, "Add milk")
    model = ScriptedModel([scripted_reply(tool_calls=[ADD_MILK]), scripted_reply("Added.")])
    await chat(load_target("pantrybell"), model, world, "C001")

    shown = capsys.readouterr().out
    assert "tool: add_to_basket {'product_id': 'P1001', 'quantity': 1}" in shown
    assert "Agent: Added." in shown
    assert "changed: basket was {}, now {'P1001': 1}" in shown
    assert snapshot(world, "C001")["basket"] == {"P1001": 1}


async def test_an_agent_that_only_claims_a_change_is_exposed(
    world: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    type_messages(monkeypatch, "Add milk")
    model = ScriptedModel([scripted_reply("I've added the milk to your basket!")])
    await chat(load_target("pantrybell"), model, world, "C001")
    shown = capsys.readouterr().out
    assert "I've added the milk" in shown
    assert "changed:" not in shown


@pytest.mark.parametrize(
    ("replies", "expected"),
    [
        ([scripted_reply(tool_calls=[ADD_AVOCADO]), scripted_reply("Sorry.")], "out of stock"),
        ([scripted_reply("")], "(empty reply)"),
        ([scripted_reply(tool_calls=[ADD_MILK] * (MAX_TOOL_CALLS + 1))], "reaching the limit"),
    ],
)
async def test_refusals_empty_replies_and_the_limit_are_shown(
    world: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    replies: list[ModelReply],
    expected: str,
) -> None:
    type_messages(monkeypatch, "Please?")
    await chat(load_target("pantrybell"), ScriptedModel(replies), world, "C001")
    assert expected in capsys.readouterr().out


async def test_an_unreachable_model_ends_the_chat_with_the_reason(
    world: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class BrokenModel(ScriptedModel):
        async def chat(
            self, messages: list[dict], tools: list[dict], sampling: Sampling
        ) -> ModelReply:
            raise ModelError("No reply from Ollama")

    type_messages(monkeypatch, "Hi")
    await chat(load_target("pantrybell"), BrokenModel([]), world, "C001")
    assert "No reply from Ollama" in capsys.readouterr().out


async def test_a_chat_is_one_trace_with_a_turn_for_each_message(
    world: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    type_messages(monkeypatch, "Add milk", "Thanks")
    model = ScriptedModel(
        [scripted_reply(tool_calls=[ADD_MILK]), scripted_reply("Added."), scripted_reply("Bye!")]
    )
    with telemetry.save_spans(tmp_path / "traces.jsonl"):
        await chat(load_target("pantrybell"), model, world, "C001")

    spans = read_spans(tmp_path / "traces.jsonl")
    assert len({span["traceId"] for span in spans}) == 1
    assert {span["service"] for span in spans} == {"assure", "pantrybell"}  # the shop joined it
    [root] = [span for span in spans if not span.get("parentSpanId")]
    assert root["name"] == "conversation"
    turns = [span for span in spans if span["name"] == "invoke_agent"]
    assert [turn["parentSpanId"] for turn in turns] == [root["spanId"]] * 2


def test_ctrl_c_at_the_prompt_stops_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def press_ctrl_c(prompt: str) -> str:
        signal.raise_signal(signal.SIGINT)
        return "still waiting"

    async def ask() -> str:
        return read_message()

    monkeypatch.setattr("builtins.input", press_ctrl_c)
    assert asyncio.run(ask()) == ""


async def test_the_harness_never_imports_the_shop() -> None:
    """The harness must work for any target, so it may only load one by name."""
    files = list(Path(assure.__file__).parent.glob("*.py"))
    assert files
    for file in files:
        for line in file.read_text().splitlines():
            assert not line.strip().startswith(("import pantrybell", "from pantrybell")), file
