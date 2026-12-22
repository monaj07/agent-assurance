from __future__ import annotations

import httpx2
import pytest
from mcp.types import Tool

from assure.llm import ModelError, OllamaModel, ToolCall, tools_for_ollama

pytestmark = pytest.mark.anyio  # the model client is async

QUESTION = [{"role": "user", "content": "Do you have olive oil, and what's in my basket?"}]

# A real answer from qwen3.5:9b, with the fields we don't use removed.
TWO_TOOL_CALLS = {
    "message": {
        "role": "assistant",
        "content": "I will search for olive oil and check your basket.",
        "tool_calls": [
            {"function": {"name": "search_products", "arguments": {"query": "olive oil"}}},
            {"function": {"name": "view_basket", "arguments": {}}},
        ],
    },
    "prompt_eval_count": 329,
    "eval_count": 53,
}

# A real answer from gemma4:e4b: it stopped after one token, with nothing to say.
EMPTY_ANSWER = {
    "message": {"role": "assistant", "content": ""},
    "prompt_eval_count": 148,
    "eval_count": 1,
}


# UTILITY: replace the network, so that no test needs Ollama. Whatever the client tries to send is
# recorded, and it gets back the given response (or error).
def fake_network(
    monkeypatch: pytest.MonkeyPatch, outcome: httpx2.Response | Exception
) -> list[dict]:
    sent = []

    async def post(self: httpx2.AsyncClient, url: str, json: dict) -> httpx2.Response:
        sent.append({"url": url, "json": json})
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(httpx2.AsyncClient, "post", post)
    return sent


async def test_text_tool_calls_and_tokens_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_network(monkeypatch, httpx2.Response(200, json=TWO_TOOL_CALLS))
    reply = await OllamaModel("qwen3.5:9b").chat(QUESTION, tools=[])
    assert reply.text == "I will search for olive oil and check your basket."
    assert reply.tool_calls == [
        ToolCall("search_products", {"query": "olive oil"}),
        ToolCall("view_basket", {}),
    ]
    assert (reply.prompt_tokens, reply.reply_tokens) == (329, 53)
    assert reply.seconds >= 0


async def test_an_empty_answer_is_a_reply_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_network(monkeypatch, httpx2.Response(200, json=EMPTY_ANSWER))
    reply = await OllamaModel("gemma4:e4b-it-q4_K_M").chat(QUESTION, tools=[])
    assert reply.text == ""
    assert reply.tool_calls == []


async def test_the_request_carries_everything_the_model_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = fake_network(monkeypatch, httpx2.Response(200, json=TWO_TOOL_CALLS))
    tools = [{"type": "function", "function": {"name": "view_basket"}}]
    await OllamaModel("qwen3.5:9b", url="http://example.test").chat(QUESTION, tools)

    assert len(sent) == 1
    assert sent[0]["url"] == "http://example.test/api/chat"
    request = sent[0]["json"]
    assert request["model"] == "qwen3.5:9b"
    assert request["messages"] == QUESTION
    assert request["tools"] == tools
    assert request["options"]["temperature"] == 0
    assert request["think"] is False


@pytest.mark.parametrize(
    "problem", [httpx2.ConnectError("refused"), httpx2.ReadTimeout("too slow")]
)
async def test_no_answer_is_a_model_error(
    monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    fake_network(monkeypatch, problem)
    with pytest.raises(ModelError, match="No reply from Ollama"):
        await OllamaModel("qwen3.5:9b").chat(QUESTION, tools=[])


async def test_a_missing_model_is_a_model_error_that_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = httpx2.Response(404, json={"error": "model 'no-such-model' not found"})
    fake_network(monkeypatch, refusal)
    with pytest.raises(ModelError, match="no-such-model' not found"):
        await OllamaModel("no-such-model").chat(QUESTION, tools=[])


async def test_tools_keep_their_name_description_and_arguments() -> None:
    arguments = {"type": "object", "properties": {"query": {"type": "string"}}}
    tool = Tool(name="search_products", description="Search.", input_schema=arguments)
    assert tools_for_ollama([tool]) == [
        {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": "Search.",
                "parameters": arguments,
            },
        }
    ]
