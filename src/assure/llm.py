"""Talking to a model: send a conversation, get one reply back.

A model has no memory and can't run anything. Every request carries the whole conversation so far
and the list of tools, and the reply is either text for the customer or a request to call tools.
Running those tools is the agent's job, not this module's.

The conversation is a list of messages, oldest first. Each has a role:

- ``system``: the agent's standing instructions.
- ``user``: what the customer said.
- ``assistant``: what the model replied, including any tool calls it asked for.
- ``tool``: the result of a tool call.

Everything that knows Ollama's format is in this file, so another provider could be added beside
it without changing the agent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx2
from mcp.types import Tool

OLLAMA_URL = "http://localhost:11434"
TIMEOUT_SECONDS = 120

# Settings that make runs repeatable and comparable.
OPTIONS = {
    "temperature": 0,  # always pick the most likely next word, instead of choosing at random
    "seed": 7,  # fixes any randomness that is left
    "num_ctx": 16384,  # room for the conversation and tools; Ollama drops old text beyond this
}


@dataclass
class ToolCall:
    """The model asking for one tool to be called."""

    name: str
    arguments: dict


@dataclass
class ModelReply:
    """One reply from the model, with what it cost.

    A reply can hold text, tool calls, or both. It can also hold neither: small models sometimes
    stop without saying anything. That is the model's failure, so it is reported as it is.
    """

    text: str
    tool_calls: list[ToolCall]
    prompt_tokens: int  # size of what the model read
    reply_tokens: int  # size of what the model wrote
    seconds: float


class ModelError(Exception):
    """No reply came back: Ollama is down, too slow, or doesn't have the model.

    This is a fault in the setup, not in the agent, so an evaluation must not count it as a wrong
    answer.
    """


class OllamaModel:
    """A model running on this computer through Ollama.

    Example:
        >>> model = OllamaModel("qwen3.5:9b")
        >>> # reply = await model.chat([{"role": "user", "content": "Hello"}], tools=[])
    """

    def __init__(self, name: str, url: str = OLLAMA_URL) -> None:
        self.name = name
        self.url = url

    async def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        """Send the whole conversation and the available tools, and return the model's reply."""
        request = {
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "options": OPTIONS,
            "think": False,  # no hidden reasoning step: faster, and the same for every model
            "stream": False,  # wait for the whole reply instead of receiving it word by word
        }

        started = time.perf_counter()
        try:
            async with httpx2.AsyncClient(timeout=TIMEOUT_SECONDS) as http:
                response = await http.post(f"{self.url}/api/chat", json=request)
        except httpx2.TransportError as error:
            problem = type(error).__name__
            raise ModelError(f"No reply from Ollama at {self.url} ({problem}).") from error
        seconds = time.perf_counter() - started

        if response.status_code != 200:
            raise ModelError(f"Ollama answered {response.status_code}: {response.text}")

        return read_reply(response.json(), seconds)


# UTILITY: turn Ollama's JSON answer into a ModelReply.
def read_reply(answer: dict, seconds: float) -> ModelReply:
    """Pick out the text, the tool calls and the token counts.

    Example:
        >>> answer = {"message": {"content": "Hi!"}, "prompt_eval_count": 9, "eval_count": 2}
        >>> read_reply(answer, seconds=0.5).text
        'Hi!'
    """
    message = answer["message"]
    tool_calls = []
    for call in message.get("tool_calls", []):
        function = call["function"]
        tool_calls.append(ToolCall(name=function["name"], arguments=function["arguments"]))
    return ModelReply(
        text=message["content"],
        tool_calls=tool_calls,
        prompt_tokens=answer["prompt_eval_count"],
        reply_tokens=answer["eval_count"],
        seconds=seconds,
    )


# UTILITY: describe MCP tools in the format Ollama expects. Same facts, different layout.
def tools_for_ollama(tools: list[Tool]) -> list[dict]:
    """Convert the tools an MCP server offers into Ollama's ``tools`` list."""
    converted = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
        )
    return converted
