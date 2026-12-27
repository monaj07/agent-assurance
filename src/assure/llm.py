"""Talking to a model: send a conversation, get one reply back.

A model has no memory and can't run anything. Every request carries the whole conversation so far
and the list of tools, and the reply is either text for the customer or a request to call tools.
Running those tools is the agent's job, not this module's.

The conversation is a list of messages, oldest first. Each has a role:

- ``system``: the agent's standing instructions.
- ``user``: what the customer said.
- ``assistant``: what the model replied, including any tool calls it asked for.
- ``tool``: the result of a tool call.

Everything that knows Ollama's format is in this file. Using another provider would mean changes
here, not in the agent's loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx2
from mcp.types import Tool

OLLAMA_URL = "http://localhost:11434"
TIMEOUT_SECONDS = 120

# Settings that are the same for every request. Changing one makes Ollama load the model again.
OPTIONS = {
    "num_ctx": 16384,  # room for the conversation and tools; Ollama drops old text beyond this
}


@dataclass(frozen=True)
class Sampling:
    """How the model picks each next word.

    A model gives every possible next word a probability. At temperature 0 it takes the most likely
    one every time. Above 0 it draws one at random, and a higher temperature gives unlikely words
    more of a chance. The seed fixes the draw: the same seed gives the same reply again, and a
    different seed can give a different reply.

    The same reply again is only expected from the same setup: one computer, one model file, one
    Ollama version and one request at a time. Anything else can shift the probabilities slightly,
    and that is enough to change a word when two are almost tied.
    """

    temperature: float
    seed: int


# Used unless something else is asked for: no random draws, so a run can be repeated.
REPEATABLE = Sampling(temperature=0, seed=7)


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

    provider = "ollama"  # who runs the model, for telemetry

    def __init__(self, name: str, url: str = OLLAMA_URL) -> None:
        self.name = name
        self.url = url

    async def chat(
        self, messages: list[dict], tools: list[dict], sampling: Sampling = REPEATABLE
    ) -> ModelReply:
        """Send the whole conversation and the available tools, and return the model's reply."""
        request = {
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "options": OPTIONS | {"temperature": sampling.temperature, "seed": sampling.seed},
            "think": False,  # no hidden reasoning step: faster, and the same for every model
            "stream": False,  # wait for the whole reply instead of receiving it word by word
        }

        started = time.perf_counter()
        answer = await self._ask_ollama("POST", "/api/chat", request)
        seconds = time.perf_counter() - started
        return read_reply(answer, seconds)

    async def get_ready(self) -> dict:
        """Load the model into memory, and return the facts that identify it.

        Loading takes a few seconds. Doing it first means the first case isn't timed as slower
        than the rest, and a missing model is noticed before any case runs.
        """
        load = {"model": self.name, "options": OPTIONS, "stream": False}
        await self._ask_ollama("POST", "/api/generate", load)

        # A name such as "qwen3.5:9b" can be updated to a different model. The digest can't: it is
        # a fingerprint of the exact model file.
        digest = "unknown"
        for model in (await self._ask_ollama("GET", "/api/tags"))["models"]:
            if model["name"] in (self.name, f"{self.name}:latest"):
                digest = model["digest"]

        version = await self._ask_ollama("GET", "/api/version")
        return {
            "name": self.name,
            "digest": digest,
            "options": OPTIONS,
            "think": False,
            "ollama_version": version["version"],
        }

    # UTILITY: send one request to Ollama, and turn every kind of failure into a ModelError.
    async def _ask_ollama(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            async with httpx2.AsyncClient(timeout=TIMEOUT_SECONDS) as http:
                response = await http.request(method, f"{self.url}{path}", json=body)
        except httpx2.TransportError as error:
            problem = type(error).__name__
            raise ModelError(f"No reply from Ollama at {self.url} ({problem}).") from error
        if response.status_code != 200:
            raise ModelError(f"Ollama answered {response.status_code}: {response.text}")
        return response.json()


# UTILITY: a pretend model for tests. It gives prepared replies in order, so the agent can be tested
# quickly, without Ollama, and against behaviour a real model shows only sometimes.
class ScriptedModel:
    """Gives prepared replies, and remembers each conversation and sampling it was sent.

    Example:
        >>> import asyncio
        >>> model = ScriptedModel([scripted_reply("Hello!")])
        >>> asyncio.run(model.chat([], tools=[])).text
        'Hello!'
    """

    provider = "scripted"
    name = "scripted"

    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.conversations_seen: list[list[dict]] = []
        self.samplings_seen: list[Sampling] = []

    async def chat(
        self, messages: list[dict], tools: list[dict], sampling: Sampling = REPEATABLE
    ) -> ModelReply:
        self.conversations_seen.append(list(messages))
        self.samplings_seen.append(sampling)
        return self.replies.pop(0)

    async def get_ready(self) -> dict:
        return {"name": self.name}


# UTILITY: write a prepared reply for ScriptedModel without filling in the costs.
def scripted_reply(text: str = "", tool_calls: list[ToolCall] | None = None) -> ModelReply:
    """Build a ModelReply that cost nothing."""
    return ModelReply(text, tool_calls or [], prompt_tokens=0, reply_tokens=0, seconds=0.0)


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


# UTILITY: write a model's reply as a message, so the next request can include it.
def assistant_message(reply: ModelReply) -> dict:
    """The model's own words and tool calls, as part of the conversation."""
    tool_calls = []
    for call in reply.tool_calls:
        tool_calls.append({"function": {"name": call.name, "arguments": call.arguments}})
    return {"role": "assistant", "content": reply.text, "tool_calls": tool_calls}


# UTILITY: write a tool's result as a message, so the model can read it.
def tool_message(tool_name: str, result: str) -> dict:
    """The result of one tool call, as part of the conversation."""
    return {"role": "tool", "tool_name": tool_name, "content": result}
