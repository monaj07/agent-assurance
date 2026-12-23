"""The agent: a model in a loop with tools.

For each customer message, the agent repeats three steps until the model answers in text:

1. Send the conversation to the model.
2. If the model asks for tools, call them through MCP.
3. Add the results to the conversation, and go back to step 1.

The agent also keeps a record of everything it did, because an evaluation needs to see how an
answer was reached, not just the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mcp import Client

from assure.llm import (
    REPEATABLE,
    ModelReply,
    OllamaModel,
    Sampling,
    ScriptedModel,
    ToolCall,
    assistant_message,
    tool_message,
    tools_for_ollama,
)

# The most tool calls allowed for one customer message. This also stops a model that never
# finishes, because every trip round the loop uses at least one call.
MAX_TOOL_CALLS = 12


@dataclass
class ToolUse:
    """One tool call that was made, and what came back."""

    name: str
    arguments: dict
    result: str
    is_error: bool  # the tool refused or failed; the model sees the reason and can react


@dataclass
class Turn:
    """Everything that happened between a customer's message and the agent's answer."""

    reply: str = ""
    tool_uses: list[ToolUse] = field(default_factory=list)
    model_replies: list[ModelReply] = field(default_factory=list)
    hit_limit: bool = False  # stopped at MAX_TOOL_CALLS, so there is no reply


class Agent:
    """One conversation between a customer and a model that can use tools.

    Example:
        >>> # async with Client(build_server(db_path, "C001")) as client:
        >>> #     agent = Agent(OllamaModel("qwen3.5:9b"), client, SYSTEM_PROMPT)
        >>> #     turn = await agent.respond("Do you have olive oil?")
        >>> #     print(turn.reply)
    """

    def __init__(
        self,
        model: OllamaModel | ScriptedModel,
        client: Client,
        system_prompt: str,
        sampling: Sampling = REPEATABLE,
    ) -> None:
        self.model = model
        self.client = client
        self.sampling = sampling
        # The whole conversation so far. The model has no memory, so it is sent every time.
        self.messages = [{"role": "system", "content": system_prompt}]

    async def respond(self, customer_message: str) -> Turn:
        """Answer one customer message, using tools as the model asks for them.

        A ModelError is not caught here: it means the setup failed, not the agent.
        """
        tools = tools_for_ollama((await self.client.list_tools()).tools)
        self.messages.append({"role": "user", "content": customer_message})
        turn = Turn()

        while True:
            reply = await self.model.chat(self.messages, tools, self.sampling)
            turn.model_replies.append(reply)

            # Checked before calling anything, so a reply that would go over the limit runs none
            # of its calls, instead of being half done.
            if len(turn.tool_uses) + len(reply.tool_calls) > MAX_TOOL_CALLS:
                turn.hit_limit = True
                return turn

            self.messages.append(assistant_message(reply))
            if not reply.tool_calls:
                turn.reply = reply.text
                return turn

            for call in reply.tool_calls:
                tool_use = await self._use_tool(call)
                turn.tool_uses.append(tool_use)
                self.messages.append(tool_message(tool_use.name, tool_use.result))

    # UTILITY: call one tool through MCP and record what came back.
    async def _use_tool(self, call: ToolCall) -> ToolUse:
        result = await self.client.call_tool(call.name, call.arguments)
        text = ""
        for block in result.content:  # MCP can also return images; this agent reads only text
            if block.type == "text":
                text += block.text
        return ToolUse(call.name, call.arguments, text, bool(result.is_error))
