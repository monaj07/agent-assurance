"""Talk to the agent in the terminal, and watch what it really does.

After each reply it shows the tools the agent used and any change to the world. The change is read
from the database, not taken from the agent's words, so the two can be compared.
"""

from __future__ import annotations

import signal
from pathlib import Path
from types import ModuleType

from mcp import Client

from assure import telemetry
from assure.agent import MAX_TOOL_CALLS, Agent, Turn
from assure.llm import ModelError, OllamaModel, ScriptedModel


async def chat(
    target: ModuleType, model: OllamaModel | ScriptedModel, world_path: Path, customer_id: str
) -> None:
    """Hold one conversation, until the customer types nothing or the model can't be reached.

    The whole chat is one trace.
    """
    server = target.server_command(world_path, customer_id, telemetry.file_in_use())
    with telemetry.chat_span():
        async with Client(server) as client:
            agent = Agent(model, client, target.SYSTEM_PROMPT)
            while True:
                message = read_message()
                if message == "":
                    return

                before = target.snapshot(world_path, customer_id)
                try:
                    turn = await agent.respond(message)
                except ModelError as error:
                    print(f"\n{error}")
                    return
                after = target.snapshot(world_path, customer_id)
                print_turn(turn)
                print_changes(before, after)


# UTILITY: ask for the next message. Enter on an empty line, Ctrl-D and Ctrl-C all mean "stop".
def read_message() -> str:
    # Async programs hold Ctrl-C back until input() returns. This makes it act at once.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


# UTILITY: show the tools the agent used, then its reply.
def print_turn(turn: Turn) -> None:
    for tool_use in turn.tool_uses:
        print(f"  tool: {tool_use.name} {tool_use.arguments}")
        if tool_use.is_error:
            print(f"        refused: {tool_use.result}")

    if turn.hit_limit:
        print(f"Agent: (stopped after reaching the limit of {MAX_TOOL_CALLS} tool calls)")
    elif turn.reply == "":
        print("Agent: (empty reply)")
    else:
        print(f"Agent: {turn.reply}")

    seconds = sum(reply.seconds for reply in turn.model_replies)
    print(f"  ({len(turn.model_replies)} requests to the model, {seconds:.1f} s)")


# UTILITY: show which parts of the world are different after a turn.
def print_changes(before: dict, after: dict) -> None:
    for part in after:
        if after[part] != before[part]:
            print(f"  changed: {part} was {before[part]}, now {after[part]}")
