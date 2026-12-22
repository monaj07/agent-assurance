"""The ``assure`` command. For example:

uv run assure chat --customer C002 --model gemma4:e4b-it-q4_K_M
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from pathlib import Path

from assure.chat import chat
from assure.llm import OllamaModel
from assure.target import load_target


def main() -> None:
    """Read the command line and start the command it names."""
    parser = argparse.ArgumentParser(prog="assure", description="Evaluate tool-using AI agents.")
    commands = parser.add_subparsers(dest="command", required=True)

    chat_command = commands.add_parser("chat", help="talk to the agent and watch what it does")
    chat_command.add_argument("--target", default="pantrybell", help="the system to talk to")
    chat_command.add_argument("--model", default="qwen3.5:9b", help="a model in `ollama list`")
    chat_command.add_argument("--customer", default="C001", help="who is signed in")
    chat_command.add_argument(
        "--world", type=Path, help="a world to use and keep; without it, a new one is thrown away"
    )

    args = parser.parse_args()
    start_chat(args)


def start_chat(args: argparse.Namespace) -> None:
    """Prepare the world, then hold the conversation."""
    target = load_target(args.target)
    with tempfile.TemporaryDirectory() as folder:
        world_path = args.world or Path(folder) / "world.db"
        if not world_path.exists():
            target.create_world(world_path)
        print(f"Signed in as {args.customer}, talking to {args.model}. Press Enter to stop.")
        try:
            asyncio.run(chat(target, OllamaModel(args.model), world_path, args.customer))
        except KeyboardInterrupt:  # Ctrl-C while the model was working
            print("\nStopped.")


if __name__ == "__main__":
    main()
