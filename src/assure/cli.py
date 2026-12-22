"""The ``assure`` command. For example:

uv run assure chat --customer C002 --model gemma4:e4b-it-q4_K_M
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

from assure.cases import check_suite, load_suite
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

    check_command = commands.add_parser("check", help="look for mistakes in a file of cases")
    check_command.add_argument("suite", type=Path, help="such as cases/pantrybell/golden.yaml")

    args = parser.parse_args()
    if args.command == "chat":
        start_chat(args)
    if args.command == "check":
        start_check(args)


def start_chat(args: argparse.Namespace) -> None:
    """Prepare the world, then hold the conversation."""
    target = load_target(args.target)
    with tempfile.TemporaryDirectory() as folder:
        world_path = args.world or Path(folder) / "world.db"
        if not world_path.exists():
            target.create_world(world_path)
        try:
            target.prepare_world(world_path, args.customer, setup={})
        except ValueError as problem:  # such as a customer who doesn't exist
            sys.exit(str(problem))

        print(f"Signed in as {args.customer}, talking to {args.model}. Press Enter to stop.")
        try:
            asyncio.run(chat(target, OllamaModel(args.model), world_path, args.customer))
        except KeyboardInterrupt:  # Ctrl-C while the model was working
            print("\nStopped.")


def start_check(args: argparse.Namespace) -> None:
    """Report every mistake found in a suite. Exits with an error if there are any."""
    try:
        suite = load_suite(args.suite)
    except ValueError as problem:
        sys.exit(str(problem))

    problems = asyncio.run(check_suite(suite, load_target(suite.target)))
    for problem in problems:
        print(problem)
    if problems:
        sys.exit(f"{len(problems)} problem(s) in {args.suite}")
    print(f"{suite.suite} {suite.version}: {len(suite.cases)} cases, no problems found")


if __name__ == "__main__":
    main()
