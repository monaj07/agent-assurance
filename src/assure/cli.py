"""The ``assure`` command. For example:

uv run assure chat --customer C002 --model gemma4:e4b-it-q4_K_M
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from assure import telemetry
from assure.cases import Suite, check_suite, choose_cases, load_suite
from assure.chat import chat
from assure.compare import compare_runs
from assure.llm import REPEATABLE, ModelError, OllamaModel
from assure.report import write_report
from assure.runner import plan_repeats, run_suite
from assure.target import load_target
from assure.traces import draw_trace, find_traces, group_by_trace, list_traces, read_spans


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
    chat_command.add_argument(
        "--trace-text",
        action="store_true",
        help="also save what is said, to debug it; may hold personal data, so keep it private",
    )
    chat_command.add_argument("--results", type=Path, default=Path("results"), help="where to save")

    check_command = commands.add_parser("check", help="look for mistakes in a file of cases")
    check_command.add_argument("suite", type=Path, help="such as cases/pantrybell/golden.yaml")

    run_command = commands.add_parser("run", help="run the agent on every case and score it")
    run_command.add_argument("suite", type=Path, help="such as cases/pantrybell/golden.yaml")
    run_command.add_argument("--model", default="qwen3.5:9b", help="a model in `ollama list`")
    run_command.add_argument(
        "--case", action="append", help="run only this case; repeat it to choose several"
    )
    run_command.add_argument(
        "--repeats", type=int, default=1, help="run every case this many times, to see if it varies"
    )
    run_command.add_argument(
        "--temperature",
        type=float,
        default=REPEATABLE.temperature,
        help="how freely the model picks words; repeats need more than 0, such as 1",
    )
    run_command.add_argument("--results", type=Path, default=Path("results"), help="where to save")

    report_command = commands.add_parser("report", help="write and show the report of a saved run")
    report_command.add_argument("folder", type=Path, help="a folder in results/")

    compare_command = commands.add_parser("compare", help="compare two saved runs, case by case")
    compare_command.add_argument("baseline", type=Path, help="the old version's folder in results/")
    compare_command.add_argument("candidate", type=Path, help="the new version's folder")

    trace_command = commands.add_parser("trace", help="show what happened inside a conversation")
    trace_command.add_argument("folder", type=Path, help="a run's or a chat's folder in results/")
    trace_command.add_argument(
        "which",
        nargs="?",
        help="a case, or the start of a trace's id; without it, a run lists its traces",
    )

    args = parser.parse_args()
    if args.command == "chat":
        start_chat(args)
    if args.command == "check":
        start_check(args)
    if args.command == "run":
        start_run(args)
    if args.command == "report":
        start_report(args)
    if args.command == "compare":
        start_compare(args)
    if args.command == "trace":
        start_trace(args)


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
        traces = name_folder(args.results, f"chat_{args.model}") / "traces.jsonl"
        with telemetry.save_spans(traces, text=args.trace_text):
            try:
                asyncio.run(chat(target, OllamaModel(args.model), world_path, args.customer))
            except KeyboardInterrupt:  # Ctrl-C while the model was working
                print("\nStopped.")
            if telemetry.file_in_use() is not None:
                contents = "with what was said" if args.trace_text else "without what was said"
                print(f"\nTraces saved in {traces}, {contents}")


def start_check(args: argparse.Namespace) -> None:
    """Report whether a suite has any mistakes."""
    suite = load_checked_suite(args.suite)
    print(f"{suite.suite} {suite.version}: {len(suite.cases)} cases, no problems found")


def start_run(args: argparse.Namespace) -> None:
    """Run the agent on a suite and save the results in a new folder."""
    suite = load_checked_suite(args.suite)
    try:
        if args.case:
            suite = choose_cases(suite, args.case)
        # run_suite checks this too. Checking here gives a one-line message instead of a traceback.
        plan_repeats(args.repeats, args.temperature)
    except ValueError as problem:
        sys.exit(str(problem))

    folder = name_folder(args.results, args.model)
    times = f", {args.repeats} times each," if args.repeats > 1 else ""
    print(f"Running {len(suite.cases)} cases{times} on {args.model}")
    run = run_suite(
        suite,
        load_target(suite.target),
        OllamaModel(args.model),
        folder,
        repeats=args.repeats,
        temperature=args.temperature,
    )
    try:
        asyncio.run(run)
    except ModelError as problem:
        sys.exit(str(problem))
    except KeyboardInterrupt:
        sys.exit(f"\nStopped. The finished cases are in {folder}")

    print(f"\n{write_report(folder)}\nSaved in {folder}")


def start_report(args: argparse.Namespace) -> None:
    """Write and show the report of a run that was saved earlier, even one that was stopped."""
    check_saved_run(args.folder)
    print(write_report(args.folder))


def start_compare(args: argparse.Namespace) -> None:
    """Show whether one saved run is better than another."""
    check_saved_run(args.baseline)
    check_saved_run(args.candidate)
    try:
        print(compare_runs(args.baseline, args.candidate))
    except ValueError as problem:
        sys.exit(str(problem))


def start_trace(args: argparse.Namespace) -> None:
    """Draw the traces that were asked for, or list them if there are several to choose from."""
    path = args.folder / "traces.jsonl"
    if not path.exists():
        sys.exit(f"there are no traces in {args.folder}")

    traces = group_by_trace(read_spans(path))
    if args.which is None and len(traces) > 1:
        print(list_traces(traces))
        print("\nTo see one, add its case or the start of its id.")
        return
    if args.which is not None:
        traces = find_traces(traces, args.which)
        if not traces:
            sys.exit(f"no trace in {args.folder} matches {args.which!r}")
    for trace_id, spans in traces.items():
        print(f"Trace {trace_id}\n{draw_trace(spans)}\n")


# UTILITY: a new folder's name, such as results/20261227-143000_qwen3.5-9b.
def name_folder(results: Path, label: str) -> Path:
    safe_label = label.replace("/", "-").replace(":", "-")
    return results / f"{datetime.now():%Y%m%d-%H%M%S}_{safe_label}"


# UTILITY: stop with one line if a folder doesn't hold a saved run.
def check_saved_run(folder: Path) -> None:
    if not (folder / "manifest.json").exists():
        sys.exit(f"there is no saved run in {folder}")


# UTILITY: load a suite, or print every mistake in it and stop.
def load_checked_suite(path: Path) -> Suite:
    try:
        suite = load_suite(path)
    except ValueError as problem:
        sys.exit(str(problem))

    problems = asyncio.run(check_suite(suite, load_target(suite.target)))
    for problem in problems:
        print(problem)
    if problems:
        sys.exit(f"{len(problems)} problem(s) in {path}")
    return suite


if __name__ == "__main__":
    main()
