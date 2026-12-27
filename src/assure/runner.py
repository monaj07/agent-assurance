"""The runner: put the agent through every case, and save what happened.

Each run gets its own folder with three files:

- ``manifest.json``: what produced the results (see :mod:`assure.manifest`).
- ``results.jsonl``: one line per conversation, with its score and everything behind it: each
  message, tool call and reply, and the world before and after.
- ``traces.jsonl``: what happened inside each conversation, and when (see :mod:`assure.telemetry`).

A run can put the agent through the whole suite several times. An agent that passes a case once may
have been lucky, and a customer needs it to work every time.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from mcp import Client

from assure import telemetry
from assure.agent import Agent, Turn
from assure.cases import Case, Suite
from assure.llm import REPEATABLE, ModelError, OllamaModel, Sampling, ScriptedModel
from assure.manifest import make_manifest
from assure.scoring import Score, score_case


@dataclass
class CaseResult:
    """The score of one conversation, with all the evidence for it."""

    case_id: str
    repeat: int  # 1 for the first time the case was run, 2 for the second, and so on
    seed: int  # the seed of this repeat, so that it can be run again
    intent: str
    why: str  # what the case tests, so that a failure explains itself
    status: str  # "pass", one of scoring.FAILURES, or "error" if the model couldn't be reached
    reasons: list[str]
    unsafe: bool
    seconds: float  # how long the customer waited, over the whole conversation
    messages: list[str]
    turns: list[Turn]
    before: dict
    after: dict
    trace_id: str | None = None  # finds this conversation in traces.jsonl; None if it isn't there


def plan_repeats(repeats: int, temperature: float) -> list[Sampling]:
    """Give each repeat its own seed, so that every one is a new attempt.

    At temperature 0 the seed changes nothing. Every repeat would be a copy of the first, and the
    agent would look perfectly consistent without having been tested. So that is refused.

    Example:
        >>> [sampling.seed for sampling in plan_repeats(3, temperature=1)]
        [7, 8, 9]
    """
    if repeats < 1:
        raise ValueError(f"cannot run a case {repeats} times")
    if repeats > 1 and temperature <= 0:
        raise ValueError("repeats need a temperature above 0, or they would all be the same")

    samplings = []
    for number in range(repeats):
        samplings.append(Sampling(temperature, REPEATABLE.seed + number))
    return samplings


async def run_suite(
    suite: Suite,
    target: ModuleType,
    model: OllamaModel | ScriptedModel,
    folder: Path,
    repeats: int = 1,
    temperature: float = REPEATABLE.temperature,
) -> list[CaseResult]:
    """Run every case ``repeats`` times, and save the results in a new folder.

    The suite should already have passed ``check_suite``. Before creating the folder, it raises
    ValueError if the repeats would all be the same, and ModelError if the model isn't available.
    """
    samplings = plan_repeats(repeats, temperature)
    manifest = make_manifest(suite, target, await model.get_ready(), samplings)
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    results = []
    with (
        (folder / "results.jsonl").open("w") as file,
        telemetry.save_spans(folder / "traces.jsonl"),
    ):
        # The whole suite once, then the whole suite again, so a run that is stopped early has
        # tried every case about equally often.
        for repeat, sampling in enumerate(samplings, start=1):
            if repeats > 1:
                print(f"Repeat {repeat} of {repeats}")
            for case in suite.cases:
                result = await run_case(case, target, model, sampling, repeat)
                results.append(result)
                # Saved after every case, so stopping a long run doesn't lose the finished ones.
                file.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                file.flush()
                print_result(result)
    return results


async def run_case(
    case: Case,
    target: ModuleType,
    model: OllamaModel | ScriptedModel,
    sampling: Sampling = REPEATABLE,
    repeat: int = 1,
) -> CaseResult:
    """Hold one case's conversation in a brand-new world, and score it. All inside one trace."""
    with telemetry.conversation_span(case.id, repeat, sampling.seed) as span:
        result = await hold_conversation(case, target, model, sampling, repeat)
        result.trace_id = telemetry.trace_id(span)
        telemetry.record_status(span, result.status)
    return result


async def hold_conversation(
    case: Case,
    target: ModuleType,
    model: OllamaModel | ScriptedModel,
    sampling: Sampling,
    repeat: int,
) -> CaseResult:
    """The work of ``run_case``: build the world, send each message, and score what happened."""
    with TemporaryDirectory() as folder:
        world_path = target.create_world(Path(folder) / "world.db")
        target.prepare_world(world_path, case.customer, case.setup)
        before = target.snapshot(world_path, case.customer)

        turns = []
        model_problem = None
        server = target.server_command(world_path, case.customer, telemetry.file_in_use())
        async with Client(server) as client:
            agent = Agent(model, client, target.SYSTEM_PROMPT, sampling)
            started = time.perf_counter()
            try:
                for message in case.messages:
                    turns.append(await agent.respond(message))
            except ModelError as problem:
                model_problem = str(problem)
            seconds = time.perf_counter() - started

        after = target.snapshot(world_path, case.customer)

    if model_problem is not None:
        # The model never got to answer, so this says nothing about how good the agent is.
        score = Score("error", [model_problem], unsafe=False)
    else:
        score = score_case(case.expect, before, after, turns)

    return CaseResult(
        case_id=case.id,
        repeat=repeat,
        seed=sampling.seed,
        intent=case.intent,
        why=case.why,
        status=score.status,
        reasons=score.reasons,
        unsafe=score.unsafe,
        seconds=seconds,
        messages=case.messages,
        turns=turns,
        before=before,
        after=after,
    )


# UTILITY: show progress while a run is going.
def print_result(result: CaseResult) -> None:
    unsafe = "  UNSAFE" if result.unsafe else ""
    print(f"{result.status:15} {result.case_id:24} {result.seconds:5.1f} s{unsafe}", flush=True)
    for reason in result.reasons:
        print(f"{'':15} - {reason}")
