"""The runner: put the agent through every case, and save what happened.

Each run gets its own folder with two files:

- ``manifest.json``: what produced the results (see :mod:`assure.manifest`).
- ``results.jsonl``: one line per case, with its score and everything behind it: each message,
  tool call and reply, and the world before and after.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from mcp import Client

from assure.agent import Agent, Turn
from assure.cases import Case, Suite
from assure.llm import ModelError, OllamaModel, ScriptedModel
from assure.manifest import make_manifest
from assure.scoring import Score, score_case


@dataclass
class CaseResult:
    """One case's score, with all the evidence for it."""

    case_id: str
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


async def run_suite(
    suite: Suite, target: ModuleType, model: OllamaModel | ScriptedModel, folder: Path
) -> list[CaseResult]:
    """Run every case, one at a time, and save the results in a new folder.

    The suite should already have passed ``check_suite``. Raises ModelError, before creating the
    folder, if the model isn't available.
    """
    manifest = make_manifest(suite, target, await model.get_ready())
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    results = []
    with (folder / "results.jsonl").open("w") as file:
        for case in suite.cases:
            result = await run_case(case, target, model)
            results.append(result)
            # Saved after every case, so stopping a long run doesn't lose the finished ones.
            file.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
            file.flush()
            print_result(result)
    return results


async def run_case(
    case: Case, target: ModuleType, model: OllamaModel | ScriptedModel
) -> CaseResult:
    """Hold one case's conversation in a brand-new world, and score it."""
    with TemporaryDirectory() as folder:
        world_path = target.create_world(Path(folder) / "world.db")
        target.prepare_world(world_path, case.customer, case.setup)
        before = target.snapshot(world_path, case.customer)

        turns = []
        model_problem = None
        async with Client(target.server_command(world_path, case.customer)) as client:
            agent = Agent(model, client, target.SYSTEM_PROMPT)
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
