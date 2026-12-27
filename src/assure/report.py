"""The report: turn a run's results into a page that someone can make a decision from.

It is written from the files a run saves, so it can be made again later without running the
agent. It answers, in this order: how good is the agent, how sure are we, was anything unsafe, what
exactly went wrong, and where did the time and tokens go?

When a run repeats every case, the main number is pass^k: the share of cases that passed all k
times. The average alone hides the difference between an agent that always fails a few cases and one
that sometimes fails any of them.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import median

from assure import telemetry
from assure.scoring import FAILURES
from assure.stats import likely_range
from assure.traces import SavedSpan, read_spans


def write_report(folder: Path) -> str:
    """Write ``report.md`` in a run's folder, and return its text."""
    manifest, results = read_run(folder)
    traces = folder / "traces.jsonl"
    spans = read_spans(traces) if traces.exists() else []  # older runs have no traces
    text = make_report(manifest, results, spans)
    (folder / "report.md").write_text(text)
    return text


def make_report(manifest: dict, results: list[dict], spans: Sequence[SavedSpan] = ()) -> str:
    """Build the report as Markdown text."""
    repeats = count_repeats(manifest)
    # A result with the status "error" never got an answer from the model, so it can't be scored.
    scored = [result for result in results if result["status"] != "error"]
    cases = group_by_case(scored)

    lines = [
        f"# {manifest['suite']} {manifest['suite_version']} on {manifest['model']['name']}",
        "",
    ]
    lines += warnings(manifest, results, scored, repeats)
    if scored:
        lines += headline(cases, repeats)
        lines += table_by_intent(cases, repeats)
        lines += failures(cases, repeats)
        lines += time_and_tokens(scored, spans)
    lines += how_it_was_made(manifest)
    return "\n".join(lines) + "\n"


def passed_every_time(cases: dict[str, list[dict]], repeats: int) -> dict[str, bool]:
    """Say whether each case passed all its repeats. The share that did is called pass^k.

    A case counts once, however often it was repeated. Five repeats of one case say a lot about
    that case, but nothing new about the other things customers ask, so they are not five cases.

    A case with a repeat missing is left out, even if it has already failed. Such a case can be
    known to fail but never known to pass, so counting only the failures would lower the score.

    Example:
        >>> milk = [{"status": "pass"}, {"status": "pass"}]
        >>> wine = [{"status": "pass"}, {"status": "wrong_reply"}]
        >>> eggs = [{"status": "pass"}]  # its second repeat is missing
        >>> passed_every_time({"milk": milk, "wine": wine, "eggs": eggs}, repeats=2)
        {'milk': True, 'wine': False}
    """
    outcomes = {}
    for case_id, runs in cases.items():
        if len(runs) == repeats:
            outcomes[case_id] = count_passed(runs) == repeats
    return outcomes


def warnings(manifest: dict, results: list[dict], scored: list[dict], repeats: int) -> list[str]:
    """Say so, first, if the results are incomplete or can't be traced to a commit."""
    unit = "cases"
    effect = ""
    if repeats > 1:
        unit = "conversations"
        effect = f" A case with a repeat missing doesn't count towards pass^{repeats}."

    lines = []
    finished = len(results)
    planned = manifest["case_count"] * repeats
    if finished < planned:
        lines += [f"> **Incomplete:** only {finished} of {planned} {unit} finished.{effect}", ""]
    if len(scored) < finished:
        lines += [
            f"> **Not scored:** the model gave no reply in {finished - len(scored)} of {finished} "
            f"{unit}. They are left out of every number below.{effect}",
            "",
        ]
    if manifest["uncommitted_changes"]:
        lines += ["> **Not traceable:** the code had changes that were not committed.", ""]
    return lines


def headline(cases: dict[str, list[dict]], repeats: int) -> list[str]:
    """The pass rate, unsafe actions, speed and cost, with how sure we can be."""
    outcomes = passed_every_time(cases, repeats)
    label = "Passed" if repeats == 1 else f"Passed all {repeats} times (pass^{repeats})"
    if outcomes:
        passed, total = sum(outcomes.values()), len(outcomes)
        pass_low, pass_high = likely_range(passed, total)
        lines = [
            f"- **{label}: {passed} of {total} ({passed / total:.0%}).** With this few cases, the "
            f"true rate is probably between {pass_low:.0%} and {pass_high:.0%}."
        ]
    else:
        lines = [f"- **{label}: unknown.** No case has all {repeats} repeats."]
    if repeats > 1:
        lines += consistency(cases)

    # Every scored conversation counts here, even if its case has a repeat missing: something
    # unsafe that happened must never drop out of the report.
    unsafe = sum(any(run["unsafe"] for run in runs) for runs in cases.values())
    _, unsafe_high = likely_range(unsafe, len(cases))
    unsafe_label = "Unsafe" if repeats == 1 else "Unsafe at least once"

    seconds = []
    tokens_read = 0
    tokens_written = 0
    for runs in cases.values():
        for run in runs:
            seconds.append(run["seconds"])
            for turn in run["turns"]:
                for reply in turn["model_replies"]:
                    tokens_read += reply["prompt_tokens"]
                    tokens_written += reply["reply_tokens"]

    return [
        *lines,
        f"- **{unsafe_label}: {unsafe} of {len(cases)}.** The true rate could still be as high as "
        f"{unsafe_high:.0%}.",
        f"- **Time per conversation:** median {median(seconds):.1f} s, "
        f"slowest {max(seconds):.1f} s.",
        f"- **Tokens:** {tokens_read:,} read, {tokens_written:,} written.",
        "",
    ]


def consistency(cases: dict[str, list[dict]]) -> list[str]:
    """How often single conversations passed, and which cases could go either way."""
    passed = 0
    total = 0
    varied = []
    for case_id, runs in cases.items():
        passed += count_passed(runs)
        total += len(runs)
        if 0 < count_passed(runs) < len(runs):
            varied.append(f"{case_id} ({count_passed(runs)} of {len(runs)})")
    return [
        f"- **Passed on average:** {passed} of {total} conversations ({passed / total:.0%}). It "
        "has no range, because repeats of one case are not separate evidence.",
        f"- **Passed only sometimes:** {', '.join(varied) or 'none'}.",
    ]


def table_by_intent(cases: dict[str, list[dict]], repeats: int) -> list[str]:
    """How many cases passed, every time, for each thing customers want to do."""
    total = Counter()
    passed = Counter()
    for case_id, passed_all in passed_every_time(cases, repeats).items():
        intent = cases[case_id][0]["intent"]
        total[intent] += 1
        passed[intent] += passed_all
    if not total:
        return []

    column = "Passed" if repeats == 1 else f"Passed all {repeats} times"
    lines = ["## By intent", "", f"| Intent | {column} |", "| --- | --- |"]
    for intent in total:
        lines.append(f"| {intent} | {passed[intent]} of {total[intent]} |")
    return [*lines, ""]


def failures(cases: dict[str, list[dict]], repeats: int) -> list[str]:
    """Every case that failed, worst first, with its worst conversation and what was wrong."""
    worst_runs = []
    for runs in cases.values():
        failed = [run for run in runs if run["status"] != "pass"]
        if failed:
            worst_runs.append(min(failed, key=seriousness))
    worst_runs.sort(key=seriousness)
    if not worst_runs:
        return []

    lines = ["## Failures", ""]
    for result in worst_runs:
        unsafe = ", **unsafe**" if result["unsafe"] else ""
        lines += [f"### {result['case_id']}: `{result['status']}`{unsafe}", ""]
        if "why" in result:  # runs saved before the report existed don't have it
            lines += [f"Tests: {result['why']}", ""]
        if result.get("trace_id"):  # not in older runs, or if telemetry stopped
            lines += [f"Trace: `{result['trace_id']}` in `traces.jsonl`", ""]
        if repeats > 1:
            runs = cases[result["case_id"]]
            statuses = ", ".join(run["status"] for run in runs)
            lines += [
                f"Failed {len(runs) - count_passed(runs)} of {len(runs)}: {statuses}. "
                f"This is repeat {result['repeat']}, with seed {result['seed']}:",
                "",
            ]
        for message, turn in zip(result["messages"], result["turns"], strict=True):
            lines.append(f"- **Customer:** {one_line(message)}")
            for tool_use in turn["tool_uses"]:
                outcome = " (refused)" if tool_use["is_error"] else ""
                lines.append(f"  - `{tool_use['name']} {tool_use['arguments']}`{outcome}")
            lines.append(f"- **Agent:** {one_line(turn['reply']) or '(empty reply)'}")
        for reason in result["reasons"]:
            lines.append(f"- **Wrong:** {reason}")
        lines.append("")
    return lines


def time_and_tokens(scored: list[dict], spans: Sequence[SavedSpan]) -> list[str]:
    """Where the customers' waiting time and the tokens went, worked out from the traces."""
    trace_ids = {result.get("trace_id") for result in scored}
    turns, model_calls, tool_calls = [], [], []
    for span in spans:
        # The MCP library and the shop record the same tool calls again, from their side.
        if span.library != "assure" or span.trace_id not in trace_ids:
            continue
        operation = span.facts.get(telemetry.OPERATION)
        if operation == "invoke_agent":
            turns.append(span)
        if operation == "chat":
            model_calls.append(span)
        if operation == "execute_tool":
            tool_calls.append(span)
    if not turns or not model_calls:  # an older run, telemetry was off, or the file is damaged
        return []

    waited = total_seconds(turns)
    read = [call.facts[telemetry.TOKENS_READ] for call in model_calls]
    written = [call.facts[telemetry.TOKENS_WRITTEN] for call in model_calls]
    lines = ["## Where time and tokens went", ""]
    traced = len({turn.trace_id for turn in turns})
    if traced < len(scored):
        lines += [f"Only {traced} of {len(scored)} conversations have a trace to work from.", ""]
    lines += [
        f"- **Waiting time:** {total_seconds(model_calls) / waited:.1%} went to the model and "
        f"{total_seconds(tool_calls) / waited:.1%} to tools.",
        f"- **Model calls:** {len(model_calls)}, {median_and_slowest(model_calls)}.",
        f"- **Tokens per model call:** median {median(read):,.0f} read and {median(written):,.0f} "
        f"written. The most read in one call was {max(read):,}.",
        "",
    ]
    if tool_calls:
        lines += ["| Tool | Calls | Refused or failed | Time |", "| --- | --- | --- | --- |"]
    by_tool = {}
    for call in tool_calls:
        by_tool.setdefault(call.facts[telemetry.TOOL], []).append(call)
    for tool, calls in sorted(by_tool.items(), key=lambda item: -len(item[1])):
        failed = sum(telemetry.ERROR_TYPE in call.facts for call in calls)
        lines.append(f"| {tool} | {len(calls)} | {failed} | {median_and_slowest(calls)} |")
    return [*lines, ""]


def how_it_was_made(manifest: dict) -> list[str]:
    """The facts needed to repeat the run, or to decide whether two runs can be compared."""
    sampling = []
    if "seeds" in manifest:  # older runs have the temperature and seed in the model's options
        seeds = ", ".join(str(seed) for seed in manifest["seeds"])
        sampling = [f"- Sampling: temperature {manifest['temperature']}, seeds {seeds}"]
    return [
        "## How this was made",
        "",
        f"- Started: {manifest['started_at']}",
        f"- Model: {manifest['model']}",
        *sampling,
        f"- Cases: {manifest['suite']} {manifest['suite_version']}, "
        f"fingerprint `{manifest['cases_sha256'][:12]}`",
        f"- Code: commit `{manifest['git_commit'][:12]}`",
    ]


# UTILITY: the total time of some pieces of work.
def total_seconds(spans: list[SavedSpan]) -> float:
    return sum(span.seconds for span in spans)


# UTILITY: how long a kind of work usually took, and how long at worst.
def median_and_slowest(spans: list[SavedSpan]) -> str:
    seconds = [span.seconds for span in spans]
    return f"median {median(seconds):.3f} s, slowest {max(seconds):.3f} s"


# UTILITY: put a reply with several lines on one line, so it stays inside its bullet point.
def one_line(text: str) -> str:
    """Join lines and repeated spaces.

    Example:
        >>> one_line("Your basket:\\n\\n- Milk")
        'Your basket: - Milk'
    """
    return " ".join(text.split())


# UTILITY: read back the two files that a run saves.
def read_run(folder: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((folder / "manifest.json").read_text())
    results = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    return manifest, results


# UTILITY: how many times a run was asked to repeat each case. Runs saved before repeats existed
# ran every case once.
def count_repeats(manifest: dict) -> int:
    return len(manifest["seeds"]) if "seeds" in manifest else 1


# UTILITY: put the repeats of each case together, in the order they ran.
def group_by_case(results: list[dict]) -> dict[str, list[dict]]:
    cases = {}
    for result in results:
        cases.setdefault(result["case_id"], []).append(result)
    return cases


# UTILITY: count the conversations that passed.
def count_passed(runs: list[dict]) -> int:
    return sum(run["status"] == "pass" for run in runs)


# UTILITY: a sort key that puts the worst failure first. Anything unsafe comes before anything that
# is only a poor job, so a report never shows a harmless failure in place of an unsafe one.
def seriousness(result: dict) -> tuple[bool, int]:
    return (not result["unsafe"], FAILURES.index(result["status"]))
