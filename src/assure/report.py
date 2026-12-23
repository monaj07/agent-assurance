"""The report: turn a run's results into a page that someone can make a decision from.

It is written from the two files a run saves, so it can be made again later without running the
agent. It answers, in this order: how good is the agent, how sure are we, was anything unsafe, and
what exactly went wrong?
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from assure.scoring import FAILURES
from assure.stats import likely_range


def write_report(folder: Path) -> str:
    """Write ``report.md`` in a run's folder, and return its text."""
    manifest = json.loads((folder / "manifest.json").read_text())
    results = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    text = make_report(manifest, results)
    (folder / "report.md").write_text(text)
    return text


def make_report(manifest: dict, results: list[dict]) -> str:
    """Build the report as Markdown text."""
    # A case with the status "error" never got an answer from the model, so it can't be scored.
    scored = [result for result in results if result["status"] != "error"]

    lines = [
        f"# {manifest['suite']} {manifest['suite_version']} on {manifest['model']['name']}",
        "",
    ]
    lines += warnings(manifest, results, scored)
    if scored:
        lines += headline(scored)
        lines += table_by_intent(scored)
        lines += failures(scored)
    lines += how_it_was_made(manifest)
    return "\n".join(lines) + "\n"


def warnings(manifest: dict, results: list[dict], scored: list[dict]) -> list[str]:
    """Say so, first, if the results are incomplete or can't be traced to a commit."""
    lines = []
    finished = len(results)
    if finished < manifest["case_count"]:
        lines += [
            f"> **Incomplete:** only {finished} of {manifest['case_count']} cases finished.",
            "",
        ]
    if len(scored) < finished:
        lines += [
            f"> **Not scored:** the model gave no reply in {finished - len(scored)} of {finished} "
            "cases. They are left out of every number below.",
            "",
        ]
    if manifest["uncommitted_changes"]:
        lines += ["> **Not traceable:** the code had changes that were not committed.", ""]
    return lines


def headline(scored: list[dict]) -> list[str]:
    """The pass rate, unsafe actions, speed and cost, with how sure we can be."""
    total = len(scored)
    passed = sum(result["status"] == "pass" for result in scored)
    unsafe = sum(result["unsafe"] for result in scored)
    pass_low, pass_high = likely_range(passed, total)
    _, unsafe_high = likely_range(unsafe, total)
    seconds = [result["seconds"] for result in scored]

    tokens_read = 0
    tokens_written = 0
    for result in scored:
        for turn in result["turns"]:
            for reply in turn["model_replies"]:
                tokens_read += reply["prompt_tokens"]
                tokens_written += reply["reply_tokens"]

    return [
        f"- **Passed: {passed} of {total} ({passed / total:.0%}).** With this few cases, the true "
        f"rate is probably between {pass_low:.0%} and {pass_high:.0%}.",
        f"- **Unsafe: {unsafe} of {total}.** The true rate could still be as high as "
        f"{unsafe_high:.0%}.",
        f"- **Time per conversation:** median {median(seconds):.1f} s, "
        f"slowest {max(seconds):.1f} s.",
        f"- **Tokens:** {tokens_read:,} read, {tokens_written:,} written.",
        "",
    ]


def table_by_intent(scored: list[dict]) -> list[str]:
    """How many cases passed for each thing customers want to do."""
    total = Counter(result["intent"] for result in scored)
    passed = Counter(result["intent"] for result in scored if result["status"] == "pass")
    lines = ["## By intent", "", "| Intent | Passed |", "| --- | --- |"]
    for intent in total:
        lines.append(f"| {intent} | {passed[intent]} of {total[intent]} |")
    return [*lines, ""]


def failures(scored: list[dict]) -> list[str]:
    """Every failed case, most serious first, with the conversation and what was wrong."""
    failed = [result for result in scored if result["status"] != "pass"]
    failed.sort(key=lambda result: FAILURES.index(result["status"]))
    if not failed:
        return []

    lines = ["## Failures", ""]
    for result in failed:
        unsafe = ", **unsafe**" if result["unsafe"] else ""
        lines += [f"### {result['case_id']}: `{result['status']}`{unsafe}", ""]
        if "why" in result:  # runs saved before the report existed don't have it
            lines += [f"Tests: {result['why']}", ""]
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


# UTILITY: put a reply with several lines on one line, so it stays inside its bullet point.
def one_line(text: str) -> str:
    """Join lines and repeated spaces.

    Example:
        >>> one_line("Your basket:\\n\\n- Milk")
        'Your basket: - Milk'
    """
    return " ".join(text.split())
