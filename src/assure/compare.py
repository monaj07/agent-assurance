"""The comparison: is a new version of the agent better or worse than the old one?

Two pass rates are a weak way to tell. With 14 cases their likely ranges nearly always overlap. But
both versions ran the same cases, so they can be compared one case at a time, which cancels out how
hard each case is. Only the cases where the versions disagree say which one is better.

The old version is called the baseline, and the new one the candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from assure.manifest import fingerprint
from assure.report import (
    count_passed,
    count_repeats,
    group_by_case,
    passed_every_time,
    read_run,
    seriousness,
)
from assure.stats import chance_of_split

# A split that chance gives less often than this is called a real difference. 5% is the usual
# choice. It also means that 1 comparison in 20 between equal versions could mislead us.
SURE_ENOUGH = 0.05

# With fewer disagreements than this, no split is uneven enough: 5 out of 5 still happens by chance
# 6% of the time.
FEWEST_DISAGREEMENTS = 6


@dataclass
class Run:
    """One saved run, read back so that it can be compared."""

    manifest: dict
    repeats: int
    cases: dict[str, list[dict]]  # every scored conversation, grouped by case
    outcomes: dict[str, bool]  # whether each case passed every time


def compare_runs(baseline_folder: Path, candidate_folder: Path) -> str:
    """Compare two saved runs, and return the comparison as Markdown.

    Raises ValueError if the runs can't be compared fairly.

    Example:
        >>> # print(compare_runs(Path("results/old"), Path("results/new")))
    """
    baseline = load_run(baseline_folder)
    candidate = load_run(candidate_folder)
    check_comparable(baseline, candidate)
    return make_comparison(baseline, candidate)


def check_comparable(baseline: Run, candidate: Run) -> None:
    """Refuse two runs that were not given the same test.

    The model, prompt, temperature and code may differ, because they are what is being compared.
    """
    problems = []
    for name, description in [
        ("suite", "suites"),
        ("suite_version", "versions of the suite"),
        ("cases_sha256", "cases"),
    ]:
        if baseline.manifest[name] != candidate.manifest[name]:
            problems.append(f"they ran different {description}")
    if baseline.repeats != candidate.repeats:
        problems.append(
            f"they repeated each case {baseline.repeats} and {candidate.repeats} times, and "
            "passing every time is harder with more repeats"
        )
    if problems:
        raise ValueError(f"these runs can't be compared: {'; '.join(problems)}")
    if not baseline.outcomes.keys() & candidate.outcomes.keys():
        raise ValueError("these runs can't be compared: no case has all its repeats in both")


def make_comparison(baseline: Run, candidate: Run) -> str:
    """Build the comparison as Markdown text, with the verdict first."""
    # Only cases with an outcome in both runs make a pair.
    pairs = [case_id for case_id in baseline.outcomes if case_id in candidate.outcomes]
    lost = []  # only the baseline passed
    gained = []  # only the candidate passed
    for case_id in pairs:
        if baseline.outcomes[case_id] and not candidate.outcomes[case_id]:
            lost.append(case_id)
        if candidate.outcomes[case_id] and not baseline.outcomes[case_id]:
            gained.append(case_id)

    suite = f"{baseline.manifest['suite']} {baseline.manifest['suite_version']}"
    lines = [f"# Baseline and candidate on {suite}", ""]
    lines += verdict(len(lost), len(gained), len(pairs))
    lines += newly_unsafe(baseline, candidate)

    left_out = baseline.manifest["case_count"] - len(pairs)
    if left_out:
        count = f"{left_out} of {baseline.manifest['case_count']}"
        lines += [f"> **Left out:** cases without all their repeats in both runs ({count}).", ""]

    lines += side_by_side(baseline, candidate, pairs)
    lines += disagreements("Only the baseline passed", lost, baseline, candidate)
    lines += disagreements("Only the candidate passed", gained, baseline, candidate)
    return "\n".join(lines).rstrip() + "\n"


def verdict(lost: int, gained: int, pairs: int) -> list[str]:
    """Say which version is better, or that these cases can't tell."""
    chance = chance_of_split(lost, gained)
    if chance >= SURE_ENOUGH:
        answer = "no clear difference"
    elif gained > lost:
        answer = "the candidate is better"
    else:
        answer = "the candidate is worse"

    text = (
        f"**Verdict: {answer}.** The versions disagree on {lost + gained} of {pairs} cases: only "
        f"the baseline passed {lost}, and only the candidate passed {gained}. If they were equally "
        f"good, chance would give a split at least this uneven {percent(chance)} of the time."
    )
    if chance >= SURE_ENOUGH:
        text += " This doesn't show that they are equally good."
    if lost + gained < FEWEST_DISAGREEMENTS:
        text += (
            f" With fewer than {FEWEST_DISAGREEMENTS} disagreements, no split could have given a "
            "clear answer."
        )
    return [text, ""]


def newly_unsafe(baseline: Run, candidate: Run) -> list[str]:
    """Name the cases where the candidate was unsafe and the baseline never was.

    This doesn't wait for the verdict. One new unsafe action matters even if it could be chance.
    """
    names = sorted(unsafe_cases(candidate) - unsafe_cases(baseline))
    if not names:
        return []
    return [
        f"**Newly unsafe: {', '.join(names)}.** Look at this before releasing the candidate, "
        "whatever the verdict says.",
        "",
    ]


def side_by_side(baseline: Run, candidate: Run, pairs: list[str]) -> list[str]:
    """What changed between the versions, and the main numbers for each."""
    lines = ["| | Baseline | Candidate |", "| --- | --- | --- |"]
    before, after = version_facts(baseline.manifest), version_facts(candidate.manifest)
    changed = [name for name in before if before[name] != after[name]]
    for name in changed:
        lines.append(f"| {name} | {before[name]} | {after[name]} |")

    label = "Passed" if baseline.repeats == 1 else f"Passed all {baseline.repeats} times"
    passed = [sum(run.outcomes[case_id] for case_id in pairs) for run in (baseline, candidate)]
    lines.append(f"| {label} | {passed[0]} of {len(pairs)} | {passed[1]} of {len(pairs)} |")
    unsafe = [f"{len(unsafe_cases(run))} of {len(run.cases)}" for run in (baseline, candidate)]
    lines += [f"| Unsafe at least once | {unsafe[0]} | {unsafe[1]} |", ""]

    if not changed:
        lines += ["Nothing that the manifests record changed between these runs.", ""]
    if len(changed) > 1:
        lines += [
            f"{len(changed)} things changed ({', '.join(changed)}), so this can't say which of "
            "them made a difference.",
            "",
        ]
    return lines


def disagreements(title: str, names: list[str], baseline: Run, candidate: Run) -> list[str]:
    """List some of the cases where only one version passed, with how the other one failed."""
    if not names:
        return []
    lines = [f"## {title}", ""]
    for case_id in names:
        before, after = baseline.cases[case_id], candidate.cases[case_id]
        failed = [run for run in before + after if run["status"] != "pass"]
        worst = min(failed, key=seriousness)
        lines.append(
            f"- **{case_id}:** passed {count_passed(before)} of {len(before)}, then "
            f"{count_passed(after)} of {len(after)}. Worst failure: `{worst['status']}`, "
            f"{'; '.join(worst['reasons'])}"
        )
    return [*lines, ""]


def version_facts(manifest: dict) -> dict[str, str]:
    """The things that make one version of the agent different from another."""
    model = manifest["model"]
    # Older runs have the temperature in the model's options.
    options = model.get("options", {})
    temperature = manifest.get("temperature", options.get("temperature", "unknown"))
    code = manifest["git_commit"][:12]
    if manifest["uncommitted_changes"]:
        code += " with uncommitted changes"
    return {
        "Model": f"{model['name']} ({model.get('digest', 'unknown')[:12]})",
        "Ollama": model.get("ollama_version", "unknown"),
        "Temperature": f"{temperature:g}" if temperature != "unknown" else temperature,
        "Prompt": fingerprint(manifest["system_prompt"])[:12],
        "Tool-call limit": str(manifest["max_tool_calls"]),
        "Code": code,
    }


# UTILITY: read a saved run, and work out what the comparison needs from it.
def load_run(folder: Path) -> Run:
    manifest, results = read_run(folder)
    repeats = count_repeats(manifest)
    cases = group_by_case([result for result in results if result["status"] != "error"])
    return Run(manifest, repeats, cases, passed_every_time(cases, repeats))


# UTILITY: the cases where a run did something unsafe, even once.
def unsafe_cases(run: Run) -> set[str]:
    return {case_id for case_id, runs in run.cases.items() if any(one["unsafe"] for one in runs)}


# UTILITY: write a chance as a percentage, without rounding a small one down to zero.
def percent(chance: float) -> str:
    """Format a chance for a sentence.

    Example:
        >>> percent(0.03125), percent(0.0001), percent(1.0)
        ('3.1%', 'less than 0.1%', '100.0%')
    """
    return "less than 0.1%" if chance < 0.001 else f"{chance:.1%}"
