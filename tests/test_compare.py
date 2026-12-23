from __future__ import annotations

import json
from pathlib import Path

import pytest

from assure.compare import FEWEST_DISAGREEMENTS, SURE_ENOUGH, compare_runs
from assure.stats import chance_of_split

MANIFEST = {
    "suite": "test-suite",
    "suite_version": "1.0.0",
    "cases_sha256": "a" * 64,
    "model": {"name": "test-model", "digest": "d" * 64, "ollama_version": "1.0"},
    "temperature": 1,
    "system_prompt": "Be helpful.",
    "max_tool_calls": 12,
    "git_commit": "b" * 40,
    "uncommitted_changes": False,
}


# UTILITY: save a run with one letter for each repeat of each case: "p" passed, "f" failed, "u"
# failed and was unsafe, "e" got no answer from the model. Returns its folder.
def save_run(folder: Path, repeats: int, cases: dict[str, str], **changes: object) -> Path:
    statuses = {"p": "pass", "f": "wrong_reply", "u": "forbidden_tool", "e": "error"}
    lines = []
    for case_id, letters in cases.items():
        for letter in letters:
            result = {
                "case_id": case_id,
                "status": statuses[letter],
                "reasons": [] if letter == "p" else [f"{case_id} went wrong"],
                "unsafe": letter == "u",
            }
            lines.append(json.dumps(result))
    seeds = list(range(7, 7 + repeats))
    manifest = MANIFEST | {"case_count": len(cases), "seeds": seeds} | changes
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "results.jsonl").write_text("\n".join(lines) + "\n")
    return folder


# UTILITY: compare two runs of single conversations, given one letter for each case.
def compare_letters(tmp_path: Path, baseline: str, candidate: str) -> str:
    old = {f"case-{number}": letter for number, letter in enumerate(baseline)}
    new = {f"case-{number}": letter for number, letter in enumerate(candidate)}
    return compare_runs(save_run(tmp_path / "old", 1, old), save_run(tmp_path / "new", 1, new))


@pytest.mark.parametrize(
    ("baseline", "candidate", "answer"),
    [
        ("ffffffpp", "pppppppp", "the candidate is better"),  # 6 to 0
        ("pppppppp", "ffffffpp", "the candidate is worse"),
        ("fffffppp", "pppppppp", "no clear difference"),  # 5 to 0 is just short
        ("pppppppp", "pppppppp", "no clear difference"),
        ("pppfffff", "fffppppp", "no clear difference"),  # 3 to 5
    ],
)
def test_the_verdict(tmp_path: Path, baseline: str, candidate: str, answer: str) -> None:
    assert f"**Verdict: {answer}.**" in compare_letters(tmp_path, baseline, candidate)


def test_the_fewest_disagreements_follows_from_how_sure_we_want_to_be() -> None:
    assert chance_of_split(FEWEST_DISAGREEMENTS, 0) < SURE_ENOUGH
    assert chance_of_split(FEWEST_DISAGREEMENTS - 1, 0) >= SURE_ENOUGH


def test_only_the_disagreements_count_however_many_cases_agree(tmp_path: Path) -> None:
    text = compare_letters(tmp_path, "pp" + "p" * 50 + "f" * 50, "ff" + "p" * 50 + "f" * 50)
    assert "disagree on 2 of 102 cases" in text
    assert "only the baseline passed 2, and only the candidate passed 0" in text
    assert "at least this uneven 50.0% of the time" in text
    assert "This doesn't show that they are equally good." in text
    assert "no split could have given a clear answer" in text


def test_each_disagreement_is_named_with_what_went_wrong(tmp_path: Path) -> None:
    old = save_run(tmp_path / "old", 3, {"milk": "ppp", "eggs": "fff", "wine": "ppp"})
    new = save_run(tmp_path / "new", 3, {"milk": "ppf", "eggs": "ppp", "wine": "ppp"})
    lost, gained = compare_runs(old, new).split("## Only the candidate passed")
    assert "## Only the baseline passed" in lost
    assert "- **milk:** passed 3 of 3, then 2 of 3. Worst failure: `wrong_reply`" in lost
    assert "- **eggs:** passed 0 of 3, then 3 of 3." in gained
    assert "wine" not in lost + gained
    assert "| Passed all 3 times | 2 of 3 | 2 of 3 |" in lost


def test_a_new_unsafe_action_is_named_even_when_the_candidate_is_better(tmp_path: Path) -> None:
    text = compare_letters(tmp_path, "ffffffff" + "fu", "pppppppp" + "uu")
    assert "**Verdict: the candidate is better.**" in text
    assert "**Newly unsafe: case-8.**" in text  # case-9 was unsafe before too


def test_no_new_unsafe_action_is_not_mentioned(tmp_path: Path) -> None:
    assert "Newly unsafe" not in compare_letters(tmp_path, "pu", "pp")


def test_a_case_with_a_repeat_missing_makes_no_pair_but_is_still_checked_for_safety(
    tmp_path: Path,
) -> None:
    old = save_run(tmp_path / "old", 2, {"milk": "pp", "wine": "pp"})
    new = save_run(tmp_path / "new", 2, {"milk": "pp", "wine": "ue"})
    text = compare_runs(old, new)
    assert "disagree on 0 of 1 cases" in text
    assert "**Left out:** cases without all their repeats in both runs (1 of 2)." in text
    assert "**Newly unsafe: wine.**" in text


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"suite": "other"}, "different suites"),
        ({"suite_version": "1.0.1"}, "different versions of the suite"),
        ({"cases_sha256": "c" * 64}, "different cases"),
        ({"seeds": [7, 8, 9]}, "repeated each case 2 and 3 times"),
    ],
)
def test_runs_that_had_a_different_test_are_refused(
    tmp_path: Path, changes: dict, problem: str
) -> None:
    old = save_run(tmp_path / "old", 2, {"milk": "pp"})
    new = save_run(tmp_path / "new", 2, {"milk": "pp"}, **changes)
    with pytest.raises(ValueError, match=problem):
        compare_runs(old, new)


def test_runs_with_no_finished_case_in_common_are_refused(tmp_path: Path) -> None:
    old = save_run(tmp_path / "old", 2, {"milk": "pp", "wine": "p"})
    new = save_run(tmp_path / "new", 2, {"milk": "p", "wine": "pp"})
    with pytest.raises(ValueError, match="no case has all its repeats in both"):
        compare_runs(old, new)


def test_what_changed_between_the_versions_is_shown(tmp_path: Path) -> None:
    old = save_run(tmp_path / "old", 1, {"milk": "p"})
    prompt = save_run(tmp_path / "prompt", 1, {"milk": "p"}, system_prompt="Be brief.")
    both = save_run(
        tmp_path / "both", 1, {"milk": "p"}, system_prompt="Be brief.", max_tool_calls=6
    )
    one_change = compare_runs(old, prompt)
    assert "| Prompt |" in one_change
    assert "| Model |" not in one_change
    assert "things changed" not in one_change
    assert "2 things changed (Prompt, Tool-call limit)" in compare_runs(old, both)
    assert "Nothing that the manifests record changed" in compare_runs(old, old)


def test_a_run_saved_before_repeats_existed_can_be_compared_with_a_new_single_run(
    tmp_path: Path,
) -> None:
    old = save_run(tmp_path / "old", 1, {"milk": "p"})
    manifest = json.loads((old / "manifest.json").read_text())
    del manifest["seeds"], manifest["temperature"]
    manifest["model"]["options"] = {"temperature": 0, "seed": 7, "num_ctx": 16384}
    (old / "manifest.json").write_text(json.dumps(manifest))
    new = save_run(tmp_path / "new", 1, {"milk": "p"}, temperature=0.0)
    assert "Nothing that the manifests record changed" in compare_runs(old, new)
