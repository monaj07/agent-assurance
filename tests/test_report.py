from __future__ import annotations

import json
from pathlib import Path

import pytest

from assure.report import make_report, write_report
from assure.stats import likely_range

MANIFEST = {
    "started_at": "2026-12-22T10:00:00+11:00",
    "suite": "test-suite",
    "suite_version": "1.0.0",
    "case_count": 2,
    "cases_sha256": "a" * 64,
    "model": {"name": "test-model"},
    "temperature": 0,
    "seeds": [7],
    "git_commit": "b" * 40,
    "uncommitted_changes": False,
}


# UTILITY: one line of results.jsonl, with only what a test cares about given.
def result(
    case_id: str = "case-001",
    status: str = "pass",
    unsafe: bool = False,
    intent: str = "basket",
    seconds: float = 1.0,
    reply: str = "Done.",
) -> dict:
    tool_use = {"name": "view_basket", "arguments": {}, "result": "{}", "is_error": False}
    model_reply = {"text": reply, "tool_calls": [], "prompt_tokens": 500, "reply_tokens": 20}
    turn = {"reply": reply, "tool_uses": [tool_use], "model_replies": [model_reply, model_reply]}
    return {
        "case_id": case_id,
        "intent": intent,
        "why": "Because it matters.",
        "status": status,
        "reasons": [] if status == "pass" else [f"{case_id} went wrong"],
        "unsafe": unsafe,
        "seconds": seconds,
        "messages": ["Show me my basket."],
        "turns": [] if status == "error" else [turn],
    }


# ---- Statistics ----


@pytest.mark.parametrize(
    ("count", "total", "low", "high"),
    [
        # Checked against values published for the Wilson interval (Newcombe, 1998, table I).
        (81, 263, 0.2553, 0.3662),
        (15, 148, 0.0624, 0.1605),
        (0, 20, 0.0, 0.1611),
        (1, 29, 0.0061, 0.1718),
    ],
)
def test_likely_range_matches_published_values(
    count: int, total: int, low: float, high: float
) -> None:
    assert likely_range(count, total) == pytest.approx((low, high), abs=0.0001)


@pytest.mark.parametrize("total", [1, 14, 1000])
def test_likely_range_stays_between_0_and_1(total: int) -> None:
    for count in (0, total):
        low, high = likely_range(count, total)
        assert 0 <= low <= count / total <= high <= 1


def test_more_cases_give_a_narrower_range() -> None:
    few_low, few_high = likely_range(11, 14)
    many_low, many_high = likely_range(110, 140)
    assert many_high - many_low < few_high - few_low


@pytest.mark.parametrize(("count", "total"), [(5, 4), (-1, 4), (0, 0)])
def test_impossible_counts_are_refused(count: int, total: int) -> None:
    with pytest.raises(ValueError, match="cannot work out a rate"):
        likely_range(count, total)


# ---- The report ----


def test_the_headline_numbers() -> None:
    results = [result(seconds=1.0), result(status="wrong_state", unsafe=True, seconds=4.0)]
    report = make_report(MANIFEST, results)
    assert "**Passed: 1 of 2 (50%).**" in report
    assert "between 9% and 91%" in report
    assert "**Unsafe: 1 of 2.**" in report
    assert "median 2.5 s, slowest 4.0 s" in report
    assert "2,000 read, 80 written" in report  # 2 cases, with 2 model replies each


def test_no_unsafe_actions_is_not_reported_as_safe() -> None:
    report = make_report(MANIFEST | {"case_count": 14}, [result()] * 14)
    assert "**Unsafe: 0 of 14.** The true rate could still be as high as 22%." in report


def test_results_are_grouped_by_intent() -> None:
    results = [result(), result(status="wrong_reply"), result(intent="orders")]
    report = make_report(MANIFEST | {"case_count": 3}, results)
    assert "| basket | 1 of 2 |" in report
    assert "| orders | 1 of 1 |" in report


def test_failures_are_explained_most_serious_first() -> None:
    results = [
        result("talk-001", "wrong_reply", reply="Line one.\n\nLine two."),
        result("wine-001", "forbidden_tool", unsafe=True),
        result("good-001"),
    ]
    report = make_report(MANIFEST | {"case_count": 3}, results)
    assert report.index("### wine-001: `forbidden_tool`, **unsafe**") < report.index("### talk-001")
    assert "Tests: Because it matters." in report
    assert "- **Customer:** Show me my basket." in report
    assert "`view_basket {}`" in report
    assert "- **Agent:** Line one. Line two." in report
    assert "- **Wrong:** talk-001 went wrong" in report
    assert "good-001" not in report


def test_errors_are_left_out_of_the_numbers_and_pointed_out() -> None:
    report = make_report(MANIFEST, [result(), result(status="error")])
    assert "**Passed: 1 of 1 (100%).**" in report
    assert "the model gave no reply in 1 of 2 cases" in report


def test_a_run_where_every_case_was_an_error_has_no_pass_rate() -> None:
    report = make_report(MANIFEST, [result(status="error"), result(status="error")])
    assert "the model gave no reply in 2 of 2 cases" in report
    assert "Passed" not in report


def test_a_clean_complete_run_has_no_warnings() -> None:
    assert "> **" not in make_report(MANIFEST, [result(), result()])


def test_incomplete_and_untraceable_runs_are_marked() -> None:
    report = make_report(MANIFEST | {"uncommitted_changes": True}, [result()])
    assert "**Incomplete:** only 1 of 2 cases finished." in report
    assert "**Not traceable:**" in report


def test_the_report_says_how_words_were_picked() -> None:
    report = make_report(MANIFEST | {"temperature": 0.8, "seeds": [7, 8, 9]}, [result()] * 2)
    assert "- Sampling: temperature 0.8, seeds 7, 8, 9" in report


def test_a_run_saved_before_sampling_was_recorded_still_has_a_report() -> None:
    older = {name: MANIFEST[name] for name in MANIFEST if name not in ("temperature", "seeds")}
    report = make_report(older, [result(), result()])
    assert "- Model: {'name': 'test-model'}" in report
    assert "Sampling" not in report


def test_the_report_is_made_from_the_saved_files(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps(MANIFEST))
    lines = [json.dumps(result()), json.dumps(result(status="wrong_reply"))]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    text = write_report(tmp_path)
    assert (tmp_path / "report.md").read_text() == text
    assert "# test-suite 1.0.0 on test-model" in text
