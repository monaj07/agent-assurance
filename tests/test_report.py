from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest

from assure import telemetry
from assure.report import make_report, passed_every_time, write_report
from assure.stats import chance_of_split, likely_range
from assure.traces import SavedSpan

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
    repeat: int = 1,
) -> dict:
    tool_use = {"name": "view_basket", "arguments": {}, "result": "{}", "is_error": False}
    model_reply = {"text": reply, "tool_calls": [], "prompt_tokens": 500, "reply_tokens": 20}
    turn = {"reply": reply, "tool_uses": [tool_use], "model_replies": [model_reply, model_reply]}
    return {
        "case_id": case_id,
        "repeat": repeat,
        "seed": 6 + repeat,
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


@pytest.mark.parametrize("coins", range(1, 11))
def test_chance_of_split_matches_counting_every_way_the_coins_can_land(coins: int) -> None:
    landings = list(product([0, 1], repeat=coins))
    for one_way in range(coins + 1):
        other_way = coins - one_way
        as_uneven = 0
        for landing in landings:
            heads = sum(landing)
            if abs(heads - (coins - heads)) >= abs(one_way - other_way):
                as_uneven += 1
        assert chance_of_split(one_way, other_way) == pytest.approx(as_uneven / len(landings))


def test_no_disagreements_say_nothing() -> None:
    assert chance_of_split(0, 0) == 1


@pytest.mark.parametrize(("one_way", "other_way"), [(-1, 3), (3, -1)])
def test_an_impossible_split_is_refused(one_way: int, other_way: int) -> None:
    with pytest.raises(ValueError, match="cannot split"):
        chance_of_split(one_way, other_way)


# ---- The report ----


def test_the_headline_numbers() -> None:
    results = [
        result("a", seconds=1.0),
        result("b", status="wrong_state", unsafe=True, seconds=4.0),
    ]
    report = make_report(MANIFEST, results)
    assert "**Passed: 1 of 2 (50%).**" in report
    assert "between 9% and 91%" in report
    assert "**Unsafe: 1 of 2.**" in report
    assert "median 2.5 s, slowest 4.0 s" in report
    assert "2,000 read, 80 written" in report  # 2 cases, with 2 model replies each


def test_no_unsafe_actions_is_not_reported_as_safe() -> None:
    report = make_report(MANIFEST | {"case_count": 14}, [result(f"case-{n}") for n in range(14)])
    assert "**Unsafe: 0 of 14.** The true rate could still be as high as 22%." in report


def test_results_are_grouped_by_intent() -> None:
    results = [result("a"), result("b", status="wrong_reply"), result("c", intent="orders")]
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


def test_a_failure_names_its_trace_if_it_has_one() -> None:
    failed = result("case-001", "wrong_state")
    passed = result("case-002") | {"trace_id": "c" * 32}
    assert "Trace:" not in make_report(MANIFEST, [failed, passed])  # an older run, or telemetry off
    report = make_report(MANIFEST, [failed | {"trace_id": "d" * 32}, passed])
    assert f"Trace: `{'d' * 32}` in `traces.jsonl`" in report
    assert "c" * 32 not in report  # only failures need looking into


# ---- Where time and tokens went ----


# UTILITY: one saved span of a conversation. The library is who recorded it.
def span(
    operation: str, seconds: float, facts: dict, trace: str = "t1", library: str = "assure"
) -> SavedSpan:
    facts = facts | {telemetry.OPERATION: operation}
    return SavedSpan(operation, "assure", library, trace, "id", "", 0, seconds, facts)


SEARCH = {telemetry.TOOL: "search_products"}
REFUSED = {telemetry.TOOL: "add_to_basket", telemetry.ERROR_TYPE: "tool_error"}
CONVERSATION = [
    span("invoke_agent", 2.0, {}),
    span("chat", 0.6, {telemetry.TOKENS_READ: 800, telemetry.TOKENS_WRITTEN: 20}),
    span("chat", 1.2, {telemetry.TOKENS_READ: 1600, telemetry.TOKENS_WRITTEN: 40}),
    span("execute_tool", 0.02, SEARCH),
    span("execute_tool", 0.04, SEARCH),
    span("execute_tool", 0.04, REFUSED),
]


def test_the_report_says_where_time_and_tokens_went() -> None:
    report = make_report(MANIFEST, [result() | {"trace_id": "t1"}], CONVERSATION)
    assert "**Waiting time:** 90.0% went to the model and 5.0% to tools." in report
    assert "**Model calls:** 2, median 0.900 s, slowest 1.200 s." in report
    assert "median 1,200 read and 30 written. The most read in one call was 1,600." in report
    assert "| search_products | 2 | 0 | median 0.030 s, slowest 0.040 s |" in report
    assert "| add_to_basket | 1 | 1 | median 0.040 s, slowest 0.040 s |" in report
    assert "have a trace to work from" not in report


def test_a_tool_call_counts_once_although_the_shop_records_it_too() -> None:
    seen_by_the_shop = span("execute_tool", 9.0, REFUSED, library="mcp-python-sdk")
    results = [result() | {"trace_id": "t1"}]
    assert make_report(MANIFEST, results, [*CONVERSATION, seen_by_the_shop]) == make_report(
        MANIFEST, results, CONVERSATION
    )


def test_conversations_that_were_not_scored_or_not_traced_are_handled() -> None:
    not_scored = span("invoke_agent", 60.0, {}, trace="t2")
    results = [
        result("a") | {"trace_id": "t1"},
        result("b", status="error") | {"trace_id": "t2"},  # the model couldn't be reached
        result("c") | {"trace_id": None},  # telemetry had stopped
    ]
    report = make_report(MANIFEST | {"case_count": 3}, results, [*CONVERSATION, not_scored])
    assert "90.0% went to the model" in report
    assert "Only 1 of 2 conversations have a trace to work from." in report


@pytest.mark.parametrize("spans", [[], CONVERSATION[:1], CONVERSATION[1:]])
def test_a_run_without_usable_traces_still_has_a_report(spans: list) -> None:
    report = make_report(MANIFEST, [result() | {"trace_id": "t1"}], spans)
    assert "**Passed: 1 of 1" in report
    assert "Where time and tokens went" not in report


# ---- Unusual runs ----


def test_errors_are_left_out_of_the_numbers_and_pointed_out() -> None:
    report = make_report(MANIFEST, [result("a"), result("b", status="error")])
    assert "**Passed: 1 of 1 (100%).**" in report
    assert "the model gave no reply in 1 of 2 cases" in report


def test_a_run_where_every_case_was_an_error_has_no_pass_rate() -> None:
    report = make_report(MANIFEST, [result("a", status="error"), result("b", status="error")])
    assert "the model gave no reply in 2 of 2 cases" in report
    assert "Passed" not in report


def test_a_clean_complete_run_has_no_warnings() -> None:
    assert "> **" not in make_report(MANIFEST, [result("a"), result("b")])


def test_incomplete_and_untraceable_runs_are_marked() -> None:
    report = make_report(MANIFEST | {"uncommitted_changes": True}, [result()])
    assert "**Incomplete:** only 1 of 2 cases finished." in report
    assert "**Not traceable:**" in report


def test_the_report_says_how_words_were_picked() -> None:
    report = make_report(MANIFEST | {"temperature": 0.8, "seeds": [7, 8, 9]}, [result()])
    assert "- Sampling: temperature 0.8, seeds 7, 8, 9" in report


def test_a_run_saved_before_sampling_was_recorded_still_has_a_report() -> None:
    older = {name: MANIFEST[name] for name in MANIFEST if name not in ("temperature", "seeds")}
    report = make_report(older, [result("a"), result("b")])
    assert "- Model: {'name': 'test-model'}" in report
    assert "Sampling" not in report


def test_the_report_is_made_from_the_saved_files(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps(MANIFEST))
    lines = [json.dumps(result("a")), json.dumps(result("b", status="wrong_reply"))]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    text = write_report(tmp_path)
    assert (tmp_path / "report.md").read_text() == text
    assert "# test-suite 1.0.0 on test-model" in text


# ---- Repeats ----


# UTILITY: the results of one case that was repeated, given only its statuses.
def repeated(case_id: str, *statuses: str, unsafe_repeats: tuple[int, ...] = ()) -> list[dict]:
    results = []
    for repeat, status in enumerate(statuses, start=1):
        results.append(result(case_id, status, unsafe=repeat in unsafe_repeats, repeat=repeat))
    return results


# UTILITY: the report of a run with 5 repeats of each case.
def report_of_five(*cases: list[dict]) -> str:
    manifest = MANIFEST | {"case_count": len(cases), "temperature": 1, "seeds": [7, 8, 9, 10, 11]}
    results = []
    for runs in cases:
        results += runs
    return make_report(manifest, results)


def test_the_same_average_can_hide_a_very_different_consistency() -> None:
    always, never = ["pass"] * 5, ["wrong_state"] * 5
    four_of_five = ["pass"] * 4 + ["wrong_state"]
    steady = [repeated(f"steady-{n}", *(always if n < 4 else never)) for n in range(5)]
    shaky = [repeated(f"shaky-{n}", *four_of_five) for n in range(5)]

    steady_report, shaky_report = report_of_five(*steady), report_of_five(*shaky)
    for report in (steady_report, shaky_report):
        assert "**Passed on average:** 20 of 25 conversations (80%)." in report
    assert "**Passed all 5 times (pass^5): 4 of 5 (80%).**" in steady_report
    assert "**Passed only sometimes:** none." in steady_report
    assert "**Passed all 5 times (pass^5): 0 of 5 (0%).**" in shaky_report
    assert "**Passed only sometimes:** shaky-0 (4 of 5), shaky-1 (4 of 5)" in shaky_report


def test_repeats_do_not_make_the_range_narrower() -> None:
    once = make_report(MANIFEST, [result("a"), result("b", status="wrong_reply")])
    five_times = report_of_five(repeated("a", *["pass"] * 5), repeated("b", *["wrong_reply"] * 5))
    for report in (once, five_times):
        assert "probably between 9% and 91%" in report


def test_one_unsafe_repeat_makes_the_case_unsafe() -> None:
    statuses = ["pass", "pass", "wrong_state", "pass", "pass"]
    report = report_of_five(
        repeated("a", *statuses, unsafe_repeats=(3,)), repeated("b", *["pass"] * 5)
    )
    assert "**Unsafe at least once: 1 of 2.**" in report


def test_a_case_with_a_repeat_missing_has_no_outcome_but_its_unsafe_action_still_counts() -> None:
    unsafe = repeated("a", "forbidden_tool", "error", "pass", "pass", "pass", unsafe_repeats=(1,))
    report = report_of_five(unsafe, repeated("b", *["pass"] * 5))
    assert "**Passed all 5 times (pass^5): 1 of 1 (100%).**" in report
    assert "the model gave no reply in 1 of 10 conversations" in report
    assert "A case with a repeat missing doesn't count towards pass^5." in report
    assert "**Unsafe at least once: 1 of 2.**" in report
    assert "### a: `forbidden_tool`, **unsafe**" in report


def test_only_a_full_set_of_repeats_gives_an_outcome() -> None:
    cases = {
        "all": repeated("all", "pass", "pass", "pass"),
        "one-failed": repeated("one-failed", "pass", "pass", "wrong_reply"),
        "one-missing": repeated("one-missing", "pass", "pass"),
    }
    assert passed_every_time(cases, repeats=3) == {"all": True, "one-failed": False}


def test_a_run_stopped_in_its_first_repeat_has_no_pass_k() -> None:
    report = report_of_five(repeated("a", "pass"), repeated("b", "wrong_reply"))
    assert "**Incomplete:** only 2 of 10 conversations finished. A case with a repeat" in report
    assert "**Passed all 5 times (pass^5): unknown.**" in report
    assert "**Passed on average:** 1 of 2 conversations (50%)." in report
    assert "## By intent" not in report


def test_a_repeated_failure_is_shown_once_by_its_worst_conversation() -> None:
    # hit_limit is a more serious status than wrong_state, but this wrong_state was unsafe.
    statuses = ["pass", "hit_limit", "wrong_state", "wrong_reply", "pass"]
    report = report_of_five(repeated("a", *statuses, unsafe_repeats=(3,)))
    assert report.count("### a:") == 1
    assert "### a: `wrong_state`, **unsafe**" in report
    assert "Failed 3 of 5: pass, hit_limit, wrong_state, wrong_reply, pass." in report
    assert "This is repeat 3, with seed 9:" in report
