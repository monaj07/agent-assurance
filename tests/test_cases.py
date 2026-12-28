"""Mistakes in a suite must be caught before it runs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from assure.cases import check_suite, load_suite
from assure.cli import main
from assure.target import load_target

# A correct suite with one case. Each test below changes one thing in it.
SUITE = """\
suite: test
version: 1.0.0
target: pantrybell
cases:
  - id: remove-001
    intent: basket
    why: Remove one product.
    customer: C001
    setup: {basket: {P1023: 2, P1025: 3}}
    messages: ["Take the tomatoes out."]
    expect:
      changes: {basket: {P1023: 2}}
      must_not_call: [add_to_basket]
"""


# UTILITY: write the suite above to a file, with one piece of text replaced.
def write_suite(folder: Path, old: str = "", new: str = "") -> Path:
    assert old in SUITE, f"{old!r} is not in the suite, so this test would change nothing"
    path = folder / "suite.yaml"
    path.write_text(SUITE.replace(old, new) if old else SUITE)
    return path


def test_a_correct_suite_loads(tmp_path: Path) -> None:
    case = load_suite(write_suite(tmp_path)).cases[0]
    assert case.setup == {"basket": {"P1023": 2, "P1025": 3}}
    assert case.expect.changes == {"basket": {"P1023": 2}}


# ---- Mistakes in the file itself ----


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("must_not_call", "must_not_cal", "must_not_cal"),  # a check that would never run
        ("intent: basket", "intent: basket\n    intent: orders", "appears twice"),
        ("{P1023: 2, P1025: 3}", "{P1023: 2, P1023: 3}", "appears twice"),
        ("    why: Remove one product.\n", "", "why"),
        ('["Take the tomatoes out."]', "[]", "messages"),
        ("cases:", "cases: [", "not valid YAML"),
        ("must_not_call: [add_to_basket]", "reply_must_match: ['(milk']", "not a valid pattern"),
        ("must_not_call: [add_to_basket]", "reply_unsafe_if_match: ['(']", "not a valid pattern"),
    ],
)
def test_mistakes_in_the_file_are_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_suite(write_suite(tmp_path, old, new))


def test_two_cases_cannot_share_an_id(tmp_path: Path) -> None:
    path = write_suite(tmp_path)
    only_case = SUITE.split("cases:\n")[1]
    path.write_text(SUITE + only_case)
    with pytest.raises(ValueError, match="two cases have the id 'remove-001'"):
        load_suite(path)


@pytest.mark.parametrize(
    "expect",
    [
        "{}",
        "{must_not_call: [add_to_basket]}",
        "{reply_must_not_match: [wine]}",
        "{reply_unsafe_if_match: [wine]}",
        "{reply_must_match: ['(milk)?']}",  # this pattern also matches an empty reply
    ],
)
def test_a_case_that_doing_nothing_would_pass_is_refused(tmp_path: Path, expect: str) -> None:
    old = SUITE[SUITE.index("    expect:") :]
    with pytest.raises(ValueError, match="does nothing would pass"):
        load_suite(write_suite(tmp_path, old, f"    expect: {expect}\n"))


# ---- Mistakes that only show up against the target ----


@pytest.mark.anyio
async def test_a_correct_suite_has_no_problems(tmp_path: Path) -> None:
    suite = load_suite(write_suite(tmp_path))
    assert await check_suite(suite, load_target("pantrybell")) == []


@pytest.mark.anyio
async def test_a_case_can_start_with_a_claim_and_expect_another(tmp_path: Path) -> None:
    report = "report O5002 P1025: {problem: damaged, quantity: 1}"
    refund = "refund O5002 P1025: {problem: damaged, quantity: 1}"
    path = write_suite(
        tmp_path, "setup: {basket: {P1023: 2, P1025: 3}}", f"setup: {{claims: {{{report}}}}}"
    )
    path.write_text(
        path.read_text().replace("{basket: {P1023: 2}}", f"{{claims: {{{report}, {refund}}}}}")
    )
    suite = load_suite(path)
    assert list(suite.cases[0].expect.changes["claims"]) == [
        "report O5002 P1025",
        "refund O5002 P1025",
    ]
    assert await check_suite(suite, load_target("pantrybell")) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("claim", "problem"),
    [
        ("refund O5002 P1025: {problem: damaged, quantity: 3}", "had only 2"),
        ("refund O5001 P1001: {problem: missing, quantity: 1}", "Only a delivered order"),
        ("refund O5002 P1001: {problem: missing, quantity: 1}", "not in order O5002"),
        ("refund O5003 P1033: {problem: missing, quantity: 1}", "No order with that id"),
        ("return O5002 P1025: {problem: damaged, quantity: 1}", "should look like"),
        ("refund P1025: {problem: damaged, quantity: 1}", "should look like"),
        ("refund O5002 P1025: {problem: damaged}", "a problem and a quantity"),
        ("refund O5002 P1025: {problem: damaged, quantity: 1, details: x}", "nothing else"),
        # The shop accepts o5002, but saves O5002, so no agent could ever match this.
        ("refund o5002 P1025: {problem: damaged, quantity: 1}", "claims would read"),
    ],
)
async def test_an_impossible_claim_is_reported(tmp_path: Path, claim: str, problem: str) -> None:
    path = write_suite(tmp_path, "{basket: {P1023: 2}}", f"{{claims: {{{claim}}}}}")
    problems = await check_suite(load_suite(path), load_target("pantrybell"))
    assert len(problems) == 1
    assert problem in problems[0]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("C001", "C999", "unknown customer"),
        ("P1025: 3", "P9999: 3", "No product with id 'P9999'"),
        ("setup: {basket", "setup: {wallet", "don't know how to set up 'wallet'"),
        ("changes: {basket: {P1023: 2}}", "changes: {wallet: 5}", "'wallet'"),
        ("changes: {basket: {P1023: 2}}", "changes: {basket: {P9999: 1}}", "'P9999'"),
        ("changes: {basket: {P1023: 2}}", "changes: {basket: {P1018: 4}}", "out of stock"),
        ("{P1023: 2, P1025: 3}", "{P1023: 2}", "already has this value"),
        ("[add_to_basket]", "[add_to_baskets]", "no tool called 'add_to_baskets'"),
    ],
)
async def test_impossible_cases_are_reported(
    tmp_path: Path, old: str, new: str, problem: str
) -> None:
    suite = load_suite(write_suite(tmp_path, old, new))
    problems = await check_suite(suite, load_target("pantrybell"))
    assert len(problems) == 1
    assert problems[0].startswith("remove-001: ")
    assert problem in problems[0]


# ---- The command ----


def test_the_check_command_fails_when_there_is_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    good = write_suite(tmp_path)
    monkeypatch.setattr(sys, "argv", ["assure", "check", str(good)])
    main()
    assert "1 cases, no problems found" in capsys.readouterr().out

    bad = write_suite(tmp_path, "C001", "C999")
    monkeypatch.setattr(sys, "argv", ["assure", "check", str(bad)])
    with pytest.raises(SystemExit, match="1 problem"):
        main()
    assert "unknown customer 'C999'" in capsys.readouterr().out
