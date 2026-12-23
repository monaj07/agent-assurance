from __future__ import annotations

import sys
from pathlib import Path

import pytest

from assure import cli

GOLDEN = str(Path(__file__).parent.parent / "cases" / "pantrybell" / "golden.yaml")


# UTILITY: type an `assure run` command, without running any cases. Returns what the runner was
# asked to do, or nothing if it was never called.
def type_run(monkeypatch: pytest.MonkeyPatch, *options: str) -> dict:
    asked = {}

    async def run_suite(suite, target, model, folder, repeats, temperature) -> None:
        asked.update(model=model.name, repeats=repeats, temperature=temperature)

    monkeypatch.setattr(cli, "run_suite", run_suite)
    monkeypatch.setattr(cli, "write_report", lambda folder: "the report")
    monkeypatch.setattr(sys, "argv", ["assure", "run", GOLDEN, *options])
    cli.main()
    return asked


def test_a_run_is_single_and_repeatable_unless_asked_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = type_run(monkeypatch)
    assert asked == {"model": "qwen3.5:9b", "repeats": 1, "temperature": 0}


def test_repeats_and_temperature_reach_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = type_run(monkeypatch, "--repeats", "5", "--temperature", "0.8")
    assert (asked["repeats"], asked["temperature"]) == (5, 0.8)


@pytest.mark.parametrize("options", [["--repeats", "2"], ["--repeats", "0", "--temperature", "1"]])
def test_impossible_repeats_end_with_one_line_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        type_run(monkeypatch, *options)
    message = str(stopped.value)
    assert "repeats need a temperature above 0" in message or "cannot run a case 0 times" in message
    assert "\n" not in message


def test_comparing_a_folder_without_a_run_ends_with_one_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", ["assure", "compare", str(tmp_path), str(tmp_path)])
    with pytest.raises(SystemExit, match="there is no saved run in"):
        cli.main()
