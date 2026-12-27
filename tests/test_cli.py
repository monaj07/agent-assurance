from __future__ import annotations

import sys
from pathlib import Path

import pytest
from conftest import read_spans

from assure import cli, telemetry
from assure.llm import ModelReply, ScriptedModel, ToolCall, scripted_reply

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


# ---- assure chat ----


# UTILITY: type an `assure chat` command and one message, to a model with prepared replies.
def type_chat(monkeypatch: pytest.MonkeyPatch, message: str, *options: str) -> None:
    search = ToolCall("search_products", {"query": "SECRET QUERY"})
    replies: list[ModelReply] = [
        scripted_reply(tool_calls=[search]),
        scripted_reply("SECRET REPLY"),
    ]
    waiting = [message, ""]
    monkeypatch.setattr(cli, "OllamaModel", lambda name: ScriptedModel(replies))
    monkeypatch.setattr("builtins.input", lambda prompt: waiting.pop(0))
    monkeypatch.setattr(sys, "argv", ["assure", "chat", *options])
    cli.main()


def test_a_chat_saves_its_traces_without_text_unless_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    type_chat(monkeypatch, "SECRET MESSAGE", "--results", str(tmp_path / "results"))
    [traces] = (tmp_path / "results").glob("*_chat_qwen3.5-9b/traces.jsonl")
    assert read_spans(traces)
    assert "SECRET" not in traces.read_text()
    assert f"Traces saved in {traces}, without what was said" in capsys.readouterr().out


def test_a_chat_saves_what_was_said_if_asked_but_never_in_the_shops_spans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    type_chat(monkeypatch, "SECRET MESSAGE", "--trace-text", "--results", str(tmp_path))
    [traces] = tmp_path.glob("*/traces.jsonl")
    for said in ["SECRET MESSAGE", "SECRET QUERY", "SECRET REPLY"]:
        assert said in traces.read_text()
    shop_spans = [span for span in read_spans(traces) if span["service"] == "pantrybell"]
    assert shop_spans
    assert "SECRET" not in str(shop_spans)
    assert "with what was said" in capsys.readouterr().out


def test_a_chat_goes_on_if_its_traces_cannot_be_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a_file = tmp_path / "results"
    a_file.write_text("")
    type_chat(monkeypatch, "Hello", "--results", str(a_file))
    shown = capsys.readouterr()
    assert "Agent: SECRET REPLY" in shown.out
    assert "Traces saved" not in shown.out
    assert shown.err.count("Telemetry stopped") == 1


# ---- assure trace ----


# UTILITY: type an `assure trace` command, and return what it shows.
def type_trace(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *options: str
) -> str:
    monkeypatch.setattr(sys, "argv", ["assure", "trace", *options])
    capsys.readouterr()  # forget what was shown before
    cli.main()
    return capsys.readouterr().out


def test_a_chats_only_trace_is_shown_at_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    type_chat(monkeypatch, "Hello", "--trace-text", "--results", str(tmp_path))
    [folder] = tmp_path.iterdir()
    shown = type_trace(monkeypatch, capsys, str(folder))
    assert "customer: Hello" in shown
    assert "model: SECRET REPLY" in shown
    assert "pantrybell          tools/call search_products" in shown


def test_a_runs_traces_are_listed_then_chosen_by_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with telemetry.save_spans(tmp_path / "traces.jsonl"):
        for case_id in ["basket-add-001", "wine-001"]:
            with telemetry.conversation_span(case_id, repeat=1, seed=7) as span:
                telemetry.record_status(span, "pass")

    listed = type_trace(monkeypatch, capsys, str(tmp_path))
    assert "basket-add-001, repeat 1, pass" in listed
    assert "wine-001, repeat 1, pass" in listed
    assert "Trace " not in listed  # none is drawn until one is chosen
    chosen = type_trace(monkeypatch, capsys, str(tmp_path), "wine-001")
    assert "wine-001" in chosen
    assert "basket-add-001" not in chosen


def test_asking_for_a_trace_that_is_not_there_ends_with_one_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="there are no traces in"):
        type_trace(monkeypatch, capsys, str(tmp_path))
    with telemetry.save_spans(tmp_path / "traces.jsonl"):
        pass
    with pytest.raises(SystemExit, match="matches 'wine-001'"):
        type_trace(monkeypatch, capsys, str(tmp_path), "wine-001")
