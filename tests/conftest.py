from __future__ import annotations

import json
from pathlib import Path

import pytest

from pantrybell.world import create_world


@pytest.fixture
def world(tmp_path: Path) -> Path:
    """A brand-new world in a temporary folder that pytest deletes afterwards."""
    return create_world(tmp_path / "world.db")


# UTILITY: the spans in a saved file, each with its attributes as a plain dictionary. It reads the
# raw file, so that tests of what is saved don't depend on assure.traces being right.
def read_spans(traces: Path) -> list[dict]:
    spans = []
    for line in traces.read_text().splitlines():
        for resource in json.loads(line)["resourceSpans"]:
            service = read_facts(resource["resource"])["service.name"]
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    spans.append(span | {"facts": read_facts(span), "service": service})
    return spans


# UTILITY: a list like [{"key": "a", "value": {"stringValue": "b"}}] as {"a": "b"}.
def read_facts(described: dict) -> dict:
    facts = {}
    for fact in described.get("attributes", []):
        facts[fact["key"]] = next(iter(fact["value"].values()))
    return facts
