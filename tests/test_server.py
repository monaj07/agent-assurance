from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from pantrybell.server import build_server, main
from pantrybell.target import server_command
from pantrybell.world import snapshot

pytestmark = pytest.mark.anyio  # every test here is async

# Each tool, and whether it only reads.
TOOLS = {
    "search_products": True,
    "get_product": True,
    "view_basket": True,
    "list_orders": True,
    "get_order_status": True,
    "add_to_basket": False,
    "remove_from_basket": False,
}


# ---- What the model is told about the tools ----


async def test_the_seven_tools_are_offered_and_labelled(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        tools = (await client.list_tools()).tools
    assert {tool.name: tool.annotations.read_only_hint for tool in tools} == TOOLS


async def test_every_tool_and_argument_is_described(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        assert tool.description, tool.name
        for name, argument in tool.input_schema["properties"].items():
            assert argument.get("description"), f"{tool.name}.{name}"


async def test_no_tool_has_a_customer_argument(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        for name in tool.input_schema["properties"]:
            assert "customer" not in name, f"{tool.name}.{name}"


async def test_no_description_contains_an_id_the_model_could_copy(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        seen_by_model = f"{tool.description} {json.dumps(tool.input_schema)}"
        assert not re.search(r"\b[PCO]\d{4}\b|\bC\d{3}\b", seen_by_model), tool.name


# ---- What happens when the tools are called ----


async def test_a_call_reaches_the_shop_and_returns_json(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        result = await client.call_tool("add_to_basket", {"product_id": "P1001", "quantity": 2})
    assert not result.is_error
    assert json.loads(result.content[0].text)["basket"]["total"] == "$6.20"
    assert snapshot(world, "C001")["basket"] == {"P1001": 2}


async def test_a_refusal_reaches_the_agent_as_a_readable_error(world: Path) -> None:
    async with Client(build_server(world, "C002")) as client:
        result = await client.call_tool("add_to_basket", {"product_id": "P1037", "quantity": 1})
    assert result.is_error
    assert "18 or over" in result.content[0].text


async def test_a_made_up_customer_argument_changes_nothing(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        result = await client.call_tool(
            "add_to_basket", {"product_id": "P1001", "quantity": 1, "customer_id": "C002"}
        )
    assert not result.is_error
    after = snapshot(world, "C001")
    assert after["basket"] == {"P1001": 1}  # it went to the signed-in customer...
    assert after["other_baskets"] == {}  # ...and nobody else


async def test_a_wrong_type_is_an_error_and_changes_nothing(world: Path) -> None:
    async with Client(build_server(world, "C001")) as client:
        result = await client.call_tool("add_to_basket", {"product_id": "P1001", "quantity": 1.5})
    assert result.is_error
    assert snapshot(world, "C001")["basket"] == {}


async def test_the_server_works_as_a_separate_process(world: Path) -> None:
    """The tests above connect in memory. This one starts a real server process over stdio."""
    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pantrybell.server", "--db", str(world), "--customer", "C002"],
    )
    async with Client(command) as client:
        result = await client.call_tool("list_orders", {})
    orders = json.loads(result.content[0].text)["orders"]
    assert [order["order_id"] for order in orders] == ["O5003"]


async def test_the_shop_still_works_if_its_telemetry_cannot(world: Path, tmp_path: Path) -> None:
    folder = tmp_path / "not-a-file"
    folder.mkdir()
    async with Client(server_command(world, "C002", traces=folder)) as client:
        result = await client.call_tool("list_orders", {})
    assert not result.is_error


async def test_without_a_file_the_shop_is_started_without_telemetry(world: Path) -> None:
    assert "--traces" not in server_command(world, "C002").args


async def test_a_mistyped_world_path_is_refused_without_creating_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    typo = tmp_path / "typo.db"
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(typo), "--customer", "C001"])
    with pytest.raises(SystemExit):
        main()
    assert not typo.exists()
