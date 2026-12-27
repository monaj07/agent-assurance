"""Everything the evaluation harness needs from Pantrybell, gathered in one place.

The harness (:mod:`assure`) uses only the five names below, and never imports the rest of
Pantrybell. A different system, such as an insurer's claims assistant, could be evaluated by
writing a module with the same five names:

- ``SYSTEM_PROMPT``: the agent's standing instructions.
- ``create_world(path)``: build a fresh world.
- ``prepare_world(path, customer_id, setup)``: put a case's starting items into it.
- ``snapshot(path, customer_id)``: read back what tools can change.
- ``server_command(path, customer_id, traces)``: how to start the MCP server for one customer.
  ``traces`` is a file for the server's telemetry, or None for no telemetry.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mcp import StdioServerParameters

from pantrybell.prompts import SYSTEM_PROMPT
from pantrybell.shop import Shop, ShopError
from pantrybell.world import create_world, snapshot

__all__ = ["SYSTEM_PROMPT", "create_world", "prepare_world", "server_command", "snapshot"]


def prepare_world(world_path: Path, customer_id: str, setup: dict) -> None:
    """Fill the customer's basket, such as ``{"basket": {"P1001": 2}}``.

    It goes through the shop, so a case can't start with something the shop would refuse. Raises
    ValueError if the customer doesn't exist, or the setup isn't possible.
    """
    shop = Shop(world_path, customer_id)
    for part, value in setup.items():
        if part != "basket":
            raise ValueError(f"don't know how to set up {part!r}")
        for product_id, quantity in value.items():
            try:
                shop.add_to_basket(product_id, quantity)
            except ShopError as refusal:
                raise ValueError(f"{product_id}: {refusal}") from refusal


def server_command(
    world_path: Path, customer_id: str, traces: Path | None = None
) -> StdioServerParameters:
    """The command that starts Pantrybell's server as a separate process.

    Example:
        >>> server_command(Path("world.db"), "C001").args[-2:]
        ['--customer', 'C001']
    """
    arguments = ["-m", "pantrybell.server", "--db", str(world_path), "--customer", customer_id]
    if traces is not None:
        arguments += ["--traces", str(traces)]
    # sys.executable is the same Python that is running now.
    return StdioServerParameters(command=sys.executable, args=arguments)
