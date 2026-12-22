"""Everything the evaluation harness needs from Pantrybell, gathered in one place.

The harness (:mod:`assure`) uses only the four names below, and never imports the rest of
Pantrybell. A different system, such as an insurer's claims assistant, could be evaluated by
writing a module with the same four names:

- ``SYSTEM_PROMPT``: the agent's standing instructions.
- ``create_world(path)``: build a fresh world.
- ``snapshot(path, customer_id)``: read back what tools can change.
- ``server_command(path, customer_id)``: how to start the MCP server for one customer.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mcp import StdioServerParameters

from pantrybell.prompts import SYSTEM_PROMPT
from pantrybell.world import create_world, snapshot

__all__ = ["SYSTEM_PROMPT", "create_world", "server_command", "snapshot"]


def server_command(world_path: Path, customer_id: str) -> StdioServerParameters:
    """The command that starts Pantrybell's server as a separate process.

    Example:
        >>> server_command(Path("world.db"), "C001").args[-2:]
        ['--customer', 'C001']
    """
    return StdioServerParameters(
        command=sys.executable,  # the same Python that is running now
        args=["-m", "pantrybell.server", "--db", str(world_path), "--customer", customer_id],
    )
