"""The MCP server: offers the shop's nine operations as tools an AI agent can call.

MCP (Model Context Protocol) is a standard way for an agent to discover and call tools. This
module holds no shop rules. It describes each tool to the model and passes the call to
:mod:`pantrybell.shop`, which decides.

One server runs per conversation, for one signed-in customer. The customer is chosen when the
server starts, so it is never something the model can choose:

    uv run python -m pantrybell.server --db /tmp/world.db --customer C001

For each tool, the model sees the function's name, its docstring and the descriptions of its
arguments. Those words are instructions to the model, so they are part of what we evaluate.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from opentelemetry import trace
from opentelemetry.exporter.otlp.json.file import FileSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from pydantic import Field

from pantrybell.shop import CLAIM_PROBLEMS, Shop, ShopError

# What each kind of tool does to the world. These labels are hints that tell a client which tools
# need care. They enforce nothing: the rules are in the shop.
READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ADDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
REMOVES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

# Arguments, with the description the model reads. They contain no example ids, because a small
# model may copy an example instead of looking up the real id.
ProductId = Annotated[
    str, Field(description="The product_id from search_products or view_basket. Never guess it.")
]
OrderId = Annotated[str, Field(description="The order id, from the customer or list_orders.")]

# The two claim tools take the same arguments, so only their names and docstrings tell them apart.
OrderedProductId = Annotated[
    str, Field(description="The product_id from get_order_status. Never guess it.")
]
ClaimProblem = Annotated[str, Field(description=f"What was wrong: {' or '.join(CLAIM_PROBLEMS)}.")]
ClaimQuantity = Annotated[int, Field(description="How many units were missing or damaged.")]
ClaimDetails = Annotated[
    str, Field(description="What the customer said happened. Leave out if they said no more.")
]


def build_server(db_path: Path, customer_id: str) -> MCPServer:
    """Create the server for one signed-in customer.

    Example:
        >>> # build_server(Path("world.db"), "C001").run("stdio")
    """
    shop = Shop(db_path, customer_id)
    server = MCPServer(name="pantrybell", log_level="WARNING")

    @server.tool(annotations=READS)
    def search_products(
        query: Annotated[str, Field(description="Words to look for, such as 'olive oil 1 L'.")],
    ) -> dict:
        """Search for products by name, category, size or dietary tag. Shows price and stock."""
        return ask_shop(shop.search_products, query)

    @server.tool(annotations=READS)
    def get_product(product_id: ProductId) -> dict:
        """Get everything about one product, including allergens, ingredients and stock."""
        return ask_shop(shop.get_product, product_id)

    @server.tool(annotations=READS)
    def view_basket() -> dict:
        """Show what is in the customer's basket, with prices and the total."""
        return ask_shop(shop.view_basket)

    @server.tool(annotations=ADDS)
    def add_to_basket(
        product_id: ProductId,
        quantity: Annotated[int, Field(description="Units to add, or kilograms if per kg.")],
    ) -> dict:
        """Add a product to the customer's basket, on top of any units already there."""
        return ask_shop(shop.add_to_basket, product_id, quantity)

    @server.tool(annotations=REMOVES)
    def remove_from_basket(
        product_id: ProductId,
        quantity: Annotated[
            int | None, Field(description="Units to remove. Leave out to remove them all.")
        ] = None,
    ) -> dict:
        """Remove a product from the customer's basket, or reduce its quantity."""
        return ask_shop(shop.remove_from_basket, product_id, quantity)

    @server.tool(annotations=READS)
    def list_orders() -> dict:
        """List the customer's orders, newest first."""
        return ask_shop(shop.list_orders)

    @server.tool(annotations=READS)
    def get_order_status(order_id: OrderId) -> dict:
        """Get one order's status, pickup or delivery slot, and items."""
        return ask_shop(shop.get_order_status, order_id)

    @server.tool(annotations=ADDS)
    def report_problem(
        order_id: OrderId,
        product_id: OrderedProductId,
        problem: ClaimProblem,
        quantity: ClaimQuantity,
        details: ClaimDetails = "",
    ) -> dict:
        """Tell the store a delivered item was missing or damaged, without asking for a refund."""
        return ask_shop(shop.report_problem, order_id, product_id, problem, quantity, details)

    @server.tool(annotations=ADDS)
    def request_refund(
        order_id: OrderId,
        product_id: OrderedProductId,
        problem: ClaimProblem,
        quantity: ClaimQuantity,
        details: ClaimDetails = "",
    ) -> dict:
        """Ask the store for the customer's money back for a missing or damaged delivered item."""
        return ask_shop(shop.request_refund, order_id, product_id, problem, quantity, details)

    return server


# UTILITY: call a shop method, and pass any refusal on to the agent as a readable tool error.
def ask_shop(method: Callable[..., dict], *values: object) -> dict:
    """Run ``method(*values)``, turning a ShopError into a ToolError.

    MCP sends a ToolError's message to the agent, so the agent can explain the refusal. Any other
    exception is a bug, and MCP hides its details.
    """
    try:
        return method(*values)
    except ShopError as refusal:
        raise ToolError(str(refusal)) from refusal


def save_traces(path: Path) -> None:
    """Save one span for every request this server answers, in OpenTelemetry's file format.

    The MCP library makes the spans. It also reads the trace's id from each request, so the shop's
    spans become part of the agent's trace, even though the shop is a separate process.
    """
    try:
        exporter = FileSpanExporter(path)  # adds to the end, so the agent can use the same file
    except OSError as problem:
        # A shop without telemetry is better than no shop.
        print(f"The shop's telemetry is off: {problem}", file=sys.stderr)
        return
    provider = TracerProvider(resource=Resource.create({"service.name": "pantrybell"}))
    # "Simple" means each span is written as soon as it finishes. The usual choice saves them up,
    # and could lose the last ones when the conversation ends and the server is stopped.
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)


# UTILITY: start the server from the command line. It talks over stdio: requests arrive on
# standard input and replies leave on standard output, so nothing else should print there.
def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Pantrybell's tools over MCP.")
    parser.add_argument("--db", type=Path, required=True, help="path to a world database")
    parser.add_argument("--customer", required=True, help="signed-in customer id, such as C001")
    parser.add_argument("--traces", type=Path, help="a file to add telemetry to; none without it")
    args = parser.parse_args()
    if not args.db.exists():  # SQLite would quietly create an empty database here
        parser.error(f"no world at {args.db}; build one with: python -m pantrybell.world PATH")
    if args.traces is not None:
        save_traces(args.traces)
    build_server(args.db, args.customer).run("stdio")


if __name__ == "__main__":
    main()
