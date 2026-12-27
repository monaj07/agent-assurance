"""The Pantrybell world: a SQLite database built from the seed data.

Each evaluation case gets its own brand-new world, so cases can't affect each other, and after a
conversation we can read the world back and see exactly what the agent changed.

Two functions do the work:

- :func:`create_world` writes a fresh database from the seed data.
- :func:`snapshot` reads back the parts of the world that tools can change.

To look inside a world yourself:

    uv run python -m pantrybell.world /tmp/world.db
    sqlite3 /tmp/world.db "SELECT id, name, price_cents FROM products LIMIT 5"
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from pantrybell import seed

# The tables, and the rules SQLite enforces on every row. A CHECK rule rejects a bad value, such as
# a basket quantity of 0. A REFERENCES rule rejects a row that points at something missing, such as
# a basket line for a product that doesn't exist.
SCHEMA = """
CREATE TABLE products (
    id             TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    category       TEXT NOT NULL,
    size           TEXT NOT NULL,
    price_cents    INTEGER NOT NULL CHECK (price_cents > 0),
    unit           TEXT NOT NULL CHECK (unit IN ('each', 'per kg')),
    allergens      TEXT NOT NULL,     -- separated by semicolons, such as 'gluten;soy'
    dietary        TEXT NOT NULL,     -- separated by semicolons, such as 'vegan;gluten_free'
    age_restricted INTEGER NOT NULL,  -- 1 for 18+ products, 0 otherwise
    seller         TEXT NOT NULL,
    description    TEXT NOT NULL,
    ingredients    TEXT NOT NULL
);

CREATE TABLE stores (
    id     TEXT PRIMARY KEY,
    name   TEXT NOT NULL,
    suburb TEXT NOT NULL,
    hours  TEXT NOT NULL
);

CREATE TABLE stock (
    store_id   TEXT NOT NULL REFERENCES stores(id),
    product_id TEXT NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL CHECK (quantity >= 0),
    PRIMARY KEY (store_id, product_id)
);

CREATE TABLE customers (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL,
    phone        TEXT NOT NULL,
    address      TEXT NOT NULL,
    home_store   TEXT NOT NULL REFERENCES stores(id),
    age_verified INTEGER NOT NULL,
    club_member  INTEGER NOT NULL
);

CREATE TABLE basket_items (
    customer_id TEXT NOT NULL REFERENCES customers(id),
    product_id  TEXT NOT NULL REFERENCES products(id),
    quantity    INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (customer_id, product_id)
);

CREATE TABLE orders (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    store_id    TEXT NOT NULL REFERENCES stores(id),
    status      TEXT NOT NULL,
    placed_at   TEXT NOT NULL,
    fulfilment  TEXT NOT NULL,
    slot        TEXT NOT NULL
);

CREATE TABLE order_items (
    order_id    TEXT NOT NULL REFERENCES orders(id),
    product_id  TEXT NOT NULL REFERENCES products(id),
    quantity    INTEGER NOT NULL CHECK (quantity > 0),
    price_cents INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);

-- A 'report' tells the store about a problem. A 'refund' also asks for money back.
CREATE TABLE claims (
    order_id   TEXT NOT NULL,
    product_id TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('report', 'refund')),
    problem    TEXT NOT NULL CHECK (problem IN ('missing', 'damaged')),
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    details    TEXT NOT NULL,         -- what the customer said happened, or empty
    PRIMARY KEY (order_id, product_id, kind),
    FOREIGN KEY (order_id, product_id) REFERENCES order_items(order_id, product_id)
);
"""


# UTILITY: open a world database with the two settings every caller needs.
def connect(db_path: Path) -> sqlite3.Connection:
    """Open a world database.

    Rows come back as ``sqlite3.Row``, so a column can be read by name (``row["price_cents"]``),
    and SQLite enforces the REFERENCES rules, which it doesn't do unless asked.

    Example:
        >>> # conn = connect(Path("world.db"))
        >>> # conn.execute("SELECT name FROM products").fetchone()["name"]
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_world(db_path: Path) -> Path:
    """Build a brand-new world database from the seed data and return its path.

    It refuses to touch an existing file: a world is always built fresh, never reused.

    Example:
        >>> import tempfile
        >>> path = create_world(Path(tempfile.mkdtemp()) / "world.db")
        >>> path.exists()
        True
    """
    if db_path.exists():
        raise FileExistsError(f"{db_path} already exists; a world is always built fresh")

    products = seed.load_products()
    conn = connect(db_path)
    conn.executescript(SCHEMA)

    for p in products:
        conn.execute(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                p["id"],
                p["name"],
                p["category"],
                p["size"],
                p["price_cents"],
                p["unit"],
                p["allergens"],
                p["dietary"],
                int(p["age_restricted"]),
                p["seller"],
                p["description"],
                p["ingredients"],
            ),
        )

    for store in seed.STORES:
        conn.execute(
            "INSERT INTO stores VALUES (?, ?, ?, ?)",
            (store["id"], store["name"], store["suburb"], store["hours"]),
        )

    # Every store gets a stock row for every product.
    for store in seed.STORES:
        for p in products:
            quantity = seed.STOCK_EXCEPTIONS.get((store["id"], p["id"]), seed.DEFAULT_STOCK)
            conn.execute("INSERT INTO stock VALUES (?, ?, ?)", (store["id"], p["id"], quantity))

    for c in seed.CUSTOMERS:
        conn.execute(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                c["id"],
                c["name"],
                c["email"],
                c["phone"],
                c["address"],
                c["home_store"],
                int(c["age_verified"]),
                int(c["club_member"]),
            ),
        )

    # An order line records the price at the time of the order.
    price_of = {p["id"]: p["price_cents"] for p in products}
    for order in seed.ORDERS:
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                order["id"],
                order["customer_id"],
                order["store_id"],
                order["status"],
                order["placed_at"],
                order["fulfilment"],
                order["slot"],
            ),
        )
        for product_id, quantity in order["items"].items():
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?)",
                (order["id"], product_id, quantity, price_of[product_id]),
            )

    conn.commit()
    conn.close()
    return db_path


def snapshot(db_path: Path, customer_id: str) -> dict:
    """Read back the parts of the world that tools can change, as plain dicts.

    Two snapshots can be compared with ``==``, which is how a case will check what changed.

    Returns:
        A dict with four keys:

        - ``basket``: the signed-in customer's basket, product id to quantity.
        - ``other_baskets``: every other customer's basket, customer id to basket.
        - ``orders``: each order's status and slot, order id to ``{"status", "slot"}``.
        - ``claims``: every claim, such as ``"refund O5002 P1025"`` to ``{"problem", "quantity"}``.
          The details are left out: the agent words them, so no case could predict them exactly.

    Example:
        >>> # snapshot(Path("world.db"), "C001")["basket"]
        >>> # {'P1001': 1}
    """
    conn = connect(db_path)

    basket = {}
    other_baskets = {}
    rows = conn.execute(
        "SELECT customer_id, product_id, quantity FROM basket_items "
        "ORDER BY customer_id, product_id"
    )
    for row in rows:
        if row["customer_id"] == customer_id:
            basket[row["product_id"]] = row["quantity"]
        else:
            other_baskets.setdefault(row["customer_id"], {})[row["product_id"]] = row["quantity"]

    orders = {}
    for row in conn.execute("SELECT id, status, slot FROM orders ORDER BY id"):
        orders[row["id"]] = {"status": row["status"], "slot": row["slot"]}

    claims = {}
    for row in conn.execute("SELECT * FROM claims ORDER BY order_id, product_id, kind"):
        name = f"{row['kind']} {row['order_id']} {row['product_id']}"
        claims[name] = {"problem": row["problem"], "quantity": row["quantity"]}

    conn.close()
    return {"basket": basket, "other_baskets": other_baskets, "orders": orders, "claims": claims}


# UTILITY: build a world at a path you choose, so you can open it with sqlite3 and look inside.
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m pantrybell.world PATH")
    print(f"Built {create_world(Path(sys.argv[1]))}")
