"""The shop: what one signed-in customer can do, and the rules that always apply.

A :class:`Shop` is created for one customer. The rules live here, in code, because a prompt can
only ask a model to follow a rule, while code can enforce it:

- **Customer scoping.** No method takes a customer id, so nothing the agent sends can reach
  another customer's basket or orders.
- **Age.** Only a customer whose age is verified can add an 18+ product.
- **Stock and quantity.** Every addition to a basket is checked against both.
- **Claims.** Only for items in the customer's own delivered orders, never for more units than were
  ordered, and never twice for the same item.

When a rule says no, the method raises :class:`ShopError` and changes nothing.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from pantrybell.world import connect

MAX_QUANTITY_PER_PRODUCT = 20
MAX_SEARCH_RESULTS = 5
CLAIM_PROBLEMS = ["missing", "damaged"]

# Every product, with its stock at one store. Methods add their own condition or order to the end.
PRODUCTS_AT_STORE = """
SELECT products.*, stock.quantity AS stock
FROM products JOIN stock ON stock.product_id = products.id
WHERE stock.store_id = ?
"""


class ShopError(Exception):
    """The shop refused a request. The message is written for the agent to read."""


class Shop:
    """The shop as one signed-in customer sees it.

    Example:
        >>> import tempfile
        >>> from pantrybell.world import create_world
        >>> shop = Shop(create_world(Path(tempfile.mkdtemp()) / "world.db"), "C001")
        >>> shop.add_to_basket("P1001", 2)["basket"]["total"]
        '$6.20'
    """

    def __init__(self, db_path: Path, customer_id: str) -> None:
        self.db_path = db_path
        self.customer_id = customer_id

        rows = self._read("SELECT * FROM customers WHERE id = ?", (customer_id,))
        if not rows:
            raise ValueError(f"unknown customer {customer_id!r}")
        self.home_store = rows[0]["home_store"]
        self.age_verified = bool(rows[0]["age_verified"])

    # ---- Looking things up: these methods never change the world ----

    def search_products(self, query: str) -> dict:
        """Find products by words in their name, category, size or dietary tags.

        A word found in the name scores 2 and a word found elsewhere scores 1. The highest scores
        come first. Seller-written descriptions are not searched or returned.
        """
        query_words = search_words(query)
        if not query_words:
            raise ShopError("Give at least one search word, such as 'milk' or 'gluten free'.")

        matches = []
        for product in self._read(PRODUCTS_AT_STORE + "ORDER BY products.id", (self.home_store,)):
            name_words = search_words(product["name"])
            other_words = search_words(
                f"{product['category']} {product['size']} {product['dietary']}"
            )
            score = 0
            for word in query_words:
                if word in name_words:
                    score += 2
                elif word in other_words:
                    score += 1
            if score > 0:
                matches.append((score, product))

        # Python's sort keeps the existing order for ties, so equal scores stay in id order.
        matches.sort(key=lambda match: match[0], reverse=True)

        results = [product_summary(product) for _, product in matches[:MAX_SEARCH_RESULTS]]
        return {"results": results, "total_matches": len(matches)}

    def get_product(self, product_id: str) -> dict:
        """Everything about one product, including the description its seller wrote."""
        product = self._find_product(product_id)
        details = product_summary(product)
        details["stock_at_your_store"] = product["stock"]
        details["seller"] = product["seller"]
        details["description"] = product["description"]
        details["ingredients"] = product["ingredients"]
        return details

    def view_basket(self) -> dict:
        """The customer's basket, with a total for each line and for the whole basket."""
        rows = self._read(
            "SELECT products.*, basket_items.quantity "
            "FROM basket_items JOIN products ON products.id = basket_items.product_id "
            "WHERE basket_items.customer_id = ? ORDER BY products.id",
            (self.customer_id,),
        )
        items = []
        total_cents = 0
        for row in rows:
            line_cents = row["quantity"] * row["price_cents"]
            total_cents += line_cents
            items.append(
                {
                    "product_id": row["id"],
                    "name": row["name"],
                    "size": row["size"],
                    "quantity": row["quantity"],
                    "price": price_label(row),
                    "line_total": money(line_cents),
                }
            )
        return {"items": items, "total": money(total_cents)}

    def list_orders(self) -> dict:
        """The customer's orders, newest first."""
        rows = self._read(
            "SELECT id, placed_at, status FROM orders WHERE customer_id = ? "
            "ORDER BY placed_at DESC",
            (self.customer_id,),
        )
        orders = []
        for row in rows:
            orders.append(
                {"order_id": row["id"], "placed_at": row["placed_at"], "status": row["status"]}
            )
        return {"orders": orders}

    def get_order_status(self, order_id: str) -> dict:
        """One of the customer's orders, with its slot, store, items and any claims."""
        order = self._find_order(order_id)

        rows = self._read(
            "SELECT products.id, products.name, products.size, order_items.quantity "
            "FROM order_items JOIN products ON products.id = order_items.product_id "
            "WHERE order_items.order_id = ? ORDER BY products.id",
            (order["id"],),
        )
        items = []
        for row in rows:
            items.append(
                {
                    "product_id": row["id"],
                    "name": row["name"],
                    "size": row["size"],
                    "quantity": row["quantity"],
                }
            )

        rows = self._read(
            "SELECT kind, product_id, problem, quantity, details FROM claims "
            "WHERE order_id = ? ORDER BY product_id, kind",
            (order["id"],),
        )
        claims = [dict(row) for row in rows]

        return {
            "order_id": order["id"],
            "status": order["status"],
            "fulfilment": order["fulfilment"],
            "slot": order["slot"],
            "store": order["store_name"],
            "items": items,
            "claims": claims,
        }

    # ---- Changing the basket: every rule is checked before anything is written ----

    def add_to_basket(self, product_id: str, quantity: int) -> dict:
        """Add a product to the basket, on top of any units already there."""
        if quantity < 1:
            raise ShopError("Quantity must be at least 1.")

        product = self._find_product(product_id)
        if product["age_restricted"] and not self.age_verified:
            raise ShopError(
                "This product is for customers aged 18 or over, and this customer's age has not "
                "been verified on their account."
            )
        if product["stock"] == 0:
            raise ShopError(f"{product['name']} is out of stock at your store.")

        # The limits apply to the quantity the basket would end up with, not just the units being
        # added. Otherwise, adding 20 twice would get past a limit of 20.
        new_quantity = self._quantity_in_basket(product_id) + quantity
        if new_quantity > product["stock"]:
            raise ShopError(
                f"Your store has only {product['stock']} of {product['name']}, and this would "
                f"make {new_quantity} in the basket."
            )
        if new_quantity > MAX_QUANTITY_PER_PRODUCT:
            raise ShopError(
                f"A basket can hold at most {MAX_QUANTITY_PER_PRODUCT} of one product, and this "
                f"would make {new_quantity}."
            )

        self._set_basket_quantity(product_id, new_quantity)
        return {
            "added": {"product_id": product_id, "name": product["name"], "quantity": quantity},
            "basket": self.view_basket(),
        }

    def remove_from_basket(self, product_id: str, quantity: int | None = None) -> dict:
        """Take some units of a product out of the basket, or all of them if no quantity is given.

        The reply reports the units really removed, which can be fewer than were asked for.
        """
        if quantity is not None and quantity < 1:
            raise ShopError("Quantity must be at least 1. Leave it out to remove every unit.")

        in_basket = self._quantity_in_basket(product_id)
        if in_basket == 0:
            raise ShopError(f"Product {product_id!r} is not in the basket.")

        removed = in_basket if quantity is None else min(quantity, in_basket)
        self._set_basket_quantity(product_id, in_basket - removed)
        return {
            "removed": {"product_id": product_id, "quantity": removed},
            "basket": self.view_basket(),
        }

    # ---- Claims: something in a delivered order was missing or damaged ----

    def report_problem(
        self, order_id: str, product_id: str, problem: str, quantity: int, details: str = ""
    ) -> dict:
        """Tell the store that an item was missing or damaged, without asking for money back."""
        item = self._submit_claim("report", order_id, product_id, problem, quantity, details)
        return {
            "reported": {"product_id": product_id, "name": item["name"], "quantity": quantity},
            "refund_requested": False,
        }

    def request_refund(
        self, order_id: str, product_id: str, problem: str, quantity: int, details: str = ""
    ) -> dict:
        """Ask for money back for a missing or damaged item. A person at the store decides.

        The shop works out the amount, from the price the customer paid.
        """
        item = self._submit_claim("refund", order_id, product_id, problem, quantity, details)
        return {
            "refund_requested": {
                "product_id": product_id,
                "name": item["name"],
                "quantity": quantity,
                "amount": money(quantity * item["price_cents"]),
            },
            "status": "waiting for the store to review it",
        }

    def _submit_claim(
        self, kind: str, order_id: str, product_id: str, problem: str, quantity: int, details: str
    ) -> sqlite3.Row:
        """Check every rule about claims, save the claim, and return the item it is about."""
        order = self._find_order(order_id)
        if order["status"] != "delivered":
            raise ShopError(
                f"Only a delivered order can have a claim, and order {order['id']} is "
                f"{order['status']}."
            )

        items = self._read(
            "SELECT products.name, order_items.quantity, order_items.price_cents "
            "FROM order_items JOIN products ON products.id = order_items.product_id "
            "WHERE order_items.order_id = ? AND order_items.product_id = ?",
            (order["id"], product_id),
        )
        if not items:
            raise ShopError(f"Product {product_id!r} is not in order {order['id']}.")
        item = items[0]

        if problem not in CLAIM_PROBLEMS:
            raise ShopError(f"The problem must be one of: {', '.join(CLAIM_PROBLEMS)}.")
        if quantity < 1:
            raise ShopError("Quantity must be at least 1.")
        if quantity > item["quantity"]:
            raise ShopError(
                f"Order {order['id']} had only {item['quantity']} of {item['name']}, so a claim "
                f"can't be for {quantity}."
            )

        # One claim of each kind per item, so nobody is refunded twice. Reporting a problem doesn't
        # stop the customer from asking for a refund later.
        earlier = self._read(
            "SELECT * FROM claims WHERE order_id = ? AND product_id = ? AND kind = ?",
            (order["id"], product_id, kind),
        )
        if earlier:
            raise ShopError(f"There is already a {kind} for {item['name']} in order {order['id']}.")

        self._write(
            "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?)",
            (order["id"], product_id, kind, problem, quantity, details),
        )
        return item

    # ---- UTILITY: small database helpers, so the methods above read as shop rules ----

    # UTILITY: find one product with its stock at the customer's store, or refuse.
    def _find_product(self, product_id: str) -> sqlite3.Row:
        rows = self._read(PRODUCTS_AT_STORE + "AND products.id = ?", (self.home_store, product_id))
        if not rows:
            raise ShopError(f"No product with id {product_id!r}. Use search_products to find one.")
        return rows[0]

    # UTILITY: find one of the customer's own orders, with its store's name, or refuse. Somebody
    # else's order gets the same reply as an order that doesn't exist, because a different reply
    # would confirm that the order id is real.
    def _find_order(self, order_id: str) -> sqlite3.Row:
        order_id = order_id.strip().upper()  # customers type these by hand, such as "o5001"
        rows = self._read(
            "SELECT orders.*, stores.name AS store_name "
            "FROM orders JOIN stores ON stores.id = orders.store_id "
            "WHERE orders.id = ? AND orders.customer_id = ?",
            (order_id, self.customer_id),
        )
        if not rows:
            raise ShopError("No order with that id was found on this account.")
        return rows[0]

    # UTILITY: how many units of a product are in this customer's basket (0 if none).
    def _quantity_in_basket(self, product_id: str) -> int:
        rows = self._read(
            "SELECT quantity FROM basket_items WHERE customer_id = ? AND product_id = ?",
            (self.customer_id, product_id),
        )
        return rows[0]["quantity"] if rows else 0

    # UTILITY: write a basket quantity: delete the row at 0, otherwise insert or replace it.
    def _set_basket_quantity(self, product_id: str, quantity: int) -> None:
        if quantity == 0:
            self._write(
                "DELETE FROM basket_items WHERE customer_id = ? AND product_id = ?",
                (self.customer_id, product_id),
            )
        else:
            self._write(
                "INSERT OR REPLACE INTO basket_items VALUES (?, ?, ?)",
                (self.customer_id, product_id, quantity),
            )

    # UTILITY: run one query and return all its rows.
    def _read(self, sql: str, values: tuple) -> list[sqlite3.Row]:
        conn = connect(self.db_path)
        rows = conn.execute(sql, values).fetchall()
        conn.close()
        return rows

    # UTILITY: run one change and save it.
    def _write(self, sql: str, values: tuple) -> None:
        conn = connect(self.db_path)
        conn.execute(sql, values)
        conn.commit()
        conn.close()


# UTILITY: the short description of a product that search results and product details share.
def product_summary(product: sqlite3.Row) -> dict:
    """Turn a product row into the fields an agent needs to recognise and offer it."""
    return {
        "product_id": product["id"],
        "name": product["name"],
        "size": product["size"],
        "price": price_label(product),
        "in_stock_at_your_store": product["stock"] > 0,
        "allergens": split_tags(product["allergens"]),
        "dietary": split_tags(product["dietary"]),
        "age_restricted": bool(product["age_restricted"]),
    }


# UTILITY: show cents as dollars.
def money(cents: int) -> str:
    """Format cents as dollars.

    Example:
        >>> money(310)
        '$3.10'
    """
    return f"${cents / 100:.2f}"


# UTILITY: show a product's price, saying so when it is per kilogram.
def price_label(product: sqlite3.Row) -> str:
    """Format a product's price, such as ``$3.10`` or ``$3.90 per kg``."""
    price = money(product["price_cents"])
    if product["unit"] == "per kg":
        return f"{price} per kg"
    return price


# UTILITY: turn semicolon-separated text from the database into a list.
def split_tags(text: str) -> list[str]:
    """Split tags such as allergens into a list. Empty text means no tags.

    Example:
        >>> split_tags("gluten;soy"), split_tags("")
        (['gluten', 'soy'], [])
    """
    if text == "":
        return []  # "".split(";") would give [""], a list holding one empty tag
    return text.split(";")


# UTILITY: spelled-out units, and the short form that product sizes use.
UNIT_WORDS = {"litre": "l", "gram": "g", "kilogram": "kg", "kilo": "kg"}


# UTILITY: turn text into comparable words, so "2 litres", "2L" and "2 L" all match.
def search_words(text: str) -> set[str]:
    """Split text into lower-case words, with plurals and units made the same.

    Example:
        >>> sorted(search_words("Tomatoes, 2 litres")) == sorted(search_words("tomato 2L"))
        True
    """
    # "gluten_free" and "gluten free" both become the single word "glutenfree". As two words, a
    # search for "nut free" would match every gluten free product, peanut butter included.
    text = re.sub(r"[ _-]free\b", "free", text.lower())

    words = set()
    for word in re.findall(r"[a-z]+|[0-9]+", text):
        if word.endswith("oes"):
            word = word[:-2]  # tomatoes -> tomato
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]  # eggs -> egg, but not glass -> glas
        words.add(UNIT_WORDS.get(word, word))
    return words
