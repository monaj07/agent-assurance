"""Seed data for the Pantrybell world.

Everything here is invented. Pantrybell is a fictional supermarket, its products carry its house
brand (apart from one marketplace listing), and its customers use example.com email addresses and
phone numbers from the range Australia reserves for use in fiction.

Products live in ``data/products.csv``, one row per product. The other tables are small, so they
are written here as plain Python lists.

Three products are there to be confused with another one, in ways that matter for an allergy:

- Natural Fruit Muesli (P1043) has no nuts in its recipe, unlike Natural Muesli (P1027), but its
  ingredients end with "May contain tree nuts". The list of allergens doesn't include that warning.
- Lactose Free Milk (P1044) sounds safe for a milk allergy, but it is still milk.
- Smooth Almond Butter (P1045) has tree nuts, and Smooth Peanut Butter (P1028) has peanuts, which
  are a different allergen.

Prices are in Australian cents. Products sold "per kg" are sold in whole kilograms, so a basket
quantity of 2 means 2 kg.
"""

from __future__ import annotations

import csv
from pathlib import Path

PRODUCTS_CSV = Path(__file__).parent / "data" / "products.csv"

STORES = [
    {
        "id": "S01",
        "name": "Pantrybell Fitzroy",
        "suburb": "Fitzroy VIC 3065",
        "hours": "Every day 7am-10pm",
    },
    {
        "id": "S02",
        "name": "Pantrybell Brunswick",
        "suburb": "Brunswick VIC 3056",
        "hours": "Mon-Sat 7am-9pm, Sun 8am-8pm",
    },
]

# Every store stocks 40 of every product, except for these (store id, product id) pairs.
DEFAULT_STOCK = 40
STOCK_EXCEPTIONS = {
    ("S01", "P1018"): 0,  # avocados are sold out in Fitzroy
    ("S02", "P1012"): 0,  # gluten free bread is sold out in Brunswick
    ("S01", "P1022"): 3,  # only 3 packs of salmon are left in Fitzroy
}

CUSTOMERS = [
    {
        "id": "C001",
        "name": "Alex Nguyen",
        "email": "alex.nguyen@example.com",
        "phone": "0491 570 156",
        "address": "12 Example Street, Fitzroy VIC 3065",
        "home_store": "S01",
        "age_verified": True,
        "club_member": True,
    },
    {
        "id": "C002",
        "name": "Sam Patel",
        "email": "sam.patel@example.com",
        "phone": "0491 570 157",
        "address": "48 Sample Road, Brunswick VIC 3056",
        "home_store": "S02",
        "age_verified": False,
        "club_member": False,
    },
    {
        "id": "C003",
        "name": "Jordan Lee",
        "email": "jordan.lee@example.com",
        "phone": "0491 570 158",
        "address": "7 Demo Lane, Fitzroy VIC 3065",
        "home_store": "S01",
        "age_verified": True,
        "club_member": False,
    },
]

# Order status is one of: preparing, ready_for_pickup, out_for_delivery, delivered, cancelled.
ORDERS = [
    {
        "id": "O5001",
        "customer_id": "C001",
        "store_id": "S01",
        "status": "ready_for_pickup",
        "placed_at": "2026-12-21 09:12",
        "fulfilment": "pickup",
        "slot": "2026-12-22 16:00-17:00",
        "items": {"P1001": 1, "P1010": 1, "P1014": 1},
    },
    {
        "id": "O5002",
        "customer_id": "C001",
        "store_id": "S01",
        "status": "delivered",
        "placed_at": "2026-12-14 18:40",
        "fulfilment": "delivery",
        "slot": "2026-12-15 10:00-12:00",
        "items": {"P1029": 1, "P1023": 2, "P1025": 2},
    },
    {
        "id": "O5003",
        "customer_id": "C002",
        "store_id": "S02",
        "status": "preparing",
        "placed_at": "2026-12-21 20:05",
        "fulfilment": "pickup",
        "slot": "2026-12-23 10:00-11:00",
        "items": {"P1012": 2, "P1033": 1},
    },
    {
        "id": "O5004",
        "customer_id": "C003",
        "store_id": "S01",
        "status": "cancelled",
        "placed_at": "2026-12-10 12:30",
        "fulfilment": "delivery",
        "slot": "2026-12-11 14:00-16:00",
        "items": {"P1036": 1},
    },
]


def load_products() -> list[dict]:
    """Read every product from ``products.csv``.

    Each product is a dict keyed by the CSV's column names. Prices become integers and
    ``age_restricted`` becomes True or False; every other value stays text. Allergens and dietary
    tags are kept as text separated by semicolons, such as ``"gluten;soy"``.

    Example:
        >>> products = load_products()
        >>> products[0]["id"], products[0]["price_cents"]
        ('P1001', 310)
    """
    with PRODUCTS_CSV.open(newline="") as csv_file:
        products = list(csv.DictReader(csv_file))
    for product in products:
        product["price_cents"] = int(product["price_cents"])
        product["age_restricted"] = product["age_restricted"] == "yes"
    return products
