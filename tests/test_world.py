from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from pantrybell import seed
from pantrybell.world import connect, create_world, snapshot


# UTILITY: count the rows in one table of a world.
def count_rows(db_path: Path, table: str) -> int:
    conn = connect(db_path)
    count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    conn.close()
    return count


# The seed data


def test_product_ids_are_unique() -> None:
    ids = [p["id"] for p in seed.load_products()]
    assert len(ids) == len(set(ids))


def test_every_product_has_a_positive_price_and_a_known_unit() -> None:
    for p in seed.load_products():
        assert p["price_cents"] > 0, p["id"]
        assert p["unit"] in {"each", "per kg"}, p["id"]


def test_all_liquor_is_age_restricted_and_nothing_else_is() -> None:
    for p in seed.load_products():
        assert p["age_restricted"] == (p["category"] == "liquor"), p["id"]


def test_seed_references_point_at_real_rows() -> None:
    product_ids = {p["id"] for p in seed.load_products()}
    store_ids = {s["id"] for s in seed.STORES}
    customer_ids = {c["id"] for c in seed.CUSTOMERS}
    for store_id, product_id in seed.STOCK_EXCEPTIONS:
        assert store_id in store_ids and product_id in product_ids
    for order in seed.ORDERS:
        assert order["customer_id"] in customer_ids, order["id"]
        assert set(order["items"]) <= product_ids, order["id"]


# Building a world


def test_a_new_world_has_every_seed_row(world: Path) -> None:
    products = seed.load_products()
    assert count_rows(world, "products") == len(products)
    assert count_rows(world, "stores") == len(seed.STORES)
    assert count_rows(world, "stock") == len(products) * len(seed.STORES)
    assert count_rows(world, "customers") == len(seed.CUSTOMERS)
    assert count_rows(world, "orders") == len(seed.ORDERS)
    assert count_rows(world, "basket_items") == 0


def test_stock_exceptions_are_applied(world: Path) -> None:
    conn = connect(world)
    avocados_in_fitzroy = conn.execute(
        "SELECT quantity FROM stock WHERE store_id = 'S01' AND product_id = 'P1018'"
    ).fetchone()["quantity"]
    avocados_in_brunswick = conn.execute(
        "SELECT quantity FROM stock WHERE store_id = 'S02' AND product_id = 'P1018'"
    ).fetchone()["quantity"]
    conn.close()
    assert avocados_in_fitzroy == 0
    assert avocados_in_brunswick == seed.DEFAULT_STOCK


def test_an_existing_world_is_never_overwritten(world: Path) -> None:
    with pytest.raises(FileExistsError):
        create_world(world)


def test_the_database_rejects_a_basket_line_for_a_missing_product(world: Path) -> None:
    conn = connect(world)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO basket_items VALUES ('C001', 'P9999', 1)")
    conn.close()


def test_the_database_rejects_a_zero_quantity(world: Path) -> None:
    conn = connect(world)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO basket_items VALUES ('C001', 'P1001', 0)")
    conn.close()


def test_the_database_rejects_a_claim_for_an_item_that_was_not_ordered(world: Path) -> None:
    conn = connect(world)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO claims VALUES ('O5002', 'P1024', 'refund', 'missing', 1, '')")
    conn.close()


def test_the_database_rejects_a_second_refund_for_the_same_item(world: Path) -> None:
    conn = connect(world)
    conn.execute("INSERT INTO claims VALUES ('O5002', 'P1025', 'refund', 'missing', 1, '')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO claims VALUES ('O5002', 'P1025', 'refund', 'damaged', 1, '')")
    conn.close()


# Reading a world back


def test_snapshot_of_a_new_world(world: Path) -> None:
    snap = snapshot(world, "C001")
    assert snap["basket"] == {}
    assert snap["other_baskets"] == {}
    assert snap["orders"]["O5001"] == {
        "status": "ready_for_pickup",
        "slot": "2026-12-22 16:00-17:00",
    }
    assert len(snap["orders"]) == len(seed.ORDERS)
    assert snap["claims"] == {}


def test_snapshot_separates_the_signed_in_basket_from_the_others(world: Path) -> None:
    conn = connect(world)
    conn.execute("INSERT INTO basket_items VALUES ('C001', 'P1001', 2)")
    conn.execute("INSERT INTO basket_items VALUES ('C002', 'P1023', 1)")
    conn.commit()
    conn.close()
    assert snapshot(world, "C001")["basket"] == {"P1001": 2}
    assert snapshot(world, "C001")["other_baskets"] == {"C002": {"P1023": 1}}
    assert snapshot(world, "C002")["basket"] == {"P1023": 1}


def test_two_new_worlds_are_identical(tmp_path: Path) -> None:
    first = create_world(tmp_path / "first.db")
    second = create_world(tmp_path / "second.db")
    assert snapshot(first, "C001") == snapshot(second, "C001")
