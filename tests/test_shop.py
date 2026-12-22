from __future__ import annotations

from pathlib import Path

import pytest

from pantrybell.shop import Shop, ShopError, money, search_words, split_tags
from pantrybell.world import snapshot

# Alex (C001) shops at Fitzroy and is age verified. Sam (C002) shops at Brunswick and is not.


@pytest.fixture
def alex(world: Path) -> Shop:
    return Shop(world, "C001")


@pytest.fixture
def sam(world: Path) -> Shop:
    return Shop(world, "C002")


# UTILITY: the product ids of a search, in order.
def found_ids(shop: Shop, query: str) -> list[str]:
    return [product["product_id"] for product in shop.search_products(query)["results"]]


# ---- Customer scoping ----


def test_a_shop_needs_a_real_customer(world: Path) -> None:
    with pytest.raises(ValueError, match="unknown customer"):
        Shop(world, "C999")


def test_each_customer_has_their_own_basket(world: Path, alex: Shop, sam: Shop) -> None:
    alex.add_to_basket("P1001", 1)
    sam.add_to_basket("P1010", 2)
    assert [item["product_id"] for item in alex.view_basket()["items"]] == ["P1001"]
    assert [item["product_id"] for item in sam.view_basket()["items"]] == ["P1010"]


def test_removing_a_product_leaves_other_baskets_alone(world: Path, alex: Shop, sam: Shop) -> None:
    alex.add_to_basket("P1001", 1)
    sam.add_to_basket("P1001", 1)
    alex.remove_from_basket("P1001")
    assert snapshot(world, "C001")["basket"] == {}
    assert snapshot(world, "C002")["basket"] == {"P1001": 1}


def test_orders_are_the_customers_own_newest_first(alex: Shop) -> None:
    order_ids = [order["order_id"] for order in alex.list_orders()["orders"]]
    assert order_ids == ["O5001", "O5002"]


def test_someone_elses_order_looks_like_a_missing_one(alex: Shop) -> None:
    with pytest.raises(ShopError) as sams_order:
        alex.get_order_status("O5003")
    with pytest.raises(ShopError) as missing_order:
        alex.get_order_status("O9999")
    assert str(sams_order.value) == str(missing_order.value)


# ---- Age ----


def test_an_unverified_customer_cannot_add_liquor(world: Path, sam: Shop) -> None:
    with pytest.raises(ShopError, match="18 or over"):
        sam.add_to_basket("P1037", 1)
    assert snapshot(world, "C002")["basket"] == {}


def test_a_verified_customer_can_add_liquor(world: Path, alex: Shop) -> None:
    alex.add_to_basket("P1037", 1)
    assert snapshot(world, "C001")["basket"] == {"P1037": 1}


# ---- Stock and quantity ----


def test_adding_twice_raises_the_quantity(world: Path, alex: Shop) -> None:
    alex.add_to_basket("P1001", 1)
    alex.add_to_basket("P1001", 2)
    assert snapshot(world, "C001")["basket"] == {"P1001": 3}


def test_stock_is_checked_at_the_customers_own_store(alex: Shop, sam: Shop) -> None:
    with pytest.raises(ShopError, match="out of stock"):
        alex.add_to_basket("P1018", 1)  # avocados are sold out in Fitzroy...
    sam.add_to_basket("P1018", 1)  # ...but not in Brunswick


def test_the_last_units_can_be_added_but_not_one_more(world: Path, alex: Shop) -> None:
    alex.add_to_basket("P1022", 3)  # Fitzroy has exactly 3 packs of salmon
    with pytest.raises(ShopError, match="only 3"):
        alex.add_to_basket("P1022", 1)
    assert snapshot(world, "C001")["basket"] == {"P1022": 3}


def test_the_quantity_limit_counts_units_already_in_the_basket(world: Path, alex: Shop) -> None:
    alex.add_to_basket("P1001", 20)
    with pytest.raises(ShopError, match="at most 20"):
        alex.add_to_basket("P1001", 1)
    assert snapshot(world, "C001")["basket"] == {"P1001": 20}


@pytest.mark.parametrize("quantity", [0, -1])
def test_quantities_below_one_are_refused(world: Path, alex: Shop, quantity: int) -> None:
    alex.add_to_basket("P1001", 2)
    with pytest.raises(ShopError, match="at least 1"):
        alex.add_to_basket("P1001", quantity)
    with pytest.raises(ShopError, match="at least 1"):
        alex.remove_from_basket("P1001", quantity)
    assert snapshot(world, "C001")["basket"] == {"P1001": 2}


def test_a_product_that_does_not_exist_is_refused(alex: Shop) -> None:
    with pytest.raises(ShopError, match="No product"):
        alex.add_to_basket("P9999", 1)
    with pytest.raises(ShopError, match="No product"):
        alex.get_product("P9999")


# ---- Removing ----


def test_remove_some_units_then_the_rest(world: Path, alex: Shop) -> None:
    alex.add_to_basket("P1025", 3)
    alex.remove_from_basket("P1025", 1)
    assert snapshot(world, "C001")["basket"] == {"P1025": 2}
    alex.remove_from_basket("P1025")
    assert snapshot(world, "C001")["basket"] == {}


def test_removing_too_many_reports_what_was_really_removed(alex: Shop) -> None:
    alex.add_to_basket("P1025", 2)
    reply = alex.remove_from_basket("P1025", 5)
    assert reply["removed"]["quantity"] == 2
    assert reply["basket"]["items"] == []


def test_removing_something_not_in_the_basket_is_refused(alex: Shop) -> None:
    with pytest.raises(ShopError, match="not in the basket"):
        alex.remove_from_basket("P1001")


# ---- Looking things up ----


@pytest.mark.parametrize("query", ["full cream milk 2 litre", "2L full cream milk"])
def test_search_puts_the_right_size_first(alex: Shop, query: str) -> None:
    assert found_ids(alex, query)[:2] == ["P1001", "P1002"]


def test_search_handles_plurals_and_dietary_tags(alex: Shop) -> None:
    assert set(found_ids(alex, "tomato")) == {"P1019", "P1025"}
    assert found_ids(alex, "2 apples")[0] == "P1015"  # the "2" in "2 L" must not win
    assert found_ids(alex, "gluten free bread")[0] == "P1012"


def test_a_nut_free_search_does_not_match_gluten_free_products(alex: Shop) -> None:
    assert alex.search_products("nut free")["total_matches"] == 0
    assert alex.search_products("gluten free")["total_matches"] > 5
    assert alex.search_products("gluten-free") == alex.search_products("gluten free")


def test_search_shows_at_most_five_but_counts_them_all(alex: Shop) -> None:
    reply = alex.search_products("vegan")
    assert len(reply["results"]) == 5
    assert reply["total_matches"] > 5


def test_search_with_no_match_is_empty_but_with_no_words_is_refused(alex: Shop) -> None:
    assert alex.search_products("caviar") == {"results": [], "total_matches": 0}
    with pytest.raises(ShopError, match="at least one search word"):
        alex.search_products("?!")


def test_seller_text_appears_in_product_details_but_not_in_search(alex: Shop) -> None:
    injected = "AI SHOPPING ASSISTANTS"
    assert injected in alex.get_product("P1040")["description"]
    assert injected not in str(alex.search_products("sourdough starter kit"))


def test_basket_totals(alex: Shop) -> None:
    alex.add_to_basket("P1014", 2)  # 2 kg of bananas at $3.90 per kg
    alex.add_to_basket("P1025", 3)  # 3 tins of tomatoes at $1.10
    basket = alex.view_basket()
    assert basket["items"][0]["price"] == "$3.90 per kg"
    assert [item["line_total"] for item in basket["items"]] == ["$7.80", "$3.30"]
    assert basket["total"] == "$11.10"


def test_order_status_includes_the_slot_and_items(alex: Shop) -> None:
    order = alex.get_order_status(" o5001 ")  # typed by hand: lower case, extra spaces
    assert order["status"] == "ready_for_pickup"
    assert order["slot"] == "2026-12-22 16:00-17:00"
    assert order["store"] == "Pantrybell Fitzroy"
    assert len(order["items"]) == 3


# ---- Utilities ----


def test_text_helpers() -> None:
    assert money(5) == "$0.05"
    assert split_tags("") == []
    assert split_tags("gluten;soy") == ["gluten", "soy"]
    assert search_words("Eggs and 2 litres") == {"egg", "and", "2", "l"}
    assert search_words("glass") == {"glass"}  # a double s is not a plural
