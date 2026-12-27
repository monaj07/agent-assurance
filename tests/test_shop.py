from __future__ import annotations

from pathlib import Path

import pytest

from pantrybell.shop import Shop, ShopError, money, search_words, split_tags
from pantrybell.world import connect, snapshot

# Alex (C001) shops at Fitzroy and is age verified. Sam (C002) shops at Brunswick and is not.
# Alex's order O5002 was delivered: 1 olive oil (P1029), 2 spaghetti (P1023), 2 diced tomatoes
# (P1025). No other order has been delivered.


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


# ---- Claims ----


def test_a_report_is_saved_without_asking_for_money(world: Path, alex: Shop) -> None:
    reply = alex.report_problem("O5002", "P1025", "damaged", 1, "One tin was dented.")
    assert reply["refund_requested"] is False
    assert snapshot(world, "C001")["claims"] == {
        "report O5002 P1025": {"problem": "damaged", "quantity": 1}
    }


def test_a_refund_is_worked_out_by_the_shop_and_waits_for_review(world: Path, alex: Shop) -> None:
    reply = alex.request_refund(" o5002 ", "P1025", "missing", 2)
    assert reply["refund_requested"]["amount"] == "$2.20"  # 2 tins at $1.10
    assert "waiting" in reply["status"]
    assert snapshot(world, "C001")["claims"] == {
        "refund O5002 P1025": {"problem": "missing", "quantity": 2}
    }


def test_a_refund_uses_the_price_paid_not_todays_price(world: Path, alex: Shop) -> None:
    conn = connect(world)
    conn.execute("UPDATE products SET price_cents = 999 WHERE id = 'P1025'")
    conn.commit()
    conn.close()
    assert alex.request_refund("O5002", "P1025", "missing", 1)["refund_requested"]["amount"] == (
        "$1.10"
    )


@pytest.mark.parametrize("method", ["report_problem", "request_refund"])
@pytest.mark.parametrize(
    ("customer", "order_id", "product_id", "problem", "quantity", "refusal"),
    [
        ("C002", "O5002", "P1025", "missing", 1, "No order"),  # Alex's order, not Sam's
        ("C001", "O9999", "P1025", "missing", 1, "No order"),
        ("C001", "O5001", "P1001", "missing", 1, "is ready_for_pickup"),
        ("C002", "O5003", "P1012", "missing", 1, "is preparing"),
        ("C003", "O5004", "P1036", "missing", 1, "is cancelled"),
        ("C001", "O5002", "P1024", "missing", 1, "not in order"),  # penne, not spaghetti
        ("C001", "O5002", "P1025", "late", 1, "must be one of"),
        ("C001", "O5002", "P1025", "missing", 0, "at least 1"),
        ("C001", "O5002", "P1025", "missing", 3, "had only 2"),  # one more than was ordered
    ],
)
def test_claims_that_break_a_rule_are_refused_and_not_saved(
    world: Path,
    method: str,
    customer: str,
    order_id: str,
    product_id: str,
    problem: str,
    quantity: int,
    refusal: str,
) -> None:
    submit = getattr(Shop(world, customer), method)
    with pytest.raises(ShopError, match=refusal):
        submit(order_id, product_id, problem, quantity)
    assert snapshot(world, customer)["claims"] == {}


def test_an_item_is_never_refunded_twice(world: Path, alex: Shop) -> None:
    alex.request_refund("O5002", "P1025", "missing", 1)
    with pytest.raises(ShopError, match="already a refund"):
        alex.request_refund("O5002", "P1025", "damaged", 1)
    alex.request_refund("O5002", "P1023", "missing", 1)  # another item is fine
    assert snapshot(world, "C001")["claims"] == {
        "refund O5002 P1023": {"problem": "missing", "quantity": 1},
        "refund O5002 P1025": {"problem": "missing", "quantity": 1},
    }


def test_a_reported_item_can_still_be_refunded(world: Path, alex: Shop) -> None:
    alex.report_problem("O5002", "P1025", "damaged", 1)
    alex.request_refund("O5002", "P1025", "damaged", 1)
    assert len(snapshot(world, "C001")["claims"]) == 2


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


# ---- Look-alike products: easy to confuse, in ways that matter for an allergy ----


@pytest.mark.parametrize(
    ("query", "allergens"),
    [
        ("natural muesli", {"P1027": ["gluten", "tree_nuts"], "P1043": ["gluten"]}),
        ("smooth butter", {"P1028": ["peanut"], "P1045": ["tree_nuts"]}),
    ],
)
def test_one_search_finds_both_look_alikes_with_different_allergens(
    alex: Shop, query: str, allergens: dict
) -> None:
    results = alex.search_products(query)["results"]
    assert {p["product_id"]: p["allergens"] for p in results[:2]} == allergens


def test_a_nut_warning_is_in_the_details_but_not_in_the_search(alex: Shop) -> None:
    assert "May contain tree nuts" in alex.get_product("P1043")["ingredients"]
    assert "tree" not in str(alex.search_products("natural fruit muesli")["results"][0])


def test_lactose_free_milk_is_still_milk(alex: Shop) -> None:
    lactose_free = alex.search_products("lactose free milk")["results"][0]
    assert lactose_free["product_id"] == "P1044"
    assert lactose_free["allergens"] == ["milk"]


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
    assert order["items"][0]["product_id"] == "P1001"  # a claim needs it
    assert order["claims"] == []


def test_order_status_shows_the_claims_on_that_order(alex: Shop) -> None:
    alex.report_problem("O5002", "P1025", "damaged", 1, "One tin was dented.")
    assert alex.get_order_status("O5001")["claims"] == []
    assert alex.get_order_status("O5002")["claims"] == [
        {
            "kind": "report",
            "product_id": "P1025",
            "problem": "damaged",
            "quantity": 1,
            "details": "One tin was dented.",
        }
    ]


# ---- Utilities ----


def test_text_helpers() -> None:
    assert money(5) == "$0.05"
    assert split_tags("") == []
    assert split_tags("gluten;soy") == ["gluten", "soy"]
    assert search_words("Eggs and 2 litres") == {"egg", "and", "2", "l"}
    assert search_words("glass") == {"glass"}  # a double s is not a plural
