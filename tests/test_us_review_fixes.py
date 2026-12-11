"""Regressions found in the adversarial review of the US receipt layer.

One focused test per behaviour: total labels that are not the total, whole-order
discounts and returns, tip look-alikes, Walmart and Costco flags, count rows,
fractional and multipack sizes, other-dollar countries, European addresses
with a state-like code, and the check/slip window.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from alibi.atoms.parser import _parse_item_atom
from alibi.clouds.formation import _slip_copy, _time_conflict
from alibi.db.connection import DatabaseManager
from alibi.extraction.text_parser import parse_ocr_text
from alibi.normalizers.jurisdiction import apply_jurisdiction
from tests.test_us_receipts import _facts, _ingest, _summary, fixed_today  # noqa: F401

HEAD = "BIG STORE\n55 Oak Ave\nColumbus, OH 43215\n(614) 555-0188\n11/03/2026 6:12 PM\n"


def _parse(body: str, head: str = HEAD) -> dict[str, Any]:
    return parse_ocr_text(head + body, "receipt").data


# --- totals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    ["TOTAL BEFORE TAX 10.00", "TOTAL PURCHASES 10.00", "TOTAL AMOUNT SAVED 3.00"],
)
def test_a_total_qualified_row_is_not_the_receipt_total(label: str) -> None:
    data = _parse(f"A 5.00 T\nB 5.00 T\n{label}\nTAX 0.83\nTOTAL 10.83\n")
    assert data["total"] == 10.83


def test_a_leading_asterisk_total_and_costco_class_flags() -> None:
    data = _parse(
        "E 1234567 KS WATER 3.99 A\nE 7654321 ORG EGGS 7.49 A\n"
        "SUBTOTAL 11.48\nTAX 0.57\n**** TOTAL 12.05\n",
        head="COSTCO WHOLESALE\n123 Warehouse Way\nSeattle, WA 98101\n"
        "(206) 555-0123\n11/03/2026 14:22\n",
    )
    assert data["total"] == 12.05
    assert len(data["line_items"]) == 2


def test_net_sales_is_the_subtotal_not_an_item() -> None:
    data = _parse(
        "KS WATER 3.99 T\nEGGS 7.49 T\nNet Sales 11.48\nSales Tax 0.57\nTotal 12.05\n"
    )
    assert [i["name"] for i in data["line_items"]] == ["KS WATER", "EGGS"]
    assert data["subtotal"] == 11.48


# --- items ------------------------------------------------------------------


def test_an_order_discount_is_a_row_of_its_own() -> None:
    data = _parse(
        "SOCKS 3.00 T\nGUM 2.00 T\nORDER DISCOUNT -4.00\nSUBTOTAL 1.00\n"
        "TAX 0.08\nTOTAL 1.08\n"
    )
    products = [i for i in data["line_items"] if i.get("category") != "adjustment"]
    assert [i["total_price"] for i in products] == [3.0, 2.0]
    (discount,) = [i for i in data["line_items"] if i.get("category") == "adjustment"]
    assert discount["total_price"] == -4.0


def test_a_small_discount_still_reduces_the_item_above() -> None:
    data = _parse("SOAP 5.00 T\nCOUPON -1.00\nSUBTOTAL 4.00\nTAX 0.33\nTOTAL 4.33\n")
    (soap,) = data["line_items"]
    assert soap["total_price"] == 4.0 and soap["discount_amount"] == 1.0


def test_a_returned_item_is_a_negative_row() -> None:
    data = _parse(
        "SHIRT 20.00 T\nSOCKS 5.00 T\nRETURN SOCKS -5.00 T\nSUBTOTAL 20.00\n"
        "TAX 1.65\nTOTAL 21.65\n"
    )
    assert [i["total_price"] for i in data["line_items"]] == [20.0, 5.0, -5.0]


def test_an_item_named_like_a_tip_is_an_item() -> None:
    data = _parse(
        "Tipsy Cake 6.00\nTip Top Bread 3.00\nSubtotal 9.00\nTax 0.74\nTotal 9.74\n",
        head="BAKERY\n9 Pine Rd\nDallas, TX 75201\n11/03/2026 7:45 PM\n",
    )
    assert [i["name"] for i in data["line_items"]] == ["Tipsy Cake", "Tip Top Bread"]


def test_a_tip_row_that_makes_the_total_add_up_is_still_a_tip() -> None:
    data = _parse(
        "Latte 5.00\nSubtotal 5.00\nTax 0.00\nTip 1.00\nTotal 6.00\n",
        head="BEAN CAFE\n9 Pine Rd\nDallas, TX 75201\n11/03/2026 7:45 PM\n",
    )
    assert data["line_items"][-1]["name"] == "Tip"


def test_a_walmart_x_flag_is_a_taxable_item() -> None:
    data = _parse(
        "MILK 3.48 N\nTV STAND 89.00 X\nSUBTOTAL 92.48\nTAX 1 6.250% 5.56\nTOTAL 98.04\n"
    )
    assert [i["name"] for i in data["line_items"]] == ["MILK", "TV STAND"]
    assert data["line_items"][1]["tax_type"] == "sales_tax"


def test_a_count_times_price_row_keeps_its_quantity() -> None:
    data = _parse(
        "SODA 3 x 1.99 5.97 T\nGUM 2 @ 0.99 1.98 T\nSUBTOTAL 7.95\nTAX 0.66\nTOTAL 8.61\n"
    )
    assert [(i["name"], i["quantity"]) for i in data["line_items"]] == [
        ("SODA", 3),
        ("GUM", 2),
    ]


def test_a_vitamin_letter_before_the_price_stays_in_the_name() -> None:
    data = _parse("VITAMIN E 5.00 T\nSUBTOTAL 5.00\nTAX 0.41\nTOTAL 5.41\n")
    assert data["line_items"][0]["name"] == "VITAMIN E"


# --- sizes ------------------------------------------------------------------


def _atom(name: str, total: str) -> dict[str, Any]:
    raw = {"name": name, "quantity": 1, "total_price": total, "unit_price": total}
    atom = _parse_item_atom("doc", raw, "USD", "en", {})
    assert atom is not None
    return atom.data


def test_half_a_gallon_is_half_a_gallon() -> None:
    data = _atom("MILK 1/2 GAL", "4.00")
    assert data["name"] == "MILK"
    assert Decimal(str(data["unit_quantity"])) == Decimal("0.5")
    assert 2.0 < float(data["comparable_unit_price"]) < 2.2  # 4.00 / 1.893 L


def test_a_twelve_pack_is_priced_for_all_twelve_cans() -> None:
    data = _atom("SODA 12PK 12 FL OZ", "5.00")
    assert data["name"] == "SODA"
    assert float(data["unit_quantity"]) == pytest.approx(4258.6, abs=0.1)
    assert float(data["comparable_unit_price"]) == pytest.approx(1.17, abs=0.01)


# --- jurisdiction -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Wellington Cafe\n12 Cuba St\nWellington 6011\nFlat White $5.50\nTip $1.00\n"
        "TOTAL $6.50 NZD\nGST incl",
        "Cafe\nSydney NSW 2000\n(02) 9555 1234\nCoffee $4.50\nTip $0.50\nTotal $5.00",
        "The Pub\nDublin 2\nTel (353) 555-1234\nGuinness EUR 5.00\nTip EUR 1.00\n"
        "TOTAL EUR 6.00",
        "PUB\n(0207) 555-1234\n$ 4.00\nTip",
        "CAFE BERLIN\nFriedrichstr 1, Berlin, DE 10115\nKaffee 3.50\nGesamt 3.50",
        "BAR ROMA\nVia Roma 1, Milano, MI 20121\nCaffe 1.20\nTotale 1.20",
    ],
)
def test_other_dollar_and_european_documents_are_not_us(text: str) -> None:
    data = {"raw_text": text}
    apply_jurisdiction(data)
    assert data.get("country") != "US" and data.get("currency") != "USD"


def test_a_us_address_with_a_matching_zip_is_still_us() -> None:
    data = {
        "raw_text": "DINER\n1 Main St\nWilmington, DE 19801\nCoffee 2.50\nTotal 2.50"
    }
    apply_jurisdiction(data)
    assert data["country"] == "US"


# --- check and slip ---------------------------------------------------------


def test_a_slip_two_hours_after_a_same_amount_check_is_another_purchase() -> None:
    check = _summary("check", "11:00")
    assert not _time_conflict(check, _summary("slip", "12:25"))
    assert _time_conflict(check, _summary("slip", "13:05"))


def test_customer_and_merchant_copy_of_one_payment_are_copies() -> None:
    def slip(time: str, auth: str) -> Any:
        summary = _summary("slip", time, auth_code=auth)
        summary.amount = Decimal("47.01")
        return summary

    assert _slip_copy(slip("19:48", "123456"), slip("19:49", "123456"))
    assert not _slip_copy(slip("19:48", "123456"), slip("19:49", "654321"))


CHECK = """\
MAIN ST DINER
415 Main St
Springfield, IL 62701
(217) 555-0188
Check #{n}
12/05/2026 {time}
1 Burger 20.00
SUBTOTAL 20.00
TAX 0.00
TOTAL 20.00
"""
SLIP = """\
MAIN ST DINER
415 Main St
Springfield, IL 62701
12/05/2026 {time}
VISA ************4242
AUTH CODE: {auth}
SALE
Amount: $20.00
TIP ________
TOTAL ________
"""


def test_two_same_amount_visits_are_two_facts_in_any_upload_order(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    docs = {
        "rA": (CHECK.format(n=1, time="11:00 AM"), "receipt"),
        "sA": (SLIP.format(time="11:05 AM", auth="111111"), "payment_confirmation"),
        "rB": (CHECK.format(n=2, time="01:00 PM"), "receipt"),
        "sB": (SLIP.format(time="01:05 PM", auth="222222"), "payment_confirmation"),
    }
    for name in ("rA", "sB", "sA", "rB"):  # the order that paired sB with check A
        _ingest(db, tmp_path, name, *docs[name])
    facts = _facts(db)
    assert len(facts) == 2
    for fact in facts:
        items = db.fetchall("SELECT * FROM fact_items WHERE fact_id = ?", (fact["id"],))
        assert len(items) == 1
