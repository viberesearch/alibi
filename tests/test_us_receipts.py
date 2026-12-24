"""United States receipts and invoices, end to end.

The documents are synthetic OCR texts (``tests/us_corpus.py``): grocery,
pharmacy, gas, restaurant check, card slips, gratuity included, coffee with a
printed tip, hotel folio, ride-share e-mail and an online invoice. Each test
covers one behaviour; the adversarial cases are the look-alikes a US document
can be mistaken for (Canada, Cyprus, Germany, a European date order).
"""

from __future__ import annotations

import datetime as dt
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from alibi.atoms.parser import _calculate_comparable_price, _parse_item_atom
from alibi.clouds.collapse import is_non_product_name
from alibi.db.connection import DatabaseManager
from alibi.db.models import DocumentType
from alibi.extraction import apple_vision
from alibi.extraction.text_parser import (
    _is_non_item_line,
    classify_ocr_text,
    filter_pollution_items,
    parse_ocr_text,
)
from alibi.extraction.us_receipt import is_tip_table, us_tax_rate
from alibi.normalizers.dates import disambiguate_date, us_date_from_text
from alibi.normalizers.jurisdiction import (
    apply_jurisdiction,
    foreign_printed_currency,
    infer_jurisdiction_with_basis,
    is_us_text,
)
from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash
from alibi.processing.trip_context import apply_trip_context
from alibi.services.fx import stamp_fact_rate
from alibi.services.reconcile import reconcile_fact
from tests import us_corpus as C

TODAY = date(2026, 12, 20)


class _FakeDate(dt.date):
    """``date.today()`` after the documents' dates (their 2-year window moves)."""

    @classmethod
    def today(cls) -> _FakeDate:
        return cls(TODAY.year, TODAY.month, TODAY.day)


@pytest.fixture
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alibi.processing.pipeline.date", _FakeDate)


def _parse(text: str, doc_type: str = "receipt") -> dict[str, Any]:
    return dict(parse_ocr_text(text, doc_type=doc_type).data)


def _items(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {i["name"]: i for i in data["line_items"]}


def _sum(data: dict[str, Any]) -> float:
    return round(sum(float(i["total_price"]) for i in data["line_items"]), 2)


def _ingest(
    db: DatabaseManager,
    tmp_path: Path,
    name: str,
    text: str,
    doc_type: str = "receipt",
) -> None:
    """Parse OCR text as the pipeline does and ingest it (Phase A and B)."""
    src = tmp_path / "inbox" / f"{name}.jpg"
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(b"synthetic-" + name.encode())
    result = parse_ocr_text(text, doc_type=doc_type)
    data = dict(result.data)
    data["raw_text"] = text
    data["_pipeline"] = "parser_only"
    data["_parser_confidence"] = result.confidence
    outcome = ProcessingPipeline(db)._post_extraction_pipeline(
        db, src, compute_file_hash(src), None, DocumentType(doc_type), data
    )
    assert outcome.success, outcome.error


def _facts(db: DatabaseManager) -> list[dict[str, Any]]:
    return [dict(r) for r in db.fetchall("SELECT * FROM facts ORDER BY total_amount")]


def _fact_items(db: DatabaseManager, fact_id: str) -> dict[str, dict[str, Any]]:
    return {
        r["name"]: dict(r)
        for r in db.fetchall("SELECT * FROM fact_items WHERE fact_id = ?", (fact_id,))
    }


# ---------------------------------------------------------------------------
# Country and currency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(C.DOCS))
def test_every_us_document_is_us_and_usd(name: str) -> None:
    data = {"raw_text": C.DOCS[name]["text"]}
    apply_jurisdiction(data)
    assert (data["country"], data["currency"]) == ("US", "USD")
    assert data["country_basis"] == "document"


def test_state_and_zip_name_the_country_before_a_place_token() -> None:
    # Waterloo (IA) and Girne (a kebab house in Houston) are Canadian and
    # North Cypriot place names; "Canada Dry" and "PST" are not Canada either.
    for text in (
        C.US_LOOKALIKE,
        "GIRNE KEBAB HOUSE\n5 Main St\nHouston, TX 77002\n$12.50",
        "VANCOUVER CAFE\n9 Pine St\nVancouver, WA 98660\nTotal $5.00",
    ):
        assert infer_jurisdiction_with_basis({"raw_text": text}) == ("US", "document")
    assert infer_jurisdiction_with_basis({"raw_text": C.CANADA})[0] == "CA"


def test_canadian_postal_code_is_canada_not_us() -> None:
    text = "CAFE\n100 Main St\nVancouver, BC V6B 1A1\n(604) 555-0100\nTotal $5.00"
    assert infer_jurisdiction_with_basis({"raw_text": text}) == ("CA", "document")
    data = {"raw_text": text}
    apply_jurisdiction(data)
    assert data["currency"] == "CAD"


def test_pst_time_zone_is_not_the_provincial_tax() -> None:
    text = "SHOP\n(415) 555-0100\n10:30 PM PST\nTOTAL $5.00\nSALES TAX 0.40"
    assert infer_jurisdiction_with_basis({"raw_text": text})[0] == "US"


def test_european_postcode_after_a_state_like_code_stays_european() -> None:
    assert infer_jurisdiction_with_basis(
        {"raw_text": "SHOP\nBerlin, DE 10115\nSumme 5,00 EUR"}
    ) == ("DE", "document")
    # The same shape with a dollar price is Delaware.
    text = "SHOP\nWilmington, DE 19801\nTotal $5.00"
    assert infer_jurisdiction_with_basis({"raw_text": text})[0] == "US"


def test_cypriot_receipt_with_a_dollar_misread_is_not_us() -> None:
    text = (
        "ALPHAMEGA\nTEL: 80080022\nYour cashier today was KATERINA\n"
        "HUMMUS 0.408 pce$9.99 4.08 D\nTOTAL 4.08\nΦΠΑ 19%"
    )
    assert infer_jurisdiction_with_basis({"raw_text": text})[0] == "CY"


def test_format_alone_needs_two_signals_and_a_us_area_code() -> None:
    us = "SOME SHOP\n(415) 555-0100\nTOTAL $5.00\nTIP 1.00"
    canada = "SOME SHOP\n(416) 555-0100\nTOTAL $5.00\nTIP 1.00"
    assert infer_jurisdiction_with_basis({"raw_text": us})[0] == "US"
    assert infer_jurisdiction_with_basis({"raw_text": canada})[0] is None
    assert infer_jurisdiction_with_basis({"raw_text": "SHOP\nTOTAL $5.00"})[0] is None


def test_is_us_text() -> None:
    assert is_us_text(C.GROCERY)
    assert not is_us_text("LIDL\nLimassol\nΦΠΑ 19%\nTOTAL 5,00")


def test_us_dollar_receipt_stays_out_of_a_cypriot_trip() -> None:
    ext = {"raw_text": "SALE $12.00\nVISA ****4242", "date": "2026-12-18"}
    assert foreign_printed_currency(ext, "CY") == "USD"
    assert foreign_printed_currency(ext, "US") is None

    class _Neighbours:
        def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
            return [{"country": "CY"}, {"country": "CY"}]

    ext["document_type"] = "receipt"
    apply_trip_context(_Neighbours(), ext)  # type: ignore[arg-type]
    assert ext.get("country") != "CY"


def test_a_cypriot_receipt_stays_out_of_a_us_trip() -> None:
    ext = {"raw_text": "KAFENEIO\nTOTAL EUR 4,50", "date": "2026-12-18"}
    ext["document_type"] = "receipt"

    class _Neighbours:
        def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
            return [{"country": "US"}, {"country": "US"}]

    apply_trip_context(_Neighbours(), ext)  # type: ignore[arg-type]
    assert ext.get("country") != "US"


def test_a_bare_slip_follows_a_us_trip() -> None:
    ext = {"raw_text": "SALE 12.00\nVISA ****4242", "date": "2026-12-18"}
    ext["document_type"] = "payment_confirmation"

    class _Neighbours:
        def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
            return [{"country": "US"}, {"country": "US"}]

    apply_trip_context(_Neighbours(), ext)  # type: ignore[arg-type]
    assert (ext["country"], ext["currency"], ext["country_basis"]) == (
        "US",
        "USD",
        "trip",
    )


# ---------------------------------------------------------------------------
# Dates and times
# ---------------------------------------------------------------------------


def test_numeric_date_is_month_first() -> None:
    assert _parse(C.GROCERY)["date"] == "2026-12-05"  # 12/05/2026
    assert _parse(C.GROCERY_CASH)["date"] == "2026-12-05"  # 12/05/26
    assert _parse(C.PHARMACY)["date"] == "2026-12-18"  # 12/18/2026 (unambiguous)


def test_month_name_dates_and_clock_times() -> None:
    assert _parse(C.GAS)["date"] == "2026-12-18"  # Dec 18, 2026
    assert _parse(C.GAS)["time"] == "18:21"  # 6:21 PM
    assert _parse(C.COFFEE_TIP)["time"] == "08:15"  # 8:15 AM
    assert _parse(C.GROCERY)["time"] == "15:47"
    assert _parse(C.ONLINE_INVOICE, "invoice")["issue_date"] == "2026-12-12"


def test_invoice_due_date_is_month_first() -> None:
    text = C.ONLINE_INVOICE + "Payment due: 01/02/2027\n"
    assert _parse(text, "invoice")["due_date"] == "2027-01-02"


def test_a_cypriot_date_stays_day_first() -> None:
    text = "SUPERMARKET\nLimassol\nΦΠΑ 19%\nDate: 12/05/2026 10:00\nTOTAL 5,00"
    assert _parse(text)["date"] == "2026-05-12"


def test_an_impossible_month_first_date_falls_back_to_day_first() -> None:
    text = C.GROCERY.replace("12/05/2026", "18/12/2026")
    assert _parse(text)["date"] == "2026-12-18"


def test_us_document_ambiguity_never_prefers_the_day_first_reading() -> None:
    parsed = date(2026, 5, 12)  # the day-first reading of "12/05/2026"
    for file_date in (date(2026, 5, 13), None):
        assert disambiguate_date(
            parsed, "12/05/2026", file_date=file_date, country="US"
        ) == date(2026, 12, 5)
    # Canada prints both orders: the proximity rules still decide there.
    assert disambiguate_date(
        parsed, "12/05/2026", file_date=date(2026, 5, 13), country="CA"
    ) == date(2026, 5, 12)


def test_a_model_date_in_day_first_order_is_corrected_from_the_text() -> None:
    text = "Total\n12/05/2026 03:47 PM"
    assert us_date_from_text(date(2026, 5, 12), text) == date(2026, 12, 5)
    # Already month-first, or printed both ways: kept.
    assert us_date_from_text(date(2026, 12, 5), text) == date(2026, 12, 5)
    both = text + "\n05/12/2026"
    assert us_date_from_text(date(2026, 5, 12), both) == date(2026, 5, 12)


def test_validation_reads_the_raw_dates_month_first_for_us() -> None:
    pipeline = ProcessingPipeline.__new__(ProcessingPipeline)
    text = "12/18/2026 and 12/05/2026"
    # day-first reading drops 12/18; the model's Dec 18 must not be "corrected"
    assert pipeline._validate_date(date(2026, 12, 18), text, month_first=True)


def test_printed_meridiem_is_applied_on_the_llm_path_too() -> None:
    from alibi.extraction.text_parser import finalize_time

    extracted: dict[str, Any] = {"time": "03:47"}
    finalize_time(extracted, "12/05/2026 03:47 PM")
    assert extracted["time"] == "15:47"
    extracted = {"time": "12:05"}
    finalize_time(extracted, "12:05 AM")
    assert extracted["time"] == "00:05"


# ---------------------------------------------------------------------------
# Grocery
# ---------------------------------------------------------------------------


def test_grocery_items_sum_to_the_subtotal_and_tax_is_not_an_item() -> None:
    data = _parse(C.GROCERY)
    names = [i["name"] for i in data["line_items"]]
    assert not any("TAX" in n or "SUBTOTAL" in n or "TOTAL" in n for n in names)
    assert data["subtotal"] == 47.04
    assert _sum(data) == 47.04
    assert round(data["subtotal"] + data["tax"], 2) == data["total"] == 48.46
    assert (data["tax_type"], data["tax_rate"]) == ("sales_tax", 8.875)


def test_weighed_and_counted_rows() -> None:
    items = _items(_parse(C.GROCERY))
    bananas = items["ORGANIC BANANAS"]  # name row, then "1.27 lb @ 0.79/lb 1.00"
    assert (bananas["unit_raw"], bananas["unit_quantity"]) == ("lb", 1.27)
    assert (bananas["unit_price"], bananas["total_price"]) == (0.79, 1.0)
    chicken = items["CHICKEN BREAST"]
    assert (chicken["unit_quantity"], chicken["total_price"]) == (2.31, 6.91)
    yogurt = items["GREEK YOGURT 32 OZ"]  # "2 @ 3.99 7.98"
    assert (yogurt["quantity"], yogurt["unit_price"], yogurt["total_price"]) == (
        2,
        3.99,
        7.98,
    )


def test_weight_detail_on_the_row_after_the_priced_name() -> None:
    text = C.GROCERY_CASH.replace(
        "BANANAS 1.27 lb @ 0.79/lb 1.00 F",
        "BANANAS 1.00 F\n1.27 lb @ 0.79/lb",
    )
    bananas = _items(_parse(text))["BANANAS"]
    assert (bananas["unit_quantity"], bananas["unit_price"]) == (1.27, 0.79)
    assert bananas["total_price"] == 1.0


def test_savings_are_a_discount_of_the_item_above() -> None:
    cheddar = _items(_parse(C.GROCERY))["CHEDDAR SHARP 8 OZ"]
    assert cheddar["discount_amount"] == 3.5
    assert cheddar["total_price"] == 3.5  # 2 @ 3.50 less BOGO -3.50


def test_trailing_minus_and_coupon_rows_are_discounts() -> None:
    text = C.GROCERY_CASH.replace(
        "PAPER TOWELS 6 RL 9.99 T", "PAPER TOWELS 6 RL 9.99 T\nSTORE COUPON 1.00-"
    ).replace("SUBTOTAL 15.28", "SUBTOTAL 14.28")
    towels = _items(_parse(text))["PAPER TOWELS 6 RL"]
    assert (towels["total_price"], towels["discount_amount"]) == (8.99, 1.0)


def test_bottle_deposit_is_a_fee_item() -> None:
    crv = _items(_parse(C.GROCERY))["CRV DEPOSIT"]
    assert (crv["category"], crv["subcategory"]) == ("adjustment", "fee")
    assert crv["total_price"] == 0.6


def test_tax_flags_set_the_item_tax_type() -> None:
    items = _items(_parse(C.GROCERY))
    assert items["PAPER TOWELS 6 RL"]["tax_type"] == "sales_tax"
    assert items["PAPER TOWELS 6 RL"]["tax_rate"] == 8.875
    assert items["WHOLE MILK 1 GAL"]["tax_type"] == "exempt"
    assert "T" not in items["PAPER TOWELS 6 RL"]["name"].split()


def test_card_block_and_change() -> None:
    data = _parse(C.GROCERY)
    assert (data["card_type"], data["card_last4"]) == ("visa", "4242")
    assert data["authorization_code"] == "084512"
    cash = _parse(C.GROCERY_CASH)
    assert cash["total"] == 16.17


def test_chips_and_cashews_are_items_not_payment_lines() -> None:
    for name in ("TORTILLA CHIPS", "CASHEWS ROASTED", "CHOCOLATE CHIP COOKIE"):
        assert not _is_non_item_line(name)
    kept = filter_pollution_items([{"name": "POTATO CHIPS", "total_price": 3.5}])
    assert len(kept) == 1
    assert _is_non_item_line("CASH 20.00")
    assert _is_non_item_line("Cashier: Maria")


def test_chips_row_on_a_receipt_is_extracted() -> None:
    text = C.GROCERY_CASH.replace(
        "WHOLE MILK 1 GAL 4.29 F", "TORTILLA CHIPS 4.29 T"
    ).replace("SUBTOTAL 15.28", "SUBTOTAL 15.28")
    assert "TORTILLA CHIPS" in _items(_parse(text))


def test_two_tax_rows_add_up_and_their_rates_sum() -> None:
    text = (
        "CORNER MARKET\n123 Main St\nSpringfield, IL 62701\n12/05/2026 3:47 PM\n"
        "MILK 4.00 T\nBREAD 6.00 T\nSUBTOTAL 10.00\nSTATE TAX 6.25% 0.63\n"
        "CITY TAX 2.5% 0.25\nTOTAL 10.88\n"
    )
    data = _parse(text)
    assert (data["tax"], data["tax_rate"]) == (0.88, 8.75)
    assert data["total"] == 10.88
    assert us_tax_rate(text) == 8.75


# ---------------------------------------------------------------------------
# Pharmacy, gas, hotel, ride share, invoice
# ---------------------------------------------------------------------------


def test_pharmacy_prescription_number_is_not_kept() -> None:
    data = _parse(C.PHARMACY)
    assert [i["name"] for i in data["line_items"]][0] == "ATORVASTATIN 20MG 30 TAB"
    assert _sum(data) == data["subtotal"] == 30.48
    assert data["tax"] == 1.69
    assert data["vendor_address"].endswith("Austin, TX 78701-2345")


def test_gas_receipt_is_one_fuel_item() -> None:
    data = _parse(C.GAS)
    (item,) = data["line_items"]
    assert item["name"] == "Regular Unleaded"
    assert (item["unit_raw"], item["unit_quantity"]) == ("gal", 12.345)
    assert (item["unit_price"], item["total_price"]) == (3.459, 42.7)
    assert data["total"] == 42.7


def test_restaurant_check_items_and_no_tip_from_the_suggestion_table() -> None:
    data = _parse(C.RESTAURANT_CHECK)
    assert [i["name"] for i in data["line_items"]] == [
        "Cheeseburger Deluxe",
        "Caesar Salad",
        "Iced Tea",
        "Apple Pie",
    ]
    assert _items(data)["Iced Tea"]["quantity"] == 2
    assert (data["subtotal"], data["tax"], data["total"]) == (36.5, 3.01, 39.51)
    assert data["tax_rate"] == 8.25


@pytest.mark.parametrize(
    "table",
    [
        "Suggested Gratuity\n18% $6.57 20% $7.30 22% $8.03",
        "Tip Guide: 15% $5.48 18% $6.57 20% $7.30",
        "Suggested tip\n18% = $6.57\n20% = $7.30\n22% = $8.03",
        "Tip suggestions 18% 6.57 20% 7.30",
    ],
)
def test_suggested_tip_table_is_neither_an_item_nor_a_tip(table: str) -> None:
    text = C.RESTAURANT_CHECK.split("Suggested Gratuity")[0] + table + "\nThank you\n"
    data = _parse(text)
    assert len(data["line_items"]) == 4
    assert _sum(data) == 36.5
    assert data["total"] == 39.51


def test_tip_table_rows_are_recognised() -> None:
    assert is_tip_table("18% $6.57 20% $7.30 22% $8.03")
    assert is_tip_table("Suggested Gratuity")
    assert is_tip_table("20% = $7.30")
    assert not is_tip_table("Tip 2.00")
    assert not is_tip_table("Gratuity Included (18%) 37.80")


def test_printed_tip_row_joins_the_items_when_the_total_includes_it() -> None:
    data = _parse(C.COFFEE_TIP)
    tip = _items(data)["Tip"]
    assert (tip["category"], tip["subcategory"], tip["total_price"]) == (
        "adjustment",
        "tip",
        2.0,
    )
    assert _sum(data) == 10.75  # 8.75 + 2.00; the 0.90 tax is not an item
    assert round(_sum(data) + data["tax"], 2) == data["total"] == 11.65
    assert [i["name"] for i in data["line_items"]][:2] == [
        "Latte 16oz",
        "Blueberry Muffin",
    ]


def test_a_tip_row_that_the_total_does_not_include_is_ignored() -> None:
    text = C.COFFEE_TIP.replace("Total 11.65", "Total 9.65")
    assert "Tip" not in _items(_parse(text))


def test_gratuity_included_is_a_service_item() -> None:
    data = _parse(C.GRATUITY_INCLUDED)
    service = _items(data)["Gratuity Included (18%)"]
    assert (service["category"], service["subcategory"]) == ("adjustment", "service")
    assert service["total_price"] == 37.8
    assert round(_sum(data) + data["tax"], 2) == data["total"] == 265.13


def test_hotel_folio_nights_tax_and_payment_date() -> None:
    data = _parse(C.HOTEL)
    assert [i["name"] for i in data["line_items"]] == [
        "Room Charge",
        "Room Charge",
        "Parking",
        "Room Charge",
    ]
    assert _sum(data) == 477.0
    assert (data["tax"], data["total"]) == (67.05, 544.05)  # the card paid the folio
    assert data["date"] == "2026-12-17"  # departure and payment, not arrival


def test_ride_share_email() -> None:
    data = _parse(C.RIDESHARE_EMAIL)
    assert data["vendor"] == "RideCo"
    assert "vendor_address" not in data
    names = {i["name"]: i for i in data["line_items"]}
    assert set(names) == {"Trip fare", "Booking fee", "Tip"}
    assert names["Tip"]["subcategory"] == "tip"
    assert (data["tax"], data["total"], data["date"]) == (1.92, 23.47, "2026-12-18")
    assert round(_sum(data) + data["tax"], 2) == 23.47


def test_online_invoice_columns_shipping_and_tax() -> None:
    data = _parse(C.ONLINE_INVOICE, "invoice")
    items = _items(data)
    assert items["USB-C Cable 2m"]["quantity"] == 2
    assert items["USB-C Cable 2m"]["unit_price"] == 9.5
    assert items["Shipping & Handling"]["subcategory"] == "fee"
    assert (data["subtotal"], data["tax"], data["amount"]) == (43.99, 2.75, 52.73)
    assert data["tax_rate"] == 6.25
    assert "issuer_address" not in data  # "Order #: ..." is not an address
    assert round(_sum(data) + data["tax"], 2) == data["amount"]


# ---------------------------------------------------------------------------
# Card slips
# ---------------------------------------------------------------------------


def test_slip_texts_classify_as_payment_confirmations() -> None:
    for text in (C.SLIP_BLANK_TIP, C.SLIP_FILLED_TIP, C.SLIP_MINIMAL):
        assert classify_ocr_text(text) == "payment_confirmation"
    assert classify_ocr_text(C.COFFEE_TIP) == "receipt"
    assert classify_ocr_text(C.GAS) == "receipt"


def test_slip_blank_and_filled_tip() -> None:
    from alibi.atoms.parser import printed_tip

    blank = _parse(C.SLIP_BLANK_TIP, "payment_confirmation")
    filled = _parse(C.SLIP_FILLED_TIP, "payment_confirmation")
    assert blank["total"] == 39.51
    assert printed_tip(C.SLIP_BLANK_TIP) is None
    assert (filled["total"], printed_tip(C.SLIP_FILLED_TIP)) == (47.01, Decimal("7.5"))


def test_slip_with_only_name_and_card_block_has_no_junk_address() -> None:
    data = _parse(C.SLIP_MINIMAL, "payment_confirmation")
    assert data["vendor"] == "MAIN ST DINER"
    assert "vendor_address" not in data
    assert (data["total"], data["time"], data["date"]) == (47.01, "19:49", "2026-12-05")
    ext = {"raw_text": C.SLIP_MINIMAL, "currency": "EUR"}
    apply_jurisdiction(ext)
    assert (ext["country"], ext["currency"]) == ("US", "USD")


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def _atom(name: str, total: str, **extra: Any) -> dict[str, Any]:
    raw = {"name": name, "quantity": 1, "total_price": total, "unit_price": total}
    raw.update(extra)
    atom = _parse_item_atom("doc", raw, "USD", "en", {})
    assert atom is not None
    return atom.data


def test_gallon_in_the_name_gives_a_price_per_litre() -> None:
    data = _atom("WHOLE MILK 1 GAL", "4.29")
    assert (data["unit"], data["name"]) == ("gal", "WHOLE MILK")
    assert Decimal(data["comparable_unit_price"]) == Decimal("1.13")
    assert data["comparable_unit"] == "l"


def test_fluid_ounces_become_millilitres() -> None:
    data = _atom("SODA 12 FL OZ", "1.99")
    assert (data["unit"], data["name"]) == ("ml", "SODA")
    assert Decimal(data["unit_quantity"]) == Decimal("354.9")
    assert Decimal(data["comparable_unit_price"]) == Decimal("5.61")
    assert data["comparable_unit"] == "l"
    assert _atom("SODA 12FL.OZ", "1.99")["unit"] == "ml"


def test_ounces_and_pounds_give_a_price_per_kilogram() -> None:
    yogurt = _atom("GREEK YOGURT 32 OZ", "3.99", quantity=2, total_price="7.98")
    assert yogurt["unit"] == "oz"
    assert Decimal(yogurt["comparable_unit_price"]) == Decimal("4.40")
    chicken = _atom(
        "CHICKEN BREAST",
        "6.91",
        unit_raw="lb",
        unit_quantity=2.31,
        unit_price="2.99",
    )
    assert chicken["unit"] == "lb"
    assert Decimal(chicken["comparable_unit_price"]) == Decimal("6.59")
    data: dict[str, Any] = {
        "total_price": "2.99",
        "quantity": "1",
        "unit": "lb",
        "unit_quantity": "1",
    }
    _calculate_comparable_price(data)
    assert data["comparable_unit_price"] == "6.59"


def test_tax_rows_are_not_products() -> None:
    for name in ("Tax", "Sales Tax 8.25%", "TAX 1.42", "Subtotal 36.50", "State Tax"):
        assert is_non_product_name(name, Decimal("1.42"))
    assert not is_non_product_name("Taxi to airport", Decimal("23.00"))


# ---------------------------------------------------------------------------
# End to end: the pipeline, joins and analytics
# ---------------------------------------------------------------------------


def test_grocery_fact(db: DatabaseManager, tmp_path: Path, fixed_today: None) -> None:
    _ingest(db, tmp_path, "grocery", C.GROCERY)
    (fact,) = _facts(db)
    assert (fact["country"], fact["currency"]) == ("US", "USD")
    assert str(fact["event_date"]) == "2026-12-05"
    assert Decimal(str(fact["total_amount"])) == Decimal("48.46")
    assert fact["status"] == "confirmed"
    items = _fact_items(db, fact["id"])
    assert round(sum(i["total_price"] for i in items.values()), 2) == 47.04
    milk = items["WHOLE MILK"]
    assert (milk["unit"], milk["comparable_unit"], milk["comparable_unit_price"]) == (
        "gal",
        "l",
        1.13,
    )
    assert items["ORGANIC BANANAS"]["comparable_unit_price"] == 1.74  # per kg
    assert items["PAPER TOWELS 6 RL"]["tax_type"] == "sales_tax"
    tax = db.fetchone(
        "SELECT data FROM atoms WHERE atom_type = 'tax'",
    )
    assert tax is not None and '"sales_tax"' in tax["data"] and "8.875" in tax["data"]
    # Items add up to the total less the tax: reconcile finds nothing to fix.
    assert reconcile_fact(db, fact["id"]).n_fixes == 0


def test_fact_converts_to_euro_with_the_ecb_rate(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "grocery", C.GROCERY)
    (fact,) = _facts(db)
    with patch("alibi.services.fx._fetch_frankfurter", return_value=0.86) as fetch:
        assert stamp_fact_rate(db, fact["id"]) == 0.86
    fetch.assert_called_once_with("USD", "2026-12-05")


def test_check_and_tipped_slip_are_one_purchase(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "check", C.RESTAURANT_CHECK)
    _ingest(db, tmp_path, "slip", C.SLIP_FILLED_TIP, "payment_confirmation")
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("47.01")
    items = _fact_items(db, fact["id"])
    assert items["Tip"]["total_price"] == 7.5
    assert items["Tip"]["category_path"] == "adjustment > tip"
    # items = subtotal + tip; the tax (3.01) is the rest of the total
    assert round(sum(i["total_price"] for i in items.values()), 2) == 44.0
    assert fact["status"] == "confirmed"
    assert reconcile_fact(db, fact["id"]).n_fixes == 0


def test_slip_first_then_check(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "slip", C.SLIP_FILLED_TIP, "payment_confirmation")
    _ingest(db, tmp_path, "check", C.RESTAURANT_CHECK)
    (fact,) = _facts(db)
    assert _fact_items(db, fact["id"])["Tip"]["total_price"] == 7.5


def test_slip_with_only_the_name_and_card_block_joins_the_check(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "check", C.RESTAURANT_CHECK)
    _ingest(db, tmp_path, "slip", C.SLIP_MINIMAL, "payment_confirmation")
    (fact,) = _facts(db)
    assert fact["country"] == "US"
    assert Decimal(str(fact["total_amount"])) == Decimal("47.01")
    assert _fact_items(db, fact["id"])["Tip"]["total_price"] == 7.5


def test_blank_slip_with_the_check_is_the_pre_tip_amount(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "check", C.RESTAURANT_CHECK)
    _ingest(db, tmp_path, "slip", C.SLIP_BLANK_TIP, "payment_confirmation")
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("39.51")
    assert "Tip" not in _fact_items(db, fact["id"])


def test_gratuity_included_is_a_service_charge_item(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "party", C.GRATUITY_INCLUDED)
    (fact,) = _facts(db)
    items = _fact_items(db, fact["id"])
    assert items["Gratuity Included (18%)"]["category_path"] == (
        "adjustment > service_charge"
    )
    assert fact["status"] == "confirmed"


def test_hotel_folio_is_one_confirmed_fact(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "hotel", C.HOTEL)
    (fact,) = _facts(db)
    assert str(fact["event_date"]) == "2026-12-17"
    assert Decimal(str(fact["total_amount"])) == Decimal("544.05")
    assert fact["status"] == "confirmed"  # items + tax = total


def test_gas_fact_price_per_litre(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "gas", C.GAS)
    (fact,) = _facts(db)
    (fuel,) = _fact_items(db, fact["id"]).values()
    assert (fuel["unit"], fuel["unit_quantity"]) == ("gal", 12.345)
    assert fuel["comparable_unit_price"] == 0.91  # USD per litre
    assert fuel["comparable_unit"] == "l"


def test_online_invoice_fact(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "order", C.ONLINE_INVOICE, "invoice")
    (fact,) = _facts(db)
    assert (fact["currency"], str(fact["event_date"])) == ("USD", "2026-12-12")
    assert Decimal(str(fact["total_amount"])) == Decimal("52.73")


def test_model_extraction_gets_the_us_tax_type_and_rate() -> None:
    extracted: dict[str, Any] = {
        "vendor": "Corner Market",
        "raw_text": C.GROCERY,
        "tax": 1.42,
        "total": 48.46,
        "line_items": [],
    }
    ProcessingPipeline._fill_locale_gaps(extracted, None)
    assert extracted["country"] == "US"
    assert (extracted["tax_type"], extracted["tax_rate"]) == ("sales_tax", 8.875)


def test_non_us_receipt_is_untouched_by_the_us_parser() -> None:
    text = (
        "LIDL\nLimassol\nTEL 25 123456\nDate: 12/05/2026 10:00\nΦΠΑ 19%\n"
        "MILK 1,20 A\nBREAD 2,30 A\nTOTAL 3,50\n"
    )
    data = _parse(text)
    assert data["date"] == "2026-05-12"
    assert "tax_type" not in data
    assert [i["name"] for i in data["line_items"]][:2] == ["MILK", "BREAD"]


# ---------------------------------------------------------------------------
# What Apple Vision does to these layouts (misread letters, dropped digits)
# ---------------------------------------------------------------------------


def test_vision_misreads_of_lb_and_dropped_zeros() -> None:
    text = (
        C.GROCERY.replace("1.27 lb @ 0.79/lb 1.00", "1.27 1b @ 0.79/16 1.00")
        .replace("2.31 lb @ 2.99/lb 6.91", "2.31 Ib @ 2.99/1b 6.91")
        .replace("2 @ 3.50 7.00", "2@3.50 7.00")
        .replace("BOGO SAVINGS -3.50", "BOGO SAVINGS -3.5")
    )
    items = _items(_parse(text))
    assert items["ORGANIC BANANAS"]["unit_raw"] == "lb"
    assert items["CHICKEN BREAST"]["unit_quantity"] == 2.31
    assert items["CHEDDAR SHARP 8 OZ"]["discount_amount"] == 3.5


def test_a_misread_detail_total_is_replaced_by_quantity_times_price() -> None:
    text = C.GROCERY.replace("2 @ 3.50 7.00", "2@3.50 1.00")
    cheddar = _items(_parse(text))["CHEDDAR SHARP 8 OZ"]
    assert (cheddar["quantity"], cheddar["total_price"]) == (2, 3.5)
    # Two suspect lines are ambiguous: nothing is guessed.
    text = text.replace("2 @ 3.99 7.98", "2 @ 3.99 1.98")
    yogurt = _items(_parse(text))["GREEK YOGURT 32 OZ"]
    assert yogurt["total_price"] == 1.98


def test_one_decimal_amounts_are_padded_on_a_receipt_of_two_decimals() -> None:
    text = C.GRATUITY_INCLUDED.replace("4 Entree 98.00", "4 Entree 98.0")
    data = _parse(text)
    assert _sum(data) == 247.8  # 112 + 98 + 37.80 gratuity


def test_mixed_script_tax_word_is_folded_to_latin() -> None:
    text = C.HOTEL.replace("Occupancy Tax 22.35", "Occupancy Tаx 22.35")
    data = _parse(text)
    assert (data["tax"], data["total"]) == (67.05, 544.05)
    assert _sum(data) == 477.0


# ---------------------------------------------------------------------------
# Joining a check with its slip
# ---------------------------------------------------------------------------


def _summary(kind: str, time: str, **extra: Any) -> Any:
    from alibi.db.models import BundleType
    from alibi.clouds.formation import BundleSummary

    bundle_type = BundleType.BASKET if kind == "check" else BundleType.PAYMENT_RECORD
    return BundleSummary(
        bundle_id=f"{kind}-{time}",
        bundle_type=bundle_type,
        vendor="MAIN ST DINER",
        vendor_normalized="main st diner",
        amount=Decimal("39.51"),
        event_date=date(2026, 12, 5),
        event_time=time,
        currency=extra.pop("currency", "USD"),
        **extra,
    )


def test_a_dollar_check_and_its_slip_may_print_36_minutes_apart() -> None:
    from alibi.clouds.formation import _time_conflict

    check, slip = _summary("check", "19:12"), _summary("slip", "19:48")
    assert not _time_conflict(check, slip)


def test_a_till_receipt_that_prints_its_card_payment_keeps_the_tight_window() -> None:
    from alibi.clouds.formation import _time_conflict

    check = _summary("check", "19:12", has_payment=True)
    assert _time_conflict(check, _summary("slip", "19:48"))


def test_a_euro_receipt_and_slip_keep_the_tight_window() -> None:
    from alibi.clouds.formation import _time_conflict

    check = _summary("check", "19:12", currency="EUR")
    assert _time_conflict(check, _summary("slip", "19:48", currency="EUR"))


def test_a_slip_after_the_tip_window_or_for_another_amount_is_another_purchase() -> (
    None
):
    from alibi.clouds.formation import _time_conflict

    check = _summary("check", "19:12")
    assert _time_conflict(check, _summary("slip", "23:30"))
    other = _summary("slip", "19:48")
    other.amount = Decimal("52.00")
    assert _time_conflict(check, other)


@pytest.mark.parametrize(
    "order",
    [
        ("check", "blank", "tipped"),
        ("check", "tipped", "blank"),
        ("blank", "check", "tipped"),
    ],
)
def test_both_slip_copies_and_the_check_are_one_purchase(
    db: DatabaseManager,
    tmp_path: Path,
    fixed_today: None,
    order: tuple[str, str, str],
) -> None:
    docs = {
        "check": (C.RESTAURANT_CHECK, "receipt"),
        "blank": (C.SLIP_BLANK_TIP, "payment_confirmation"),
        "tipped": (C.SLIP_FILLED_TIP, "payment_confirmation"),
    }
    for name in order:
        text, doc_type = docs[name]
        _ingest(db, tmp_path, name, text, doc_type)
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("47.01")
    assert _fact_items(db, fact["id"])["Tip"]["total_price"] == 7.5


def test_online_order_read_as_a_receipt_has_the_same_figures() -> None:
    # An uploaded order page is classified as a receipt (it has a card line).
    data = _parse(C.ONLINE_INVOICE)
    assert (data["subtotal"], data["tax"], data["total"]) == (43.99, 2.75, 52.73)
    assert round(_sum(data) + data["tax"], 2) == 52.73
    assert data["vendor"] == "BLUEBIRD SUPPLY CO."


# ---------------------------------------------------------------------------
# Prompts that must not force VAT or day-first dates
# ---------------------------------------------------------------------------


def test_prompts_do_not_force_vat_inclusive_prices() -> None:
    from alibi.extraction import gemini_structurer, prompts, schemas

    for prompt in (prompts.RECEIPT_PROMPT_V2, prompts.UNIVERSAL_PROMPT_V2):
        assert "MUST be the VAT-inclusive" not in prompt
        assert "never add sales tax to a price" in prompt
        assert "month-first" in prompt
        assert "vendor_vat null" in prompt
    assert "VAT-inclusive where" in gemini_structurer._SYSTEM_PROMPT or (
        "US DOCUMENTS" in gemini_structurer._SYSTEM_PROMPT
    )
    assert "pre-tax on a US receipt" in str(schemas.RECEIPT_SCHEMA)


def test_micro_prompts_tell_the_model_about_a_us_document() -> None:
    from alibi.extraction.micro_prompts import (
        _build_footer_prompt,
        _build_header_prompt,
        _build_line_items_prompt,
    )

    header = _build_header_prompt(["date"], C.GROCERY, "receipt", {})
    assert "month-first" in header
    european = _build_header_prompt(["date"], "LIDL\nLimassol\nΦΠΑ 19%", "receipt", {})
    assert "month-first" not in european
    assert "sales tax is added" in _build_footer_prompt(
        ["total"], C.GROCERY, "receipt", {}
    )
    rows = [{"total_price": 40.0}, {"total_price": 7.04}]
    items = _build_line_items_prompt(C.GROCERY, "receipt", rows, 48.46, 1.42)
    assert "add up to 47.04" in items
    plain = _build_line_items_prompt(C.GROCERY, "receipt", [{"total_price": 1}], 48.46)
    assert "must add up to the total" in plain


def test_micro_prompt_merge_accepts_items_that_add_up_to_the_total_less_tax() -> None:
    from alibi.extraction.micro_prompts import _reconcile_line_items, _reconciles

    parser = [{"name": "A", "total_price": 40.0}, {"name": "B", "total_price": 7.04}]
    assert not _reconciles(parser, 48.46, None)
    assert _reconciles(parser, 48.46, None, tax=1.42)
    llm = [{"name": "A", "total_price": 40.0}]
    base = {"total": 48.46, "tax": 1.42, "tax_type": "sales_tax"}
    chosen = _reconcile_line_items({"line_items": llm}, parser, llm, base)
    assert [i["total_price"] for i in chosen] == [40.0, 7.04]


def test_text_prompts_carry_the_us_rules_only_for_a_us_text() -> None:
    from alibi.extraction.prompts import (
        get_correction_prompt,
        get_text_extraction_prompt,
    )

    for doc_type, text in (("receipt", C.GROCERY), ("invoice", C.ONLINE_INVOICE)):
        prompt = get_text_extraction_prompt(text, doc_type)
        assert prompt.count("AMERICAN DOCUMENT") == 1
        assert "month-first" in prompt
    correction = get_correction_prompt({"vendor": "x"}, C.GROCERY, "receipt")
    assert correction.count("AMERICAN DOCUMENT") == 1
    european = "LIDL\nLimassol\nΦΠΑ 19%\nTOTAL 5,00"
    # the invoice prompt has no static US rules: only a US text adds them
    assert "AMERICAN DOCUMENT" not in get_text_extraction_prompt(european, "invoice")
    assert "AMERICAN DOCUMENT" not in get_correction_prompt({}, european, "receipt")


# ---------------------------------------------------------------------------
# Vendor identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "EIN: 12-3456789",
        "Fed ID 12-3456789",
        "Federal Tax ID: 12-3456789",
        "FEIN 123456789",
    ],
)
def test_an_ein_is_the_tax_id_and_never_the_vat(label: str) -> None:
    text = C.GROCERY_CASH.replace("(217) 555-0142", f"(217) 555-0142\n{label}")
    data = _parse(text)
    assert data["vendor_tax_id"] == "12-3456789"
    assert not data.get("vendor_vat")
    assert data["vendor_address"] == "123 Main St, Springfield, IL 62701"


def test_a_model_that_read_an_ein_as_vat_is_corrected() -> None:
    extracted: dict[str, Any] = {
        "vendor": "Corner Market",
        "raw_text": C.GROCERY,
        "vendor_vat": "12-3456789",
        "line_items": [],
    }
    ProcessingPipeline._fill_locale_gaps(extracted, None)
    assert extracted["vendor_vat"] is None
    assert extracted["vendor_tax_id"] == "12-3456789"


def test_a_us_vendor_without_an_ein_is_identified_by_name(
    db: DatabaseManager, tmp_path: Path, fixed_today: None
) -> None:
    _ingest(db, tmp_path, "grocery", C.GROCERY)
    (fact,) = _facts(db)
    assert fact["vendor_key"].startswith("noid_")
    assert fact["vendor"] == "CORNER MARKET"
    atom = db.fetchone("SELECT data FROM atoms WHERE atom_type = 'vendor'")
    assert (
        atom is not None and "123 Main St" in atom["data"]
    )  # address kept as evidence


# ---------------------------------------------------------------------------
# Apple Vision on a rendered image (macOS hosts only)
# ---------------------------------------------------------------------------

_COURIER = Path("/System/Library/Fonts/Supplemental/Courier New.ttf")


def _render(text: str, path: Path) -> None:
    """The text as a receipt image: a right-aligned amount column, black on white."""
    import re

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(_COURIER), 30)
    width = 42
    lines = text.rstrip("\n").split("\n")
    img = Image.new(
        "RGB", (int(font.getlength("M") * width) + 80, 44 * (len(lines) + 2)), "white"
    )
    draw = ImageDraw.Draw(img)
    y = 22
    for line in lines:
        m = re.match(r"^(.*?\S)\s+(-?\$?\d+\.\d{2}-?(?:\s[A-Z]{1,2})?)$", line)
        if m and len(m.group(1)) + len(m.group(2)) < width - 2:
            line = (
                m.group(1)
                + " " * (width - len(m.group(1)) - len(m.group(2)))
                + m.group(2)
            )
        draw.text((40, y), line, fill="black", font=font)
        y += 44
    img.save(path)


@pytest.mark.skipif(
    not _COURIER.exists() or not apple_vision.is_available(),
    reason="needs macOS with the Vision bindings (uv sync --extra macos)",
)
@pytest.mark.parametrize("name", ["grocery", "restaurant_check", "gratuity_included"])
def test_vision_reading_of_a_rendered_us_document(name: str, tmp_path: Path) -> None:
    from types import SimpleNamespace

    image = tmp_path / f"{name}.png"
    _render(C.DOCS[name]["text"], image)
    config = SimpleNamespace(apple_vision_enabled=True, apple_vision_languages="en-US")
    text = apple_vision.read_text(image, config)
    assert text
    data = _parse(text)
    expected = C.DOCS[name]
    ext = {"raw_text": text, "date": data["date"]}
    apply_jurisdiction(ext)
    assert (ext["country"], ext["currency"]) == ("US", "USD")
    assert data["date"] == expected["date"]
    assert data["total"] == expected["total"]
    assert len(data["line_items"]) >= 3


# ---------------------------------------------------------------------------
# Layouts of the first real US receipts (synthetic copies)
# ---------------------------------------------------------------------------

CLASS_FLAGS = """\
CORNER MARKET
Store #12
100 Lake Rd
Springfield, FL
Your cashier today was Lee
700101 Plain Bagels 4.00 FA
700102 Paper Bags 0.20 NB
700103 Artichokes 2.50 FA
700104 Banana Organic 1.50 FA
(G) 2.011b -
(T) 0.011b
(N) 2.00 1b x 0.75/1b
700105 Sweet Peas 0.80 FA
VISA 9.02
************4242 OTHER
12/23/26 15:35 Ref/Seq # 100200
Auth # 100300
++APPROVED++
SUBTOTAL 9.00
B-Taxable @7.500% 0.02
A-Taxable @0.00% 0.00
AMOUNT DUE 9.02
TOTAL $ 9.02
5 ITEMS
"""

CLOSED_CHECK = """\
Lee M 12/24/2026, 1:02 PM
Check #7 Table 12
1 Iced Tea $4.00
Little Ice
2 Side Fries $16.00
Subtotal $20.00
Tax $1.50
Total $21.50
Amount Tip Payment
VISA 4242 21.50 4.30 25.80
Total $21.50 $4.30 $25.80
Check Closed 1:59 PM
"""

SERVICE_CHECK = """\
Harbor Raw Bar
100 Pier Street
Springfield, FL 33040
Server: Lee H
Check #7 Table 12
Ordered: 12/20/26 4:07 PM
1 CAESAR $11.00
1 Fish Sandwich $29.00
Subtotal $40.00
Service (20.00%) $8.00
Tax $3.00
Total $51.00
Authorization Approved
Approval Code 100300
Amount $51.00
Add a Tip:
+[ ] 2%: (Tip $0.80 Total $51.80)
"""


def test_tax_class_flags_article_numbers_and_net_weight() -> None:
    data = _parse(CLASS_FLAGS)
    items = _items(data)
    assert list(items) == [
        "Plain Bagels",
        "Paper Bags",
        "Artichokes",
        "Banana Organic",
        "Sweet Peas",
    ]
    assert (data["subtotal"], data["tax"], data["total"]) == (9.0, 0.02, 9.02)
    assert (data["tax_rate"], _sum(data)) == (7.5, 9.0)
    assert items["Paper Bags"]["tax_rate"] == 7.5
    assert items["Plain Bagels"]["tax_type"] == "exempt"
    banana = items["Banana Organic"]
    assert (banana["unit_quantity"], banana["unit_raw"]) == (2.0, "lb")
    assert (banana["unit_price"], banana["total_price"]) == (0.75, 1.5)
    assert "vendor_tax_id" not in data  # "ArTIChokes" is not a TIC


def test_two_taxed_classes_add_their_amounts_not_their_rates() -> None:
    text = CLASS_FLAGS.replace("A-Taxable @0.00% 0.00", "A-Taxable @2.00% 0.18")
    text = text.replace("9.02", "9.20")
    data = _parse(text)
    assert data["tax"] == 0.2
    assert "tax_rate" not in data


def test_a_closed_check_includes_the_tip_that_was_paid() -> None:
    data = _parse(CLOSED_CHECK)
    assert (data["subtotal"], data["tax"], data["total"]) == (20.0, 1.5, 25.8)
    tip = _items(data)["Tip"]
    assert (tip["total_price"], tip["subcategory"]) == (4.3, "tip")
    assert "vendor" not in data  # the check number is not a name


def test_a_service_row_with_only_a_rate_is_a_service_charge() -> None:
    data = _parse(SERVICE_CHECK)
    service = _items(data)["Service (20.00%)"]
    assert (service["total_price"], service["subcategory"]) == (8.0, "service")
    assert (data["tax"], data["total"]) == (3.0, 51.0)
    assert data["authorization_code"] == "100300"  # not "Approved"


def test_one_misread_tax_digit_is_repaired_from_the_other_rows() -> None:
    assert _parse(SERVICE_CHECK.replace("Tax $3.00", "Tax $8.00"))["tax"] == 3.0
    # Two digits off, or a total printed once: left as read.
    assert _parse(SERVICE_CHECK.replace("Tax $3.00", "Tax $8.40"))["tax"] == 8.4
    once = SERVICE_CHECK.replace("Tax $3.00", "Tax $8.00").replace("Amount $51.00", "")
    assert _parse(once)["tax"] == 8.0


def test_gas_grade_row_and_a_welcome_line() -> None:
    text = (
        "WELCOME TO\nRoadside Fuel\n100 Lake Rd\nSpringfield, FL\n"
        "12/21/2026 18:03:15\nAPPROVAL: 100300\nPUMP 1\nGRADE SPEC-EXTRA\n"
        "GALLONS 10.000\nPRICE/GAL $ 3.500\nFUEL TOTAL $ 35.00\nCREDIT $ 35.00\n"
        "AUTHORIZATION MODE:\nIssuer\n"
    )
    data = _parse(text)
    assert data["vendor"] == "Roadside Fuel"
    assert data["authorization_code"] == "100300"  # not "MODE"
    (fuel,) = data["line_items"]
    assert (fuel["name"], fuel["unit_quantity"]) == ("Fuel Spec-Extra", 10.0)
    assert _parse(text.replace("TO\nRoad", "TO Road"))["vendor"] == "Roadside Fuel"


def test_a_letter_read_for_the_last_zero_of_an_amount() -> None:
    text = SERVICE_CHECK.replace("$8.00\n", "$8.0OźŚŘ\n").replace("Tax $3", "Tax $8")
    data = _parse(text)
    assert _items(data)["Service (20.00%)"]["total_price"] == 8.0
    assert (data["tax"], data["total"]) == (3.0, 51.0)


@pytest.mark.parametrize(
    ("logo", "vendor"),
    [
        ("Harbar", "Harbor Raw Bar"),  # near-copy of the first word
        ("Hấbo", "Harbor Raw Bar"),  # letters of no Western language
        ("Joe's", "Joe's"),  # another name: kept
        ("Café Olé", "Café Olé"),
    ],
)
def test_a_misread_logo_gives_way_to_the_printed_name(logo: str, vendor: str) -> None:
    assert _parse(f"{logo}\n{SERVICE_CHECK}")["vendor"] == vendor


CAFE = """Harbor Grill
123 Main St
Austin, TX 78701
12/05/2026 1:15 PM
1 Burger 14.00
1 Fries 6.00
Subtotal 20.00
Tax {tax}
{extra}Total {total}
VISA {total}
"""


def test_one_misread_tax_digit_is_repaired() -> None:
    assert _parse(CAFE.format(tax="1.65", extra="", total="26.65"))["tax"] == 6.65


@pytest.mark.parametrize(
    ("extra", "total"),
    [
        ("Tip 3.00\n", "24.65"),
        ("DONATION 1.00\n", "22.65"),
        ("STORE COUPON -1.00\n", "20.65"),
    ],
)
def test_a_row_that_explains_the_gap_keeps_the_tax(extra: str, total: str) -> None:
    assert _parse(CAFE.format(tax="1.65", extra=extra, total=total))["tax"] == 1.65


@pytest.mark.parametrize(
    ("name", "below"),
    [
        ("Phở Hòa", "Authentic Vietnamese Cuisine"),
        ("Best Buy", "Best Buy Union Square"),
        ("LOWE'S", "Lowes Home Centers LLC"),
    ],
)
def test_a_real_name_above_a_tagline_stays(name: str, below: str) -> None:
    text = CAFE.format(tax="1.65", extra="", total="21.65")
    assert _parse(text.replace("Harbor Grill", f"{name}\n{below}"))["vendor"] == name
