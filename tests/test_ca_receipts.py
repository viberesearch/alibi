"""Canadian receipts read like US ones: dollar rows, sales taxes on top
(GST/HST/PST/QST, in Quebec TPS/TVQ), tax flags after the price; and dollar
card slips with a tip are slips (round 9). Synthetic OCR texts.
"""

from __future__ import annotations

from alibi.extraction.text_parser import classify_ocr_text, parse_ocr_text

QUEBEC_BILL = """RESTO-BAR SAMPLE
3035, de la chapelle
Mont-Tremblant, Qc J8E 1B1

2026-04-24 18:01:57
ADDITION #3736915-1
TABLE #904

1 CHILI $20.00 FP
1 TRIO MINI BURGER $27.00 FP
2x POUTINE $26.00 FP

SOUS-TOTAL : $73.00

TPS $3.65
TVQ $7.28

TOTAL : $83.93

POURBOIRE/TIP NON INCLUS
T.P.S. 137730123 RT 0001
T.V.Q. 1016581841 TQ 0001
"""

ONTARIO_BILL = """SAMPLE SEA COVE
93 Front St. E., Toronto, ON M5E 1C3

Apr 19, 2026 11:27 AM
Server Aly
Qty Description Price
1 LG LOBSTER BISQUE $10.00
Fresh Tacouleh $5.99 -HST
Total $15.99
H.S.T. $2.08
Sale Total $18.07
Cash $18.07
HST Number:775271299
"""

TIPPED_SLIP = """SAMPLE CAFE
75 JARVIS ST
TORONTO,ON M5C 2H2

SALE
04/18/26
17:24:44
APPR CODE: 193597
VISA Proximity
**** **** **** 7201

AMOUNT $66.67
TIP $10.00
TOTAL $76.67

APPROVED
CUSTOMER COPY
"""

QUEBEC_SLIP = """SAMPLE BAR YQB
2530-505 RUE PRINCIPAL
QUEBEC QC

CREDIT/VISA (XXXXXXXXXXXX7201
AUTH #: 446415 BATCH #: 0873
2026/04/29 01:27:04 p.m.

SALE

AMOUNT $79.16
TIP $10.33
TOTAL $89.49

TRANSACTION APPROUVEE
CARDHOLDER COPY
"""


def _names(data: dict) -> list[str]:
    return [i["name"] for i in data["line_items"]]


def test_quebec_bill_items_and_taxes_on_top() -> None:
    data = parse_ocr_text(QUEBEC_BILL, "receipt").data
    assert _names(data) == ["CHILI", "TRIO MINI BURGER", "POUTINE"]
    assert data["line_items"][2]["quantity"] == 2
    assert data["subtotal"] == 73.00
    assert data["tax"] == 10.93  # TPS + TVQ; registration lines are no tax
    assert data["total"] == 83.93


def test_a_tax_block_printed_twice_counts_once() -> None:
    text = QUEBEC_BILL.replace("TOTAL : $83.93", "TOTAL : $83.93\nTPS $3.65\nTVQ $7.28")
    assert parse_ocr_text(text, "receipt").data["tax"] == 10.93


def test_ontario_dotted_hst_and_flag_after_the_price() -> None:
    data = parse_ocr_text(ONTARIO_BILL, "receipt").data
    assert _names(data) == ["LG LOBSTER BISQUE", "Fresh Tacouleh"]
    assert data["tax"] == 2.08
    assert data["total"] == 18.07


def test_dollar_slip_with_a_tip_is_a_slip() -> None:
    assert classify_ocr_text(TIPPED_SLIP) == "payment_confirmation"


def test_quebec_slip_without_a_country_is_a_slip() -> None:
    """No postal code names Canada: AUTH # and APPROUVEE still say slip."""
    assert classify_ocr_text(QUEBEC_SLIP) == "payment_confirmation"


def test_cypriot_receipt_is_not_read_as_north_american() -> None:
    text = (
        "SAMPLE KIOSK LTD\nLIMASSOL\nVAT 10136730G\n"
        "COFFEE 3.50\nWATER 1.00\nTOTAL 4.50\nVAT 19% 0.72\n"
    )
    data = parse_ocr_text(text, "receipt").data
    assert data["total"] == 4.50
    assert data.get("tax_type") != "sales_tax"


def test_a_bare_dollar_is_the_documents_own_dollar() -> None:
    """A Canadian slip's YAML with currency "$" is CAD; a US one USD."""
    from alibi.normalizers.jurisdiction import document_currency

    assert document_currency({"country": "CA", "currency": "$"}) == "CAD"
    assert document_currency({"country": "US", "currency": "$"}) == "USD"
    assert document_currency({"currency": "$"}) == "USD"
    assert document_currency({"country": "CY", "currency": "$"}) == "USD"
    assert document_currency({"country": "CA", "currency": "USD"}) == "USD"
    assert document_currency({"country": "CY"}) == "EUR"


def test_a_canadian_slip_with_a_bare_dollar_pays_its_cad_bill(db, tmp_path) -> None:
    from decimal import Decimal

    from tests.test_tip_matching import _facts, _ingest, _receipt, _slip

    bill = _receipt("166.11", "15:59", vendor="SAMPLE BISTRO")
    bill.update(currency="CAD", country="CA")
    slip = _slip("191.03", "16:02", "Subtotal $166.11\nTip $24.92")
    slip.update(vendor="Sample Bistro", currency="$", country="CA")
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "slip", slip)
    facts = _facts(db)
    assert len(facts) == 1
    assert facts[0]["currency"] == "CAD"
    assert Decimal(str(facts[0]["total_amount"])) == Decimal("191.03")


US_HEAD = "JOE DINER\n12 Main St\nAustin, TX 78701\n(512) 555-0100\n04/24/2026 18:01\nServer Amy\n"


def test_two_checks_printing_one_tax_each_keep_both() -> None:
    text = US_HEAD + (
        "BURGER 10.00\nSubtotal 10.00\nTax 0.83\n"
        "FRIES 10.00\nSubtotal 10.00\nTax 0.83\nTotal 21.66\n"
    )
    assert parse_ocr_text(text, "receipt").data["tax"] == 1.66


def test_a_canadian_tax_word_starting_a_product_is_an_item() -> None:
    text = US_HEAD + (
        "TV STAND 89.99 T\nTPS REPORT BINDER 3.99 T\nTVQ CABLE 5.00\n"
        "Subtotal 98.98\nTax 8.17\nTotal 107.15\n"
    )
    data = parse_ocr_text(text, "receipt").data
    assert _names(data) == ["TV STAND", "TPS REPORT BINDER", "TVQ CABLE"]
    assert data["tax"] == 8.17


def test_a_later_line_is_the_total_only_when_it_adds_the_tax() -> None:
    for tail in ("Balance Due $0.00\n", "Total with tip $62.25\n"):
        text = US_HEAD + "BURGER $50.00\nTotal $54.13\nTax $4.13\n" + tail
        assert parse_ocr_text(text, "receipt").data["total"] == 54.13


def test_a_tps_line_on_a_euro_receipt_is_not_north_american() -> None:
    text = (
        "CAFE SAMPLE\n172 Bd Saint-Germain\n75006 Paris\nCAFE 3.50\n"
        "CROISSANT 2.30\nTOTAL 5.80 EUR\nTVA 5.5% 0.32\nTPS 0.00\n"
    )
    assert parse_ocr_text(text, "receipt").data.get("tax_type") != "sales_tax"
