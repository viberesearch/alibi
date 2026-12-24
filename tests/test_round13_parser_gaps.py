"""Card digits that are no card, Canadian date orders, invoice rows with a VAT
amount, bills of several checks and wrapped names. Synthetic texts and numbers only.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from alibi.atoms.parser import split_payments
from alibi.extraction.text_parser import finalize_card, parse_ocr_text
from alibi.normalizers.dates import canadian_date, canadian_date_from_text

TODAY = date(2026, 12, 24)


def _parse(text: str, doc_type: str = "receipt") -> dict[str, Any]:
    return dict(parse_ocr_text(text, doc_type).data)


def _rows(text: str) -> list[tuple[Any, ...]]:
    return [(i["name"], i["total_price"]) for i in _parse(text)["line_items"]]


# --- card digits -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "model", "kept"),
    [
        ("VISA : 33,33\nCARD NUMBER: 12345678 Maria", "5678", None),
        ("CARD NUMBER: 1234 5678 Maria", "5678", None),
        ("CARD NUMBER: 12345678\nPAN ************4321", "5678", "4321"),
        ("TID: *****9870 MID: *****9880\nVISA ************4321", "9870", "4321"),
        ("Loyalty XXXXXXXXXXXX5859\nVISA", "5859", None),
        ("REF 1000-2000-9890\nVISA", "9890", None),
        # the card, however it is printed
        ("CARD NUMBER: ********5678", "5678", "5678"),
        ("CARD NUMBER 5678", "5678", "5678"),
        ("XXXX XXXX XXXX 5678", "5678", "5678"),
        ("MIR (E4)*5678 A0000006", "5678", "5678"),
        ("PAN 220015**5678", "5678", "5678"),
        ("VISA 4000001234565678", "5678", "5678"),
        ("Member VISA ****5678", "5678", "5678"),
        ("CARD NUMBER: 12345678\nVISA ****5678", "5678", "5678"),
        ("POS DEBIT XXXXXXXXXXXX5678", "5678", "5678"),
        ("POS PURCHASE ************5678", "5678", "5678"),
        ("MERCHANT COPY ****5678", "5678", "5678"),
        ("BONUS KART NO: 5400 61** **** 5678", "5678", "5678"),
        ("Gift/Credit Card ****5678", "5678", "5678"),
        ("CARD: 4000001234565678", "5678", "5678"),
        ("КАРТА 2200150000005678", "5678", "5678"),
        ("CARD NO 400000 5678", "5678", "5678"),
        ("VISA CREDIT\n4000 0012 3456 5678", "5678", "5678"),
        ("Interac 4500 5678", "5678", "5678"),
        ("no digits here", "5678", "5678"),
        ("VISA-CREDIT CB30 10,00", "CB30", None),  # a misread, no four digits
        ("VISA ****4321", "CB30", "4321"),
        ("DEBIT CARD 0045 APPROVED", "45", "0045"),  # lost its zeros
        ("VISA ****4321\nMC ****0123", "123", "0123"),  # nothing to check against
    ],
)
def test_card_digits_come_from_a_card(text: str, model: str, kept: str | None) -> None:
    data = {"card_last4": model}
    finalize_card(data, text)
    assert data.get("card_last4") == kept


def test_a_long_line_is_checked_in_linear_time() -> None:
    from time import perf_counter

    start = perf_counter()
    text = "1" * 60000 + " x\nreturns until\n" + "1" * 60000 + "5678"
    finalize_card({"card_last4": "5678"}, text)
    canadian_date_from_text(date(2026, 5, 6), text)
    assert perf_counter() - start < 5


def test_the_parser_skips_a_masked_loyalty_number() -> None:
    text = "SHOP\nTea 3.50\nTOTAL 3.50\nLoyalty XXXXXXXXXXXX5859\nVISA XXXXXXXX4321\n"
    assert _parse(text)["card_last4"] == "4321"


# --- Canadian dates --------------------------------------------------------


@pytest.mark.parametrize(
    ("printed", "text", "expected"),
    [
        ("26/04/22", "", date(2026, 4, 22)),  # a terminal prints the year first
        ("26/04/25", "", date(2026, 4, 25)),
        ("25/04/26", "", date(2026, 4, 25)),  # day first is the later past date
        ("04/22/26", "", date(2026, 4, 22)),
        ("27/04/2026", "", date(2026, 4, 27)),
        ("04/05/2026", "", date(2026, 4, 5)),  # tills print the month first
        ("04/05/2026", "le 4 mai 2026", date(2026, 5, 4)),
        ("04/05/2026", "2026-05-04 12:00", date(2026, 5, 4)),
        ("12/11/2026", "", date(2026, 12, 11)),
        ("12/30/2026", "", date(2026, 12, 30)),
        ("11/12/2027", "", date(2027, 11, 12)),
    ],
)
def test_canadian_date_orders(printed: str, text: str, expected: date) -> None:
    assert canadian_date(*printed.split("/"), text, today=TODAY) == expected


@pytest.mark.parametrize(
    "note",
    [
        "Returns accepted until Jun 5, 2026",
        "Return by 2026-06-05",
        "Returns until\nJun 5, 2026",
    ],
)
def test_a_return_date_is_not_the_purchase_date(note: str) -> None:
    text = f"05/06/2026 10:15\n{note}\n"
    assert canadian_date("05", "06", "2026", text, today=TODAY) == date(2026, 5, 6)
    assert canadian_date_from_text(date(2026, 5, 6), text) == date(2026, 5, 6)


def test_a_future_reading_gives_way() -> None:
    assert canadian_date("12", "11", "2026", "", today=date(2026, 11, 20)) == date(
        2026, 11, 12
    )


def test_a_canadian_slip_is_read_year_first() -> None:
    text = (
        "SAMPLE EXPRESS\n1 Main Ave\nHalton Hills, ON, L7G 1A1\nPURCHASE\n"
        "DATE/TIME: 26/03/19 10:15:20\nAMOUNT $20.00\nTIP $2.00\nTOTAL $22.00\nAPPROVED\n"
    )
    data = _parse(text, "payment_confirmation")
    assert (data["date"], data["time"]) == ("2026-03-19", "10:15:20")
    assert canadian_date_from_text(date(2019, 3, 26), text) == date(2026, 3, 19)
    assert canadian_date_from_text(date(2026, 4, 20), text) == date(2026, 4, 20)


# --- rows ------------------------------------------------------------------


@pytest.mark.parametrize("tail", ["19.00%", "120.00"])
def test_invoice_row_with_the_vat_amount(tail: str) -> None:
    text = (
        "SAMPLE TRADING LTD\nDate : 19 Jun 2026\n# Item & Description\n"
        f"1 23. Mixing Bowl T6 - 40210 120.00 19.16 {tail}\n"
        "Sub Total 19.16 120.00\n\nTotal €120.00\n"
    )
    (item,) = _parse(text)["line_items"]
    assert (item["name"], item["total_price"], item["tax_rate"]) == (
        "Mixing Bowl T6 - 40210",
        120.0,
        19.0,
    )
    # an amount that is not the VAT of the price is no such row
    assert ("Mixing Bowl T6 - 40210", 120.0) not in _rows(
        text.replace("19.16", "17.16")
    )


def test_a_flag_glued_to_the_price_and_example_tips() -> None:
    text = (
        "RESTO SAMPLE\nQuebec, QC G1K 4G8\n2026-05-02 14:32\n"
        "1 SOUPE $14.00FP\n2 THE/TISANE $6.00FP\nSOUS-TOTAL $20.00\n"
        "EXEMPLE SERVICE/TIP(15%) $3.00\nEXEMPLE SERVICE/TIP(20%) $4.00\n"
        "TPS $1.00\nTVQ $2.00\nTOTAL $23.00\n"
    )
    data = _parse(text)
    assert _rows(text) == [("SOUPE", 14.0), ("THE/TISANE", 6.0)]
    assert (data["subtotal"], data["tax"], data["total"]) == (20.0, 3.0, 23.0)


def test_a_number_that_belongs_to_the_name() -> None:
    text = (
        "CASSE-CROUTE SAMPLE\nQuebec, QC G1K 4G8\n2026-05-02 14:32\n"
        "1 POUTINE $12.00FP\n2 THE $6.00FP\n7 UP $3.50FP\n3 MUSKETEERS $1.99FP\n"
        "6 BAGELS $5.99FP\nBIERE\n2 @ $3.00 $6.00FP\n"
        "SOUS-TOTAL $35.48\nTPS $1.77\nTVQ $3.54\nTOTAL $40.79\n"
    )
    items = [
        (i["name"], i["quantity"], i["total_price"]) for i in _parse(text)["line_items"]
    ]
    assert items == [
        ("POUTINE", 1, 12.0),
        ("THE", 2, 6.0),
        ("7 UP", 1, 3.5),
        ("3 MUSKETEERS", 1, 1.99),
        ("6 BAGELS", 1, 5.99),
        ("BIERE", 2, 6.0),
    ]


def test_an_item_named_example_is_no_tip_table() -> None:
    text = (
        "EPICERIE SAMPLE\n505 RUE PRINCIPALE\nQUEBEC, QC G1K 4G8\n2026-05-02 14:32\n"
        "Example Service Kit 20% off 9.00\nSOUS-TOTAL 9.00\nTPS 0.45\nTVQ 0.90\nTOTAL 10.35\n"
    )
    data = _parse(text)
    assert (_rows(text), data["subtotal"]) == (
        [("Example Service Kit 20% off", 9.0)],
        9.0,
    )
    assert data["vendor_address"].startswith("505 RUE PRINCIPALE")


def test_tvo_is_a_misread_tvq() -> None:
    text = (
        "RESTO SAMPLE\nQuebec, QC G1K 4G8\n2026-04-28 14:32\n"
        "SOUPE $14.00 FP\nSOUS-TOTAL $14.00\nTPS $0.70\nTVO $1.40\nTOTAL $16.10\n"
    )
    data = _parse(text)
    assert _rows(text) == [("SOUPE", 14.0)]
    assert data["tax"] == 2.1


HEAD = "JOE DINER\n12 Main St\nAustin, TX 78701\n(512) 555-0100\n04/24/2026 18:01\nServer Amy\n"
CHECKS = (
    "Check #101\nBURGER 10.00\nCOKE 3.00\nSubtotal 13.00\nTax 8.25% 1.07\nTotal 14.07\n"
    "Check #102\nFRIES 6.00\nSALAD 9.00\nSubtotal 15.00\nTax 8.25% 1.24\nTotal 16.24\n"
)


@pytest.mark.parametrize(
    "tail",
    [
        "Grand Total 30.31\n",
        "VISA 30.31\n",
        "Subtotal 28.00\nTax 2.31\nTotal 30.31\n",
    ],
)
def test_a_bill_of_two_checks_keeps_both(tail: str) -> None:
    data = _parse(HEAD + CHECKS + tail)
    assert [i["name"] for i in data["line_items"]] == [
        "BURGER",
        "COKE",
        "FRIES",
        "SALAD",
    ]
    assert (data["subtotal"], data["tax"], data["total"]) == (28.0, 2.31, 30.31)
    assert data["tax_rate"] == 8.25


def test_two_checks_without_a_common_total_are_not_added_up() -> None:
    assert _parse(HEAD + CHECKS)["total"] == 14.07


def test_a_bill_printed_twice_counts_once() -> None:
    bill = "BURGER 10.00\nSubtotal 10.00\nTax 0.83\nTotal 10.83\n"
    for paid in ("", "CASH 21.66\nCHANGE 10.83\n"):
        data = _parse(HEAD + bill + bill + paid)
        assert (data["total"], len(data["line_items"])) == (10.83, 1)


def test_a_name_wrapped_above_its_row() -> None:
    head = "PET CORNER LTD\n4 Main Street, Limassol\n10/12/2026 14:09:00\n"
    text = head + (
        "Grilled chicken\nwith rice 2 5.00 10.00\nSalad 1 4.00 4.00\nBeef stew\n"
        "& onions 1 9.00 9.00\nTOTAL 23.00\n"
    )
    assert _rows(text) == [
        ("Grilled chicken with rice", 10.0),
        ("Salad", 4.0),
        ("Beef stew & onions", 9.0),
    ]
    # a line under its row still continues the name above
    text = head + "SWEATER 1 20.00 20.00\nCOZY M\nHat 1 5.00 5.00\nTOTAL 25.00\n"
    assert _rows(text) == [("SWEATER COZY M", 20.0), ("Hat", 5.0)]


def test_a_lower_case_name_is_a_whole_name() -> None:
    head = "PET CORNER LTD\n4 Main Street, Limassol\n10/12/2026 14:09:00\nWelcome\n"
    text = head + "iced latte 1 3.50 3.50\nOat milk\neBook 1 4.00 4.00\nTOTAL 7.50\n"
    assert _rows(text) == [("iced latte Oat milk", 3.5), ("eBook", 4.0)]


def test_a_count_of_one_is_no_vat_amount() -> None:
    text = (
        "PAPER SHOP LTD\n4 Main Street, Limassol\n10/12/2026\n"
        "Notebook 3.50 1.00 3.50\nPen set 5.00 1.00 5.00\nTOTAL 8.50\n"
    )
    assert [i["tax_rate"] for i in _parse(text)["line_items"]] == [None, None]


def test_a_star_rating_is_no_card() -> None:
    text = "SHOP\nTea 3.50\nTOTAL 3.50\nRate us ★★★★★ 2500 reviews\n"
    assert _parse(text).get("card_last4") is None


# --- payments --------------------------------------------------------------


def test_a_part_of_an_unknown_kind_is_no_split() -> None:
    parts = [("cash", 21), ("visa", 52.18), ("something", 50)]
    raw = {
        "total": "123.18",
        "payments": [{"method": m, "amount": a} for m, a in parts],
    }
    assert split_payments(raw) is None
