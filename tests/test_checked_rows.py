"""Receipt rows that print their own arithmetic (name, count, price, total),
whole-order discounts and the payabl. card slip. Synthetic texts."""

from __future__ import annotations

from typing import Any

import pytest

from alibi.extraction.text_parser import classify_ocr_text, parse_ocr_text


def _parse(text: str, doc_type: str = "receipt") -> dict[str, Any]:
    return dict(parse_ocr_text(text, doc_type=doc_type).data)


def _rows(text: str) -> list[tuple[Any, ...]]:
    return [
        (i["name"], i["quantity"], i["unit_price"], i["total_price"])
        for i in _parse(text)["line_items"]
    ]


HEAD = "PET CORNER LTD\n4 Main Street, Limassol\n10/12/2026 14:09:00\n"


def test_price_count_vat_rate_total_with_name_lines_below() -> None:
    text = HEAD + (
        "SWEATER    20.00    1    19%    20.00\nCOZY M\nGREY\n"
        "CAT FOOD 15.00 5% 30.00\n"
    )
    # 15.00 with no count is not 30.00: the layout is refused as a whole
    assert ("SWEATER COZY M GREY", 1, 20.0, 20.0) not in _rows(text)
    text = text.replace("15.00 5%", "15.00 2 5%") + (
        "WITH KRILL\nΣυν. Ποσότητα : 3\nSIX PAYMENT 50.00\nΠοσό ΦΠΑ : 4.62\n"
        "Εισπρακτέο Ποσό : € 50.00\n5 28.57 1.43\n19 16.81 3.19\n"
    )
    assert _rows(text) == [
        ("SWEATER COZY M GREY", 1, 20.0, 20.0),
        ("CAT FOOD WITH KRILL", 2, 15.0, 30.0),
    ]
    assert [i["tax_rate"] for i in _parse(text)["line_items"]] == [19.0, 5.0]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("Energy Drink 2.000 1.75 0 3.50", ("Energy Drink", 2, 1.75, 3.5)),
        ("CUTLET 2 pcs 1.000 3.50 3.50 C\n0.00", ("CUTLET 2 pcs", 1, 3.5, 3.5)),
        ("CREPES 1.000 3.503.50 C", ("CREPES", 1, 3.5, 3.5)),
        ("Tea 1 @ 3.50 3.50", ("Tea", 1, 3.5, 3.5)),
        ("Filter - 3.50 3.50", ("Filter", 1, 3.5, 3.5)),
    ],
)
def test_other_column_orders(row: str, expected: tuple[Any, ...]) -> None:
    assert _rows(f"{HEAD}{row}\nTOTAL 3.50\nCARD 3.50\n") == [expected]


def test_a_weighed_row_keeps_the_weight_as_the_unit_quantity() -> None:
    (item,) = _parse(HEAD + "BANANA 1.050 2.00 0 2.10\nTotal 2.10\n")["line_items"]
    assert (item["quantity"], item["unit_quantity"], item["unit_raw"]) == (
        1,
        1.05,
        "kg",
    )


def test_rows_that_do_not_make_the_printed_total_are_left_to_the_other_readers() -> (
    None
):
    from alibi.extraction.text_parser import _extract_checked_rows

    def rows(text: str) -> Any:
        return _extract_checked_rows(text.split("\n"))

    assert rows("Tea 3.50 3.50\nTotal 4.50\nCash 3.50") is None
    # a discounted row does not multiply out, so the item list is incomplete
    assert rows("Tea 3.50 3.50\nKEFIR 500 G 1.000 2.90 1.50\nTotal 3.50") is None
    # detail rows of the name above them, and price per litre with litres
    assert rows("Shawarma\n1 serv x 14.50 14.50\nTotal 14.50") is None
    assert rows("PUMP 7 UNL95 1.500 10.00 15.00\nTotal 15.00") is None


def test_an_order_discount_between_subtotal_and_total_is_a_negative_row() -> None:
    text = HEAD + (
        "Name Qty Amount\nShawarma 15.00\nSubtotal: 15.00\n"
        "Take away 20% - 20% -3.00\nTOTAL DUE: 12.00\nBank Cards 12.00\n"
    )
    rows = _rows(text)
    assert rows == [("Shawarma", 1, 15.0, 15.0), ("Take away 20%", 1, -3.0, -3.0)]
    discount = _parse(text)["line_items"][1]
    assert (discount["category"], discount["subcategory"]) == ("adjustment", "discount")
    # An amount that does not explain the total is not taken.
    assert len(_rows(text.replace("-3.00", "-2.00"))) == 1


def test_payabl_slip_reads_the_merchant_and_the_sale_amount() -> None:
    text = (
        "payab_\n14.12.2026 12:46\nReceipt number 00053\nCORNER SHOP LIMITED\n"
        "Limassol\nMerchant ID: ***********0100\nTerminal ID: ****1370\n"
        "RECEIPT FOR CUSTOMER\nAPPROVED\nSale € 3.50\n************4242 /00 (L)\n"
        "MASTERCARD\nAuth. code: 100300\nNo Pin\n"
    )
    assert classify_ocr_text(text) == "payment_confirmation"
    data = _parse(text, "payment_confirmation")
    assert (data["vendor"], data["total"]) == ("CORNER SHOP LIMITED", 3.5)
    assert (data["card_last4"], data["authorization_code"]) == ("4242", "100300")


def test_a_company_number_and_tic_without_a_label() -> None:
    text = (
        "CORNER SHOP LIMITED\n5 Main Street, Limassol\nHE123456 12123456P\n"
        "APPROVED\nSale € 3.50\n************4242\nMASTERCARD\nAuth. code: 100300\n"
    )
    data = _parse(text, "payment_confirmation")
    assert data["vendor_tax_id"] == "12123456P"
    assert "HE123456" not in str(data.get("vendor_address"))


SHOP = "Papas Market\nLimassol\n05/12/2026 13:15\n"


def test_barcodes_above_their_items_and_tax_codes() -> None:
    text = SHOP + (
        "4006381333931\nCutlet 1.000 5.30 5.30 C\n5901234123457\n"
        "Wine 1.000 9.00 9.00 D\nTOTAL 14.30\nVAT SUMMARY\n"
        "C 5.00% 0.25 5.30\nD 19.00% 1.44 9.00\n"
    )
    rows = [
        (i["name"], i["barcode"], i["tax_rate"]) for i in _parse(text)["line_items"]
    ]
    assert rows == [("Cutlet", "4006381333931", 5.0), ("Wine", "5901234123457", 19.0)]


def test_a_priced_line_outside_the_rows_is_not_lost() -> None:
    text = SHOP + (
        "Newspaper 1.50\nBread 2 2.00 4.00\nPens 1 3.00 3.00\nTOTAL 8.50\n"
        "CASH 8.50\nTOTAL 19% 7.00\nTOTAL 0% 1.50\n"
    )
    assert "Newspaper" in [i["name"] for i in _parse(text)["line_items"]]


@pytest.mark.parametrize(
    ("line", "code"),
    [
        ("AUTH CODE:\n100200", "100200"),
        ("Approval: 05/12/2026\nAUTH CODE: 100200", "100200"),
        ("AUTH CODE\n1 Milk", None),
    ],
)
def test_the_authorization_code_is_not_a_date_or_a_count(
    line: str, code: str | None
) -> None:
    data = _parse(f"{SHOP}Milk 2.00\nTOTAL 2.00\nVISA ****4242\n{line}\n")
    assert data.get("authorization_code") == code


def test_a_section_heading_is_not_part_of_a_name() -> None:
    text = SHOP + "Greek Salad 1 6.50 6.50\nMAINS\nSouvlaki 2 8.00 16.00\nTOTAL 22.50\n"
    names = [i["name"] for i in _parse(text)["line_items"]]
    assert names == ["Greek Salad", "Souvlaki"]
