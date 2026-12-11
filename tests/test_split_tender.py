"""A bill paid partly in cash and partly by card, and the card slip that pays
the card part, are one purchase (owner, 2026-12-11: SOUVENIRS DU LYS).
Synthetic receipts only.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from alibi.atoms.parser import split_payments
from alibi.db.connection import DatabaseManager
from alibi.extraction.text_parser import parse_ocr_text
from tests.test_tip_matching import _facts, _ingest, _slip

SHOP = "SAMPLE SOUVENIRS\n44 RUE SAMPLE\nQUEBEC, QC G1K 4G8\n27/04/2026 6:56PM\n"


def _parse(tail: str) -> dict:
    return parse_ocr_text(SHOP + "MUG $99.95\nT-SHIRT $23.23\n" + tail, "receipt").data


def test_cash_and_card_rows_make_the_payments() -> None:
    data = _parse("***TOTAL $123.18\nCASH $21.00\nCHARGE1 $102.18\nMERCI\n")
    assert data["payments"] == [
        {"method": "cash", "amount": 21.0},
        {"method": "card", "amount": 102.18},
    ]


def test_item_rows_above_the_total_are_no_tender() -> None:
    """Adversarial review: "BAR" and "CHARGE" item rows that add up."""
    text = SHOP + "BAR $21.00\nCHARGE $102.18\nTOTAL $123.18\nVISA $123.18\n"
    assert "payments" not in parse_ocr_text(text, "receipt").data


def test_a_debit_card_row_is_the_card_part() -> None:
    data = _parse("TOTAL $123.18\nCASH $21.00\nDEBIT CARD $102.18\n")
    assert data["payments"][1] == {"method": "card", "amount": 102.18}


def test_change_comes_off_the_cash() -> None:
    data = _parse("TOTAL $123.18\nCASH $40.00\nCHANGE $19.00\nVISA $102.18\n")
    assert data["payments"][0] == {"method": "cash", "amount": 21.0}


@pytest.mark.parametrize(
    "tail",
    [
        "TOTAL $123.18\nCASH $150.00\nCHANGE $26.82\n",  # cash only
        "TOTAL $123.18\nVISA: $123.18\n",  # card only
        "TOTAL $123.18\nCREDIT CARD $123.18\nCHANGE $0.00\n",
        "TOTAL $123.18\nCASH $21.00\nVISA $90.00\n",  # parts do not add up
        "TOTAL $123.18\nCARD NUMBER: 12345678\nCASH $21.00\n",  # a loyalty card
    ],
)
def test_no_split_without_both_parts_making_the_total(tail: str) -> None:
    assert "payments" not in _parse(tail)


def test_split_payments_needs_a_cash_part_and_the_total() -> None:
    ok = {
        "total": "123.18",
        "payments": [
            {"method": "cash", "amount": 21},
            {"method": "card", "amount": "102.18"},
        ],
    }
    assert split_payments(ok) is not None
    assert split_payments({**ok, "total": "130.00"}) is None
    two_cards = {
        "total": "30",
        "payments": [
            {"method": "card", "amount": 10},
            {"method": "visa", "amount": 20},
        ],
    }
    assert split_payments(two_cards) is None


def _bill() -> dict:
    return {
        "document_type": "receipt",
        "vendor": "SAMPLE SOUVENIRS",
        "date": "2026-04-27",
        "time": "18:56",
        "total": "123.18",
        "currency": "CAD",
        "payment_method": "cash + card",
        "payments": [
            {"method": "cash", "amount": 21.0},
            {"method": "card", "amount": 102.18},
        ],
        "line_items": [
            {"name": "MUG", "quantity": 1, "total_price": "99.95"},
            {"name": "T-SHIRT", "quantity": 1, "total_price": "23.23"},
        ],
    }


def _card_slip(amount: str = "102.18") -> dict:
    slip = _slip(
        amount, "18:57:07", "AMOUNT $" + amount + "\nAPPROVED", date="2026-04-27"
    )
    slip.update(vendor="SAMPLE SOUVENIRS", currency="CAD")
    return slip


@pytest.mark.parametrize("slip_first", [False, True])
def test_bill_and_its_card_slip_are_one_purchase(
    db: DatabaseManager, tmp_path: Path, slip_first: bool
) -> None:
    order = [("slip", _card_slip()), ("bill", _bill())]
    for name, data in order if slip_first else order[::-1]:
        _ingest(db, tmp_path, name, data)
    facts = _facts(db)
    assert len(facts) == 1
    fact = facts[0]
    assert Decimal(str(fact["total_amount"])) == Decimal("123.18")
    assert fact["status"] == "confirmed"
    assert "21.0" in str(fact["payments"])


def test_a_slip_of_another_amount_stays_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _bill())
    _ingest(db, tmp_path, "slip", _card_slip("110.00"))
    assert len(_facts(db)) == 2


def test_a_gift_card_part_is_no_card_charge() -> None:
    raw = {
        "total": "123.18",
        "payments": [
            {"method": "cash", "amount": 21},
            {"method": "gift card voucher", "amount": "102.18"},
        ],
    }
    assert split_payments(raw) is None
    raw["payments"][1]["method"] = "visa"
    assert split_payments(raw) is not None


@pytest.mark.parametrize("order", ["ASB", "BSA", "SAB", "SBA", "ABS", "BAS"])
def test_a_second_bill_of_the_card_part_amount_stays_its_own_purchase(
    db: DatabaseManager, tmp_path: Path, order: str
) -> None:
    """Adversarial review: a plain bill of 102.18 the same evening and one
    slip of 102.18 never merge the two bills, in any order."""
    plain = _bill()
    plain.update(total="102.18", time="18:58", payment_method="card")
    del plain["payments"]
    plain["line_items"] = [{"name": "CAP", "quantity": 1, "total_price": "102.18"}]
    docs = {"A": _bill(), "B": plain, "S": _card_slip()}
    for key in order:
        _ingest(db, tmp_path, key, docs[key])
    facts = _facts(db)
    assert sorted(Decimal(str(f["total_amount"])) for f in facts) == [
        Decimal("102.18"),
        Decimal("123.18"),
    ]
