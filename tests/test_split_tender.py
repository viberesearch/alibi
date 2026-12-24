"""A bill paid partly in cash and partly by card, and the card slip that pays
the card part, are one purchase (owner, 2026-12-11: SOUVENIRS DU LYS).
Synthetic receipts only.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from alibi.atoms.parser import split_payments
from alibi.db.connection import DatabaseManager
from alibi.extraction.text_parser import parse_ocr_text
from tests.test_tip_matching import _facts, _ingest, _items, _slip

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


# --- limits lifted 2026-12-24: tips, disagreeing photos, three parts ----------


def _totals(db: DatabaseManager) -> list[Decimal]:
    return sorted(Decimal(str(f["total_amount"])) for f in _facts(db))


def _tipped_slip() -> dict:
    slip = _slip(
        "112.18",
        "19:05:07",
        "AMOUNT $102.18\nTIP $10.00\nTOTAL $112.18\nAPPROVED",
        date="2026-04-27",
    )
    slip.update(vendor="SAMPLE SOUVENIRS", currency="CAD")
    return slip


def _paid(fact: dict) -> list[Decimal]:
    return sorted(Decimal(str(p["amount"])) for p in json.loads(fact["payments"]))


@pytest.mark.parametrize("order", ["BT", "TB", "BST", "BTS", "SBT", "TBS"])
def test_a_tip_on_the_slip_of_a_split_bill(
    db: DatabaseManager, tmp_path: Path, order: str
) -> None:
    copy = _card_slip()
    for doc in (copy, tipped := _tipped_slip()):
        doc["authorization_code"] = "123456"
    docs = {"B": _bill(), "S": copy, "T": tipped}
    for key in order:
        _ingest(db, tmp_path, key, docs[key])
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("133.18")
    assert _items(db, fact["id"])["Tip"][0] == 10.0
    assert _paid(fact) == [Decimal("21"), Decimal("112.18")]


def test_an_unprinted_tip_on_a_split_bill_is_not_guessed(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _bill())
    _ingest(db, tmp_path, "slip", _card_slip("112.18"))
    assert _totals(db) == [Decimal("112.18"), Decimal("123.18")]


@pytest.mark.parametrize("order", ["PQS", "QPS", "SQP"])
def test_one_photo_that_shows_the_card_part_is_enough(
    db: DatabaseManager, tmp_path: Path, order: str
) -> None:
    other = _bill()
    del other["payments"]
    other["payment_method"] = "card"
    docs = {"P": _bill(), "Q": other, "S": _card_slip()}
    for key in order:
        _ingest(db, tmp_path, key, docs[key])
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("123.18")
    assert _paid(fact) == [Decimal("21"), Decimal("102.18")]


def test_three_parts_are_read() -> None:
    data = _parse("TOTAL $123.18\nCASH $40.00\nCHANGE DUE $19.00\nVISA $102.18\n")
    assert data["payments"][0] == {"method": "cash", "amount": 21.0}
    data = _parse("TOTAL $123.18\nCASH $21.00\nVISA $52.18\nMASTERCARD $50.00\n")
    assert [p["amount"] for p in data["payments"]] == [21.0, 52.18, 50.0]
    data = _parse("TOTAL $123.18\nCASH $21.00\nGIFT CARD $52.18\nVISA $50.00\n")
    assert [p["method"] for p in data["payments"]] == ["cash", "gift card", "card"]


@pytest.mark.parametrize(
    "tail",
    [
        "TOTAL $123.18\nCASH $21.00\nVISA $52.18\nMC $40.00\n",  # not the total
        "TOTAL $123.18\nVISA $52.18\nMC $50.00\nDEBIT $21.00\n",  # no cash part
        "TOTAL $123.18\nCASH $21.00\nVISA $52.18\nTHANK YOU\nMC $50.00\n",
    ],
)
def test_three_rows_that_are_no_split(tail: str) -> None:
    assert "payments" not in _parse(tail)


def test_two_slips_pay_the_two_card_parts(db: DatabaseManager, tmp_path: Path) -> None:
    bill = _bill()
    bill["payments"] = [
        {"method": "cash", "amount": 21.0},
        {"method": "card", "amount": 52.18},
        {"method": "card", "amount": 50.0},
    ]
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "one", _card_slip("52.18"))
    _ingest(db, tmp_path, "two", _card_slip("50.00"))
    (fact,) = _facts(db)
    assert Decimal(str(fact["total_amount"])) == Decimal("123.18")
    assert _paid(fact) == [Decimal("21"), Decimal("50"), Decimal("52.18")]


# --- adversarial review 2026-12-24 ------------------------------------------


def _three_parts(one: float = 52.18, two: float = 50.0) -> dict:
    bill = _bill()
    cash = round(123.18 - one - two, 2)
    bill["payments"] = [
        {"method": "cash", "amount": cash},
        {"method": "card", "amount": one},
        {"method": "card", "amount": two},
    ]
    return bill


def _part_slip(amount: str, code: str, tip: str | None = None) -> dict:
    slip = _card_slip(amount)
    slip["authorization_code"] = code
    if tip:
        base = Decimal(amount) - Decimal(tip)
        slip["raw_text"] = (
            f"AMOUNT ${base}\nTIP ${tip}\nTOTAL ${amount}\nAPPROVED CODE {code}"
        )
    return slip


@pytest.mark.parametrize("order", ["BST", "BTS", "SBT", "TBS", "STB"])
@pytest.mark.parametrize("vendor", ["HARBOUR PHARMACY", "SAMPLE SOUVENIRS"])
def test_a_later_purchase_photographed_twice_stays_apart(
    db: DatabaseManager, tmp_path: Path, order: str, vendor: str
) -> None:
    slip = _part_slip("102.18", "111111")
    slip.update(vendor=vendor, time="21:26:00")
    docs = {"B": _bill(), "S": slip, "T": dict(slip)}
    for key in order:
        _ingest(db, tmp_path, key, docs[key])
    assert _totals(db) == [Decimal("102.18"), Decimal("123.18")]


@pytest.mark.parametrize("order", ["BST", "BTS", "SBT", "TBS"])
@pytest.mark.parametrize("first_tip", [None, "5.00"])
def test_each_card_part_may_have_its_own_tip(
    db: DatabaseManager, tmp_path: Path, order: str, first_tip: str | None
) -> None:
    first = "57.18" if first_tip else "52.18"
    docs = {
        "B": _three_parts(),
        "S": _part_slip(first, "111111", first_tip),
        "T": _part_slip("56.00", "222222", "6.00"),
    }
    for key in order:
        _ingest(db, tmp_path, key, docs[key])
    (fact,) = _facts(db)
    assert _paid(fact) == [Decimal("21"), *sorted([Decimal(first), Decimal("56")])]
    assert Decimal(str(fact["total_amount"])) == sum(_paid(fact))


def test_a_card_part_does_not_block_another_shops_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    bistro = {**_bill(), "vendor": "RIVER BISTRO", "total": 95.0, "time": "18:50"}
    del bistro["payments"]
    bistro["line_items"] = [{"name": "Dinner", "quantity": 1, "total_price": 95.0}]
    slip = _card_slip("102.18")
    slip.update(vendor="RIVER HOLDINGS LTD", time="19:20:00")
    for key, doc in (("B", _bill()), ("X", bistro), ("S", slip)):
        _ingest(db, tmp_path, key, doc)
    assert _totals(db) == [Decimal("102.18"), Decimal("123.18")]


def test_equal_parts_of_a_bill_photographed_twice(
    db: DatabaseManager, tmp_path: Path
) -> None:
    for key in "BC":
        _ingest(db, tmp_path, key, _three_parts(50.0, 50.0))
    (fact,) = _facts(db)
    assert _paid(fact) == [Decimal("23.18"), Decimal("50"), Decimal("50")]


def test_two_photos_of_one_slip_settle_one_part(
    db: DatabaseManager, tmp_path: Path
) -> None:
    slip = {**_part_slip("50.00", "111111"), "card_last4": "1111"}
    for key, doc in (("B", _three_parts(50.0, 50.0)), ("S", slip), ("T", dict(slip))):
        _ingest(db, tmp_path, key, doc)
    (fact,) = _facts(db)
    cards = [p.get("card_last4") for p in json.loads(fact["payments"])]
    assert sorted(cards, key=str) == ["1111", None, None]


def test_a_tipped_slip_without_card_details(
    db: DatabaseManager, tmp_path: Path
) -> None:
    slip = _tipped_slip()
    for key in ("payment_method", "card_last4", "authorization_code"):
        slip.pop(key, None)
    _ingest(db, tmp_path, "bill", _bill())
    _ingest(db, tmp_path, "slip", slip)
    (fact,) = _facts(db)
    assert _paid(fact) == [Decimal("21"), Decimal("112.18")]
