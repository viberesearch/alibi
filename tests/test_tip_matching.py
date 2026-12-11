"""A card slip that pays its receipt plus a tip joins that receipt's purchase.

Owner decisions (2026-11-14): the tip is a "Tip" line item of the purchase,
and a slip without a printed tip matches on amount and time alone (the tip is
the difference). Synthetic receipts only.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from alibi.atoms.parser import printed_tip
from alibi.db.connection import DatabaseManager
from alibi.services.reconcile import reconcile_fact
from alibi.extraction.yaml_cache import write_yaml_cache
from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash


def _ingest(db: DatabaseManager, tmp_path: Path, name: str, data: dict) -> None:
    """Write ``data`` as the YAML of a new file (its own document type) and ingest it."""
    src = tmp_path / "inbox" / f"{name}.jpg"
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(b"synthetic-" + name.encode())
    write_yaml_cache(src, data, data["document_type"], file_hash=compute_file_hash(src))
    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error


def _receipt(
    total: str, time: str, vendor: str = "MM", date: str = "2026-09-07"
) -> dict:
    return {
        "document_type": "receipt",
        "vendor": vendor,
        "date": date,
        "time": time,
        "total": total,
        "currency": "EUR",
        "line_items": [
            {"name": "Pasta", "quantity": 1, "total_price": "60.00"},
            {
                "name": "Wine",
                "quantity": 1,
                "total_price": f"{Decimal(total) - 60:.2f}",
            },
        ],
    }


def _slip(total: str, time: str, text: str = "", date: str = "2026-09-07") -> dict:
    return {
        "document_type": "payment_confirmation",
        "vendor": "SAMPLE HOSPITALITY LTD",
        "date": date,
        "time": time,
        "total": total,
        "currency": "EUR",
        "payment_method": "card",
        "raw_text": f"SAMPLE HOSPITALITY LTD\nSALE:\n{total}\n{text}\nVISA",
    }


def _facts(db: DatabaseManager) -> list[dict[str, Any]]:
    return [dict(r) for r in db.fetchall("SELECT * FROM facts ORDER BY total_amount")]


def _items(db: DatabaseManager, fact_id: str) -> dict[str, tuple[float, Any]]:
    return {
        r["name"]: (r["total_price"], r["category_path"])
        for r in db.fetchall(
            "SELECT name, total_price, category_path FROM fact_items WHERE fact_id = ?",
            (fact_id,),
        )
    }


def test_printed_tip_formats() -> None:
    assert printed_tip("SALE:\n(104.50 + 10.45 Tip)\n") == Decimal("10.45")
    assert printed_tip("AMOUNT EUR50.00\nTIP EUR6.55\nTOTAL EUR56.55") == Decimal(
        "6.55"
    )
    assert printed_tip("Tip Amount: €7.05") == Decimal("7.05")
    assert printed_tip("PAYMENT WITH TIP\nTIP:  EUR 0,00") == 0  # no tip, for sure
    assert printed_tip("REFUND\nAMOUNT EUR110.00") == 0
    assert printed_tip("Tip for the team is not included.") is None


def test_printed_tip_joins_the_receipt(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "bill", _receipt("104.50", "17:20"))
    _ingest(db, tmp_path, "slip", _slip("114.95", "17:21", "(104.50 + 10.45 Tip)"))

    facts = _facts(db)
    assert len(facts) == 1
    fact = facts[0]
    assert Decimal(str(fact["total_amount"])) == Decimal("114.95")
    items = _items(db, fact["id"])
    assert items["Tip"] == (10.45, "adjustment > tip")
    assert round(sum(v[0] for v in items.values()), 2) == 114.95
    # Reconcile leaves the tip out: the receipt lines already add up.
    assert reconcile_fact(db, fact["id"]).n_fixes == 0


def test_slip_first_then_receipt(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "slip", _slip("113.30", "22:31", "(103.00 + 10.30 Tip)"))
    _ingest(db, tmp_path, "bill", _receipt("103.00", "20:04"))
    facts = _facts(db)
    assert len(facts) == 1
    assert _items(db, facts[0]["id"])["Tip"][0] == 10.30


def test_unprinted_tip_is_the_difference(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "slip", _slip("112.00", "13:40"))
    facts = _facts(db)
    assert len(facts) == 1
    assert _items(db, facts[0]["id"])["Tip"][0] == 12.0


def test_slip_before_the_receipt_is_another_purchase(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "slip", _slip("112.00", "12:50"))
    assert len(_facts(db)) == 2


def test_tip_over_thirty_percent_is_another_purchase(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "slip", _slip("135.00", "13:30"))
    assert len(_facts(db)) == 2


def test_two_possible_receipts_merge_with_neither(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill1", _receipt("100.00", "13:00", vendor="MM"))
    _ingest(db, tmp_path, "bill2", _receipt("101.00", "13:05", vendor="Other Bistro"))
    _ingest(db, tmp_path, "slip", _slip("110.00", "13:40"))
    assert len(_facts(db)) == 3


def test_receipt_with_its_own_slip_takes_no_second(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "slip1", _slip("110.00", "13:30", "(100.00 + 10.00 Tip)"))
    _ingest(db, tmp_path, "slip2", _slip("108.00", "13:45"))
    assert len(_facts(db)) == 2


def test_exact_amount_beats_a_tip(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "bill1", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "bill2", _receipt("108.00", "13:20"))
    _ingest(db, tmp_path, "slip", _slip("108.00", "13:25"))
    # A receipt has the slip's exact amount: no tip is guessed for the 100.00
    # one. (The slip's other name keeps it apart from that receipt.)
    assert not db.fetchall("SELECT 1 FROM fact_items WHERE name = 'Tip'")
    assert [f["total_amount"] for f in _facts(db)][0] == 100.0


def test_printed_zero_tip_vetoes_the_difference(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "slip", _slip("105.00", "13:20", "TIP: EUR 0,00"))
    assert len(_facts(db)) == 2


def test_tip_purchase_takes_no_second_receipt(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "slip", _slip("110.00", "13:30", "(100.00 + 10.00 Tip)"))
    _ingest(db, tmp_path, "bill1", _receipt("100.00", "13:00"))
    _ingest(db, tmp_path, "bill2", _receipt("110.00", "13:25"))
    for fact in _facts(db):
        items = _items(db, fact["id"])
        assert round(sum(v[0] for v in items.values()), 2) == fact["total_amount"]


def test_slip_naming_another_shop_is_not_an_unprinted_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A 1.70 'STOP & SHOP' slip is not a 0.25 tip on a 1.45 'Plus Discount' receipt."""
    _ingest(db, tmp_path, "bill", _receipt("100.00", "09:40", vendor="Plus Discount"))
    slip = _slip("112.00", "10:15")
    slip["vendor"] = "STOP & SHOP C.T.M"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2


def test_slip_sharing_a_name_word_takes_an_unprinted_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("34.31", "13:00", vendor="ESPACE VEGO"))
    slip = _slip("44.50", "13:20")
    slip["vendor"] = "A!Espace pour la vie"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 1


def test_printed_tip_slip_of_another_registration_pays_the_bill(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A hotel's terminal at a leased restaurant (owner, 2026-11-14): the
    receipt's registration stays the purchase's."""
    slip = _slip("110.00", "19:52", "AMOUNT EUR100.00\nTIP EUR10.00")
    slip["vendor"] = "SAMPLE HOTEL"
    slip["vendor_vat"] = "10009897G"
    _ingest(db, tmp_path, "slip", slip)
    bill = _receipt("100.00", "18:13", vendor="SAMPLE RESTAURANT")
    bill["vendor_vat"] = "10342418C"
    _ingest(db, tmp_path, "bill", bill)
    facts = _facts(db)
    assert len(facts) == 1
    assert facts[0]["vendor_key"] == "10342418C"
    assert _items(db, facts[0]["id"])["Tip"][0] == 10.0


def test_unprinted_tip_of_another_registration_stays_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    bill = _receipt("100.00", "18:13")
    bill["vendor_vat"] = "10342418C"
    _ingest(db, tmp_path, "bill", bill)
    slip = _slip("110.00", "19:52")
    slip["vendor_vat"] = "10009897G"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2


def _cross_vat_pair(slip_text: str = "AMOUNT EUR100.00\nTIP EUR10.00") -> tuple:
    slip = _slip("110.00", "19:52", slip_text)
    slip["vendor"] = "SAMPLE HOTEL"
    slip["vendor_vat"] = "10009897G"
    bill = _receipt("100.00", "18:13", vendor="SAMPLE RESTAURANT")
    bill["vendor_vat"] = "10342418C"
    return slip, bill


def test_cross_registration_receipt_first_keeps_the_receipts_vat(
    db: DatabaseManager, tmp_path: Path
) -> None:
    slip, bill = _cross_vat_pair()
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "slip", slip)
    facts = _facts(db)
    assert len(facts) == 1
    assert facts[0]["vendor_key"] == "10342418C"


def test_cross_registration_needs_an_unpaid_bill(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A receipt that prints its own payment was settled: no other shop's slip."""
    slip, bill = _cross_vat_pair()
    bill["payment_method"] = "cash"
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2


def test_cross_registration_tip_over_thirty_percent_stays_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    slip, bill = _cross_vat_pair("AMOUNT EUR100.00\nTIP EUR40.00")
    slip["total"] = "140.00"
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2


def test_own_registration_receipt_wins_over_another(
    db: DatabaseManager, tmp_path: Path
) -> None:
    other = _receipt("100.00", "19:00", vendor="OTHER BISTRO")
    other["vendor_vat"] = "10342418C"
    own = _receipt("100.00", "19:30", vendor="SAMPLE HOTEL BAR")
    own["vendor_vat"] = "10009897G"
    _ingest(db, tmp_path, "other", other)
    _ingest(db, tmp_path, "own", own)
    slip, _ = _cross_vat_pair()
    _ingest(db, tmp_path, "slip", slip)
    joined = [f for f in _facts(db) if Decimal(str(f["total_amount"])) == 110]
    assert len(joined) == 1
    assert joined[0]["vendor_key"] == "10009897G"


def test_same_name_slip_takes_an_unprinted_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Identical or transliterated names are one shop ("Cafe Ole", Greek/Latin)."""
    for i, (bill_name, slip_name) in enumerate(
        [("Cafe Ole", "CAFE OLE"), ("ΜΑΡΙΝΑ ΤΑΒΕΡΝΑ", "MARINA TAVERNA")]
    ):
        date = f"2026-09-0{i + 1}"
        _ingest(db, tmp_path, f"b{i}", _receipt("100.00", "13:00", bill_name, date))
        slip = _slip("110.00", "13:30", date=date)
        slip["vendor"] = slip_name
        _ingest(db, tmp_path, f"s{i}", slip)
    assert len(_facts(db)) == 2


def test_acquirer_slip_takes_an_unprinted_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("100.00", "13:00", vendor="Plus Discount"))
    slip = _slip("110.00", "13:30")
    slip["vendor"] = "JCC PAYMENT SYSTEMS"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 1


def test_receipt_and_slip_of_one_vat_join_across_clocks(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Till 13:34, terminal 14:01: one registration, the exact amount."""
    bill = _receipt("106.36", "13:34", vendor="Plus Discount Market")
    bill["vendor_vat"] = "10153201Q"
    bill["payment_method"] = "visa"
    _ingest(db, tmp_path, "bill", bill)
    slip = _slip("106.36", "14:01:28")
    slip["vendor_vat"] = "10153201Q"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 1


def test_receipt_and_slip_without_vat_keep_the_twenty_minute_window(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "bill", _receipt("106.36", "13:34"))
    _ingest(db, tmp_path, "slip", _slip("106.36", "14:01:28"))
    assert len(_facts(db)) == 2


def test_late_window_needs_the_receipts_card_payment(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A receipt paid in cash is not paid by a card slip 40 minutes later."""
    bill = _receipt("106.36", "12:00", vendor="Plus Discount Market")
    bill["vendor_vat"] = "10153201Q"
    bill["payment_method"] = "cash"
    _ingest(db, tmp_path, "bill", bill)
    slip = _slip("106.36", "12:40")
    slip["vendor_vat"] = "10153201Q"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2


def test_two_same_coffees_forty_minutes_apart_stay_two(
    db: DatabaseManager, tmp_path: Path
) -> None:
    def doc(kind: str, time: str) -> dict:
        d = (
            _receipt("102.80", time, vendor="Cafe Sample")
            if kind == "r"
            else _slip("102.80", time)
        )
        d["vendor_vat"] = "10153201Q"
        if kind == "r":
            d["payment_method"] = "visa"
        return d

    for name, kind, time in (
        ("rA", "r", "10:00"),
        ("sA", "s", "10:01"),
        ("rB", "r", "10:40"),
        ("sB", "s", "10:41"),
    ):
        _ingest(db, tmp_path, name, doc(kind, time))
    assert len(_facts(db)) == 2
