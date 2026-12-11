"""A tipped slip another shop's bill took goes back to its own receipt when
that receipt arrives (round 8, R7.4 limit L1). Synthetic receipts only.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from alibi.annotations.store import add_annotation, get_annotations
from alibi.db.connection import DatabaseManager
from tests.test_tip_matching import _facts, _ingest, _items, _receipt, _slip

OWN_VAT = "10009897G"
OTHER_VAT = "10342418C"


def _tipped_slip() -> dict:
    slip = _slip("110.00", "19:52", "AMOUNT EUR100.00\nTIP EUR10.00")
    slip["vendor"] = "SAMPLE HOTEL"
    slip["vendor_vat"] = OWN_VAT
    return slip


def _other_bill() -> dict:
    bill = _receipt("100.00", "18:13", vendor="OTHER BISTRO")
    bill["vendor_vat"] = OTHER_VAT
    return bill


def _own_bill(total: str = "100.00", time: str = "19:30") -> dict:
    bill = _receipt(total, time, vendor="SAMPLE HOTEL BAR")
    bill["vendor_vat"] = OWN_VAT
    return bill


def _by_vat(db: DatabaseManager) -> dict[str, dict[str, Any]]:
    return {f["vendor_key"]: f for f in _facts(db)}


def test_own_receipt_takes_its_slip_from_another_shops_bill(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "slip", _tipped_slip())
    _ingest(db, tmp_path, "other", _other_bill())
    assert len(_facts(db)) == 1  # the hotel-terminal fallback joined them
    other_fact = _facts(db)[0]
    add_annotation(db, "note", "fact", other_fact["id"], "note", "kept with the bill")

    _ingest(db, tmp_path, "own", _own_bill())

    facts = _by_vat(db)
    assert len(facts) == 2
    own, other = facts[OWN_VAT], facts[OTHER_VAT]
    assert Decimal(str(own["total_amount"])) == Decimal("110.00")
    assert _items(db, own["id"])["Tip"][0] == 10.0
    assert Decimal(str(other["total_amount"])) == Decimal("100.00")
    assert "Tip" not in _items(db, other["id"])
    notes = get_annotations(db, target_type="fact", target_id=other["id"])
    assert [a["value"] for a in notes] == ["kept with the bill"]


def test_own_receipt_with_a_different_total_leaves_the_slip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "slip", _tipped_slip())
    _ingest(db, tmp_path, "other", _other_bill())
    _ingest(db, tmp_path, "own", _own_bill("90.00"))
    facts = _by_vat(db)
    assert Decimal(str(facts[OTHER_VAT]["total_amount"])) == Decimal("110.00")
    assert len(_facts(db)) == 2
    assert "Tip" in _items(db, facts[OTHER_VAT]["id"])


def test_own_receipt_that_already_has_its_slip_leaves_the_tipped_one(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "slip", _tipped_slip())
    _ingest(db, tmp_path, "other", _other_bill())
    own_slip = _slip("100.00", "19:31")
    own_slip["vendor"] = "SAMPLE HOTEL"
    own_slip["vendor_vat"] = OWN_VAT
    _ingest(db, tmp_path, "ownslip", own_slip)
    _ingest(db, tmp_path, "own", _own_bill())
    facts = _facts(db)
    assert len(facts) == 2
    other = _by_vat(db)[OTHER_VAT]
    assert Decimal(str(other["total_amount"])) == Decimal("110.00")
    assert "Tip" in _items(db, other["id"])
