"""A bill and its tipped card slip stay one purchase, with one Tip item,
whatever order their photos are (re-)ingested in (round 9, Pushkin case).
Synthetic receipts only.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from alibi.clouds.correction import move_bundle
from alibi.db.connection import DatabaseManager
from tests.test_tip_matching import _facts, _ingest, _items, _receipt, _slip

BILL_VAT = "10343340E"


def _bill() -> dict:
    bill = _receipt("70.50", "18:59", vendor="SAMPLE BISTRO")
    bill["vendor_vat"] = BILL_VAT
    return bill


def _tipped_slip() -> dict:
    slip = _slip("77.55", "20:36", "AMOUNT EUR70.50\nTIP EUR7.05\nAUTH 583375")
    slip["vendor"] = "Sample Bistro Restaurant"
    slip["authorization_code"] = "583375"
    return slip


def _four(db: DatabaseManager, tmp_path: Path) -> None:
    """Two photos of the bill, then two photos of the slip."""
    _ingest(db, tmp_path, "bill1", _bill())
    _ingest(db, tmp_path, "bill2", _bill())
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    _ingest(db, tmp_path, "slip2", _tipped_slip())


def _one_purchase(db: DatabaseManager) -> None:
    facts = _facts(db)
    assert len(facts) == 1
    fact = facts[0]
    assert Decimal(str(fact["total_amount"])) == Decimal("77.55")
    tips = db.fetchall(
        "SELECT total_price FROM fact_items WHERE fact_id = ? AND name = 'Tip'",
        (fact["id"],),
    )
    assert [r["total_price"] for r in tips] == [7.05]
    assert round(sum(v[0] for v in _items(db, fact["id"]).values()), 2) == 77.55
    assert fact["event_time"].startswith("18:59")  # the bill's clock


def _split(db: DatabaseManager) -> None:
    """Put the bills in a cloud of their own, as an earlier version left them."""
    bills = db.fetchall(
        "SELECT b.id FROM bundles b WHERE b.bundle_type = 'basket' ORDER BY b.id"
    )
    first = move_bundle(db, bills[0]["id"], None, learn=False)
    assert first.success
    assert move_bundle(db, bills[1]["id"], first.target_cloud_id, learn=False).success
    assert len(_facts(db)) == 2


def test_four_photos_make_one_purchase_with_one_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _four(db, tmp_path)
    _one_purchase(db)


def test_reingested_slip_keeps_the_tip(db: DatabaseManager, tmp_path: Path) -> None:
    _four(db, tmp_path)
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    _ingest(db, tmp_path, "slip2", _tipped_slip())
    _one_purchase(db)


def test_reingested_slip_joins_the_bill_split_from_it(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _four(db, tmp_path)
    _split(db)
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    _one_purchase(db)


def test_reingested_bill_joins_the_slip_split_from_it(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _four(db, tmp_path)
    _split(db)
    _ingest(db, tmp_path, "bill2", _bill())
    _one_purchase(db)


def test_second_bill_of_the_tipped_amount_keeps_them_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Another table's bill of the same total that day: which bill the slip
    paid is not printed, so the split stays for the owner."""
    _four(db, tmp_path)
    _split(db)
    other = _receipt("70.50", "19:40", vendor="SAMPLE BISTRO")
    other["vendor_vat"] = BILL_VAT
    other["line_items"][0]["name"] = "Soup"
    _ingest(db, tmp_path, "other", other)
    n = len(_facts(db))
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    assert len(_facts(db)) == n


def test_lone_slip_with_two_bills_on_offer_stays_alone(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A cloud of one document is formation's decision: not re-paired."""
    _ingest(db, tmp_path, "bill1", _bill())
    other = _receipt("70.50", "19:40", vendor="SAMPLE BISTRO")
    other["vendor_vat"] = BILL_VAT
    other["line_items"][0]["name"] = "Soup"
    _ingest(db, tmp_path, "other", other)
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    assert len(_facts(db)) == 3


def test_bill_and_slip_photos_interleaved_make_one_purchase(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Bill, slip, second bill photo, second slip photo (adversarial review)."""
    _ingest(db, tmp_path, "bill1", _bill())
    _ingest(db, tmp_path, "slip1", _tipped_slip())
    _ingest(db, tmp_path, "bill2", _bill())
    _ingest(db, tmp_path, "slip2", _tipped_slip())
    _one_purchase(db)


def test_a_card_footer_does_not_stop_a_guessed_tip(
    db: DatabaseManager, tmp_path: Path
) -> None:
    bill = _bill()
    bill["payment_method"] = "card"
    bill["raw_text"] = "SAMPLE BISTRO\nWe accept VISA and MasterCard\nTOTAL 70.50"
    _ingest(db, tmp_path, "bill", bill)
    slip = _slip("77.55", "19:40")
    slip["vendor"] = "Sample Bistro Restaurant"
    _ingest(db, tmp_path, "slip", slip)
    facts = _facts(db)
    assert len(facts) == 1
    assert _items(db, facts[0]["id"])["Tip"][0] == 7.05


def test_a_printed_card_payment_keeps_a_larger_slip_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    bill = _bill()
    bill["payment_method"] = "card"
    bill["raw_text"] = "SAMPLE BISTRO\nPAYEE PAR :\nVISA : 70.50"
    _ingest(db, tmp_path, "bill", bill)
    slip = _slip("77.55", "19:40")
    slip["vendor"] = "Sample Bistro Restaurant"
    _ingest(db, tmp_path, "slip", slip)
    assert len(_facts(db)) == 2
