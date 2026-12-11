"""A guest bill and two photos of one card slip make one purchase (round 9).

The slip's amount rows ("Amount", "Tip Amount") were read as products, which
typed it as a receipt, and its approval code ("APPROVED 583375") was not
extracted, so the second photo of the slip could not join as a copy.
Synthetic receipts only.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from alibi.atoms.parser import printed_approval_code
from alibi.db.connection import DatabaseManager
from alibi.db.models import DocumentType
from alibi.processing.pipeline import ProcessingPipeline
from tests.test_tip_matching import _facts, _ingest, _items, _receipt

_SLIP_TEXT = (
    "MERCHANT COPY\nWillow Garden Restaurant\n04/12/2025 20:36:00\n"
    "Visa sale\nPAN: *********7201\nRef # 533818011234\n\n"
    "Amount EUR70.50\nTip Amount EUR7.05\nTotal Amount EUR77.55\n\n"
    "Approved\nAPPROVED {code}\n"
)


def _guest_bill() -> dict:
    bill = _receipt("70.50", "18:59", vendor="Willow Garden ---- CM LTD")
    bill["vendor_tax_id"] = "10343340E"
    bill["line_items"] = [
        {"name": "Soup", "quantity": 1, "total_price": "20.50"},
        {"name": "Main", "quantity": 1, "total_price": "50.00"},
    ]
    return bill


def _slip_photo(code: str, last4: str, kind: str = "payment_confirmation") -> dict:
    return {
        "document_type": kind,
        "vendor": "Willow Garden Restaurant",
        "date": "2026-09-07",
        "time": "20:36:00",
        "total": "77.55",
        "currency": "EUR",
        "payment_method": "card",
        "card_last4": last4,
        "authorization_code": "",
        "raw_text": _SLIP_TEXT.format(code=code),
    }


def test_printed_approval_code_formats() -> None:
    assert printed_approval_code("Approved\nAPPROVED 583375\n") == "583375"
    assert printed_approval_code("APPROVED: 12345678") == "12345678"
    assert printed_approval_code("Approved\nCardholder Device Verified") is None
    assert printed_approval_code("APPROVED 000000") is None
    assert printed_approval_code("Order approved 583375 by the manager") is None
    assert printed_approval_code(None) is None
    # a number on the line after a bare APPROVED is not the code
    assert printed_approval_code("APPROVED\n7201\nVISA") is None
    assert printed_approval_code("Status: APPROVED\n\n20251204") is None


def test_slip_amount_rows_are_not_products() -> None:
    junk = ProcessingPipeline._is_slip_junk_name
    for name in ("Amount", "Tip Amount", "Total Amount", "Sale Amount:", "AMOUNT"):
        assert junk(name), name
    for name in ("Amount of Joy candle", "Tip jar", "Mixed amount salad", "Tip"):
        assert not junk(name), name


def _override(data: dict) -> DocumentType:
    pipeline = ProcessingPipeline.__new__(ProcessingPipeline)
    pipeline.config = type("Cfg", (), {"prompt_mode": "specialized"})()  # type: ignore[assignment]
    return pipeline._apply_type_overrides(DocumentType.RECEIPT, data)


def test_one_line_card_receipt_named_amount_stays_a_receipt() -> None:
    """A parking or donation receipt whose only row is "Amount" or "Net Amount"
    is the purchase, not a slip artifact: card details alone do not retype it."""
    for label in ("Amount", "Net Amount"):
        data = {
            "document_type": "receipt",
            "vendor": "City Parking",
            "date": "2026-09-07",
            "total": "12.00",
            "currency": "EUR",
            "payment_method": "card",
            "card_last4": "7201",
            "line_items": [{"name": label, "total_price": 12.0}],
            "raw_text": f"City Parking\n{label} 12.00\nVISA ****7201\n",
        }
        assert _override(data) == DocumentType.RECEIPT, label
        assert len(data["line_items"]) == 1


def test_single_amount_row_with_slip_markers_is_a_payment_confirmation() -> None:
    data = _slip_photo("583375", "6936", kind="receipt")
    data["line_items"] = [{"name": "Amount", "total_price": 77.55}]
    assert _override(data) == DocumentType.PAYMENT_CONFIRMATION
    assert data["line_items"] == []


def test_slip_read_as_receipt_with_amount_rows_is_a_payment_confirmation() -> None:
    data = _slip_photo("583375", "6936", kind="receipt")
    data["line_items"] = [
        {"name": "Amount", "total_price": 70.5},
        {"name": "Tip Amount", "total_price": 7.05},
    ]
    pipeline = ProcessingPipeline.__new__(ProcessingPipeline)
    pipeline.config = type("Cfg", (), {"prompt_mode": "specialized"})()  # type: ignore[assignment]
    doc_type = pipeline._apply_type_overrides(DocumentType.RECEIPT, data)
    assert doc_type == DocumentType.PAYMENT_CONFIRMATION
    assert data["line_items"] == []


def test_bill_and_both_slip_photos_make_one_purchase(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """The second photo prints the same approval code but a card number read
    from the merchant id: it joins the purchase as a copy of the slip."""
    _ingest(db, tmp_path, "bill", _guest_bill())
    _ingest(db, tmp_path, "slipA", _slip_photo("583375", "7201"))
    _ingest(db, tmp_path, "slipB", _slip_photo("583375", "6936"))
    facts = _facts(db)
    assert len(facts) == 1
    assert Decimal(str(facts[0]["total_amount"])) == Decimal("77.55")
    assert _items(db, facts[0]["id"])["Tip"][0] == 7.05


def test_second_slip_with_another_approval_code_is_another_payment(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Same amount, minute and place, but another approval code: two payments."""
    _ingest(db, tmp_path, "bill", _guest_bill())
    _ingest(db, tmp_path, "slipA", _slip_photo("583375", "7201"))
    _ingest(db, tmp_path, "slipB", _slip_photo("583376", "7201"))
    assert len(_facts(db)) == 2


def test_second_slip_without_any_code_stays_apart(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """No printed code on the second photo: nothing proves a copy."""
    _ingest(db, tmp_path, "bill", _guest_bill())
    _ingest(db, tmp_path, "slipA", _slip_photo("583375", "7201"))
    plain = _slip_photo("583375", "6936")
    plain["raw_text"] = plain["raw_text"].replace("APPROVED 583375\n", "")
    _ingest(db, tmp_path, "slipB", plain)
    assert len(_facts(db)) == 2
