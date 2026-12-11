"""Regressions the round-8 replay of the production snapshot found. Synthetic
text and bundles modelled on the documents that changed.
"""

from __future__ import annotations

from typing import Any

from alibi.clouds.collapse import try_collapse
from alibi.db.models import Cloud, CloudStatus, FactStatus
from alibi.extraction.text_parser import classify_ocr_text, parse_ocr_text


def _bundle(
    btype: str,
    bid: str,
    vendor: str,
    total: str,
    vat: str | None = None,
    items: tuple[tuple[str, str, bool], ...] = (),
) -> dict[str, Any]:
    vendor_data: dict[str, Any] = {"name": vendor}
    if vat:
        vendor_data["vat_number"] = vat
    atoms: list[dict[str, Any]] = [
        {"atom_type": "vendor", "data": vendor_data},
        {
            "atom_type": "amount",
            "data": {"value": total, "currency": "EUR", "semantic_type": "total"},
        },
        {"atom_type": "datetime", "data": {"value": "2026-06-08 10:00:00"}},
    ]
    for name, price, tip in items:
        data: dict[str, Any] = {"name": name, "quantity": "1", "total_price": price}
        if tip:
            data["tip"] = True
        atoms.append({"atom_type": "item", "data": data})
    return {"bundle_id": bid, "bundle_type": btype, "atoms": atoms}


def _collapse(bundles: list[dict[str, Any]]) -> Any:
    return try_collapse(Cloud(id="c", status=CloudStatus.FORMING), bundles)


def test_cyprus_tic_under_afm_label_is_tax_id_not_vat() -> None:
    # Cyrillic Ф in the label, a 12xxxxxxL number, the VAT after "ΦΠΑ No"
    text = (
        "JUMBO TRADING LTD\nΑФM 12044824H ΦΠA No 10044824F\n"
        "10/12/2026 14:30\nItem 5.00\nTOTAL 5.00\n"
    )
    data = parse_ocr_text(text, "receipt").data
    assert data.get("vendor_tax_id") == "12044824H"
    assert data.get("vendor_vat") != "12044824H"
    # a Greek nine-digit ΑΦΜ stays the VAT
    greek = "ALPHA CANTEEN A.E\nΑФM 800799211\nΣΥΝΟΛΟ 12,70\n"
    assert parse_ocr_text(greek, "receipt").data.get("vendor_vat") == "800799211"


def test_terminal_slip_printed_with_fiscal_receipt_stays_receipt() -> None:
    slip = (
        "ПАО ВТБ\nТерминал: W0243388\nОплата\nОДОБРЕНО\nСУММА: 5184.12 RUB\n"
        "Карта:МИР PAN:************5985\nКод авторизации:XV2A7I\n"
    )
    fiscal = (
        "07.07.26 09:10\nИНН: 420900063247\n"
        "ФН К. 7384440901096382\nКАССОВЫЙ ЧЕК\nПродажа N65430\n"
    )
    assert classify_ocr_text(slip + fiscal) == "receipt"
    assert classify_ocr_text(slip) == "payment_confirmation"


def test_tip_slip_of_another_registration_does_not_confirm_the_vendor() -> None:
    receipt = ("basket", "r", "FENTRODIA LTD", "45.00", "10342418C")
    tip = (("TIP", "4.50", True),)
    other = ("payment_record", "s", "AMARA HOTEL", "49.50", "10009897G")
    conflicting = _collapse([_bundle(*receipt), _bundle(*other, items=tip)])
    # the join stays, but two registrations are no vendor corroboration
    assert conflicting.collapsed
    assert conflicting.fact.status == FactStatus.PARTIAL
    # no registration on the slip: the tip still corroborates
    bare = ("payment_record", "s", "AMARA HOTEL", "49.50")
    assert (
        _collapse([_bundle(*receipt), _bundle(*bare, items=tip)]).fact.status
        == FactStatus.CONFIRMED
    )
    # a VAT and its TIC twin are one registration
    twin = ("payment_record", "s", "AMARA HOTEL", "49.50", "12342418X")
    assert (
        _collapse([_bundle(*receipt), _bundle(*twin, items=tip)]).fact.status
        == FactStatus.CONFIRMED
    )


def test_slip_only_adjustment_keeps_its_base_amount_line() -> None:
    slip = _bundle(
        "basket",
        "b",
        "BLAXTON YQB",
        "89.49",
        items=(("SALE", "79.16", False), ("TIP", "10.33", False)),
    )
    items = _collapse([slip]).items
    assert [str(i.total_price) for i in items] == ["79.16", "10.33"]
    # a receipt with products and its slip's "Amount" row still count once
    receipt = _bundle(
        "basket",
        "r",
        "CAFE",
        "10.00",
        items=(("Milk", "4.00", False), ("Bread", "6.00", False)),
    )
    amount_slip = _bundle(
        "payment_record", "s", "CAFE", "10.00", items=(("Amount", "10.00", False),)
    )
    assert len(_collapse([receipt, amount_slip]).items) == 2


def test_restore_base_lines_is_bounded_on_a_long_document() -> None:
    """Many filtered lines: no exponential search, the filter stands."""
    import time
    from decimal import Decimal

    from alibi.clouds.collapse import _restore_base_lines
    from alibi.db.models import FactItem

    def item(name: str, price: str) -> FactItem:
        return FactItem(
            id=name, fact_id="f", atom_id=name, name=name, total_price=Decimal(price)
        )

    items = [item("TIP", "1.00")] + [item(f"Amount {n}", "0.37") for n in range(40)]
    kept = [True] + [False] * 40
    started = time.monotonic()
    assert _restore_base_lines(kept, items, Decimal("999.99")) == kept
    assert time.monotonic() - started < 1.0
