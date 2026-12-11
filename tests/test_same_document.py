"""Same-document test for a changed source file (synthetic readings)."""

from alibi.matching.same_document import compare, dates_in, has_enough_facts, times_in

_CAFE = """CORNER CAFE LTD
VAT 10999999X TEL 22000000
Flat white 3.20
Croissant 2.10
TOTAL 5.30
CARD 5.30
07.09.2026 {time}
"""
_CAFE_DATA = {"total": 5.30, "date": "2026-09-07", "time": "08:15"}


def test_same_receipt_read_by_another_engine_matches() -> None:
    old = _CAFE.format(time="08:15")
    new = old.replace(".", ",").replace("07,09,2026", "07.09.26")
    assert compare(old, new, _CAFE_DATA).same


def test_thousands_separators_match() -> None:
    old = "ООО Ромашка\nХлеб 1 250,00\nСыр 1 300,00\nИТОГ 2 550,00\n18-06-2026 21:48\n"
    new = old.replace("1 250,00", "1250.00").replace("2 550,00", "2,550.00")
    data = {"total": 2550, "date": "2026-06-18", "time": "21:48"}
    assert compare(old, new, data).same


def test_another_receipt_from_the_same_cafe_and_day_is_refused() -> None:
    """Same items, price and day; only the time differs."""
    old, new = _CAFE.format(time="08:15"), _CAFE.format(time="08:42")
    verdict = compare(old, new, _CAFE_DATA)
    assert not verdict.same
    assert verdict.missing == [
        "time 08:15 not found",
        "dates or times the original does not show",
    ]


def test_card_slip_of_the_same_purchase_is_refused() -> None:
    """Total, date and time match, nothing else does."""
    old = _CAFE.format(time="08:15") + "Receipt No 004211\n"
    slip = "JCC PAYMENT SYSTEMS\nTID 77001234 MID 0012345678\nSALE 5.30\n07/09/2026 08:15\n"
    assert not compare(old, slip, _CAFE_DATA).same


def test_anchor_the_original_did_not_show_is_not_required() -> None:
    """A date typed in by the owner cannot be looked for in the picture."""
    old = "CORNER CAFE\nFlat white 3.20\nCroissant 2.10\nTOTAL 5.30\nNo 004211\n"
    assert compare(old, old, {"total": 5.30, "date": "2026-09-07"}).same


def test_stored_reading_without_any_anchor_is_refused() -> None:
    old = "PETROL STATION\nVAT 10999999X TEL 22000000\nTOTAL 4O.OO\n2O.1O.2G\n"
    assert not compare(old, old, {"total": 40.0, "date": "2026-10-20"}).same


def test_whole_total_is_not_read_out_of_a_time() -> None:
    """TOTAL 5.00 on the stored kiosk receipt; the new one is 3.50 at 12:05."""
    old = (
        "KIOSK 24\nVAT 10999999X\nWater 2.00\nGum 3.00\nTOTAL 5.00\n05.06.2026 12:05\n"
    )
    new = "KIOSK 24\nVAT 10999999X\nWater 2.00\nMints 1.50\nTOTAL 3.50\n05.06.2026 12:05\n"
    data = {"total": 5.0, "date": "2026-06-05", "time": "12:05"}
    assert not compare(old, new, data).same


def test_next_months_invoice_is_refused() -> None:
    """Its period line repeats the stored invoice's date."""
    old = (
        "ACME HOSTING LTD VAT 10999999X\nInvoice 01.10.2026\n"
        "Period 01.09.2026 - 30.09.2026\nFee 25.21\nVAT 4.79\nTotal 30.00\n"
    )
    new = (
        "ACME HOSTING LTD VAT 10999999X\nInvoice 01.11.2026\n"
        "Period 01.10.2026 - 31.10.2026\nFee 25.21\nVAT 4.79\nTotal 30.00\n"
    )
    assert not compare(old, new, {"total": 30.0, "date": "2026-10-01"}).same


def test_day_and_month_swapped_is_another_day() -> None:
    old = _CAFE.format(time="08:15")
    new = old.replace("07.09.2026", "09.07.2026")
    assert not compare(old, new, _CAFE_DATA).same


def test_looping_stored_reading_still_matches() -> None:
    old = _CAFE.format(time="08:15") + "Flat white 3.20\n" * 40
    assert compare(old, _CAFE.format(time="08:15"), _CAFE_DATA).same


def test_month_name_dates_and_short_readings() -> None:
    assert dates_in("Date Jan 25, 2026, 8:08 AM") == dates_in("25 Jan 2026")
    assert len(dates_in("28 Feb'26 17:59")) == 1
    assert not dates_in("2 Margherita 12\nMarket 24, 2026")
    assert not has_enough_facts("CORNER CAFE\nThank you\n")


def test_next_months_invoice_with_month_name_dates_is_refused() -> None:
    for oct1, nov1 in (
        ("1st October 2026", "1st November 2026"),
        ("01-Oct-2026", "01-Nov-2026"),
    ):
        old = (
            f"TELECOM LTD VAT 10999999X Account 7700123\nInvoice date {oct1}\n"
            "Monthly fee 25.21\nVAT 4.79\nTotal 30.00\n"
        )
        new = old.replace(oct1, nov1) + f"Previous invoice {oct1}\n"
        assert not compare(old, new, {"total": 30.0, "date": "2026-10-01"}).same


def test_twelve_hour_times() -> None:
    assert times_in("2:22 PM") == {(14, 22)}
    assert times_in("12:05 am") == {(0, 5)}
    old = _CAFE.format(time="2:22 PM")
    new = _CAFE.format(time="2:22 AM")
    assert not compare(old, new, {"total": 5.30, "date": "2026-09-07"}).same
