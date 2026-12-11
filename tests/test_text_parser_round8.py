"""Round-8 parser fixes: times, dates, VAT labels, slips, amounts, service charge.

Synthetic receipts and OCR fragments only.
"""

import pytest

from alibi.extraction.text_parser import (
    _extract_date_time,
    finalize_time,
    normalize_time_value,
    parse_ocr_text,
)


def _time_of(text: str) -> str | None:
    data: dict = {}
    _extract_date_time(text, data, [])
    return data.get("time")


class TestTimeParsing:
    def test_dot_then_colon_time_after_date(self):
        data: dict = {}
        _extract_date_time("Date 13/11/2026 11.59:48 EUR", data, [])
        assert data["time"] == "11:59:48"
        assert data["date"] == "2026-11-13"

    def test_iso_t_time_keeps_hour(self):
        assert _time_of("HTS: 2026-04-29T13:27:04") == "13:27:04"

    def test_labelled_times_unchanged(self):
        assert _time_of("TIME:10:10:58") == "10:10:58"
        assert _time_of("TIME: :16:39 u.u.") == "16:39"

    def test_dotted_triplet_is_not_a_time(self):
        assert _time_of("ref 12.30.45") is None

    def test_invoice_number_is_not_a_time(self):
        assert _time_of("Inv 1234:56:78") is None

    def test_tail_of_longer_clock_never_matches(self):
        # every H:MM:SS with a one or two character prefix must read the hour
        for prefix in ("T", ".", ":", " ", "-", "T ", " -"):
            got = _time_of(f"x{prefix}13:27:04")
            assert got in ("13:27:04", None), (prefix, got)
            assert got != "27:04", prefix

    def test_impossible_clock_after_date_falls_back(self):
        data: dict = {}
        _extract_date_time("13/11/2026 26:44", data, [])
        assert "time" not in data

    def test_unpadded_time_is_padded(self):
        assert _time_of("TIME 9:14:56") == "09:14:56"


class TestNormalizeTimeValue:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("27:04", None),
            ("26:44", None),
            ("9:14:56", "09:14:56"),
            ("3:21", "03:21"),
            ("14:30:00", "14:30:00"),
            ("12:60", None),
            ("noon", None),
            ("", None),
            (None, None),
            ("6:35 PM", "18:35"),
            ("2026-11-13T14:30:00.250Z", "14:30:00"),
            ("14:30:00.250", "14:30:00"),
        ],
    )
    def test_rules(self, raw, expected):
        assert normalize_time_value(raw) == expected


class TestFinalizeTime:
    def test_pm_marker_applied(self):
        ex = {"time": "01:34"}
        finalize_time(ex, "TIME:: 01:34 μ.μ.")
        assert ex["time"] == "13:34"

    def test_noon_am_becomes_midnight_hour(self):
        ex = {"time": "12:05"}
        finalize_time(ex, "12:05 a.m.")
        assert ex["time"] == "00:05"

    def test_24h_time_with_pm_is_unchanged(self):
        ex = {"time": "14:44"}
        finalize_time(ex, "14:44 PM")
        assert ex["time"] == "14:44"

    def test_impossible_hour_rederived_from_text(self):
        ex = {"time": "26:44"}
        finalize_time(ex, "TIME 14:44 PM")
        assert ex["time"] == "14:44"

    def test_impossible_hour_without_text_dropped(self):
        ex = {"time": "26:44"}
        finalize_time(ex, None)
        assert "time" not in ex

    def test_other_pm_time_does_not_move_purchase_time(self):
        ex = {"time": "08:00"}
        finalize_time(ex, "Open 08:00 - 10:00 p.m.\nTIME 08:00")
        assert ex["time"] == "08:00"

    def test_no_text_leaves_valid_hour(self):
        ex = {"time": "01:34"}
        finalize_time(ex, "")
        assert ex["time"] == "01:34"


def test_atoms_parser_drops_invalid_time():
    from alibi.atoms.parser import _parse_datetime_atom

    atom = _parse_datetime_atom("doc", {"date": "2026-11-13", "time": "27:04"})
    assert atom is not None and atom.data["value"] == "2026-11-13"
    atom = _parse_datetime_atom("doc", {"date": "2026-11-13", "time": "9:14:56"})
    assert atom is not None and atom.data["value"] == "2026-11-13 09:14:56"


def test_slip_with_mixed_separator_time_parses():
    text = "JCC\nTerminal ID: *****6247\n13/11/2026 11.59:48\nSALE EUR 10,00"
    res = parse_ocr_text(text, "payment_confirmation")
    assert res.data.get("time") == "11:59:48"


def _header(text: str) -> dict:
    from alibi.extraction.text_parser import ParseResult  # noqa: F401

    return parse_ocr_text(text, "receipt").data


class TestVatAndTaxIdLines:
    @pytest.mark.parametrize("line", ["10226732M /", "10226732M/", "10226732 M ."])
    def test_bare_vat_with_trailing_junk(self, line):
        data = _header(f"ANIMAL HEALTH LTD\nclinic@example.com\n{line}\nTotal 10,00")
        assert data.get("vendor_vat") == "10226732M"

    @pytest.mark.parametrize(
        "line",
        [
            "10226732M extra",
            "25583334 /",
            "12345678AB",
            "1234567890123",
            "Tel 99386999 /",
            "10226731M /",  # wrong check letter
        ],
    )
    def test_bare_vat_negatives(self, line):
        data = _header(f"ANIMAL HEALTH LTD\nclinic@example.com\n{line}\nTotal 10,00")
        assert not data.get("vendor_vat")

    def test_tax_id_with_registry_prefix(self):
        data = _header("Baloo\nTax ID HE 452255\nMain St 5, Larnaca\nTotal 3,00")
        assert data.get("vendor_tax_id") == "HE 452255"
        assert "Tax ID" not in (data.get("vendor_address") or "")

    def test_vat_with_letter_and_tic_variant_on_one_line(self):
        data = _header(
            "E.K.S LTD\nV.A.T. No.: 10154482 N T.L.C. No.: 12154482 P\nTotal 3,00"
        )
        assert data.get("vendor_vat") == "10154482N"
        assert data.get("vendor_tax_id") == "12154482P"

    def test_tic_variants_need_digits_and_letter(self):
        data = _header("SHOP\nT.L.C. No.: soon\nVAT NO.\nTotal 3,00")
        assert not data.get("vendor_tax_id")
        assert not data.get("vendor_vat")
        data = _header("SHOP\nFIT C NO 12154482P\nTotal 3,00")
        assert data.get("vendor_tax_id") == "12154482P"


SLIP_TID_FIRST = """JCC PAYMENT SYSTEMS
MERCHANT COPY
Terminal ID: *****6247
PAN: *************5679
VISA
SALE EUR 10,00
AUTH CODE: 123456
"""


class TestCardSlipFields:
    def test_card_last4_skips_terminal_line(self):
        from alibi.extraction.text_parser import _extract_payment

        data: dict = {}
        _extract_payment(SLIP_TID_FIRST, data)
        assert data["card_last4"] == "5679"

    def test_junk_ids_not_captured(self):
        from alibi.extraction.text_parser import _extract_payment

        data: dict = {}
        _extract_payment(SLIP_TID_FIRST, data)
        assert "merchant_id" not in data
        assert "terminal_id" not in data

    def test_real_ids_still_captured(self):
        from alibi.extraction.text_parser import _extract_payment

        data: dict = {}
        _extract_payment("TERMINAL ID 66238120\nMERCHANT NO: 7700123\n", data)
        assert data["terminal_id"] == "66238120"
        assert data["merchant_id"] == "7700123"

    def test_tid_only_masked_number_is_not_a_card(self):
        from alibi.extraction.text_parser import _extract_payment

        data: dict = {}
        _extract_payment("TID: *****0438\nTOTAL 5,00", data)
        assert "card_last4" not in data

    def test_unlabelled_and_inline_formats(self):
        from alibi.extraction.text_parser import _extract_payment

        for text, want in (
            ("VISA 7201\nTOTAL 1,00", "7201"),
            ("CARD ****-7201", "7201"),
            ("Карта: ************1234", "1234"),
            ("****7201", "7201"),
        ):
            data: dict = {}
            _extract_payment(text, data)
            assert data["card_last4"] == want, text


def _date_of(text: str) -> str | None:
    data: dict = {}
    _extract_date_time(text, data, [])
    return data.get("date")


class TestDatePriority:
    VISIT = "VET CLINIC\n380651 13-Nov-26 11:59\nVaccination fee 20,00"
    NEXT = "Next vaccination: 13/11/2027"

    def test_next_vaccination_does_not_outrank_visit_date(self):
        assert _date_of(self.VISIT + "\n" + self.NEXT) == "2026-11-13"
        assert _date_of(self.NEXT + "\n" + self.VISIT) == "2026-11-13"

    def test_future_date_in_other_pattern_family(self):
        assert _date_of(self.VISIT + "\nNext visit 2027-11-13") == "2026-11-13"

    def test_valid_until_is_skipped_when_another_date_exists(self):
        assert _date_of("Gift voucher\nValid until 31.12.2026\nDate: 10/10/2026") == (
            "2026-10-10"
        )

    def test_only_a_labelled_future_date_is_still_used(self):
        assert _date_of("Voucher\nValid until 31.12.2026") == "2026-12-31"
        assert _date_of("Invoice\nDue date 01/12/2026") == "2026-12-01"

    def test_invoice_date_beats_due_date(self):
        text = "Invoice date: 01/11/2026\nDue date 01/12/2026"
        assert _date_of(text) == "2026-11-01"

    def test_greek_label_picks_the_receipt_date(self):
        text = "ΤΙΜΗ ΥΠΑΝΔΟΥ 11.12.2026\nHMEP:30/05/2026 17:24"
        assert _date_of(text) == "2026-05-30"

    def test_unlabelled_dates_earliest_position_wins(self):
        assert _date_of("10/10/2026\n12/10/2026") == "2026-10-10"

    def test_product_expiry_still_skipped(self):
        assert _date_of("Date: 12/02/2026\nExp 03-Dec-25") == "2026-02-12"

    def test_line_order_does_not_matter(self):
        lines = [
            "Shop",
            "Date: 05/06/2026 10:00",
            "Expires 01/01/2030",
            "Next 02/02/2027",
        ]
        import itertools

        for perm in itertools.permutations(lines):
            assert _date_of("\n".join(perm)) == "2026-06-05", perm

    def test_invalid_first_match_falls_through(self):
        assert _date_of("31/02/2026\n12/03/2026") == "2026-03-12"


def _items(text: str) -> list[dict]:
    return parse_ocr_text(text, "receipt").data.get("line_items", [])


class TestGroupedAmounts:
    def test_total_label_with_amount_on_next_line(self):
        text = (
            "КОФЕ\nДата: 24.11.2026 12:30\nБэйгл 1 500,00\nИТОГО К ОПЛАТЕ:\n3 980,00\n"
        )
        assert parse_ocr_text(text, "receipt").data["total"] == 3980.0

    def test_item_line_with_grouped_price(self):
        text = (
            "КОФЕ\nДата: 24.11.2026 12:30\n"
            "Бэйгл 240г 1 1 500,00\nСырники 1 100,00\nИТОГО: 2 600,00\n"
        )
        res = parse_ocr_text(text, "receipt")
        assert res.data["total"] == 2600.0
        assert [i["total_price"] for i in res.data["line_items"]] == [1500.0, 1100.0]

    def test_five_digit_group(self):
        text = "Магазин\nДата: 24.11.2026\nТовар 12 345,67\nИТОГО 12 345,67\n"
        res = parse_ocr_text(text, "receipt")
        assert res.data["total"] == 12345.67

    def test_quantity_then_price_resolved_by_total(self):
        base = "МАГАЗИН\nДата: 24.11.2026 12:30\nМолоко 3 250,00\nХлеб 1 80,00\n"
        qty = parse_ocr_text(base + "ИТОГО: 330,00\n", "receipt").data
        assert [i["total_price"] for i in qty["line_items"]] == [250.0, 80.0]
        grouped = parse_ocr_text(base + "ИТОГО: 3 330,00\n", "receipt").data
        assert [i["total_price"] for i in grouped["line_items"]] == [3250.0, 80.0]

    def test_mixed_rows_each_resolved(self):
        text = (
            "МАГАЗИН\nДата: 24.11.2026 10:00\nМолоко 3 250,00\nСыр 1 380,00\n"
            "Хлеб 1 80,00\nИТОГО: 1 710,00\n"
        )
        # milk 250 (3 pcs), cheese 1 380, bread 80
        res = parse_ocr_text(text, "receipt").data
        assert [i["total_price"] for i in res["line_items"]] == [250.0, 1380.0, 80.0]

    def test_english_receipt_unchanged(self):
        text = "CAFE\nDate 12/02/2026\nCoffee Qty 2 3.50\nTea 1.20\nTOTAL 4.70\n"
        res = parse_ocr_text(text, "receipt").data
        assert res["total"] == 4.7
        assert [i["total_price"] for i in res["line_items"]] == [3.5, 1.2]

    def test_phone_number_is_not_an_amount(self):
        from alibi.extraction.text_parser import _group_amounts

        text, rows = _group_amounts("Магазин\nТел 8 800 555,35\nИТОГО 10,00")
        assert "8 800 555,35" in text and not rows

    def test_vat_row_group_is_joined(self):
        from alibi.extraction.text_parser import _group_amounts

        text, _ = _group_amounts("Магазин\nНДС 10% 1 234,50")
        assert "10% 1234,50" in text

    def test_unambiguous_dot_and_comma_groups(self):
        from alibi.extraction.text_parser import _group_amounts

        text, _ = _group_amounts("TUTAR 1.330,00 TL\nTotal 1,234.56 EUR")
        assert "1330,00" in text and "1234.56" in text

    def test_implausible_total_lowers_confidence(self):
        text = "Магазин\nДата: 24.11.2026\nТовар 1 500,00\nИТОГО 20,00\n"
        res = parse_ocr_text(text, "receipt")
        assert res.field_confidence["total"] < 0.5 or res.data["total"] == 1500.0


GREEK_TIPPED = """CAFE TEST LTD
ΕΞΥΠΗΡΕΤΗΤΗΣ 1
AID: A0000000031010
VISA ****1234
ΠΟΣΟ/AMOUNT EUR50,00
ΦΙΛΟΔΩΡΗΜΑ/TIP EUR5,00
ΣΥΝΟΛΟ/TOTAL EUR55,00
AUTH CODE 123456
"""
GREEK_UNTIPPED = """CAFE TEST LTD
VISA ****1234
AID: A0000000031010
ΠΟΣΟ/AMT: 859,32 EUR
AUTH CODE 123456
"""
SBER_SLIP = """ПАО СБЕРБАНК Оплата
T: 20437252 M:2010000002288
MIR A0000006581010
Карта:(E4) ***************7631
Сумма (Руб): 3530.00
Комиссия за операцию - 0 Руб.
ОДОБРЕНО
К/А: 31E6HW RRN: 623529972108
"""
SBER_TIPPED = SBER_SLIP.replace("Комиссия", "Чаевые (Руб): 350.00\nКомиссия")
VTB_SLIP = """ПАО ВТБ
Терминал: W0243389
Оплата
ОДОБРЕНО
СУММА: 8814.62
RUB
Карта:МИР PAN:************
5985
Номер ссылки RRN: 621988216355
"""
TURKISH_SLIP = """POS NO: PS031144
SATIŞ
******* **** **** 2989
TUTAR
1.330,00 TL
TW Visa Card
ONAY KODU : 046411
"""


class TestSlipClassification:
    @pytest.mark.parametrize(
        "text",
        [GREEK_TIPPED, GREEK_UNTIPPED, SBER_SLIP, SBER_TIPPED, VTB_SLIP, TURKISH_SLIP],
    )
    def test_slips_are_payment_confirmations(self, text):
        from alibi.extraction.text_parser import classify_ocr_text

        assert classify_ocr_text(text) == "payment_confirmation"

    def test_russian_fiscal_receipt_stays_receipt(self):
        from alibi.extraction.text_parser import classify_ocr_text

        text = (
            "ООО Магазин\nИНН 7707083893\nЧЕК 12 ПРИХОД\n"
            "Хлеб 1 шт 45,00\nМолоко 1 шт 89,90\nИТОГ 134,90\n"
            "БЕЗНАЛИЧНЫМИ 134,90\nКарта: MIR ****1234\nОДОБРЕНО RRN 123456789012\n"
        )
        assert classify_ocr_text(text) == "receipt"

    def test_greek_supermarket_with_card_block_stays_receipt(self):
        from alibi.extraction.text_parser import classify_ocr_text

        text = (
            "ΣΟΥΠΕΡ ΜΑΡΚΕΤ ΛΤΔ\nΠΟΣΟ\nΓΑΛΑ 1Λ 1,20\nΨΩΜΙ 0,95\nΤΥΡΙ 2 x 2,40 4,80\n"
            "ΜΗΛΑ 1,10\nΝΕΡΟ 0,50\nΣΥΝΟΛΟ 8,55\nVISA ****1234\nAUTH CODE 654321\n"
            "TERMINAL 12345678\nΠΟΣΟ EUR 8,55\n"
        )
        assert classify_ocr_text(text) == "receipt"

    def test_tipped_restaurant_bill_with_qty_rows_stays_receipt(self):
        from alibi.extraction.text_parser import classify_ocr_text

        text = (
            "RESTAURANT\nQty Item Price\n2 x Pizza 24,00\n1 x Salad 8,00\n"
            "Subtotal 32,00\nTip 3,00\nTotal 35,00\nVISA ****1234 APPROVED\n"
            "AUTH CODE 1111\nTERMINAL 22222222\n"
        )
        assert classify_ocr_text(text) == "receipt"


class TestSlipTotals:
    def _total(self, text):
        return parse_ocr_text(text, "payment_confirmation").data.get("total")

    def test_greek_tipped_total_line(self):
        assert self._total(GREEK_TIPPED) == 55.0

    def test_greek_amt_line(self):
        assert self._total(GREEK_UNTIPPED) == 859.32

    def test_sber_amount_and_tip_without_total_line(self):
        assert self._total(SBER_SLIP) == 3530.0
        assert self._total(SBER_TIPPED) == 3880.0

    def test_vtb_amount(self):
        assert self._total(VTB_SLIP) == 8814.62

    def test_turkish_amount_on_next_line(self):
        assert self._total(TURKISH_SLIP) == 1330.0

    def test_tip_atoms(self):
        from alibi.atoms.parser import printed_tip

        assert str(printed_tip("ΦΙΛΟΔΩΡΗΜΑ/TIP EUR5,00")) == "5.00"
        assert str(printed_tip("Чаевые (Руб): 350,00")) == "350.00"
        assert str(printed_tip("TIP: EUR 0,00")) == "0"


BILL = """КАФЕ ТЕСТ
Дата: 26.06.2026 18:08
Салат 1 200,00
Суп 800,00
Чай 500,00
{charge}
ИТОГО К ОПЛАТЕ: {total}
"""


class TestServiceCharge:
    def _parse(self, charge: str, total: str) -> dict:
        return parse_ocr_text(BILL.format(charge=charge, total=total), "receipt").data

    def test_percent_line_becomes_adjustment_item(self):
        data = self._parse("Обслуживание 10% 250.00", "2 750,00")
        items = data["line_items"]
        service = [i for i in items if i.get("subcategory") == "service"]
        assert len(service) == 1
        assert service[0]["category"] == "adjustment"
        assert service[0]["total_price"] == 250.0
        assert round(sum(i["total_price"] for i in items), 2) == 2750.0

    def test_surcharge_line_with_grouped_amount(self):
        data = self._parse('Надбавка "Обслуживание": +250,00', "2 750,00")
        assert sum(i["total_price"] for i in data["line_items"]) == 2750.0

    def test_integer_amount_after_percent_sign(self):
        data = self._parse("% Обслуживания 250", "2 750,00")
        assert sum(i["total_price"] for i in data["line_items"]) == 2750.0

    def test_bill_without_charge_still_mismatches(self):
        data = self._parse("", "2 750,00")
        assert not any(i.get("subcategory") == "service" for i in data["line_items"])
        assert sum(i["total_price"] for i in data["line_items"]) == 2500.0

    def test_charge_that_does_not_explain_the_total_is_not_added(self):
        from alibi.extraction.text_parser import _record_service_charge

        data = {
            "total": 3100.0,
            "line_items": [
                {"name": "Салат", "total_price": 1200.0},
                {"name": "Суп", "total_price": 800.0},
                {"name": "Чай", "total_price": 500.0},
            ],
        }
        assert not _record_service_charge(['Надбавка "Обслуживание": +250,00'], data)
        assert len(data["line_items"]) == 3

    def test_item_already_parsed_is_tagged_not_duplicated(self):
        from alibi.extraction.text_parser import _record_service_charge

        data = {
            "total": 2750.0,
            "line_items": [
                {"name": "Салат", "total_price": 1200.0},
                {"name": "Суп", "total_price": 800.0},
                {"name": "Чай", "total_price": 500.0},
                {"name": "Обслуживание 10%", "total_price": 250.0},
            ],
        }
        assert _record_service_charge(["Обслуживание 10% 250.00"], data)
        assert len(data["line_items"]) == 4
        assert data["line_items"][3]["subcategory"] == "service"


VAT_COLUMN = """HB TEST IMPORTS LTD
Tel: 25000000
13/11/2026 11:59:48
Qty Description Extend VAT%
2.000 RED BULL 4.20 {rate}
Subtotal 3.53
VAT1 {rate}% 0.67
Total EUR4.20
Paid Cash EUR4.20
"""


class TestVatPercentColumn:
    @pytest.mark.parametrize("rate", ["19.00", "5.00", "9.00"])
    def test_rate_column_is_not_the_line_total(self, rate):
        data = parse_ocr_text(VAT_COLUMN.format(rate=rate), "receipt").data
        items = data["line_items"]
        assert [i["total_price"] for i in items] == [4.2]
        assert data["total"] == 4.2

    def test_greek_header(self):
        text = VAT_COLUMN.replace("VAT%", "ΦΠΑ%").format(rate="19.00")
        items = parse_ocr_text(text, "receipt").data["line_items"]
        assert [i["total_price"] for i in items] == [4.2]

    def test_subtotal_is_not_an_item(self):
        text = "SHOP\n13/11/2026 11:59\nTea 2.00\nSubtotal 2.00\nTotal 2.00\n"
        names = [i["name"] for i in parse_ocr_text(text, "receipt").data["line_items"]]
        assert not any("ubtotal" in n for n in names)

    def test_true_price_after_amount_is_kept_without_header(self):
        text = "SHOP\n13/11/2026 11:59\nTea 2.00 5.00\nTotal 5.00\n"
        items = parse_ocr_text(text, "receipt").data["line_items"]
        assert [i["total_price"] for i in items] == [5.0]

    def test_value_that_is_not_a_printed_rate_is_kept(self):
        text = VAT_COLUMN.format(rate="19.00").replace("4.20 19.00", "4.20 2.50")
        items = parse_ocr_text(text, "receipt").data["line_items"]
        assert items[0]["total_price"] == 2.5


SHIFTED = """HB TEST IMPORTS LTD
13/11/2026 11:59:48
RED BULL 4.20
Subtotal 4.20 19.00
VAT1 19.00% 3.53
Total 0.67
Paid Cash 4.20
"""


def _totals(text: str) -> dict:
    return parse_ocr_text(text, "receipt").data


def _summary(
    sub: float, vat: float, total: float, rate: int = 19, tail: str = ""
) -> str:
    return (
        "SHOP LTD\n13/11/2026 11:59\nItem 1.00\n"
        f"Subtotal {sub:.2f}\nVAT1 {rate:.2f}% {vat:.2f}\nTotal {total:.2f}\n{tail}"
    )


class TestTaxSummaryOrder:
    def test_shifted_column_is_repaired(self):
        data = _totals(SHIFTED)
        assert (data["subtotal"], data["tax"], data["total"]) == (3.53, 0.67, 4.2)

    def test_vat_percent_column_after_subtotal(self):
        text = (
            "SHOP LTD\n13/11/2026 11:59\nItem 4.20\nSubtotal 3.53 19.00\n"
            "VAT1 19.00% 0.67\nTotal 4.20\nPaid Cash 4.20\n"
        )
        data = _totals(text)
        assert (data["subtotal"], data["tax"], data["total"]) == (3.53, 0.67, 4.2)

    @pytest.mark.parametrize("rate", [5, 9, 19, 24])
    def test_every_permutation_is_put_back(self, rate):
        import itertools

        net = 20.0
        vat = round(net * rate / 100, 2)
        gross = round(net + vat, 2)
        for perm in itertools.permutations((net, vat, gross)):
            text = _summary(*perm, rate=rate, tail=f"Paid Cash {gross:.2f}\n")
            data = _totals(text)
            if abs(perm[0] + perm[1] - perm[2]) <= 0.02:
                # as printed it adds up: nothing is reassigned
                assert (data["subtotal"], data["tax"], data["total"]) == perm
                continue
            assert (data["subtotal"], data["tax"], data["total"]) == (
                net,
                vat,
                gross,
            ), perm

    def test_discount_receipt_untouched(self):
        text = (
            "SHOP\n13/11/2026 11:59\nSubtotal 10.00\nDiscount 1.00\n"
            "VAT1 19.00% 1.44\nTotal 9.00\nPaid Cash 9.00\n"
        )
        data = _totals(text)
        assert (data["subtotal"], data["total"]) == (10.0, 9.0)

    def test_two_vat_rates_untouched(self):
        text = (
            "SHOP\n13/11/2026 11:59\nSubtotal 4.20\nVAT1 19.00% 3.53\n"
            "VAT2 5.00% 0.10\nTotal 0.67\nPaid Cash 4.20\n"
        )
        assert _totals(text)["total"] == 0.67

    def test_correct_identity_untouched(self):
        data = _totals(_summary(3.53, 0.67, 4.20, tail="Paid Cash 4.20\n"))
        assert (data["subtotal"], data["tax"], data["total"]) == (3.53, 0.67, 4.2)

    def test_cash_tender_above_total_untouched(self):
        data = _totals(_summary(3.53, 0.67, 4.20, tail="Cash 20.00\nChange 15.80\n"))
        assert data["total"] == 4.2


GREEK_QTY_TILL = """SUPERMARKET TEST LTD
VAT: 60024172V
DATE: 20/03/2026 10:16
KOKKINOS RYZI BIO 5,25 5
Qty:1,000 @ 5,25 each
PEARL BARLEY 800GR 3,25 5
Qty:1,000 @ 3,25 each
KOTOPOULO KITRINO 9,27 5
Qty:2,180 @ 4,25 each
TOTAL: 17,77
"""


class TestGreekQtyLines:
    def test_name_comes_from_the_line_above_the_qty_line(self):
        items = parse_ocr_text(GREEK_QTY_TILL, "receipt").data["line_items"]
        assert [i["name"] for i in items] == [
            "KOKKINOS RYZI BIO",
            "PEARL BARLEY",
            "KOTOPOULO KITRINO",
        ]
        assert not any(i["name"].lower().startswith("qty") for i in items)
        assert round(sum(i["total_price"] for i in items), 2) == 17.77

    def test_qty_line_sets_unit_price_and_weight(self):
        items = parse_ocr_text(GREEK_QTY_TILL, "receipt").data["line_items"]
        assert items[2]["unit_price"] == 4.25
        assert items[2]["unit_quantity"] == 2.18


class TestJunkVendors:
    @pytest.mark.parametrize(
        "heading",
        [
            "ΦΟΡΟΛΟΓΙΚΗ ΝΟΜΙΜΗ ΑΠΟΔΕΙΞΗ",
            "*ΦΟΡΟΛΟΓΙΚΗ ΝΟΜΙΜΗ ΑΠΟΔΕΙΞΗ-ΕΝΑΡΞΗ*",
            "Φορολογική Νόμιμη Απόδειξη",
            "ΑΠΟΔΕΙΞΗ ΛΙΑΝΙΚΗΣ",
        ],
    )
    def test_greek_heading_is_not_the_vendor(self, heading):
        text = f"{heading}\nP.N. PET WORLD LTD\nVAT No. 60102583 V\nPET FOOD 25,00\nTOTAL 25,00\n"
        assert parse_ocr_text(text, "receipt").data["vendor"] == "P.N. PET WORLD LTD"

    def test_heading_only_header_gives_no_vendor(self):
        text = "ΦΟΡΟΛΟΓΙΚΗ ΝΟΜΙΜΗ ΑΠΟΔΕΙΞΗ\n16-04-2026 17:24\nPET FOOD 25,00\nTOTAL 25,00\n"
        assert not parse_ocr_text(text, "receipt").data.get("vendor")

    @pytest.mark.parametrize("junk", ["0M/1342M/1342", "Ticket", "12-34"])
    def test_implausible_registration_is_not_a_vat(self, junk):
        text = f"SHOP LTD\nUSt-IdNr: {junk}\nVAT No: {junk}\nTOTAL 5,00\n"
        assert not parse_ocr_text(text, "receipt").data.get("vendor_vat")

    def test_real_registrations_survive(self):
        for vat in (
            "10337127M",
            "CY10337127M",
            "DE123456789",
            "60024172V",
            "12345678Α",
        ):
            data = parse_ocr_text(
                f"SHOP LTD\nVAT No: {vat}\nTOTAL 5,00\n", "receipt"
            ).data
            assert data["vendor_vat"] == vat


# --- adversarial review fixes ------------------------------------------------


class TestOneItemReceiptWithCardBlock:
    @pytest.mark.parametrize(
        "text",
        [
            "CAFE MOCHA\n10/12/2026 14:30\nCappuccino 3.50\nTOTAL 3.50\n"
            "VISA ****1234\nAPPROVED\n",
            "TAXI LTD\n10/12/2026 14:30\nFare 12.50\nTOTAL EUR 12.50\n"
            "Paid by card VISA\nRRN 123456789012\n",
            "ΠΑΡΚΙΝΓΚ ΑΕ\n10/12/2026 14:30\nΣτάθμευση 4,00\nΣΥΝΟΛΟ 4,00\n"
            "ΚΑΡΤΑ ****1234\nΕΓΚΡΙΘΗΚΕ\n",
            "ООО Кафе\nИНН 7743278400\n10.12.2026 14:30\nКофе 250,00\n"
            "ИТОГО 250,00\nКарта: MIR ****1234\nОДОБРЕНО\n",
            "SHELL STATION\n10/12/2026 14:30\n1 x Unleaded 62.10\nTOTAL 62.10\n"
            "Mastercard ****1234\nAPPROVED\n",
        ],
    )
    def test_single_priced_row_with_total_stays_receipt(self, text):
        from alibi.extraction.text_parser import classify_ocr_text

        assert classify_ocr_text(text) == "receipt"

    def test_bare_slip_is_still_a_payment_confirmation(self):
        from alibi.extraction.text_parser import classify_ocr_text

        text = (
            "BANK OF CYPRUS\nMERCHANT COPY\nDATE 10/12/2026 14:30\nVISA ****1234\n"
            "AMOUNT EUR 45.00\nAPPROVED\nTID 12345678\n"
        )
        assert classify_ocr_text(text) == "payment_confirmation"


class TestFutureDatedLineTime:
    def test_time_of_a_next_appointment_is_not_the_purchase_time(self):
        data: dict = {}
        _extract_date_time(
            "Next appointment: 20/12/2026 10:00\nDate: 10/12/2026\nVaccination 25.00\n",
            data,
            [],
        )
        assert data["date"] == "2026-12-10"
        assert "time" not in data

    def test_purchase_time_on_another_line_is_still_found(self):
        data: dict = {}
        _extract_date_time(
            "Next appointment: 20/12/2026 10:00\nDate: 10/12/2026\nTime: 14:30\n",
            data,
            [],
        )
        assert data["time"] == "14:30"


class TestTotalLabelBeforeAmountColumn:
    def test_first_amount_of_a_column_is_not_the_total(self):
        text = (
            "CAFE LTD\n10/12/2026 14:30\nCoffee\nCake\nSubtotal\nVAT 19%\nTOTAL\n"
            "3.50\n4.00\n7.50\n1.43\n8.93\n"
        )
        assert parse_ocr_text(text, "receipt").data.get("total") is None

    def test_amount_alone_after_the_label_still_counts(self):
        text = "Кафе\n10.12.2026 14:30\nКофе 250,00\nИТОГО\n250,00\n"
        assert parse_ocr_text(text, "receipt").data.get("total") == 250.0


class TestHyphenatedVat:
    @pytest.mark.parametrize("value", ["12345678-2-41", "123-4567-89", "10-154-482-N"])
    def test_multi_hyphen_vat_is_kept_whole(self, value):
        text = f"SHOP LTD\nVAT No: {value}\n10/12/2026 14:30\nItem 5.00\nTOTAL 5.00\n"
        assert parse_ocr_text(text, "receipt").data["vendor_vat"] == value


class TestVatCheckLetterAfterSpace:
    @pytest.mark.parametrize(
        "line,expected",
        [
            ("VAT: 10154482 N   FIT C NO 12154482P", "10154482N"),
            ("VAT 10154482 N", "10154482N"),
            ("ΑΦΜ 10154482 Ν", "10154482Ν"),
        ],
    )
    def test_check_letter_stays_in_the_vat(self, line, expected):
        text = f"SHOP LTD\n{line}\n10/12/2026 14:30\nItem 5.00\nTOTAL 5.00\n"
        assert parse_ocr_text(text, "receipt").data["vendor_vat"] == expected


class TestTimeValueVariants:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("14.30", "14:30"),
            ("14h30", "14:30"),
            ("14:30Z", "14:30"),
            ("14:30:00+02:00", "14:30:00"),
            ("14:30:00Z", "14:30:00"),
        ],
    )
    def test_model_time_variants_are_normalized(self, raw, expected):
        assert normalize_time_value(raw) == expected

    def test_finalize_time_keeps_a_zoned_time_without_ocr_text(self):
        extracted = {"time": "14:30:00Z"}
        finalize_time(extracted, "")
        assert extracted == {"time": "14:30:00"}
