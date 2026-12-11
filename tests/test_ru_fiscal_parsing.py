"""Russian/Kazakh fiscal-receipt parsing: 2-digit-year dates, boilerplate
lines that are not items, heading/card-slip lines that are not vendors."""

from typing import Any

import pytest

from alibi.extraction.text_parser import (
    _extract_date_time,
    _is_non_item_line,
    _swap_generic_title_vendor,
    parse_ocr_text,
)
from alibi.processing.pipeline import ProcessingPipeline


def test_two_digit_year_date_and_time() -> None:
    data: dict[str, Any] = {}
    _extract_date_time("ИТОГ =2400.00\nПРИХОД: 10.07.26 17:30\nФН 7381", data, [])
    assert data["date"] == "2026-07-10"
    assert data["time"] == "17:30"


def test_four_digit_year_still_preferred() -> None:
    data: dict[str, Any] = {}
    _extract_date_time("18.09.2026 16:34", data, [])
    assert data["date"] == "2026-09-18"


def test_raw_text_dates_include_two_digit_year() -> None:
    dates = ProcessingPipeline._extract_dates_from_text("ПРИХОД 11.07.26 12:01 =950.00")
    assert [d.isoformat() for d in dates] == ["2026-07-11"]


@pytest.mark.parametrize(
    "line",
    [
        "НАС НЕ ОБЛАГАЕТСЯ",
        "СУММА БЕЗ НДС =2400.00",
        "ИНН 500100000001",
        "ОТСКАНИРУЙТЕ QR КОД",
        "РН ККТ 0010052491023302",
        "Код ответа 000",
    ],
)
def test_fiscal_boilerplate_is_not_an_item(line: str) -> None:
    assert _is_non_item_line(line)


@pytest.mark.parametrize(
    "line", ["Насос ручной", "Электронная сигарета", "Наличник дверной", "винтаж"]
)
def test_products_are_not_boilerplate(line: str) -> None:
    assert not _is_non_item_line(line)


@pytest.mark.parametrize(
    ("vendor", "legal", "expected"),
    [
        ("ОНЛАЙН-КАССА", 'ООО "НОВОЕ ЛЮДИ"', 'ООО "НОВОЕ ЛЮДИ"'),
        ("КОД ОТВЕТА 000", None, ""),
        ("Продажа №18860 Смена №167", None, ""),
        ("М А Г Н И Т", None, "МАГНИТ"),
        ("Пекарня Хлебница", None, "Пекарня Хлебница"),
    ],
)
def test_heading_vendors_replaced(
    vendor: str, legal: str | None, expected: str
) -> None:
    data: dict[str, Any] = {"vendor": vendor, "vendor_legal_name": legal}
    _swap_generic_title_vendor(data)
    assert data["vendor"] == expected


@pytest.mark.parametrize(
    "raw",
    [
        "JCC\nSALE\nEUR 51,00\nTRANSACTION DECLINED\n",
        "ОПЛАТА\n*** ОПЕРАЦИЯ ОТКЛОНЕНА ***\nСУММА 1200.00",
        "ΠΩΛΗΣΗ\nΑΠΟΡΡΙΦΘΗΚΕ\n",
    ],
)
def test_declined_slip_marked(raw: str) -> None:
    from alibi.extraction.text_parser import mark_declined_transaction

    data: dict[str, Any] = {"raw_text": raw, "line_items": []}
    assert mark_declined_transaction(data)
    assert data["transaction_status"] == "declined"


def test_receipt_with_items_never_declined() -> None:
    from alibi.extraction.text_parser import mark_declined_transaction

    data: dict[str, Any] = {
        "raw_text": "Хлеб 50.00\nОТКАЗ\nИТОГ 50.00",
        "line_items": [{"name": "Хлеб", "total_price": 50.0}],
    }
    assert not mark_declined_transaction(data)


def test_return_policy_text_is_not_declined() -> None:
    from alibi.extraction.text_parser import mark_declined_transaction

    data: dict[str, Any] = {
        "raw_text": "Отказ от товара возможен в течение 14 дней при наличии чека",
        "line_items": [],
    }
    assert not mark_declined_transaction(data)


@pytest.mark.parametrize(
    "line",
    [
        "ПЛАСТИКОВАЯ КАРТА =690,00",
        "ПЛАТЕЖ =690,00",
        "ПЛАТЕ%",
        "ОПЛАТА КРЕДИТА",
        "СУИМА БЕЗ НАС =1150.00",
        "Касссовый чек",
        "Начислено баллов 199",
        "Сбер чаевые",
        "Комиссия за операцию - 0 Руб.",
        "Сумма (Руб): 3980.00",
    ],
)
def test_ocr_forms_of_bank_and_loyalty_lines_are_not_items(line: str) -> None:
    assert _is_non_item_line(line)


@pytest.mark.parametrize(
    "line",
    [
        "Платёж за услугу 500.00",
        "Чаевые 10% 150.00",
        "Платежка бумага А4",
        "Пластиковый стакан 250мл",
        "Карта подарочная 500",
    ],
)
def test_real_names_near_the_new_vocabulary_stay_items(line: str) -> None:
    assert not _is_non_item_line(line)


def _basket(n: int, price: float = 10.0) -> str:
    lines = ["Магазин Тест", "Дата: 12.01.2026 10:00"]
    lines += [f"Товар номер {i} {price:.2f}" for i in range(n)]
    lines += [f"ИТОГО {n * price:.2f}"]
    return "\n".join(lines)


def test_large_reconciling_basket_keeps_full_item_confidence() -> None:
    result = parse_ocr_text(_basket(60), doc_type="receipt")
    assert len(result.data["line_items"]) == 60
    assert result.field_confidence["line_items"] == 1.0


def test_items_adding_up_to_more_than_the_total_lower_the_confidence() -> None:
    text = _basket(6).replace("ИТОГО 60.00", "ИТОГО 20.00")
    result = parse_ocr_text(text, doc_type="receipt")
    assert result.field_confidence["line_items"] == 0.5


def test_items_adding_up_to_less_than_the_total_keep_the_confidence() -> None:
    # A service charge or tip not itemised leaves the sum short of the total.
    text = _basket(6).replace("ИТОГО 60.00", "ИТОГО 66.00")
    result = parse_ocr_text(text, doc_type="receipt")
    assert result.field_confidence["line_items"] == 1.0
