"""Tests for RU/KZ fiscal receipt layouts (items, footer vendor, totals)."""

from alibi.extraction.fiscal_receipt import (
    apply_fiscal_receipt,
    extract_fiscal_items,
    extract_fiscal_vendor,
    is_cyrillic_fiscal,
)
from alibi.extraction.text_parser import parse_ocr_text


def _prices(items: list[dict]) -> list[float]:
    return [i["total_price"] for i in items]


class TestItemLayouts:
    def test_qty_x_price_with_discount_lines(self) -> None:
        lines = [
            "КАССОВЫЙ ЧЕК",
            "Продажа N18860 Смена N167",
            "Сырники с вишней",
            "1.000 x 180.50 =180.50",
            "СКИДКА =9.50",
            "ЦЕНА =190.00",
            "Какао 0,2",
            "1.000 x 161.50 =161.50",
            "ОБЩАЯ СТОИМОСТЬ =360.00",
        ]
        items = extract_fiscal_items(lines)
        assert [i["name"] for i in items] == ["Сырники с вишней", "Какао 0,2"]
        assert _prices(items) == [180.5, 161.5]

    def test_price_star_qty_with_vat_line_between(self) -> None:
        lines = [
            "Цена до скидки Скидка Цена Кол-во Итого",
            "ЯИЦО KIND.SUR.М.ШОК/ИГР.20Г",
            "НДС 22% 169.99",
            "169.99*1 ШТ 169.99",
            "СПМ ГОВЯДИНА ДУХОВАЯ 1КГ",
            "НДС 10% 1359.00",
            "1359.00*1.448 КГ 1967.83",
            "Итог с учетом скидок:",
        ]
        items = extract_fiscal_items(lines)
        assert [i["name"] for i in items] == [
            "ЯИЦО KIND.SUR.М.ШОК/ИГР.20Г",
            "СПМ ГОВЯДИНА ДУХОВАЯ 1КГ",
        ]
        assert items[1]["quantity"] == 1.448 and items[1]["unit_raw"] == "кг"

    def test_magnit_price_discounted_qty_total(self) -> None:
        lines = [
            "ОГУРЦЫ КОРОТКОПЛОДНЫЕ 1КГ",
            "129.99 129.99 0.744КГ 96.71",
            "3031 DIAL-EXPORT Масло 500мл",
            "249.99 199.99 1шт. 199.99",
            "Скидка по Карте Магнит 193.00",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [96.71, 199.99]
        assert items[1]["unit_price"] == 249.99

    def test_inline_with_free_modifier_skipped(self) -> None:
        lines = [
            "Чай в ассортименте 390.00 *1 шт. =390.00",
            "-сосновый лес 0.00 *1 шт. =0.00",
            "Бургер Кулёк 750.00*1 шт. =750.00",
            "НДС не облагается",
            "ИТОГ =1140.00",
        ]
        items = extract_fiscal_items(lines)
        assert [i["name"] for i in items] == ["Чай в ассортименте", "Бургер Кулёк"]

    def test_kz_inline_total_on_next_line(self) -> None:
        lines = [
            "ntn: 0200287769908",
            "Батончик шоколадный SNICKERS 5 407.00 *1",
            "=407.00",
            "Жев.резинка ORBIT Кола Вишня Р.263.00 *1",
            "=263.00",
            "Колбаса САРЫБАС сервелат Конск 4620.0 *0.552 =",
            "2550.00",
            "БЕЗНАЛИЧНЫМИ",
        ]
        items = extract_fiscal_items(lines)
        assert [i["name"] for i in items] == [
            "Батончик шоколадный SNICKERS 5",
            "Жев.резинка ORBIT Кола Вишня Р",
            "Колбаса САРЫБАС сервелат Конск",
        ]
        assert _prices(items) == [407.0, 263.0, 2550.0]


class TestVendor:
    def test_trade_name_legal_name_and_tax_id(self) -> None:
        v = extract_fiscal_vendor(
            [
                "Место расчетов Магазин Магнит Вольфсбург",
                'АО "Тандер" 125414, Москва г. Петрозаводская',
                "ИНН 2310031475",
            ]
        )
        assert v == {
            "trade_name": "Магнит Вольфсбург",
            "vendor_legal_name": 'АО "Тандер"',
            "vendor_tax_id": "2310031475",
        }

    def test_place_on_next_line_long_form_and_store_code(self) -> None:
        v = extract_fiscal_vendor(
            [
                'ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "ЛИР"',
                "Место расчетов 02.09.26 18:06",
                'Ресторан "Качели"',
            ]
        )
        assert v["trade_name"] == "Качели"
        assert v["vendor_legal_name"] == 'ООО "ЛИР"'
        coded = extract_fiscal_vendor(["Место расчетов:В309. Универсам 76"])
        assert "trade_name" not in coded

    def test_kz_bin_with_slash_label(self) -> None:
        v = extract_fiscal_vendor(["Касса: 14 БСН/БНН:060340005616"])
        assert v["vendor_tax_id"] == "060340005616"


class TestParserIntegration:
    RU = "\n".join(
        [
            "Цена до скидки Скидка Цена Кол-во Итого",
            "ТОМАТЫ ЧЕРРИ 200Г",
            "НДС 10% 67.99",
            "67.99*1 ШТ 67.99",
            "ПАКЕТ МАЙКА",
            "НДС 22% 10.99",
            "10.99*1 ШТ 10.99",
            "СКИДКА: 0.00 ПОДЫТОГ: 78.98",
            "ОКРУГЛЕНИЕ: 0.00 ИТОГ: 78.98",
            "АО ТД Перекресток",
            "ИНН:7728029110 СНО:ОСН",
            "Кассовый чек ПРИХОД",
        ]
    )

    def test_items_total_subtotal_vendor(self) -> None:
        d = parse_ocr_text(self.RU, doc_type="receipt").data
        assert _prices(d["line_items"]) == [67.99, 10.99]
        assert d["total"] == 78.98
        assert d["subtotal"] == 78.98
        assert d.get("discount") is None
        assert d["vendor"] == "АО ТД Перекресток"
        assert d["vendor_tax_id"] == "7728029110"

    def test_itog_amount_on_next_line_and_payment_fallback(self) -> None:
        base = "Кассовый чек ПРИХОД ИНН 7728029110\nХлеб\n1.000 x 45.00 =45.00\n"
        d = parse_ocr_text(base + "Итог с учетом скидок:\n45.00", "receipt").data
        assert d["total"] == 45.0
        d = parse_ocr_text(base + "БЕЗНАЛИЧНЫМИ\n=45.00", "receipt").data
        assert d["total"] == 45.0

    def test_latin_receipt_untouched(self) -> None:
        text = "LIDL\nMILK 1.29\nBREAD 2.10\nTOTAL 3.39"
        assert is_cyrillic_fiscal(text) is False


class TestRegisterVariants:
    def test_unit_before_x_triple_bar_and_trailing_marks(self) -> None:
        lines = [
            "Номер рейса : XX 0000",
            "224884 СК ВАРЕНЬЕ ИЗ ЖИМОЛОСТИ 200 Г.",
            "1 шт. Х 750.00 ≡750.00_НДС 22%",
            "159256 НИЧ ДЮШЕС НАПИТОК",
            "1 шт. Х 180.00 5421 [М*] ≡180.00_НДС 22%",
            "Булочка с колбаской",
            "1шт.х500.00=500.00Р",
            "БЕРГАМОТ ТАПИОКА",
            "500.00*1шт. =500 (",
            "ИТОГ ≡1930.00",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [750.0, 180.0, 500.0, 500.0]
        assert items[2]["name"] == "Булочка с колбаской"


class TestVisionRows:
    """Rows as Apple Vision rebuilds them: merged columns, damaged digits."""

    def test_truncated_total_recovered_from_price_and_qty(self) -> None:
        lines = [
            "ШТ. КЕФИР 1% 89.99 * 1 = 89.9",
            "НДС: 10% СКИДКА=0.00 ЦЕНА БЕЗ СКИДКИ=89.99",
            "ШТ. ПЕЧЕНЬЕ 45.50 * 2 = 91.0",
        ]
        assert _prices(extract_fiscal_items(lines)) == [89.99, 91.0]

    def test_disagreeing_total_kept_as_printed(self) -> None:
        # 89.99 * 1 is not 88.9...: a real discount or a misread, not truncation
        items = extract_fiscal_items(["ШТ. КЕФИР 1% 89.99 * 1 = 88.9"])
        assert _prices(items) == [88.9]

    def test_vat_line_merged_into_amounts(self) -> None:
        lines = [
            "ПЕЧЕНЬЕ ОВСЯНОЕ 300Г",
            "НДС 22% 119.99 119.99*1 ШТ 119.99",
            "ЯБЛОКИ СЕЗОННЫЕ",
            "НПС 10% 89.90 89.90*0.512 КГ 46.03",
            "КВАС 1Л",
            "59.99 3.00 56.99*1 56.99",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [119.99, 46.03, 56.99]
        assert items[1]["quantity"] == 0.512

    def test_price_spread_over_tokens_not_joined(self) -> None:
        lines = ["КВАС 1Л", "НДС 22% 119 99 119.99*1. ШT 119.99"]
        items = extract_fiscal_items(lines)
        assert items[0]["unit_price"] == 119.99
        assert items[0]["unit_raw"] == "шт"

    def test_unit_lookalikes(self) -> None:
        lines = [
            "БАНАНЫ",
            "99.90 99.90 0.900kг 89.91",
            "СЫРОК",
            "45.99 45.99 1шT. 45.99",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [89.91, 45.99]
        assert items[0]["unit_raw"] == "кг"
        assert items[1]["unit_raw"] == "шт"

    def test_unit_price_on_next_row(self) -> None:
        lines = [
            "ШТ. ТВОРОГ 5% * 1 = 99.9",
            "99.99",
            "ШТ. СЫРОК * 2 = 70.00",
            "35.00",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [99.99, 70.0]
        assert items[1]["unit_price"] == 35.0

    def test_star_row_without_unit_price_is_not_an_item(self) -> None:
        lines = [
            "Молоко 3.2%",
            "79.99*1 ШТ 79.99",
            "Карта *4321 = 79.99",
            "Скидка *1 = 10.00",
            "ИТОГ 79.99",
        ]
        assert _prices(extract_fiscal_items(lines)) == [79.99]

    def test_inline_item_named_like_a_code(self) -> None:
        lines = ["Чай 390.00 *1 шт. =390.00", "Т12 120.00 *2 шт. =240.00"]
        items = extract_fiscal_items(lines)
        assert [i["name"] for i in items] == ["Чай", "Т12"]
        assert items[1]["quantity"] == 2

    def test_percent_row_is_not_a_qty_row(self) -> None:
        assert extract_fiscal_items(["Вода", "100.00 %5 95.00"]) == []

    def test_magnit_rows_with_garbled_qty(self) -> None:
        lines = [
            "ПАКЕТ МАЙКА",
            "9.99 9.99 IWI - 9.99",
            "ОРЕХИ ГРЕЦКИЕ",
            "1000.00 1000.00 0.150KT 150.00",
            "ШОКОЛАДНЫЙ БАТОНЧИК",
            "49.99 49.99 10T 49.99",
            "ПАСТИЛА",
            "99.99 89.99 89.99",
            "НЕКТАРИНЫ",
            "150.00 150.00 0.800кг 020.00",
            "ДЖЕМ",
            "129.99 119.99",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [9.99, 150.0, 49.99, 89.99, 120.0, 119.99]
        assert items[1]["quantity"] == 0.15
        assert items[2]["quantity"] == 1

    def test_magnit_row_that_does_not_add_up_is_skipped(self) -> None:
        items = extract_fiscal_items(["СЫР", "99.99 89.99 12345 70.00"])
        assert items == []

    def test_amount_pairs_need_a_magnit_receipt(self) -> None:
        # Without a clean Magnit row a bare pair is a footer figure.
        lines = [
            "Молоко",
            "79.99*1 ШТ 79.99",
            "Бонусы",
            "10.00 10.00",
            "Банковская карта",
            "79.99 79.99",
        ]
        assert _prices(extract_fiscal_items(lines)) == [79.99]

    def test_split_price_discount_row_keeps_its_amounts_row(self) -> None:
        lines = [
            "ВОДА",
            "50.00 50.00 1ШТ 50.00",
            "МОЛОКО",
            "59.99 3.00",
            "56.99*1 56.99",
        ]
        items = extract_fiscal_items(lines)
        assert _prices(items)[0] == 50.0
        assert 3.0 not in _prices(items)

    def test_receipt_discount_line_keeps_fiscal_items(self) -> None:
        text = "\n".join(
            [
                "КАССОВЫЙ ЧЕК ПРИХОД",
                "Пицца Маргарита 390.00 *1 шт. =390.00",
                "Лимонад 150.00 *2 шт. =300.00",
                "Скидка -81.00",
                "ИТОГ =609.00",
                "ИНН 0000000000",
            ]
        )
        items = parse_ocr_text(text, doc_type="receipt").data["line_items"]
        assert [(i["name"], i["quantity"], i["total_price"]) for i in items] == [
            ("Пицца Маргарита", 1, 390.0),
            ("Лимонад", 2, 300.0),
        ]

    def test_footer_pair_on_a_magnit_receipt_is_not_an_item(self) -> None:
        lines = [
            "ВОДА",
            "50.00 50.00 1ШТ 50.00",
            "Банковская карта",
            "50.00 50.00",
            "В т.ч. НДС 22%",
            "9.02 9.02 1 9.02",
            "ИТОГ 50.00",
        ]
        assert _prices(extract_fiscal_items(lines)) == [50.0]

    def test_split_rows_joined_into_one_item(self) -> None:
        lines = [
            "ВОДА",
            "50.00 50.00 1ШТ 50.00",
            "ОГУРЦЫ",
            "129.99 129.99",
            "0.744КГ 96.71",
            "КВАС",
            "59.99 3.00",
            "НДС 22% 56.99",
            "56.99*1 56.99",
        ]
        items = extract_fiscal_items(lines)
        assert [(i["name"], i["quantity"], i["total_price"]) for i in items] == [
            ("ВОДА", 1, 50.0),
            ("ОГУРЦЫ", 0.744, 96.71),
            ("КВАС", 1, 56.99),
        ]

    def test_vat_label_rule_needs_a_vat_word(self) -> None:
        assert extract_fiscal_items(["Масло", "Сыр 45% 300.00*0.5 150.00"]) == []


class TestSplitAndAttributeLayouts:
    @staticmethod
    def _dessert_block() -> list[str]:
        return [
            "ПИРОЖНОЕ КАРТОШКА 230.00*1 шт. =230.00",
            "НАС не облагается",
            "ОПЛАТА КРЕДИТА",
            "ПЛАТЕ%",
        ]

    def test_payment_attribute_lines_do_not_end_the_item_list(self) -> None:
        lines = ["Касссовый чек"] + self._dessert_block() * 5
        lines += ["ИТОГ =1150.00", "СУИМА БЕЗ НАС =1150.00"]
        items = extract_fiscal_items(lines)
        assert _prices(items) == [230.0] * 5

    def test_qty_price_with_total_on_the_next_row(self) -> None:
        lines = ["фильтр эфиопия 250мл", "1,000 x 690,00", "=690,00", "ИТОГ: ≡690,00"]
        items = extract_fiscal_items(lines)
        assert [(i["name"], i["total_price"]) for i in items] == [
            ("фильтр эфиопия 250мл", 690.0)
        ]

    def test_qty_price_with_a_bare_total_row(self) -> None:
        lines = ["фильтр эфиопия 250мл", "1,000 x 690,00", "690,00", "ИТОГ 690,00"]
        assert _prices(extract_fiscal_items(lines)) == [690.0]

    def test_bare_amount_that_is_not_the_total_is_not_joined(self) -> None:
        lines = ["Кофе", "1,000 x 150,00", "320,00", "Чай", "1,000 x 320,00 =320,00"]
        assert 150.0 not in _prices(extract_fiscal_items(lines))

    def test_payment_footer_still_ends_the_list(self) -> None:
        lines = [
            "Кофе",
            "1,000 x 150,00 =150,00",
            "Оплата картой 500,00",
            "Чай",
            "1,000 x 320,00 =320,00",
        ]
        assert _prices(extract_fiscal_items(lines)) == [150.0]

    def test_a_name_that_starts_like_an_attribute_is_a_name(self) -> None:
        lines = [
            "Платёж за услугу",
            "1,000 x 500,00 =500,00",
            "Кофе",
            "1 x 50,00 =50,00",
        ]
        assert [i["name"] for i in extract_fiscal_items(lines)] == [
            "Платёж за услугу",
            "Кофе",
        ]

    def test_fiscal_items_further_from_the_total_do_not_replace_generic(self) -> None:
        raw = "\n".join(
            [
                "КАССОВЫЙ ЧЕК ПРИХОД",
                "Пицца 390.00 *1 шт. =390.00",
                "Лимонад 150.00 *2 шт. =300.00",
                "ИТОГ =100.00",
                "ИНН 0000000000",
            ]
        )
        generic = [{"name": "Пицца", "total_price": 60.0, "x": None}]
        generic += [{"name": "Лимонад", "total_price": 40.0, "x": None}]
        data: dict = {"total": 100.0, "line_items": list(generic)}
        apply_fiscal_receipt(raw, raw.splitlines(), data)
        assert data["line_items"] == generic

    def test_fiscal_items_closer_to_the_total_replace_generic(self) -> None:
        raw = "\n".join(
            [
                "КАССОВЫЙ ЧЕК ПРИХОД",
                "Пицца 390.00 *1 шт. =390.00",
                "Лимонад 150.00 *2 шт. =300.00",
                "ИТОГ =690.00",
                "ИНН 0000000000",
            ]
        )
        data: dict = {
            "total": 690.0,
            "line_items": [{"name": "ИТОГ", "total_price": 5.0, "x": None}],
        }
        apply_fiscal_receipt(raw, raw.splitlines(), data)
        assert _prices(data["line_items"]) == [390.0, 300.0]

    def test_noisy_generic_nearer_the_total_does_not_beat_clean_fiscal(self) -> None:
        # A photo fragment: the generic parse adds bonus/legal rows that move
        # its sum toward the printed total without reaching it.
        raw = "\n".join(
            [
                "КАССОВЫЙ ЧЕК ПРИХОД",
                "Пицца 390.00 *1 шт. =390.00",
                "Лимонад 150.00 *2 шт. =300.00",
                "ИТОГ =2443.53",
                "ИНН 0000000000",
            ]
        )
        generic = [
            {"name": "Пицца", "total_price": 390.0, "x": None},
            {"name": "Лимонад", "total_price": 300.0, "x": None},
            {"name": "Баланс бонусов", "total_price": 700.0, "x": None},
            {"name": "СКИДКА АО Тандер", "total_price": 700.0, "x": None},
        ]
        data: dict = {"total": 2443.53, "line_items": list(generic)}
        apply_fiscal_receipt(raw, raw.splitlines(), data)
        assert [i["name"] for i in data["line_items"]] == ["Пицца", "Лимонад"]


class TestWholeReceipts:
    _FOOTER = [
        "Кассир Иванова А.",
        'ООО "ТЕСТ"',
        "ИНН 7707000000",
        "ФН 7384440900000000",
        "ПРИХОД",
        "24.11.26 19:16",
    ]

    def test_five_identical_dessert_rows_with_payment_attributes(self) -> None:
        block = [
            "ПИРОЖНОЕ КАРТОШКА 230.00*1 шт. =230.00",
            "НАС не облагается",
            "ОПЛАТА КРЕДИТА",
            "ПЛАТЕ%",
        ]
        text = "\n".join(
            ["Кафе Тест", "Касссовый чек"]
            + block * 5
            + ["ИТОГ =1150.00", "СУИМА БЕЗ НАС =1150.00", "БЕЗНАЛИЧНЫМИ =1150.00"]
            + self._FOOTER
        )
        data = parse_ocr_text(text, doc_type="receipt").data
        assert [i["total_price"] for i in data["line_items"]] == [230.0] * 5
        assert data["total"] == 1150.0

    def test_single_item_with_total_on_its_own_row(self) -> None:
        text = "\n".join(
            [
                "Кафе Тест",
                "КАССОВЫЙ ЧЕК/ПРИХОД",
                "фильтр эфиопия 250мл",
                "1,000 x 690,00",
                "=690,00",
                "ИТОГ: ≡690,00",
                "БЕЗНАЛИЧНЫМИ ≡690,00",
                "ПЛАСТИКОВАЯ КАРТА ≡690,00",
                "СУММА БЕЗ НДС ≡690,00",
            ]
            + self._FOOTER
        )
        data = parse_ocr_text(text, doc_type="receipt").data
        assert [(i["name"], i["total_price"]) for i in data["line_items"]] == [
            ("фильтр эфиопия 250мл", 690.0)
        ]
