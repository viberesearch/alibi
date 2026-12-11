"""Tests for jurisdiction inference and country-aware currency resolution."""

from alibi.normalizers.jurisdiction import (
    _haystack,
    _printed_currency,
    apply_jurisdiction,
    foreign_printed_currency,
    infer_jurisdiction,
    infer_jurisdiction_with_basis,
    resolve_currency,
)


class TestInferJurisdiction:
    def test_canada_from_place_and_hst(self) -> None:
        ext = {
            "vendor": "University of Guelph",
            "raw_text": "Coffee 3.45\nHST 5% $\nHST 8% $\nTotal 9.16",
        }
        assert infer_jurisdiction(ext) == "CA"

    def test_northern_cyprus_from_place(self) -> None:
        ext = {
            "vendor_address": "Lefkoşa, KKTC",
            "raw_text": "KDV %18  Toplam 250.00 TL",
        }
        assert infer_jurisdiction(ext) == "CY-NORTH"

    def test_northern_cyprus_girne(self) -> None:
        ext = {"vendor_address": "Girne / Kyrenia", "raw_text": "Toplam 120 TL"}
        assert infer_jurisdiction(ext) == "CY-NORTH"

    def test_austria_from_place(self) -> None:
        ext = {"vendor_address": "Wien, Österreich", "raw_text": "MwSt 20% EUR"}
        assert infer_jurisdiction(ext) == "AT"

    def test_austria_from_atu_vat(self) -> None:
        ext = {"vendor_vat": "ATU12345678", "raw_text": "Rechnung"}
        assert infer_jurisdiction(ext) == "AT"

    def test_cyprus_from_place(self) -> None:
        ext = {"vendor_address": "Limassol 4047", "raw_text": "ΦΠΑ 19%"}
        assert infer_jurisdiction(ext) == "CY"

    def test_cyprus_from_greek_place(self) -> None:
        ext = {"raw_text": "ΛΕΜΕΣΟΣ ΦΠΑ 19% ΣΥΝΟΛΟ 12.00"}
        assert infer_jurisdiction(ext) == "CY"

    def test_cyprus_from_fpa_vat_marker_only(self) -> None:
        # No city, but ΦΠΑ present (every Cyprus receipt has it).
        ext = {"vendor": "ALPHAMEGA", "raw_text": "Description Amount ΦΠΑ 19% 14.00"}
        assert infer_jurisdiction(ext) == "CY"

    def test_turkey_mainland(self) -> None:
        ext = {"vendor_address": "Istanbul", "raw_text": "KDV %8 TL"}
        assert infer_jurisdiction(ext) == "TR"

    def test_canada_dry_does_not_trigger_canada(self) -> None:
        # A Cyprus restaurant selling "Canada Dry" must stay Cyprus.
        ext = {
            "vendor": "PARKLANE RESORT",
            "vendor_address": "Limassol",
            "raw_text": "CANADA DRY 3.50  ΦΠΑ 19%  Limassol",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_gst_as_guests_count_not_canada(self) -> None:
        # "GST 2" on a Cyprus restaurant slip means GUESTS, not Canadian tax.
        ext = {
            "vendor": "PARKLANE",
            "vendor_address": "11 Yianni Kranidioti, 4534 Limassol",
            "raw_text": "11086 TBL 42/1 GST 2  STEAK 44.00",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_real_canada_hst_still_detected(self) -> None:
        ext = {"vendor": "Tim Hortons", "raw_text": "Coffee 2.00 HST 13% Ontario"}
        assert infer_jurisdiction(ext) == "CA"

    def test_bare_canada_address_still_detected(self) -> None:
        ext = {"vendor_address": "123 Main St, Canada", "raw_text": "Total 5.00"}
        assert infer_jurisdiction(ext) == "CA"

    def test_smoked_turkey_product_does_not_trigger_turkey(self) -> None:
        # A Cyprus supermarket selling smoked turkey must stay Cyprus, not TR.
        ext = {
            "vendor": "ALPHAMEGA",
            "raw_text": "GRIDOUJ SMOKED TURKEY SLC 20 4.99  ΦΠΑ 19% Limassol",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_adana_kebab_does_not_trigger_turkey(self) -> None:
        ext = {
            "vendor": "Cyprus Grill",
            "raw_text": "Adana Kebab 12.50  ΦΠΑ 9% Nicosia",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_bare_tl_token_is_not_a_currency_cue(self) -> None:
        # A stray "TL" with no adjacent amount must not flip a Cyprus doc to TR.
        ext = {"vendor": "PAPAS", "raw_text": "ITEM TL CODE 4.99 EUR Limassol"}
        assert infer_jurisdiction(ext) == "CY"

    def test_tl_next_to_amount_is_a_lira_cue(self) -> None:
        ext = {"vendor": "Burhan Restaurant", "raw_text": "Toplam 250 TL"}
        assert infer_jurisdiction(ext) == "TR"

    def test_north_cyprus_village_token(self) -> None:
        ext = {"vendor_address": "Kaplıca", "raw_text": "Toplam 120 TL"}
        assert infer_jurisdiction(ext) == "CY-NORTH"

    def test_greek_script_fallback_to_cyprus(self) -> None:
        # Greek-text receipt with no city/ΦΠΑ still resolves to Cyprus.
        ext = {"vendor": "ΧΑΤΖΗΑΝΤΩΝΗΣ", "raw_text": "ΓΑΛΑ ΨΩΜΙ ΤΥΡΙ ΣΥΝΟΛΟ 8.40"}
        assert infer_jurisdiction(ext) == "CY"

    def test_no_signal_returns_none(self) -> None:
        ext = {"vendor": "Generic Shop", "raw_text": "Item 1.00 Total 1.00"}
        assert infer_jurisdiction(ext) is None

    def test_russia_from_cyrillic_place(self) -> None:
        ext = {"vendor_address": "Москва, ул. Тверская", "raw_text": "Молоко 80 ИТОГО"}
        assert infer_jurisdiction(ext) == "RU"

    def test_russia_from_rouble_and_nds(self) -> None:
        ext = {"vendor": "Пятёрочка", "raw_text": "ИТОГО 540 ₽  НДС 20%"}
        assert infer_jurisdiction(ext) == "RU"

    def test_russia_from_cyrillic_script_fallback(self) -> None:
        # Substantial Cyrillic, no place/currency token.
        ext = {"vendor": "Магазин", "raw_text": "Хлеб Масло Сыр Колбаса Чай"}
        assert infer_jurisdiction(ext) == "RU"

    def test_russia_latin_place(self) -> None:
        ext = {"vendor_address": "Moscow, Russia", "raw_text": "Total 540 RUB"}
        assert infer_jurisdiction(ext) == "RU"

    def test_spice_rub_word_does_not_trigger_russia(self) -> None:
        # A "DRY RUB" product with no Russian signal must not become RU.
        ext = {"vendor": "BBQ Shop", "raw_text": "DRY RUB SEASONING 4.99 Total 4.99"}
        assert infer_jurisdiction(ext) is None

    def test_north_cyprus_wins_over_turkey_tokens(self) -> None:
        # Both a north-Cyprus place and Turkish lira present.
        ext = {"vendor_address": "Gazimağusa, KKTC", "raw_text": "KDV TL Istanbul"}
        assert infer_jurisdiction(ext) == "CY-NORTH"


class TestVendorVatCountry:
    """A valid EU VAT number names the seller's country when no place does."""

    def test_cyprus_vat_without_a_known_place(self) -> None:
        ext = {
            "vendor_vat": "CY10431313S",
            "vendor_address": "Profiti Elia 8z, 4046, Germasogia",
            "raw_text": "Receipt\nDouble Espresso 2.80\nTotal 2.80\nVISA 2.80",
        }
        apply_jurisdiction(ext)
        assert (ext["country"], ext["country_basis"], ext["currency"]) == (
            "CY",
            "document",
            "EUR",
        )

    def test_misread_vat_names_no_country(self) -> None:
        # A digit dropped: CY needs eight digits and a check letter.
        assert infer_jurisdiction({"vendor_vat": "CY1043131S"}) is None
        assert infer_jurisdiction({"vendor_vat": "CY10431312S"}) is None

    def test_bare_number_does_not_beat_a_currency_cue(self) -> None:
        # An order number of the Cypriot VAT shape on a Turkish receipt.
        ext = {"vendor_vat": "12345678F", "raw_text": "TOPLAM 120,00 TL KDV %20"}
        assert infer_jurisdiction(ext) == "TR"

    def test_bare_cypriot_number_with_no_other_cue(self) -> None:
        assert infer_jurisdiction({"vendor_vat": "10027397Z"}) == "CY"

    def test_invoice_issuer_vat(self) -> None:
        assert infer_jurisdiction({"issuer_vat": "CY10431313S"}) == "CY"

    def test_place_still_wins_over_vat(self) -> None:
        ext = {"vendor_vat": "IT12345678901", "vendor_address": "Limassol"}
        assert infer_jurisdiction(ext) == "CY"


class TestResolveCurrency:
    def test_canada_dollar_becomes_cad_not_usd(self) -> None:
        ext = {"currency": "USD", "raw_text": "HST 5% $"}
        assert resolve_currency(ext, "CA") == "CAD"

    def test_northern_cyprus_multicurrency_is_try(self) -> None:
        # Receipt prints all three; canonical is the Lira.
        ext = {
            "currency": "EUR",
            "raw_text": "Toplam: 250 TL / 7.50 EUR / 8.00 USD  KDV %18",
        }
        assert resolve_currency(ext, "CY-NORTH") == "TRY"

    def test_austria_missing_currency_fills_eur(self) -> None:
        ext = {"raw_text": "MwSt 20%"}
        assert resolve_currency(ext, "AT") == "EUR"

    def test_explicit_gbp_kept(self) -> None:
        ext = {"currency": "GBP", "raw_text": "VAT 20%"}
        assert resolve_currency(ext, "GB") == "GBP"

    def test_unknown_jurisdiction_keeps_extracted(self) -> None:
        ext = {"currency": "EUR", "raw_text": "Total 5.00"}
        assert resolve_currency(ext, None) == "EUR"

    def test_russia_resolves_to_rub(self) -> None:
        ext = {"raw_text": "ИТОГО 540 ₽"}
        assert resolve_currency(ext, "RU") == "RUB"

    def test_rouble_cue_without_jurisdiction(self) -> None:
        ext = {"currency": "", "raw_text": "Сумма 540 ₽"}
        assert resolve_currency(ext, None) == "RUB"

    def test_printed_eur_overrides_cyrillic_inferred_rub(self) -> None:
        # A Russian-language venue that prices in EUR: the Cyrillic room name
        # forces RU jurisdiction, but the printed total is explicitly EUR with
        # no rouble cue anywhere -> the printed currency must win.
        ext = {
            "vendor": "LITTLE SINS COFFEE BAR",
            "currency": "RUB",
            "raw_text": "Table # 1 (Основной зал)\nTotal 3.00 eur\nCard 3.00 eur",
        }
        assert resolve_currency(ext, "RU") == "EUR"

    def test_printed_guard_keeps_rub_when_rouble_cue_present(self) -> None:
        # Both EUR and a rouble cue printed -> multi-currency, jurisdiction wins.
        ext = {"currency": "EUR", "raw_text": "Итого 540 ₽  (≈ 5 eur)  НДС 20%"}
        assert resolve_currency(ext, "RU") == "RUB"


class TestApplyJurisdiction:
    def test_canada_sets_country_and_corrects_currency(self) -> None:
        ext = {
            "vendor": "University of Guelph",
            "currency": "USD",
            "raw_text": "Coffee 3.45 HST 5% $ Total 9.16",
        }
        apply_jurisdiction(ext)
        assert ext["country"] == "CA"
        assert ext["currency"] == "CAD"

    def test_northern_cyprus(self) -> None:
        ext = {
            "vendor_address": "Lefkoşa KKTC",
            "currency": "EUR",
            "raw_text": "Toplam 250 TL KDV %18",
        }
        apply_jurisdiction(ext)
        assert ext["country"] == "CY-NORTH"
        assert ext["currency"] == "TRY"

    def test_cyrillic_language_with_eur_leaves_country_unknown(self) -> None:
        # Russian-speaking venue pricing in EUR: language is not a country.
        # Don't fabricate RU; leave country unknown and honour the printed EUR.
        ext = {
            "vendor": "LITTLE SINS COFFEE BAR",
            "currency": "RUB",
            "raw_text": "Table # 1 (Основной зал)\nTotal 3.00 eur\nCard 3.00 eur",
        }
        apply_jurisdiction(ext)
        assert ext.get("country") is None
        assert ext["currency"] == "EUR"

    def test_russian_place_name_pins_country_even_with_eur(self) -> None:
        # A real Russian place name pins RU; an EUR invoice keeps EUR currency.
        ext = {
            "currency": "RUB",
            "raw_text": "ООО Ромашка  Санкт-Петербург  Total 100.00 eur",
        }
        apply_jurisdiction(ext)
        assert ext["country"] == "RU"
        assert ext["currency"] == "EUR"

    def test_default_country_does_not_override_currency(self) -> None:
        # No jurisdiction signal: fall back to default country, keep currency.
        ext = {"currency": "EUR", "raw_text": "Item 1.00 Total 1.00"}
        apply_jurisdiction(ext, default_country="CY")
        assert ext["country"] == "CY"
        assert ext["currency"] == "EUR"

    def test_cyprus_eur_unchanged(self) -> None:
        ext = {
            "vendor_address": "Limassol",
            "currency": "EUR",
            "raw_text": "ΦΠΑ 19% ΣΥΝΟΛΟ 12.00",
        }
        apply_jurisdiction(ext)
        assert ext["country"] == "CY"
        assert ext["currency"] == "EUR"

    def test_empty_dict_safe(self) -> None:
        ext: dict = {}
        apply_jurisdiction(ext)
        assert ext == {}


class TestKazakhstan:
    def test_tenge_word_is_kz_despite_inn_and_nds(self) -> None:
        # Russian-language KZ receipt: prints ИНН and НДС like a Russian one.
        ext = {
            "vendor": "Лепим и Варим Керуен ИП",
            "raw_text": "ИНН\nТОВАРНЫЙ ЧЕК\nИтого к оплате: 1 250,00\nНДС 0\n"
            "ВСЕ СУММЫ В ТЕНГЕ",
        }
        assert infer_jurisdiction(ext) == "KZ"
        apply_jurisdiction(ext)
        assert ext["country"] == "KZ"
        assert ext["currency"] == "KZT"

    def test_bin_and_kazakh_letters(self) -> None:
        ext = {"raw_text": "БИН 123456789012\nФискалдық белгі\nҚҚС 12%\nИтого 1515"}
        assert infer_jurisdiction(ext) == "KZ"

    def test_tg_next_to_amount(self) -> None:
        ext = {"raw_text": "Кофе 1 200 тг\nИтого 1 200 тг"}
        assert infer_jurisdiction(ext) == "KZ"

    def test_kz_city_word_boundary(self) -> None:
        # "СЕМЕЙНЫЙ" (family) must not match the city Семей.
        ext = {"raw_text": "СЕМЕЙНЫЙ НАБОР\nИТОГ 500 руб\nНДС 20%"}
        assert infer_jurisdiction(ext) == "RU"

    def test_russian_receipt_with_fns_is_not_kz(self) -> None:
        ext = {"raw_text": "ИИН 1234\nРН ККТ 0010052491023302\nСАЙТ ФНС nalog.gov.ru"}
        assert infer_jurisdiction(ext) == "RU"

    def test_fiscal_qr_country_wins(self) -> None:
        ext = {
            "raw_text": "Итого 2562",
            "fiscal_qr": {"country": "KZ", "total": 2562.0},
        }
        assert infer_jurisdiction(ext) == "KZ"


class TestScriptFallbackOrdering:
    def test_cyprus_place_beats_cyrillic_lines(self) -> None:
        # Limassol shop printing Russian payment lines is Cyprus, not Russia.
        ext = {
            "vendor_address": "KOLONAKIOU 38 AGIOS ATHANASIOS - LIMASSOL",
            "raw_text": "TOTAL DUE: 77.00\nCard Банковские карты 77.00\n"
            "Счёт будет пополнен на 2.24 бон.",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_cyrillic_only_defers_to_cyrillic_folder_default(self) -> None:
        ext = {"vendor": "АЛАЗАНИ", "raw_text": "Хинкали 2 шт\nИтого 30140"}
        assert infer_jurisdiction(ext, default_country="KZ") == "KZ"
        apply_jurisdiction(ext, default_country="KZ")
        assert ext["currency"] == "KZT"

    def test_cyrillic_only_without_folder_stays_russia(self) -> None:
        ext = {"vendor": "АЛАЗАНИ", "raw_text": "Хинкали 2 шт\nИтого 30140"}
        assert infer_jurisdiction(ext) == "RU"
        assert infer_jurisdiction(ext, default_country="CY") == "RU"

    def test_greek_text_with_cyrillic_look_alikes_is_cyprus(self) -> None:
        # OCR read some Greek capitals as Cyrillic ones (В, Т, А, І).
        ext = {
            "vendor_vat": "00967962T",
            "raw_text": "STOP & SHOP CTM\nВАΣІΛΕΩΣ ΚΩΝΣТАNTINOY 53, 3071, ΛΕΜΕΣΩΣ\n"
            "ΔΙΑΦΟРА 5% 1 1.80 1.80\nTOTAL AMOUNT: 1.80",
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_greek_receipt_read_all_in_cyrillic_is_cyprus(self) -> None:
        # The whole receipt in look-alikes: "АР. ФПА" is the Greek ΦΠΑ marker.
        ext = {
            "raw_text": "MATZHANTRNHZ\nУПЕРАГОРА\nПЕРМАБОГЕІА\n"
            "АР. ФПА: 60024172V\nLANITIS MILK 3% 1.5L 2,50"
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_cyrillic_word_spelling_a_greek_place_stays_russia(self) -> None:
        # "Пафос" (pathos) folds to ΠΑΦΟΣ; only a standalone ΦΠΑ counts.
        ext = {"raw_text": "Бар ПАФОСНЫЙ\nКоктейль 1 шт 450,00\nИТОГ 450,00"}
        assert infer_jurisdiction(ext) == "RU"
        ua = {"raw_text": "ТОВ ПАФОС\nКава 1 х 55,00\nСУМА 55,00"}
        assert infer_jurisdiction(ua, default_country="UA") == "UA"

    def test_russian_receipt_stays_russia(self) -> None:
        ext = {"vendor": "ВкусВилл", "raw_text": "Сырники 1 шт 250\nИтого 250"}
        assert infer_jurisdiction(ext) == "RU"


class TestOtherEuropean:
    def test_lithuania_vilnius_pvm(self) -> None:
        ext = {"vendor_address": "Gedimino pr. 9, Vilnius", "raw_text": "PVM 21% 1,05"}
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("LT", "EUR")

    def test_poland_zloty_amount_and_nip(self) -> None:
        ext = {"raw_text": "NIP 525-000-00-00\nSUMA PLN 23,50\nGotówka 23,50 zł"}
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("PL", "PLN")

    def test_nip_code_on_a_cyprus_invoice_is_not_poland(self) -> None:
        ext = {
            "raw_text": "Blue Island PLC\nP.O.Box 26073, 1666 Nicosia, Cyprus\n"
            "Περκα Φλέτο (Lates Niloticus) - NIP 17.47"
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_polish_receipt_naming_a_cyprus_product_stays_poland(self) -> None:
        ext = {
            "raw_text": "BIEDRONKA\nul. Lipowa 3, 20-020 Lublin\nNIP 779-10-11-327\n"
            "PARAGON FISKALNY\nSER HALLOUMI CYPRUS 12,99\nSUMA PLN 12,99\nPTU C 5%"
        }
        assert infer_jurisdiction(ext) == "PL"

    def test_bare_zl_token_is_not_poland(self) -> None:
        ext = {"vendor_address": "Limassol", "raw_text": "ZL SHOES 20.00 ΦΠΑ"}
        assert infer_jurisdiction(ext) == "CY"

    def test_gel_inside_a_name_is_not_lari(self) -> None:
        ext = {"raw_text": "ΚΑΤΑΣΤΗΜΑ\nΤΑΜΙΑΣ: AGGELA\nΣΥΝΟΛΟ 12.40"}
        assert _printed_currency(_haystack(ext)) is None
        assert infer_jurisdiction(ext) != "GE"

    def test_georgia_lari_code(self) -> None:
        ext = {"raw_text": "TOTAL 45.00 GEL"}
        assert _printed_currency(_haystack(ext)) == "GEL"

    def test_georgia_lari_script(self) -> None:
        ext = {"raw_text": "გადახდა ბარათით\nსულ 45.00 ₾"}
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("GE", "GEL")


_GREEK_HEADER = (
    "ALPHA CANTEEN A.E\nΛΕΩΦ. ΔΟΚΙΜΗΣ 4, 17456 ΑΛΙΜΟΣ\nΑΘΗΝΑ\n"
    "AΦΜ: 800799211 ΔΟΥ. ΚΕΦΟΔΕ ΑΤΤΙΚΗΣ\n"  # Latin A in the label
)
_GREEK_BODY = (
    "1.00 x ΚΑΠΑΚΙ 24,00%\n0,05 0,05\n1.00 x ΓΑΛΑ 13,00%\n4,60 4,60\n"
    "ΣΥΝΟΛΟ ΜΕ ΦΠΑ: 12,70"
)


class TestGreece:
    def test_athens_receipt_with_afm_is_greece_in_euro(self) -> None:
        ext = {
            "vendor": "ALPHA CANTEEN A.E",
            "vendor_address": "ΛΕΩΦ. ΔΟΚΙΜΗΣ 4, 17456 ΑΛΙΜΟΣ, ΑΘΗΝΑ",
            "vendor_vat": "800799211",
            "raw_text": _GREEK_HEADER + _GREEK_BODY,
        }
        assert infer_jurisdiction_with_basis(ext) == ("GR", "document")
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("GR", "EUR")

    def test_cypriot_greek_receipt_stays_cyprus(self) -> None:
        ext = {
            "vendor_address": "ΛΕΜΕΣΟΣ 3025",
            "raw_text": "ΣΟΥΠΕΡ ΜΑΡΚΕΤ\nΦΠΑ 19,00% 1,90\nΦΠΑ 9,00% 0,40\nΣΥΝΟΛΟ 12,70",
        }
        assert infer_jurisdiction_with_basis(ext) == ("CY", "document")

    def test_greek_script_without_a_greek_cue_stays_weak_cyprus(self) -> None:
        ext = {"raw_text": "ΚΑΤΑΣΤΗΜΑ\nΚΑΦΕΣ ΕΛΛΗΝΙΚΟΣ 2,50\nΣΥΝΟΛΟ 2,50"}
        assert infer_jurisdiction_with_basis(ext) == ("CY", "script")

    def test_cyprus_item_line_does_not_outvote_a_valid_afm(self) -> None:
        ext = {
            "vendor_address": "17456 ΑΛΙΜΟΣ ΑΘΗΝΑ",
            "raw_text": _GREEK_HEADER + "ΧΑΛΛΟΥΜΙ CYPRUS 4,20\n" + _GREEK_BODY,
        }
        assert infer_jurisdiction(ext) == "GR"

    def test_cyprus_place_in_the_vendor_address_beats_the_afm(self) -> None:
        ext = {
            "vendor_address": "Makarios Ave 12, Limassol",
            "raw_text": _GREEK_HEADER + _GREEK_BODY,
        }
        assert infer_jurisdiction(ext) == "CY"

    def test_restaurant_named_athens_in_limassol_is_cyprus(self) -> None:
        ext = {
            "vendor": "Athens Grill",
            "vendor_address": "Anexartisias 5, 3040 Limassol",
            "raw_text": "Athens Grill\nΦΠΑ 19%\nΣΥΝΟΛΟ 25,00",
        }
        assert infer_jurisdiction(ext) == "CY"
        nameless = {"vendor": "Athens Grill", "raw_text": "Athens Grill\nΦΠΑ 19%"}
        assert infer_jurisdiction(nameless) == "CY"

    def test_afm_label_with_a_failing_check_digit_is_not_greece(self) -> None:
        ext = {"raw_text": "ΚΑΤΑΣΤΗΜΑ\nΑΦΜ: 800799212\nΦΠΑ 19%\nΣΥΝΟΛΟ 3,00"}
        assert infer_jurisdiction(ext) == "CY"

    def test_cypriot_receipt_printing_an_afm_label_is_not_greece(self) -> None:
        # A Limassol supermarket prints "ΑΦΜ" before its Cypriot 8-digit + letter id.
        ext = {
            "vendor_address": "ΑΓΙΟΣ ΑΘΑΝΑΣΙΟΣ 4102 ΛΕΜΕΣΟΣ",
            "raw_text": "ΑΦΜ 12044824H ΦΠΑ No 10044824F\nΦΠΑ 19,00%\nΣΥΝΟΛΟ 5,00",
        }
        assert infer_jurisdiction(ext) == "CY"
        bare = {"raw_text": "ΑΦΜ 12044824H ΦΠΑ No 10044824F\nΦΠΑ 19,00%"}
        assert infer_jurisdiction(bare) == "CY"

    def test_greek_city_with_five_digit_postcode_is_greece(self) -> None:
        ext = {
            "vendor_address": "Tsimiski 10, 54623 Thessaloniki",
            "raw_text": "ΦΠΑ\nΣΥΝΟΛΟ 3,00",
        }
        assert infer_jurisdiction(ext) == "GR"

    def test_greek_vat_rates_with_fpa_are_greek(self) -> None:
        ext = {"raw_text": "ΚΑΤΑΣΤΗΜΑ\nΦΠΑ 24,00% 2,40\nΣΥΝΟΛΟ 12,40"}
        assert infer_jurisdiction(ext) == "GR"

    def test_el_prefixed_vat_is_greece_only_with_a_valid_check_digit(self) -> None:
        assert infer_jurisdiction({"vendor_vat": "EL800799211"}) == "GR"
        assert infer_jurisdiction({"vendor_vat": "EL800799212"}) is None

    def test_cyrillic_look_alike_label_is_greece_not_russia(self) -> None:
        # OCR read the whole Greek receipt in Cyrillic look-alikes.
        ext = {"raw_text": "МАГАЗИН ПЕРМАБОГЕІА\nАФМ: 800799211\nКАРТА 12,70"}
        assert infer_jurisdiction_with_basis(ext) == ("GR", "document")

    def test_russian_receipt_with_a_nine_digit_inn_is_not_greece(self) -> None:
        ext = {"raw_text": "ООО РОМАШКА\nИНН 800799211\nИтого 250,00"}
        assert infer_jurisdiction(ext) == "RU"


class TestPlaceTokens:
    def test_polska_in_a_product_name_on_a_cyprus_receipt(self) -> None:
        ext = {
            "vendor_address": "Limassol",
            "raw_text": "SOUR CREAM POLSKA 200G 1,89\nΦΠΑ 5%\nΣΥΝΟΛΟ 1,89",
        }
        assert infer_jurisdiction(ext) == "CY"
        assert infer_jurisdiction({"raw_text": "SOUR CREAM POLSKA\nΦΠΑ 5%"}) == "CY"

    def test_polska_in_the_header_of_a_polish_receipt(self) -> None:
        ext = {"raw_text": "SKLEP POLSKA\nul. Dluga 1\nPTU A 23%\nSUMA PLN 10,00"}
        assert infer_jurisdiction(ext) == "PL"
        assert infer_jurisdiction({"raw_text": "MLEKO POLSKA 1L"}) == "PL"

    def test_limassol_district_names_are_cyprus(self) -> None:
        for addr in (
            "VASILEOS GEORGIOU 131, 4048 GERMASOGEIA",
            "PROMACHON ELEFTHERIAS 25, AGIOS ATHANASIOS 4103",
            "4103 AYIOS ATHANASIOS",
        ):
            assert infer_jurisdiction({"vendor_address": addr}) == "CY", addr

    def test_agios_athanasios_with_a_greek_postcode_is_not_cyprus(self) -> None:
        ext = {"vendor_address": "Agios Athanasios, 54124 Thessaloniki"}
        assert infer_jurisdiction(ext) == "GR"

    def test_italian_airport_slip_is_italy_in_euro(self) -> None:
        ext = {
            "vendor_address": "Via Dell'Aeroporto 320, Aeroporto di Fiumicino",
            "raw_text": "P.IVA 04269090272\nDOCUMENTO COMMERCIALE\n"
            "TOTALE COMPLESSIVO 19,10",
        }
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("IT", "EUR")

    def test_roma_pizza_in_limassol_is_cyprus(self) -> None:
        ext = {
            "vendor": "Roma Pizza",
            "vendor_address": "Roma Street 4, Limassol",
            "raw_text": "ROMA PIZZA\nΦΠΑ 19%\nΣΥΝΟΛΟ 9,00",
        }
        assert infer_jurisdiction(ext) == "CY"
        assert infer_jurisdiction({"vendor_address": "Via Roma 3, Roma"}) == "IT"


class TestPrintedSymbolEvidence:
    _ORDER = (
        "ALION VEGETABLES LIMASSOL\nTel +357 25 000000\nVAT 5%\n"
        "Fresh Milk, -£0.80, 2 L 1 2.67 2.67\nTotal 79.80"
    )

    def test_one_misread_symbol_in_an_item_line_is_not_a_currency(self) -> None:
        ext = {"vendor_address": "Limassol, Cyprus", "raw_text": self._ORDER}
        assert _printed_currency(_haystack(ext)) is None
        assert foreign_printed_currency(ext, "CY") is None
        apply_jurisdiction(ext)
        assert (ext["country"], ext["currency"]) == ("CY", "EUR")

    def test_a_symbol_on_a_total_line_still_counts(self) -> None:
        ext = {"raw_text": "THE TEA ROOM\nCambridge CB1 1AA\nTOTAL £12.50"}
        assert _printed_currency(_haystack(ext)) == "GBP"
        greek = {"raw_text": "ΚΑΦΕ\nΣΎΝΟΛΟ £12.50"}
        assert _printed_currency(_haystack(greek)) == "GBP"

    def test_a_symbol_repeated_on_item_lines_still_counts(self) -> None:
        # Documented limit: two misreads look like a printed currency.
        ext = {"raw_text": "SHOP\nMilk £2.00\nBread £1.50\nPaid 3.50"}
        assert _printed_currency(_haystack(ext)) == "GBP"

    def test_a_euro_symbol_ending_a_price_line_is_euro_not_rouble(self) -> None:
        for text in (
            "Основной зал\nЛатте 3.50 €\nИтого 3.50",
            "Основной зал\nЛатте 3.50\nИТОГО\n3.50 €",
        ):
            ext = {"vendor": "Кафе", "raw_text": text}
            assert _printed_currency(_haystack(ext)) == "EUR"
            assert resolve_currency(ext, infer_jurisdiction(ext)) == "EUR"


class TestAdversarialReview:
    def test_italian_word_in_a_restaurant_name_is_not_italy(self) -> None:
        cyprus_vat = {
            "vendor": "Napoli Pizza",
            "vendor_vat": "CY10336127M",
            "vendor_address": "Napoli Pizza, Makarios Ave 12",
            "raw_text": "ΦΠΑ 19%\nTOTAL EUR 20.00",
        }
        assert infer_jurisdiction(cyprus_vat) == "CY"
        little_italy = {
            "vendor_address": "Little Italy, Griva Digeni 5",
            "raw_text": "ΦΠΑ 19%",
        }
        assert infer_jurisdiction(little_italy) == "CY"
        assert infer_jurisdiction({"vendor_address": "Napoli Pizza, Griva 5"}) is None

    def test_italian_word_in_address_yields_to_other_countries(self) -> None:
        afm = {"vendor_address": "Milano 5", "raw_text": "AFM 094259216"}
        assert infer_jurisdiction(afm) == "GR"
        for place, country in (
            ("Moscow", "RU"),
            ("Tbilisi", "GE"),
            ("Istanbul", "TR"),
        ):
            ext = {"vendor_address": f"{place}, Roma Cafe", "raw_text": "TOTAL 5"}
            assert infer_jurisdiction(ext) == country, place

    def test_italian_city_ending_the_address_is_still_italy(self) -> None:
        ext = {"vendor_address": "Via Roma 3, 00100 Roma, Italia", "raw_text": "x"}
        assert infer_jurisdiction_with_basis(ext) == ("IT", "document")

    def test_greek_rate_on_a_discount_line_is_not_a_vat_rate(self) -> None:
        for text in (
            "ΦΠΑ 19,00% 1,90\nΕΚΠΤΩΣΗ 24,00% -2,40\nΣΥΝΟΛΟ 12,50",
            "FPA 9,00% 0,50\nPROMO -24,00% 2,40\nTOTAL 9,00",
        ):
            ext = {"vendor": "SUPER MARKET", "raw_text": text}
            assert infer_jurisdiction_with_basis(ext) == ("CY", "document"), text

    def test_greek_rate_after_a_bare_fpa_header_still_counts(self) -> None:
        ext = {"raw_text": "ΚΑΤΑΣΤΗΜΑ\nΦΠΑ\n24,00% 2,40\nΣΥΝΟΛΟ 12,40"}
        assert infer_jurisdiction(ext) == "GR"

    def test_cyprus_rate_on_a_vat_line_vetoes_the_greek_rate(self) -> None:
        ext = {"raw_text": "ΦΠΑ 24,00% 1,00\nΦΠΑ 19,00% 1,00"}
        assert infer_jurisdiction(ext) == "CY"
