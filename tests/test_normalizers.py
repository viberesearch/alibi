"""Tests for alibi.normalizers module.

Comprehensive tests covering normal cases, edge cases, and multilingual support.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from alibi.db.models import FieldType, TaxType, UnitType
from alibi.normalizers.vendors import (
    is_generic_legal_name,
    sole_trader_names_match,
    strip_sole_trader_prefix,
)
from alibi.normalizers import (
    calculate_tax,
    convert_unit,
    detect_language,
    infer_field_type,
    infer_tax_type,
    init_unit_mappings,
    normalize_currency,
    normalize_date_format,
    normalize_text,
    normalize_unit,
    normalize_vendor,
    parse_amount_with_currency,
    parse_currency,
    parse_date,
    parse_number,
    parse_percentage,
    parse_quantity_unit,
    parse_tax_rate,
    reset_unit_mappings,
)

# ---------------------------------------------------------------------------
# numbers.py tests
# ---------------------------------------------------------------------------


class TestParseNumber:
    """Tests for parse_number function."""

    def test_plain_numbers(self):
        """Test parsing plain numeric values."""
        assert parse_number(42) == 42.0
        assert parse_number(3.14) == 3.14
        assert parse_number(-7.5) == -7.5
        assert parse_number("100") == 100.0

    def test_comma_separated(self):
        """Test parsing comma-separated numbers."""
        assert parse_number("4,200,000") == 4200000.0
        assert parse_number("1,234.56") == 1234.56

    def test_european_format(self):
        """Test parsing European number format (dot as thousands, comma as decimal)."""
        assert parse_number("1.234,56") == 1234.56
        assert parse_number("3,14") == 3.14

    def test_multiplier_suffixes(self):
        """Test parsing numbers with multiplier suffixes."""
        assert parse_number("4.2M") == 4200000.0
        assert parse_number("1.5K") == 1500.0
        assert parse_number("2B") == 2000000000.0
        assert parse_number("0.8T") == 800000000000.0

    def test_approximate_prefix(self):
        """Test parsing numbers with approximate markers."""
        assert parse_number("~4M") == 4000000.0
        assert parse_number("~1,200") == 1200.0

    def test_currency_prefixed(self):
        """Test parsing numbers with currency symbols."""
        assert parse_number("$4.2M") == 4200000.0
        assert parse_number("€1.5M") == 1500000.0
        assert parse_number("£100") == 100.0

    def test_percentage_suffix(self):
        """Test parsing percentages."""
        assert parse_number("45%") == 45.0
        assert parse_number("3.5%") == 3.5

    def test_edge_cases(self):
        """Test edge cases."""
        assert parse_number(None) is None
        assert parse_number("") is None
        assert parse_number("   ") is None
        assert parse_number("invalid") is None


class TestParseCurrency:
    """Tests for parse_currency function."""

    def test_currency_with_symbol(self):
        """Test parsing currency with symbols."""
        assert parse_currency("$42.50") == (42.50, "USD")
        assert parse_currency("€1,234.56") == (1234.56, "EUR")
        assert parse_currency("£100") == (100.0, "GBP")

    def test_currency_with_code(self):
        """Test parsing currency with ISO codes."""
        assert parse_currency("1500 RUB") == (1500.0, "RUB")
        assert parse_currency("EUR 42.50") == (42.50, "EUR")

    def test_currency_with_multiplier(self):
        """Test parsing currency with multipliers."""
        assert parse_currency("£3.2M") == (3200000.0, "GBP")

    def test_edge_cases(self):
        """Test edge cases."""
        assert parse_currency("") == (None, None)
        assert parse_currency(None) == (None, None)  # type: ignore[arg-type]


class TestParsePercentage:
    """Tests for parse_percentage function."""

    def test_valid_percentages(self):
        """Test parsing valid percentages."""
        assert parse_percentage("45%") == 45.0
        assert parse_percentage("3.5%") == 3.5
        assert parse_percentage("100%") == 100.0

    def test_without_percent_sign(self):
        """Test parsing numbers without percent sign."""
        assert parse_percentage("45") == 45.0

    def test_edge_cases(self):
        """Test edge cases."""
        assert parse_percentage("") is None
        assert parse_percentage(None) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# units.py tests
# ---------------------------------------------------------------------------


class TestNormalizeUnit:
    """Tests for normalize_unit function."""

    def test_weight_units(self):
        """Test normalizing weight units."""
        assert normalize_unit("kg") == UnitType.KILOGRAM
        assert normalize_unit("кг") == UnitType.KILOGRAM  # Russian
        assert normalize_unit("g") == UnitType.GRAM
        assert normalize_unit("lbs") == UnitType.POUND

    def test_volume_units(self):
        """Test normalizing volume units."""
        assert normalize_unit("l") == UnitType.LITER
        assert normalize_unit("λίτρα") == UnitType.LITER  # Greek
        assert normalize_unit("ml") == UnitType.MILLILITER

    def test_count_units(self):
        """Test normalizing count units."""
        assert normalize_unit("pcs") == UnitType.PIECE
        assert normalize_unit("τεμ") == UnitType.PIECE  # Greek
        assert normalize_unit("Stk") == UnitType.PIECE  # German
        assert normalize_unit("шт") == UnitType.PIECE  # Russian

    def test_each_maps_to_piece(self):
        """Test 'ea' and 'each' map to PIECE."""
        assert normalize_unit("ea") == UnitType.PIECE
        assert normalize_unit("each") == UnitType.PIECE
        assert normalize_unit("EA") == UnitType.PIECE

    def test_unicode_liter_symbol(self):
        """Test Unicode liter symbol maps to LITER."""
        assert normalize_unit("ℓ") == UnitType.LITER

    def test_ka_ocr_artifact(self):
        """Test 'ka' OCR artifact maps to KILOGRAM."""
        assert normalize_unit("ka") == UnitType.KILOGRAM

    def test_x_pattern_maps_to_piece(self):
        """Test X<N> pattern (e.g., X12) maps to PIECE."""
        assert normalize_unit("X12") == UnitType.PIECE
        assert normalize_unit("x6") == UnitType.PIECE
        assert normalize_unit("X1") == UnitType.PIECE

    def test_single_letter_tax_code_maps_to_piece(self):
        """Test single-letter unknowns (tax codes) map to PIECE."""
        assert normalize_unit("C") == UnitType.PIECE
        assert normalize_unit("D") == UnitType.PIECE

    def test_edge_cases(self):
        """Test edge cases."""
        assert normalize_unit("") == UnitType.OTHER
        assert normalize_unit("unknown") == UnitType.OTHER


class TestConvertUnit:
    """Tests for convert_unit function."""

    def test_weight_conversions(self):
        """Test weight unit conversions."""
        assert convert_unit(1000, UnitType.GRAM, UnitType.KILOGRAM) == 1.0
        assert convert_unit(1, UnitType.KILOGRAM, UnitType.GRAM) == 1000.0
        result = convert_unit(1, UnitType.POUND, UnitType.KILOGRAM)
        assert result is not None and abs(result - 0.453592) < 0.001

    def test_volume_conversions(self):
        """Test volume unit conversions."""
        assert convert_unit(1, UnitType.LITER, UnitType.MILLILITER) == 1000.0
        assert convert_unit(1000, UnitType.MILLILITER, UnitType.LITER) == 1.0

    def test_same_unit(self):
        """Test conversion with same source and target unit."""
        assert convert_unit(42, UnitType.KILOGRAM, UnitType.KILOGRAM) == 42.0

    def test_incompatible_units(self):
        """Test conversion between incompatible units."""
        assert convert_unit(1, UnitType.KILOGRAM, UnitType.LITER) is None


class TestParseQuantityUnit:
    """Tests for parse_quantity_unit function."""

    def test_quantity_with_unit(self):
        """Test parsing quantity with unit."""
        qty, unit, raw = parse_quantity_unit("500g")
        assert qty == Decimal("500")
        assert unit == UnitType.GRAM
        assert raw == "g"

        qty, unit, raw = parse_quantity_unit("1.5L")
        assert qty == Decimal("1.5")
        assert unit == UnitType.LITER
        assert raw == "L"

    def test_quantity_with_space(self):
        """Test parsing quantity with space before unit."""
        qty, unit, raw = parse_quantity_unit("12 pieces")
        assert qty == Decimal("12")
        assert unit == UnitType.PIECE
        assert raw == "pieces"

    def test_european_format(self):
        """Test parsing quantity with European decimal format."""
        qty, unit, raw = parse_quantity_unit("3,5kg")
        assert qty == Decimal("3.5")
        assert unit == UnitType.KILOGRAM

    def test_edge_cases(self):
        """Test edge cases."""
        qty, unit, raw = parse_quantity_unit("")
        assert qty == Decimal("1")
        assert unit == UnitType.PIECE
        assert raw is None


# ---------------------------------------------------------------------------
# dates.py tests
# ---------------------------------------------------------------------------


class TestParseDate:
    """Tests for parse_date function."""

    def test_iso_format(self):
        """Test parsing ISO date format."""
        assert parse_date("2024-12-31") == date(2024, 12, 31)
        assert parse_date("2024-01-15") == date(2024, 1, 15)

    def test_european_format(self):
        """Test parsing European date format."""
        assert parse_date("31/12/2024") == date(2024, 12, 31)
        assert parse_date("15.01.2024") == date(2024, 1, 15)
        assert parse_date("31-12-2024") == date(2024, 12, 31)

    def test_us_format_unambiguous(self):
        """Test parsing unambiguous US date format."""
        assert parse_date("13/01/2024") == date(2024, 1, 13)  # Day > 12, must be DD/MM

    def test_short_year(self):
        """Test parsing dates with 2-digit year."""
        assert parse_date("31/12/24") == date(2024, 12, 31)
        assert parse_date("15.01.24") == date(2024, 1, 15)

    def test_edge_cases(self):
        """Test edge cases."""
        assert parse_date(None) is None
        assert parse_date("") is None
        assert parse_date("invalid") is None
        assert parse_date("2024-13-01") is None  # Invalid month


class TestNormalizeDateFormat:
    """Tests for normalize_date_format function."""

    def test_iso_format(self):
        """Test formatting to ISO."""
        d = date(2024, 12, 31)
        assert normalize_date_format(d, "iso") == "2024-12-31"

    def test_european_format(self):
        """Test formatting to European format."""
        d = date(2024, 12, 31)
        assert normalize_date_format(d, "eu") == "31/12/2024"

    def test_us_format(self):
        """Test formatting to US format."""
        d = date(2024, 12, 31)
        assert normalize_date_format(d, "us") == "12/31/2024"


# ---------------------------------------------------------------------------
# tax.py tests
# ---------------------------------------------------------------------------


class TestParseTaxRate:
    """Tests for parse_tax_rate function."""

    def test_parse_with_percentage(self):
        """Test parsing tax rates with percentage sign."""
        assert parse_tax_rate("incl. 24% VAT") == Decimal("24")
        assert parse_tax_rate("ΦΠΑ 13%") == Decimal("13")
        assert parse_tax_rate("MwSt 19%") == Decimal("19")

    def test_parse_decimal_rate(self):
        """Test parsing decimal tax rates."""
        assert parse_tax_rate("13.5%") == Decimal("13.5")

    def test_edge_cases(self):
        """Test edge cases."""
        assert parse_tax_rate("") is None
        assert parse_tax_rate("no tax info") is None


class TestInferTaxType:
    """Tests for infer_tax_type function."""

    def test_vat_inference(self):
        """Test inferring VAT from text."""
        assert infer_tax_type("incl. 24% VAT") == TaxType.VAT
        assert infer_tax_type("ΦΠΑ 13%") == TaxType.VAT
        assert infer_tax_type("MwSt 19%") == TaxType.VAT

    def test_sales_tax_inference(self):
        """Test inferring sales tax."""
        assert infer_tax_type("Sales Tax 8%") == TaxType.SALES_TAX

    def test_gst_inference(self):
        """Test inferring GST."""
        assert infer_tax_type("GST 10%") == TaxType.GST

    def test_exempt_inference(self):
        """Test inferring tax-exempt."""
        assert infer_tax_type("Tax-free") == TaxType.EXEMPT

    def test_country_based_inference(self):
        """Test country-based tax type inference."""
        assert infer_tax_type("Tax 20%", "FI") == TaxType.VAT
        assert infer_tax_type("Tax 8%", "US") == TaxType.SALES_TAX
        assert infer_tax_type("Tax 10%", "AU") == TaxType.GST


class TestCalculateTax:
    """Tests for calculate_tax function."""

    def test_calculate_tax(self):
        """Test tax calculation."""
        assert calculate_tax(Decimal("100"), Decimal("20")) == Decimal("20.00")
        assert calculate_tax(Decimal("50"), Decimal("10")) == Decimal("5.00")


# ---------------------------------------------------------------------------
# currency.py tests
# ---------------------------------------------------------------------------


class TestNormalizeCurrency:
    """Tests for normalize_currency function."""

    def test_symbol_to_code(self):
        """Test converting symbols to ISO codes."""
        assert normalize_currency("€") == "EUR"
        assert normalize_currency("$") == "USD"
        assert normalize_currency("£") == "GBP"

    def test_greek_euro_word(self):
        """Greek 'euro' (common on Cyprus/Greek receipt OCR) maps to EUR."""
        assert normalize_currency("ΕΥΡΩ") == "EUR"
        assert normalize_currency("ευρω") == "EUR"

    def test_iso_code_passthrough(self):
        """Test ISO codes pass through unchanged."""
        assert normalize_currency("EUR") == "EUR"
        assert normalize_currency("usd") == "USD"

    def test_edge_cases(self):
        """Test edge cases."""
        assert normalize_currency("") == "EUR"  # Default
        assert normalize_currency("UNKNOWN") == "UNKNOWN"

    def test_whitespace_and_sentinels_default_to_eur(self):
        """OCR junk in the currency field ('\\n', whitespace, 'null') -> EUR,
        never stored verbatim (this is what reached a fact as currency '\\n')."""
        assert normalize_currency("\n") == "EUR"
        assert normalize_currency("   ") == "EUR"
        assert normalize_currency("null") == "EUR"
        assert normalize_currency("N/A") == "EUR"
        assert normalize_currency("-") == "EUR"

    def test_rouble_word(self):
        assert normalize_currency("руб") == "RUB"
        assert normalize_currency("₽") == "RUB"


class TestParseAmountWithCurrency:
    """Tests for parse_amount_with_currency function."""

    def test_parse_with_symbol(self):
        """Test parsing with currency symbols."""
        amount, currency = parse_amount_with_currency("$42.50")
        assert amount == Decimal("42.50")
        assert currency == "USD"

    def test_parse_with_code(self):
        """Test parsing with ISO codes."""
        amount, currency = parse_amount_with_currency("42.50 EUR")
        assert amount == Decimal("42.50")
        assert currency == "EUR"

    def test_parse_with_multiplier(self):
        """Test parsing with multipliers."""
        amount, currency = parse_amount_with_currency("£3.2M")
        assert amount == Decimal("3200000")
        assert currency == "GBP"

    def test_edge_cases(self):
        """Test edge cases."""
        amount, currency = parse_amount_with_currency("")
        assert amount is None
        assert currency == "EUR"


# ---------------------------------------------------------------------------
# vendors.py tests
# ---------------------------------------------------------------------------


class TestNormalizeVendor:
    """Tests for normalize_vendor function."""

    def test_strip_legal_suffixes(self):
        """Test stripping legal suffixes."""
        assert normalize_vendor("ACME Corporation, Inc.") == "Acme"
        assert normalize_vendor("Best Shop Ltd") == "Best Shop"

    def test_strip_prefixes(self):
        """Test stripping prefixes."""
        assert normalize_vendor("The Best Shop Ltd") == "Best Shop"

    def test_multilingual(self):
        """Test multilingual vendor names."""
        assert normalize_vendor("Μαγαζί Μου Ε.Ε.") == "Μαγαζί Μου"
        assert normalize_vendor("ООО Компания") == "Компания"

    def test_edge_cases(self):
        """Test edge cases."""
        assert normalize_vendor("") == ""
        assert normalize_vendor("   ") == ""


# ---------------------------------------------------------------------------
# language.py tests
# ---------------------------------------------------------------------------


class TestDetectLanguage:
    """Tests for detect_language function."""

    def test_latin_scripts(self):
        """Test detecting Latin scripts."""
        assert detect_language("Hello world") == "en"
        assert detect_language("Bonjour le monde") == "en"  # Defaults to 'en' for Latin

    def test_greek(self):
        """Test detecting Greek."""
        assert detect_language("Γεια σου κόσμε") == "el"

    def test_cyrillic(self):
        """Test detecting Cyrillic (Russian)."""
        assert detect_language("Привет мир") == "ru"

    def test_mixed_scripts(self):
        """Test detecting dominant script in mixed text."""
        # Greek text with some Latin
        assert detect_language("Γεια σου world") == "el"

    def test_edge_cases(self):
        """Test edge cases."""
        assert detect_language("") == "en"
        assert detect_language("123") == "en"


class TestNormalizeText:
    """Tests for normalize_text function."""

    def test_strip_whitespace(self):
        """Test stripping whitespace."""
        assert normalize_text("  hello  ") == "hello"
        assert normalize_text("hello  world") == "hello world"

    def test_unicode_normalization(self):
        """Test Unicode normalization."""
        # é can be represented as single char or e + combining accent
        assert normalize_text("café") == "café"

    def test_edge_cases(self):
        """Test edge cases."""
        assert normalize_text("") == ""
        assert normalize_text("   ") == ""


# ---------------------------------------------------------------------------
# fields.py tests
# ---------------------------------------------------------------------------


class TestInferFieldType:
    """Tests for infer_field_type function."""

    def test_currency_inference(self):
        """Test inferring currency fields."""
        assert infer_field_type("unit_price", 42.50) == FieldType.CURRENCY
        assert infer_field_type("total_amount", 100) == FieldType.CURRENCY
        assert infer_field_type("cost", None) == FieldType.CURRENCY

    def test_percentage_inference(self):
        """Test inferring percentage fields."""
        assert infer_field_type("tax_rate", 19) == FieldType.PERCENTAGE
        assert infer_field_type("discount_pct", "10%") == FieldType.PERCENTAGE

    def test_weight_inference(self):
        """Test inferring weight fields."""
        assert infer_field_type("weight", 500) == FieldType.WEIGHT
        assert infer_field_type("weight_kg", 1.5) == FieldType.WEIGHT

    def test_count_inference(self):
        """Test inferring count fields."""
        assert infer_field_type("quantity", 5) == FieldType.COUNT
        assert infer_field_type("qty", 10) == FieldType.COUNT

    def test_boolean_inference(self):
        """Test inferring boolean fields."""
        assert infer_field_type("is_active", True) == FieldType.BOOLEAN
        assert infer_field_type("has_discount", False) == FieldType.BOOLEAN

    def test_date_inference(self):
        """Test inferring date fields."""
        assert infer_field_type("created_date", "2024-12-31") == FieldType.DATE
        assert infer_field_type("date", None) == FieldType.DATE

    def test_value_only_inference(self):
        """Test inferring from value alone."""
        assert infer_field_type("", True) == FieldType.BOOLEAN
        assert infer_field_type("", 42) == FieldType.NUMBER
        assert infer_field_type("", "hello") == FieldType.TEXT


# ---------------------------------------------------------------------------
# User unit alias YAML tests
# ---------------------------------------------------------------------------


class TestUserUnitAliases:
    """Tests for user-defined unit alias loading from YAML."""

    def teardown_method(self) -> None:
        """Reset unit mappings after each test."""
        reset_unit_mappings()

    def test_load_valid_aliases(self, tmp_path: Path):
        """User YAML aliases are used by normalize_unit()."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("kilogramm: kg\nlitre: l\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kilogramm") == UnitType.KILOGRAM
        assert normalize_unit("litre") == UnitType.LITER

    def test_user_alias_overrides_hardcoded(self, tmp_path: Path):
        """User aliases take priority over hardcoded defaults."""
        yaml_file = tmp_path / "aliases.yaml"
        # Remap "st" (normally PIECE) to PACK via user config
        yaml_file.write_text("st: pack\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("st") == UnitType.PACK

    def test_missing_yaml_file(self, tmp_path: Path):
        """Missing YAML file falls back gracefully to hardcoded only."""
        init_unit_mappings(tmp_path / "nonexistent.yaml")
        # Hardcoded mappings still work
        assert normalize_unit("kg") == UnitType.KILOGRAM

    def test_empty_yaml_file(self, tmp_path: Path):
        """Empty YAML file falls back to hardcoded only."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kg") == UnitType.KILOGRAM

    def test_corrupt_yaml_file(self, tmp_path: Path):
        """Corrupt YAML logs warning, falls back to hardcoded."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text(":\n  - [\n  invalid yaml {{{\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kg") == UnitType.KILOGRAM

    def test_invalid_unit_value_skipped(self, tmp_path: Path):
        """Invalid UnitType values in YAML are skipped, valid ones loaded."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("kilogramm: kg\nbogus_unit: not_a_unit\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kilogramm") == UnitType.KILOGRAM
        assert normalize_unit("bogus_unit") == UnitType.OTHER

    def test_reset_clears_cache(self, tmp_path: Path):
        """reset_unit_mappings() clears loaded user aliases."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("kilogramm: kg\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kilogramm") == UnitType.KILOGRAM

        reset_unit_mappings()
        assert normalize_unit("kilogramm") == UnitType.OTHER

    def test_case_insensitive_keys(self, tmp_path: Path):
        """YAML keys are lowercased for case-insensitive matching."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("Kilogramm: kg\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("KILOGRAMM") == UnitType.KILOGRAM
        assert normalize_unit("kilogramm") == UnitType.KILOGRAM

    def test_init_with_none_clears(self, tmp_path: Path):
        """init_unit_mappings(None) clears any loaded aliases."""
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("kilogramm: kg\n")
        init_unit_mappings(yaml_file)
        assert normalize_unit("kilogramm") == UnitType.KILOGRAM

        init_unit_mappings(None)
        assert normalize_unit("kilogramm") == UnitType.OTHER


class TestVendorSlugTransliteration:
    """Greek-script vendor names must slug to their Latin equivalent so a
    Greek receipt and its Latin-script card slip share a cloud key."""

    def test_greek_slugs_to_latin(self):
        from alibi.normalizers.vendors import normalize_vendor_slug

        assert normalize_vendor_slug("ΣΚΛΑΒΕΝΙΤΗΣ") == "sklavenitis"
        assert normalize_vendor_slug("ΓΑΛΑ") == "gala"

    def test_greek_and_latin_vendor_match(self):
        from alibi.clouds.formation import vendors_match

        # Same name, different script (transliteration, not translation).
        assert vendors_match("ΣΚΛΑΒΕΝΙΤΗΣ", "SKLAVENITIS")
        # Shared Latin word (e.g. "COLUMBIA") survives, as on the real receipts.
        assert vendors_match("ΣΚΛΑΒΕΝΙΤΗΣ COLUMBIA", "SKLAVENITIS COLUMBIA")

    def test_distinct_vendors_do_not_match(self):
        from alibi.clouds.formation import vendors_match

        assert not vendors_match("LIDL", "FRESKO")

    def test_latin_names_unchanged(self):
        from alibi.normalizers.vendors import normalize_vendor_slug

        assert normalize_vendor_slug("FreSko BUTANOLO LTD") == "freskobutanolo"

    def test_cyrillic_slugs_to_latin(self):
        from alibi.normalizers.vendors import normalize_vendor_slug

        assert normalize_vendor_slug("РОМАШКА") == "romashka"
        # ё -> e matches the brand's own Latin spelling "Pyaterochka".
        assert normalize_vendor_slug("Пятёрочка") == "pyaterochka"

    def test_cyrillic_legal_prefix_stripped(self):
        from alibi.normalizers.vendors import normalize_vendor_slug

        # "ООО Ромашка" (receipt) and a slip's bare "Romashka" slug alike.
        assert normalize_vendor_slug("ООО Ромашка") == "romashka"
        assert normalize_vendor_slug("ЗАО Магнит") == "magnit"

    def test_cyrillic_and_latin_vendor_match(self):
        from alibi.clouds.formation import vendors_match

        assert vendors_match("ООО Ромашка", "ROMASHKA")
        assert vendors_match("МАГНИТ", "Magnit")


class TestIsPaymentIntermediary:
    """Card acquirers / processors / ATMs are not real merchants."""

    def test_acquirers_detected(self):
        from alibi.normalizers.vendors import is_payment_intermediary

        assert is_payment_intermediary("JCC PAYMENT SYSTEMS")
        assert is_payment_intermediary("JGC PAYMENT SYSTEMS")  # OCR variant
        assert is_payment_intermediary("P3T PAYMENT SOLUTIONS")
        assert is_payment_intermediary("ATM ERB 2183 050226")
        assert is_payment_intermediary("БСПБ")

    def test_real_merchants_not_flagged(self):
        from alibi.normalizers.vendors import is_payment_intermediary

        assert not is_payment_intermediary("PAPAS HYPERMARKET")
        assert not is_payment_intermediary("The Nut Cracker House")
        assert not is_payment_intermediary("ATMOSPHERE CAFE")  # ATM substring
        assert not is_payment_intermediary(None)


class TestCleanRegistration:
    """Sentinel VAT/tax-id strings must be treated as missing, not stored."""

    def test_sentinels_become_none(self):
        from alibi.normalizers.vendors import clean_registration

        for sentinel in ("", "null", "NULL", "None", "n/a", "N/A", "na", "-", "--"):
            assert clean_registration(sentinel) is None, sentinel
        assert clean_registration(None) is None
        assert clean_registration("  null  ") is None

    def test_real_registration_preserved(self):
        from alibi.normalizers.vendors import clean_registration

        assert clean_registration(" CY10370773Q ") == "CY10370773Q"
        assert clean_registration("103055400K") == "103055400K"


class TestSoleTraderNamesMatch:
    """Sole trader written with initials on one document and in full on another."""

    @pytest.mark.parametrize(
        "a,b",
        [
            ("ИП Иванов П.С.", "ИП Иванов Пётр Сергеевич"),
            ("ИП Иванов П. С.", "ИП Иванов Пётр Сергеевич"),
            ("ИП Иванов П.", "ИП Иванов Пётр Сергеевич"),
            ("ИП П.С. Иванов", "ИП Иванов Пётр Сергеевич"),
            ("ип иванов п.с.", "ИП Иванов Пётр Сергеевич"),
            ("ИП Иванов Пётр Сергеевич", "ИП Иванов Пётр Сергеевич"),
        ],
    )
    def test_same_person(self, a: str, b: str) -> None:
        assert sole_trader_names_match(a, b)
        assert sole_trader_names_match(b, a)

    @pytest.mark.parametrize(
        "a,b",
        [
            ("ИП Иванов А.С.", "ИП Иванов Пётр Сергеевич"),  # other initial
            ("ИП Иванов Пётр Сергеевич", "ИП Иванов Павел Сергеевич"),  # other name
            ("ИП Петров П.С.", "ИП Иванов Пётр Сергеевич"),  # other surname
            ("Иванов П.С.", "Иванов Пётр Сергеевич"),  # no sole-trader marker
            ("ИП Иванов", "ИП Иванов Пётр"),  # bare surname is not enough
            ("ИП Иванов П.С.", None),
        ],
    )
    def test_different_person(self, a: str, b: str | None) -> None:
        assert not sole_trader_names_match(a, b)

    def test_strip_prefix(self) -> None:
        assert strip_sole_trader_prefix("ИП Иванов П.С.") == "Иванов П.С."
        assert strip_sole_trader_prefix("Ипподром") == "Ипподром"


class TestIsGenericLegalName:
    @pytest.mark.parametrize(
        "name",
        [
            "ООО",
            "ИП",
            "ТОО",
            "LTD",
            "Ltd.",
            "ООО «Ко»",
            "",
            "ООО Торговый дом",
            "ООО Магазин",
            'ООО "Продукты"',
            "Supermarket Ltd",
            "Mini Market",
            "Trading Co",
        ],
    )
    def test_generic(self, name: str) -> None:
        assert is_generic_legal_name(name)

    @pytest.mark.parametrize(
        "name",
        [
            'ООО "Василёк"',
            "ИП Тестовые Пельмени",
            "ИП Иванов П.С.",
            "Alpha Market",
            'ТОО "Торговый дом Бета"',
        ],
    )
    def test_distinctive(self, name: str) -> None:
        assert not is_generic_legal_name(name)


class TestRegistrationChecksum:
    @pytest.mark.parametrize(
        "value",
        ["0099123457", "0099123425", "500123456750", "123456789013", "RU0099123457"],
    )
    def test_valid(self, value: str) -> None:
        from alibi.normalizers.tax_ids import registration_checksum_valid

        assert registration_checksum_valid(value) is True

    @pytest.mark.parametrize("value", ["0099123454", "0779123457", "123456789012"])
    def test_invalid(self, value: str) -> None:
        from alibi.normalizers.tax_ids import registration_checksum_valid

        assert registration_checksum_valid(value) is False

    @pytest.mark.parametrize("value", ["10355430K", "CY10370773Q", "12345", ""])
    def test_unknown_format(self, value: str) -> None:
        from alibi.normalizers.tax_ids import registration_checksum_valid

        assert registration_checksum_valid(value) is None


class TestEuVatValid:
    def test_cyprus_check_letter(self) -> None:
        from alibi.normalizers.tax_ids import eu_vat_valid

        assert eu_vat_valid("CY10431313S") is True
        assert eu_vat_valid("10180201N") is True  # bare, Cypriot shape
        assert eu_vat_valid("CY10431312S") is False  # one digit misread
        assert eu_vat_valid("CY1043131S") is False  # one digit dropped

    def test_other_formats(self) -> None:
        from alibi.normalizers.tax_ids import eu_vat_country, eu_vat_valid

        assert eu_vat_valid("DE123456789") is True
        assert eu_vat_valid("DE12345678") is False
        assert eu_vat_valid("7701234567") is None  # no EU prefix
        assert eu_vat_country("EL800799211") == "GR"
        assert eu_vat_valid("EL800799212") is False  # AFM check digit
        assert eu_vat_valid("EL123456789") is False  # shape fits, check digit fails
        assert eu_vat_country("10027397Z") == "CY"  # bare, valid check letter
        assert eu_vat_country("10027397A") is None  # bare, wrong letter


class TestCyRegistrationCandidates:
    def test_misread_digit_gives_the_valid_neighbour(self) -> None:
        from alibi.normalizers.tax_ids import cy_registration_candidates

        assert cy_registration_candidates("16154482N") == ["10154482N"]
        assert cy_registration_candidates("CY 16154482 N") == ["10154482N"]

    def test_valid_number_has_no_candidates(self) -> None:
        from alibi.normalizers.tax_ids import cy_registration_candidates

        assert cy_registration_candidates("10154482N") == []
        assert cy_registration_candidates("CY10431313S") == []

    def test_other_shapes_and_unreachable_numbers(self) -> None:
        from alibi.normalizers.tax_ids import cy_registration_candidates

        assert cy_registration_candidates("DE123456789") == []
        assert cy_registration_candidates("1234567") == []
        assert cy_registration_candidates(None) == []
        assert cy_registration_candidates("22222222A") == []  # no confusable digit

    def test_lost_letter_lists_every_neighbour_with_its_letter(self) -> None:
        from alibi.normalizers.tax_ids import cy_registration_candidates

        found = cy_registration_candidates("16154482")
        assert "10154482N" in found
        assert all(len(c) == 9 for c in found)


class TestFoldMixedScriptTokens:
    def test_greek_word_with_latin_and_cyrillic_lookalikes(self) -> None:
        from alibi.normalizers.scripts import fold_mixed_script_tokens

        assert (
            fold_mixed_script_tokens(
                "4 AKARNANIAS, LIMASSOL, KY\u03a0\u0420\u041e\u03a3"
            )
            == "4 AKARNANIAS, LIMASSOL, \u039a\u03a5\u03a0\u03a1\u039f\u03a3"
        )
        assert fold_mixed_script_tokens("Z\u043e\u0440\u03c0\u03b1\u03c2") == (
            "\u0396\u03bf\u03c1\u03c0\u03b1\u03c2"
        )

    def test_cyrillic_word_with_a_latin_letter(self) -> None:
        from alibi.normalizers.scripts import fold_mixed_script_tokens

        assert fold_mixed_script_tokens(
            "T\u0432\u0435\u0440\u0441\u043a\u0430\u044f 5"
        ) == ("\u0422\u0432\u0435\u0440\u0441\u043a\u0430\u044f 5")

    def test_greek_line_keeps_a_mixed_word_greek(self) -> None:
        from alibi.normalizers.scripts import fold_mixed_script_tokens

        # Greek K, Cyrillic U and R, Latin P, O, Y in a Greek address
        mixed = "\u03a3\u03a0\u03a5\u03a1\u039f\u03a5 \u039a\u0423\u0420POY"
        assert fold_mixed_script_tokens(mixed) == (
            "\u03a3\u03a0\u03a5\u03a1\u039f\u03a5 \u039a\u03a5\u03a1\u03a1\u039f\u03a5"
        )

    def test_single_script_words_never_change(self) -> None:
        from alibi.normalizers.scripts import fold_mixed_script_tokens

        for text in (
            "\u041e\u041e\u041e \u0420\u043e\u0433\u0430",
            "CAF\u00c9",
            "\u042f\u043d\u0434\u0435\u043a\u0441 Go",
            "\u0391\u039b\u03a6\u0391\u039c\u0395\u0393\u0391 ALPHAMEGA",
        ):
            assert fold_mixed_script_tokens(text) == text

    def test_unfoldable_or_ambiguous_words_are_left_alone(self) -> None:
        from alibi.normalizers.scripts import fold_mixed_script_tokens

        # no single script holds every letter
        assert fold_mixed_script_tokens("\u0425\u0430\u0442z\u043d\u03c9n") == (
            "\u0425\u0430\u0442z\u043d\u03c9n"
        )
        # two scripts hold it equally well, nothing around to decide
        assert fold_mixed_script_tokens("A\u03b1") == "A\u03b1"
        assert fold_mixed_script_tokens("") == ""
        assert fold_mixed_script_tokens(None) == ""


class TestAfmCheckDigit:
    def test_afm_check_digit(self) -> None:
        from alibi.normalizers.tax_ids import afm_valid

        assert afm_valid("800799211") is True
        assert afm_valid("800799212") is False  # last digit misread
        assert afm_valid("000000000") is False
        assert afm_valid("80079921") is False  # eight digits
        assert afm_valid(None) is False

    def test_nine_digit_ids_of_other_countries_are_not_checked_as_afm(self) -> None:
        from alibi.normalizers.tax_ids import eu_vat_valid

        assert eu_vat_valid("DE800799212") is True  # German shape, no AFM rule
        assert eu_vat_valid("800799212") is None  # bare: unknown country
