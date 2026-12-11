"""Tests for the 3-layer item verifier."""

import json
import os
import tempfile
import pytest
from decimal import Decimal

from alibi.extraction.item_verifier import (
    CrossValidationResult,
    ItemCorrection,
    ItemFlag,
    ItemVerificationResult,
    _is_header_or_garbage,
    _fix_embedded_weight,
    _fix_leading_quantity,
    _validate_item_math,
    _check_zero_price,
    validate_barcode_items,
    verify_items,
    cross_validate_receipt,
    count_amount_lines,
)

# ---------------------------------------------------------------------------
# TestIsHeaderOrGarbage
# ---------------------------------------------------------------------------


class TestIsHeaderOrGarbage:
    def test_column_header_combo(self):
        item = {"name": "QTY DESCRIPTION PRICE AMOUNT VAT"}
        assert _is_header_or_garbage(item) is True

    def test_vat_line(self):
        item = {"name": "VAT 24.00% on 5.50"}
        assert _is_header_or_garbage(item) is True

    def test_short_name(self):
        item = {"name": "A"}
        assert _is_header_or_garbage(item) is True

    def test_all_digits(self):
        item = {"name": "12345"}
        assert _is_header_or_garbage(item) is True

    def test_separator_line(self):
        item = {"name": "-------------------"}
        assert _is_header_or_garbage(item) is True

    def test_normal_item_passes(self):
        item = {"name": "MILK 1L FULL FAT"}
        assert _is_header_or_garbage(item) is False

    def test_ticket_metadata_detected(self):
        """TICKET: footer lines from receipt printers should be garbage."""
        item = {"name": "TICKET:A11T/ DATE: 12/2/2026 TIME: 13:"}
        assert _is_header_or_garbage(item) is True

    def test_ticket_with_spaces(self):
        item = {"name": "TICKET : B22X"}
        assert _is_header_or_garbage(item) is True


# ---------------------------------------------------------------------------
# TestFixEmbeddedWeight
# ---------------------------------------------------------------------------


class TestFixEmbeddedWeight:
    def test_avocado_pattern(self):
        """Pattern 1: NAME 0.765 3.50"""
        item = {
            "name": "AVOCADO HASS 0.765 3.50",
            "quantity": "1",
            "unit": "pcs",
            "unit_price": "3.50",
            "total_price": "3.50",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)

        assert fixed is True
        assert item["name"] == "AVOCADO HASS"
        assert item["quantity"] == "0.765"
        # Unit not assumed — could be kg or L depending on product
        assert "unit" not in item
        assert item["unit_price"] == "3.50"
        assert item["total_price"] == "2.68"  # 0.765 * 3.50
        assert result.items_corrected == 1

    def test_printed_line_sum_below_qty_price_is_a_discount(self):
        """'SMETANA 1.000 2.28 1.37': the charged 1.37 stays, 0.91 is the discount."""
        item = {
            "name": "SMETANA 15 perc FAT 1.000 2.28",
            "quantity": 1,
            "unit_price": 1.37,
            "total_price": 1.37,
        }
        result = ItemVerificationResult()
        assert _fix_embedded_weight(item, 0, result) is True
        assert item["name"] == "SMETANA 15 perc FAT"
        assert item["unit_price"] == "2.28"
        assert item["total_price"] == "1.37"
        assert item["discount_amount"] == "0.91"

    def test_printed_sum_below_half_is_a_misread_not_a_discount(self):
        """'BANANAS 1.234 1.99' printed 0.46 (lost '2'): recomputed to 2.46."""
        item = {
            "name": "BANANAS 1.234 1.99",
            "quantity": 1,
            "unit_price": 0.46,
            "total_price": 0.46,
        }
        _fix_embedded_weight(item, 0, ItemVerificationResult())
        assert item["total_price"] == "2.46"
        assert "discount_amount" not in item

    def test_printed_line_sum_above_qty_price_is_recomputed(self):
        """A printed sum above qty * price is not a discount: computed as before."""
        item = {
            "name": "AVOCADO HASS 0.765 3.50",
            "quantity": "1",
            "unit_price": "9.99",
            "total_price": "9.99",
        }
        result = ItemVerificationResult()
        _fix_embedded_weight(item, 0, result)
        assert item["total_price"] == "2.68"
        assert "discount_amount" not in item

    def test_discounted_line_passes_math_check(self):
        item = {
            "name": "SMETANA 15 perc FAT",
            "quantity": "1.000",
            "unit_price": "2.28",
            "total_price": "1.37",
            "discount_amount": "0.91",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)
        assert result.flags == []

    def test_hash_separator_pattern(self):
        """Pattern 2: NAME 1.535 # 13.99 each"""
        item = {
            "name": "BEEF MINCE 1.535 # 13.99 each",
            "quantity": "1",
            "unit": "pcs",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)

        assert fixed is True
        assert item["name"] == "BEEF MINCE"
        assert item["quantity"] == "1.535"
        assert "unit" not in item  # Unit not assumed
        assert item["unit_price"] == "13.99"

    def test_weight_code_prefix_pattern(self):
        """Pattern 3: 0.765 12345 NAME 3.50"""
        item = {
            "name": "0.765 20001 APPLES ROYAL 3.50",
            "quantity": "1",
            "unit": "pcs",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)

        assert fixed is True
        assert item["name"] == "20001 APPLES ROYAL"
        assert item["quantity"] == "0.765"
        assert "unit" not in item  # Unit not assumed

    def test_already_has_weight_unit_skips(self):
        """Items already in kg should not be modified."""
        item = {
            "name": "BANANAS 1.200 2.99",
            "quantity": "1.200",
            "unit_raw": "kg",
            "unit": "kg",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)
        assert fixed is False

    def test_already_has_volume_unit_skips(self):
        """Items already in ml/l should not be modified."""
        item = {
            "name": "JUICE 0.750 3.99",
            "quantity": "0.750",
            "unit_raw": "l",
            "unit": "l",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)
        assert fixed is False

    def test_qty_not_one_skips(self):
        """Only fix qty=1 items."""
        item = {
            "name": "ORANGES 0.500 4.00",
            "quantity": "3",
            "unit": "pcs",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)
        assert fixed is False

    def test_unreasonable_weight_skips(self):
        """Weight > 50 should not match."""
        item = {
            "name": "ITEM 99.999 1.00",
            "quantity": "1",
            "unit": "pcs",
        }
        result = ItemVerificationResult()
        fixed = _fix_embedded_weight(item, 0, result)
        assert fixed is False


# ---------------------------------------------------------------------------
# TestFixLeadingQuantity
# ---------------------------------------------------------------------------


class TestFixLeadingQuantity:
    def test_red_bull_pattern(self):
        """'4 Red Bull 250ml' where 4 * 0.99 = 3.96"""
        item = {
            "name": "4 Red Bull 250ml",
            "quantity": "1",
            "unit_price": "0.99",
            "total_price": "3.96",
        }
        result = ItemVerificationResult()
        fixed = _fix_leading_quantity(item, 0, result)

        assert fixed is True
        assert item["name"] == "Red Bull 250ml"
        assert item["quantity"] == "4"
        assert result.items_corrected == 1

    def test_non_matching_skips(self):
        """Leading number doesn't match math."""
        item = {
            "name": "4 Red Bull 250ml",
            "quantity": "1",
            "unit_price": "1.50",
            "total_price": "3.96",
        }
        result = ItemVerificationResult()
        fixed = _fix_leading_quantity(item, 0, result)
        assert fixed is False

    def test_no_leading_number(self):
        item = {
            "name": "Red Bull 250ml",
            "quantity": "1",
            "unit_price": "0.99",
            "total_price": "0.99",
        }
        result = ItemVerificationResult()
        fixed = _fix_leading_quantity(item, 0, result)
        assert fixed is False


class TestFixSizesAsQuantity:
    """A package size copied into the quantity ('Choco Bar 120GR' -> qty 120)."""

    @staticmethod
    def _item(qty, unit_price, total_price, unit_raw="gr", size=None, name="Choco"):
        return {
            "name": name,
            "quantity": qty,
            "unit_raw": unit_raw,
            "unit_quantity": qty if size is None else size,
            "unit_price": unit_price,
            "total_price": total_price,
        }

    @staticmethod
    def _bag(price=1.0):
        return {"name": "Bag", "quantity": 1, "unit_price": price, "total_price": price}

    @pytest.mark.parametrize(
        "unit_price, total_price",
        [(2.40, 288.0), (2.40, 2.40), (0.02, 2.40)],
        ids=["total_multiplied", "prices_right", "unit_price_rounded"],
    )
    def test_size_taken_as_quantity(self, unit_price, total_price):
        data = {
            "total": 3.40,
            "line_items": [self._item(120, unit_price, total_price), self._bag()],
        }
        result = verify_items(data)
        item = data["line_items"][0]
        assert (item["quantity"], item["unit_quantity"]) == (1, 120)
        assert (item["unit_price"], item["total_price"]) == (2.40, 2.40)
        assert result.items_corrected == 1 and not result.flags

    def test_two_items_resolved_together(self):
        data = {
            "total": 7.35,
            "line_items": [
                self._item(120, 3.35, 402.0),
                self._item(150, 2.0, 300.0, name="Chips"),
                self._bag(2.0),
            ],
        }
        verify_items(data)
        got = [(i["quantity"], i["total_price"]) for i in data["line_items"]]
        assert got == [(1, 3.35), (1, 2.0), (1, 2.0)]

    def test_garbage_row_after_the_item_is_not_counted(self):
        garbage = {"name": "1", "quantity": 1, "unit_price": 0.5, "total_price": 0.5}
        data = {
            "total": 5.35,
            "line_items": [self._item(120, 3.35, 402.0), self._bag(2.0), garbage],
        }
        verify_items(data)
        assert data["line_items"][0]["total_price"] == 3.35

    @pytest.mark.parametrize(
        "total",
        [None, 50.0, float("nan"), "NaN"],
        ids=["no_total", "nothing_adds_up", "nan", "nan_string"],
    )
    def test_ambiguous_prices_left_alone(self, total):
        data = {"total": total, "line_items": [self._item(120, 2.40, 288.0)]}
        verify_items(data)
        assert data["line_items"][0]["quantity"] == 120

    def test_size_divided_price_is_never_the_pack_price(self):
        # An unitemised discount makes 2.00 + 0.05 tie to the total; 0.05 is
        # still not the price of a 120 g pack.
        data = {
            "total": 2.05,
            "line_items": [self._item(120, 0.05, 6.0), self._bag(2.0)],
        }
        verify_items(data)
        assert data["line_items"][0]["quantity"] == 120

    @pytest.mark.parametrize(
        "unit_price, total_price",
        [(0.0, 1.20), (None, 1.20), (1.20, None)],
        ids=["divided_to_zero", "no_unit_price", "no_total"],
    )
    def test_one_price_is_the_pack_price(self, unit_price, total_price):
        data = {
            "total": 1.20,
            "line_items": [self._item(330, unit_price, total_price, "ml")],
        }
        verify_items(data)
        item = data["line_items"][0]
        assert (item["quantity"], item["unit_price"], item["total_price"]) == (
            1,
            1.20,
            1.20,
        )

    @pytest.mark.parametrize("unit_raw", ["γρ", "г", "мл"])
    def test_greek_and_cyrillic_units(self, unit_raw):
        data = {"total": 3.35, "line_items": [self._item(120, 3.35, 402.0, unit_raw)]}
        verify_items(data)
        assert data["line_items"][0]["total_price"] == 3.35

    def test_priceless_rows_do_not_block_resolution(self):
        heading = {"name": "DAIRY AND MILK PRODUCTS SECTION"}
        milk = {"name": "Milk", "quantity": 1, "unit_price": 2.5, "total_price": None}
        data = {
            "total": 5.85,
            "line_items": [heading, self._item(120, 3.35, 402.0), milk],
        }
        verify_items(data)
        (nut,) = [i for i in data["line_items"] if i.get("unit_quantity") == 120]
        assert (nut["quantity"], nut["total_price"]) == (1, 3.35)

    def test_many_items_resolved_together(self):
        data = {
            "total": 3.35 * 6,
            "line_items": [
                self._item(120, 3.35, 402.0, name=f"Nut {n}") for n in range(6)
            ],
        }
        verify_items(data)
        assert [i["quantity"] for i in data["line_items"]] == [1] * 6

    @pytest.mark.parametrize(
        "item",
        [
            {"quantity": 6, "unit_raw": "g", "unit_quantity": 120},  # 6 x 120 g
            {"quantity": 2, "unit_raw": "kg", "unit_quantity": 2},  # 2 x 2 kg
            {"quantity": 5, "unit_raw": "g", "unit_quantity": 5},  # below 10
            {"quantity": 330, "unit_raw": "pcs", "unit_quantity": 330},
            {"quantity": 0.975, "unit_raw": "g", "unit_quantity": 0.975},
        ],
        ids=["multipack", "kg", "small", "pcs", "fraction"],
    )
    def test_left_alone(self, item):
        item.update(name="Choco Bar", unit_price=2.40, total_price=2.40)
        data = {"total": 2.40, "line_items": [item]}
        verify_items(data)
        assert data["line_items"][0]["quantity"] == item["quantity"]

    def test_unrelated_prices_left_alone(self):
        data = {"total": 7.10, "line_items": [self._item(120, 2.40, 7.10)]}
        verify_items(data)
        assert data["line_items"][0]["quantity"] == 120


# ---------------------------------------------------------------------------
# TestValidateItemMath
# ---------------------------------------------------------------------------


class TestValidateItemMath:
    def test_correct_math(self):
        item = {
            "name": "MILK",
            "quantity": "2",
            "unit_price": "1.50",
            "total_price": "3.00",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)
        assert result.items_flagged == 0
        assert result.items_corrected == 0

    def test_weight_in_name_fix(self):
        """0.230 in name, qty=1, unit_price=20.00, total=4.60 -> qty becomes 0.230"""
        item = {
            "name": "CHEESE GOUDA 0.230",
            "quantity": "1",
            "unit_price": "20.00",
            "total_price": "4.60",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)

        assert result.items_corrected == 1
        assert item["quantity"] == "0.230"
        assert "unit" not in item  # Unit not assumed — could be kg or L

    def test_unfixable_flags(self):
        item = {
            "name": "MYSTERY ITEM",
            "quantity": "1",
            "unit_price": "5.00",
            "total_price": "7.50",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)
        assert result.items_flagged == 1
        assert result.flags[0].issue == "math_mismatch"

    def test_tolerance_within_range(self):
        """0.01 difference is within 0.02 tolerance — should pass."""
        item = {
            "name": "TEA",
            "quantity": "1",
            "unit_price": "2.99",
            "total_price": "3.00",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)
        assert result.items_flagged == 0  # 0.01 within 0.02 tolerance

    def test_exact_tolerance_passes(self):
        """Exactly at tolerance boundary (0.02)."""
        item = {
            "name": "TEA",
            "quantity": "1",
            "unit_price": "2.98",
            "total_price": "3.00",
        }
        result = ItemVerificationResult()
        _validate_item_math(item, 0, result)
        assert result.items_flagged == 0  # 0.02 is within tolerance


# ---------------------------------------------------------------------------
# TestCheckUnreasonablePrice
# ---------------------------------------------------------------------------


class TestCheckUnreasonablePrice:
    def test_ocr_digit_merge_flagged(self):
        """Price > 500 flagged as likely OCR digit merge."""
        from alibi.extraction.item_verifier import _check_unreasonable_price

        item = {"name": "MILK 1L", "total_price": "5011.0"}
        result = ItemVerificationResult()
        _check_unreasonable_price(item, 0, result)
        assert result.items_flagged == 1
        assert result.flags[0].issue == "unreasonable_price"

    def test_normal_price_passes(self):
        from alibi.extraction.item_verifier import _check_unreasonable_price

        item = {"name": "MILK 1L", "total_price": "3.50"}
        result = ItemVerificationResult()
        _check_unreasonable_price(item, 0, result)
        assert result.items_flagged == 0

    def test_borderline_500_passes(self):
        from alibi.extraction.item_verifier import _check_unreasonable_price

        item = {"name": "Electronics", "total_price": "499.99"}
        result = ItemVerificationResult()
        _check_unreasonable_price(item, 0, result)
        assert result.items_flagged == 0


# ---------------------------------------------------------------------------
# TestCheckZeroPrice
# ---------------------------------------------------------------------------


class TestCheckZeroPrice:
    def test_flagged(self):
        item = {"name": "BREAD", "unit_price": "0", "total_price": "0"}
        result = ItemVerificationResult()
        _check_zero_price(item, 0, result)
        assert result.items_flagged == 1

    def test_deposit_exempt(self):
        item = {"name": "Pfand 0.25", "unit_price": "0", "total_price": "0"}
        result = ItemVerificationResult()
        _check_zero_price(item, 0, result)
        assert result.items_flagged == 0

    def test_normal_price_passes(self):
        item = {"name": "BREAD", "unit_price": "1.50", "total_price": "1.50"}
        result = ItemVerificationResult()
        _check_zero_price(item, 0, result)
        assert result.items_flagged == 0


# ---------------------------------------------------------------------------
# TestVerifyItemsIntegration
# ---------------------------------------------------------------------------


class TestVerifyItemsIntegration:
    def test_mixed_issues(self):
        """Multiple items with different issues."""
        extracted = {
            "line_items": [
                {
                    "name": "QTY DESCRIPTION PRICE AMOUNT",
                    "quantity": "1",
                    "unit_price": "0",
                },
                {
                    "name": "AVOCADO 0.765 3.50",
                    "quantity": "1",
                    "unit": "pcs",
                    "unit_price": "3.50",
                    "total_price": "3.50",
                },
                {
                    "name": "MILK",
                    "quantity": "2",
                    "unit_price": "1.50",
                    "total_price": "3.00",
                },
            ]
        }
        result = verify_items(extracted)

        # Header row removed
        assert result.items_removed == 1
        # Avocado weight fixed
        assert result.items_corrected >= 1
        # 2 items remain (header removed)
        assert len(extracted["line_items"]) == 2
        # Milk is clean
        assert extracted["line_items"][1]["name"] == "MILK"

    def test_empty_items(self):
        extracted = {"line_items": []}
        result = verify_items(extracted)
        assert result.items_verified == 0

    def test_no_items_key(self):
        extracted = {"vendor": "TEST SHOP"}
        result = verify_items(extracted)
        assert result.items_verified == 0

    def test_all_clean_receipt(self):
        extracted = {
            "line_items": [
                {
                    "name": "MILK",
                    "quantity": "1",
                    "unit_price": "1.50",
                    "total_price": "1.50",
                },
                {
                    "name": "BREAD",
                    "quantity": "2",
                    "unit_price": "2.00",
                    "total_price": "4.00",
                },
            ]
        }
        result = verify_items(extracted)
        assert result.items_verified == 2
        assert result.items_corrected == 0
        assert result.items_flagged == 0
        assert result.items_removed == 0


# ---------------------------------------------------------------------------
# TestCrossValidateReceipt
# ---------------------------------------------------------------------------


class TestItemsIncomplete:
    """``items_incomplete``: the document's own items fall short of its total."""

    @staticmethod
    def _cv(total, prices, **extra):
        return cross_validate_receipt(
            {
                "total": total,
                "line_items": [{"total_price": p} for p in prices],
                **extra,
            }
        )

    def test_sum_between_10_and_50_percent_off_is_incomplete(self):
        result = self._cv("100.00", ["50.00", "30.00"])
        assert result.items_incomplete
        assert not result.needs_review

    def test_sum_within_10_percent_is_complete(self):
        assert not self._cv("100.00", ["50.00", "45.00"]).items_incomplete

    def test_matching_sum_is_complete(self):
        assert not self._cv("5.50", ["2.50", "3.00"]).items_incomplete

    def test_fewer_items_than_declared_with_a_gap_is_incomplete(self):
        result = self._cv("100.00", ["50.00", "48.00"], declared_item_count=4)
        assert result.item_count_mismatch == 2
        assert result.items_incomplete

    def test_fewer_items_than_declared_but_sum_agrees_is_complete(self):
        result = self._cv("100.00", ["60.00", "40.00"], declared_item_count=3)
        assert result.item_count_mismatch == 1
        assert not result.items_incomplete

    def test_net_priced_items_plus_printed_tax_are_complete(self):
        result = self._cv("119.00", ["60.00", "40.00"], subtotal="100.00", tax="19.00")
        assert not result.items_incomplete

    def test_us_sales_tax_over_10_percent_is_complete(self):
        result = self._cv("230.00", ["120.00", "80.00"], tax="30.00")
        assert not result.items_incomplete

    def test_items_over_total_by_a_printed_discount_are_complete(self):
        result = self._cv("80.00", ["60.00", "40.00"], discount="20.00")
        assert not result.items_incomplete

    def test_tax_and_discount_together_are_complete(self):
        # 100 - 20 discount = 80, + 16 tax = 96
        result = self._cv("96.00", ["60.00", "40.00"], tax="16.00", discount="20.00")
        assert not result.items_incomplete

    def test_tax_that_does_not_explain_the_gap_is_incomplete(self):
        result = self._cv("119.00", ["60.00", "40.00"], tax="5.00")
        assert result.items_incomplete

    def test_implausibly_large_tax_does_not_excuse_missing_items(self):
        # 50 of 100 printed with a "tax" of 50: a misread, not a net invoice
        result = self._cv("100.00", ["30.00", "20.00"], tax="50.00")
        assert result.items_incomplete


class TestCrossValidateReceipt:
    def test_matching_sum(self):
        extracted = {
            "total": "5.50",
            "line_items": [
                {"total_price": "2.50"},
                {"total_price": "3.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert len(result.warnings) == 0
        assert not result.needs_review

    def test_large_mismatch_needs_review(self):
        """Mismatch >50% flags needs_review."""
        extracted = {
            "total": "100.00",
            "line_items": [
                {"total_price": "10.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert len(result.warnings) == 1
        assert "85.0%" in result.warnings[0]
        assert result.needs_review

    def test_moderate_mismatch_warns_only(self):
        """Mismatch 10-50% warns but does not flag needs_review."""
        extracted = {
            "total": "100.00",
            "line_items": [
                {"total_price": "60.00"},
                {"total_price": "20.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert len(result.warnings) == 1
        assert "20.0%" in result.warnings[0]
        assert not result.needs_review

    def test_no_total(self):
        extracted = {
            "line_items": [
                {"total_price": "10.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert len(result.warnings) == 0
        assert not result.needs_review

    def test_discount_negative_reconciles(self):
        """A discount as a negative line item makes the sum match the total."""
        extracted = {
            "total": "18.65",
            "line_items": [
                {"total_price": "10.00"},
                {"total_price": "10.00"},
                {"total_price": "-1.35"},  # discount
            ],
        }
        result = cross_validate_receipt(extracted)
        assert not result.needs_review
        assert not any("differs from receipt total" in w for w in result.warnings)

    def test_under_extraction_flagged_by_amount_lines(self):
        """Far fewer items than receipt amount lines -> needs_review."""
        ocr = (
            "SHOP\nMILK 1.20\nBREAD 0.90\nEGGS 2.30\nCHEESE 4.10\n"
            "BUTTER 1.80\nAPPLES 2.50\nYOGURT 1.10\nWATER 0.80\n"
            "TOTAL 14.70\nCARD 14.70\n"
        )
        extracted = {
            "total": "14.70",
            "raw_text": ocr,
            "line_items": [{"total_price": "1.20"}, {"total_price": "0.90"}],
        }
        result = cross_validate_receipt(extracted)
        assert result.needs_review
        assert any("amount lines" in w for w in result.warnings)

    @staticmethod
    def _noisy_ocr() -> str:
        """Eight money lines (VAT table, weights, qty x price), one real item."""
        return (
            "SHOP\nMILK 1.45\nVAT 19% 0.23\nNET 1.22\nWEIGHT 0.500 kg 2.90\n"
            "2 x 0.72\nRATE 1.10\nCHANGE 0.55\nPAID 2.00\nTOTAL 1.45\n"
        )

    def test_coverage_warning_does_not_flag_when_the_sum_matches(self):
        extracted = {
            "total": "1.45",
            "raw_text": self._noisy_ocr(),
            "line_items": [{"total_price": "1.45"}],
        }
        result = cross_validate_receipt(extracted)
        assert any("amount lines" in w for w in result.warnings)
        assert not result.needs_review

    def test_coverage_flags_when_the_sum_is_a_few_percent_off(self):
        extracted = {
            "total": "1.60",
            "raw_text": self._noisy_ocr(),
            "line_items": [{"total_price": "1.45"}],
        }
        assert cross_validate_receipt(extracted).needs_review

    def test_large_sum_mismatch_flags_whatever_the_coverage(self):
        extracted = {
            "total": "3.60",
            "raw_text": self._noisy_ocr(),
            "line_items": [{"total_price": "1.45"}],
        }
        assert cross_validate_receipt(extracted).needs_review

    def test_sum_within_tolerance_of_a_large_total_passes(self):
        # 3564.2 against 3564.0: inside 1 percent of the printed total.
        ocr = "\n".join(f"LINE {i} {i + 100}.00" for i in range(12)) + "\nTOTAL 3564.0"
        extracted = {
            "total": "3564.0",
            "raw_text": ocr,
            "line_items": [{"total_price": "3564.2"}],
        }
        assert not cross_validate_receipt(extracted).needs_review

    def test_missing_total_or_zero_sum_unchanged(self):
        assert not cross_validate_receipt(
            {"raw_text": self._noisy_ocr(), "line_items": [{"total_price": "1.45"}]}
        ).needs_review
        assert not cross_validate_receipt(
            {
                "total": "1.45",
                "raw_text": self._noisy_ocr(),
                "line_items": [{"total_price": "0"}],
            }
        ).needs_review

    def test_full_extraction_no_coverage_warning(self):
        ocr = "SHOP\nMILK 1.20\nBREAD 0.90\nEGGS 2.30\nTOTAL 4.40\n"
        extracted = {
            "total": "4.40",
            "raw_text": ocr,
            "line_items": [
                {"total_price": "1.20"},
                {"total_price": "0.90"},
                {"total_price": "2.30"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert not any("amount lines" in w for w in result.warnings)


class TestCountAmountLines:
    def test_counts_item_rows_excluding_summary(self):
        ocr = (
            "MITSIDE FLOUR 1.48\n"
            "FRESH MILK 2.96\n"
            "EGGS 12pcs 3.69\n"
            "Discount -0.45\n"
            "SUBTOTAL 7.68\n"
            "VAT 19% 1.23\n"
            "TOTAL 7.68\n"
            "CARD 7.68\n"
        )
        # 3 products + 1 discount row = 4 amount lines; summaries excluded.
        assert count_amount_lines(ocr) == 4

    def test_empty(self):
        assert count_amount_lines("") == 0
        assert count_amount_lines("no prices here") == 0


class TestPriceSwapDetection:
    """Tests for price/total swap detection between adjacent items."""

    def test_swap_detected_and_fixed(self):
        extracted = {
            "line_items": [
                {
                    "name": "Milk 1L",
                    "quantity": "2",
                    "unit_price": "1.50",
                    "total_price": "4.00",
                },
                {
                    "name": "Bread",
                    "quantity": "1",
                    "unit_price": "4.00",
                    "total_price": "3.00",
                },
            ]
        }
        result = verify_items(extracted)
        assert result.items_corrected >= 2
        items = extracted["line_items"]
        # After swap: Milk should be 3.00, Bread should be 4.00
        assert str(items[0]["total_price"]) == "3.00"
        assert str(items[1]["total_price"]) == "4.00"

    def test_no_swap_when_math_correct(self):
        extracted = {
            "line_items": [
                {
                    "name": "Milk",
                    "quantity": "2",
                    "unit_price": "1.50",
                    "total_price": "3.00",
                },
                {
                    "name": "Bread",
                    "quantity": "1",
                    "unit_price": "2.00",
                    "total_price": "2.00",
                },
            ]
        }
        result = verify_items(extracted)
        assert result.items_corrected == 0


class TestContinuationMerge:
    """Tests for multi-line item name merge detection."""

    def test_merge_into_previous(self):
        extracted = {
            "line_items": [
                {
                    "name": "EGGS JONIS",
                    "quantity": "1",
                    "unit_price": "3.50",
                    "total_price": "3.50",
                },
                {
                    "name": "FARM (1X30)",
                    "quantity": None,
                    "unit_price": None,
                    "total_price": None,
                },
            ]
        }
        result = verify_items(extracted)
        items = extracted["line_items"]
        assert len(items) == 1
        assert "EGGS JONIS" in items[0]["name"]
        assert "FARM" in items[0]["name"]

    def test_no_merge_with_prices(self):
        extracted = {
            "line_items": [
                {
                    "name": "Milk",
                    "quantity": "1",
                    "unit_price": "1.50",
                    "total_price": "1.50",
                },
                {
                    "name": "Bread",
                    "quantity": "1",
                    "unit_price": "2.00",
                    "total_price": "2.00",
                },
            ]
        }
        result = verify_items(extracted)
        assert len(extracted["line_items"]) == 2

    def test_merge_into_next(self):
        """Priceless item at start merges into next item."""
        extracted = {
            "line_items": [
                {
                    "name": "ORGANIC",
                    "quantity": None,
                    "unit_price": None,
                    "total_price": None,
                },
                {
                    "name": "BANANAS",
                    "quantity": "1",
                    "unit_price": "2.50",
                    "total_price": "2.50",
                },
            ]
        }
        result = verify_items(extracted)
        items = extracted["line_items"]
        assert len(items) == 1
        assert "ORGANIC" in items[0]["name"]
        assert "BANANAS" in items[0]["name"]


# ---------------------------------------------------------------------------
# TestItemCountValidation
# ---------------------------------------------------------------------------


class TestItemCountValidation:
    """Tests for declared item count validation in cross_validate_receipt."""

    def test_matching_item_count(self):
        """No warning when extracted count matches declared count."""
        extracted = {
            "total": "10.00",
            "declared_item_count": 2,
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert not any("declares" in w for w in result.warnings)

    def test_mismatched_item_count(self):
        """Warning when extracted count differs from declared."""
        extracted = {
            "total": "10.00",
            "declared_item_count": 5,
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        mismatch_warnings = [w for w in result.warnings if "declares" in w]
        assert len(mismatch_warnings) == 1
        assert "2 items" in mismatch_warnings[0]
        assert "5 items" in mismatch_warnings[0]

    def test_no_declared_count(self):
        """No item count warning when receipt has no declared count."""
        extracted = {
            "total": "10.00",
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert not any("declares" in w for w in result.warnings)

    def test_item_count_mismatch_positive(self):
        """item_count_mismatch is positive when items are missing."""
        extracted = {
            "total": "15.00",
            "declared_item_count": 5,
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert result.item_count_mismatch == 2

    def test_item_count_mismatch_zero_when_match(self):
        """item_count_mismatch is 0 when counts match."""
        extracted = {
            "total": "10.00",
            "declared_item_count": 2,
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert result.item_count_mismatch == 0

    def test_item_count_mismatch_negative_when_extra(self):
        """item_count_mismatch is negative when more items than declared."""
        extracted = {
            "total": "15.00",
            "declared_item_count": 2,
            "line_items": [
                {"total_price": "5.00"},
                {"total_price": "5.00"},
                {"total_price": "5.00"},
            ],
        }
        result = cross_validate_receipt(extracted)
        assert result.item_count_mismatch == -1


class TestInvestigateMissingItems:
    """Tests for OCR-based missing item investigation."""

    def test_finds_unmatched_price_lines(self):
        from alibi.extraction.item_verifier import investigate_missing_items

        extracted = {
            "_ocr_text": (
                "ALPHAMEGA MILK 1L    1.50\n"
                "BARILLA SPAGHETTI    2.00\n"
                "FETA CHEESE DODONI   3.50\n"
                "TOTAL                7.00"
            ),
            "line_items": [
                {"name": "ALPHAMEGA MILK 1L"},
                {"name": "BARILLA SPAGHETTI"},
            ],
        }
        missed = investigate_missing_items(extracted, declared_count=3)
        assert len(missed) == 1
        assert "FETA CHEESE" in missed[0]

    def test_skips_total_lines(self):
        from alibi.extraction.item_verifier import investigate_missing_items

        extracted = {
            "_ocr_text": "MILK 1L    1.50\nSUBTOTAL   1.50\nTOTAL      1.50",
            "line_items": [
                {"name": "MILK 1L"},
            ],
        }
        missed = investigate_missing_items(extracted, declared_count=2)
        # Total/subtotal lines should not be returned as missed items
        assert not any("TOTAL" in m.upper() for m in missed)

    def test_empty_ocr_returns_empty(self):
        from alibi.extraction.item_verifier import investigate_missing_items

        extracted = {
            "line_items": [{"name": "MILK"}],
        }
        missed = investigate_missing_items(extracted, declared_count=3)
        assert missed == []

    def test_no_missing_returns_empty(self):
        from alibi.extraction.item_verifier import investigate_missing_items

        extracted = {
            "_ocr_text": "MILK 1.50\nBREAD 2.00",
            "line_items": [
                {"name": "MILK"},
                {"name": "BREAD"},
            ],
        }
        missed = investigate_missing_items(extracted, declared_count=2)
        assert missed == []


# ---------------------------------------------------------------------------
# TestBarcodeItemValidation
# ---------------------------------------------------------------------------


class TestBarcodeItemValidation:
    """Tests for barcode-to-item cross-validation using product_cache."""

    @pytest.fixture
    def db(self):
        """Create a temp DB with full schema."""
        from alibi.config import Config, reset_config
        from alibi.db.connection import DatabaseManager

        reset_config()
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        config = Config(db_path=db_path)
        manager = DatabaseManager(config)
        if not manager.is_initialized():
            manager.initialize()
        yield manager
        manager.close()
        os.unlink(db_path)

    def test_matching_barcode_no_flag(self, db):
        """No flag when OFF product name matches item name."""
        db.execute(
            "INSERT INTO product_cache (barcode, data, source) VALUES (?, ?, ?)",
            (
                "5201054025642",
                json.dumps({"product_name": "Alphamega Full Fat Milk 1L"}),
                "openfoodfacts",
            ),
        )
        extracted = {
            "line_items": [
                {
                    "name": "ALPHAMEGA MILK 1L FULL FAT",
                    "barcode": "5201054025642",
                },
            ],
        }
        flags = validate_barcode_items(extracted, db)
        assert len(flags) == 0

    def test_valid_ean_mismatch_auto_corrects(self, db):
        """Valid EAN with low similarity auto-corrects item name."""
        db.execute(
            "INSERT INTO product_cache (barcode, data, source) VALUES (?, ?, ?)",
            (
                "5201054025642",
                json.dumps({"product_name": "Coca-Cola Zero 330ml"}),
                "openfoodfacts",
            ),
        )
        extracted = {
            "line_items": [
                {
                    "name": "ORGANIC BANANAS",
                    "barcode": "5201054025642",
                },
            ],
        }
        flags = validate_barcode_items(extracted, db)
        assert len(flags) == 1
        assert flags[0].issue == "barcode_item_corrected"
        assert "Coca-Cola" in flags[0].context
        # Item name was corrected in-place
        assert extracted["line_items"][0]["name"] == "Coca-Cola Zero 330ml"

    def test_invalid_ean_mismatch_flags_only(self, db):
        """Non-EAN barcode with low similarity flags without correction."""
        db.execute(
            "INSERT INTO product_cache (barcode, data, source) VALUES (?, ?, ?)",
            (
                "12345678",
                json.dumps({"product_name": "Coca-Cola Zero 330ml"}),
                "openfoodfacts",
            ),
        )
        extracted = {
            "line_items": [
                {
                    "name": "ORGANIC BANANAS",
                    "barcode": "12345678",
                },
            ],
        }
        flags = validate_barcode_items(extracted, db)
        assert len(flags) == 1
        assert flags[0].issue == "barcode_item_mismatch"
        # Item name NOT corrected
        assert extracted["line_items"][0]["name"] == "ORGANIC BANANAS"

    def test_short_barcode_skipped(self, db):
        """Short barcodes (product codes, not EAN) are skipped."""
        extracted = {
            "line_items": [
                {
                    "name": "MILK",
                    "barcode": "3886",
                },
            ],
        }
        flags = validate_barcode_items(extracted, db)
        assert len(flags) == 0

    def test_not_found_sentinel_skipped(self, db):
        """Negative cache entries (_not_found) are skipped."""
        db.execute(
            "INSERT INTO product_cache (barcode, data, source) VALUES (?, ?, ?)",
            (
                "5201054025642",
                json.dumps({"_not_found": True}),
                "openfoodfacts",
            ),
        )
        extracted = {
            "line_items": [
                {
                    "name": "SOME ITEM",
                    "barcode": "5201054025642",
                },
            ],
        }
        flags = validate_barcode_items(extracted, db)
        assert len(flags) == 0

    def test_no_db_returns_empty(self):
        """No flags when db is None."""
        extracted = {
            "line_items": [
                {"name": "MILK", "barcode": "5201054025642"},
            ],
        }
        flags = validate_barcode_items(extracted, db=None)
        assert len(flags) == 0


class TestRecoverLineItems:
    """Basket recovery after verification emptied line_items."""

    _OCR = (
        "КОФЕМАНИЯ\n"
        "Наименование\nКол-во\nСумма\n"
        "C/C ферма Иемен Аль Хайма\n250мл\n1 550,00\n"
        "ИТОГО К ОПЛАТЕ:\n550,00\n"
    )

    def _extracted(self, **kw):
        base = {"line_items": [], "total": 550.0, "_ocr_text": self._OCR}
        base.update(kw)
        return base

    def test_recovers_items_from_llm(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import recover_line_items

        monkeypatch.setattr(
            structurer,
            "structure_ocr_text",
            lambda *a, **kw: {
                "items": [
                    {
                        "name": "C/C ферма Иемен Аль Хайма 250мл",
                        "quantity": 1,
                        "unit_price": 550.0,
                        "total_price": 550.0,
                    }
                ]
            },
        )
        extracted = self._extracted()
        assert recover_line_items(extracted) is True
        assert len(extracted["line_items"]) == 1
        assert extracted["line_items"][0]["name"].startswith("C/C ферма")

    def test_no_amount_lines_skips_llm(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import recover_line_items

        def _boom(*a, **kw):
            raise AssertionError("LLM must not be called")

        monkeypatch.setattr(structurer, "structure_ocr_text", _boom)
        extracted = self._extracted(_ocr_text="КОФЕМАНИЯ\nСпасибо!")
        assert recover_line_items(extracted) is False

    def test_nonempty_basket_untouched(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import recover_line_items

        def _boom(*a, **kw):
            raise AssertionError("LLM must not be called")

        monkeypatch.setattr(structurer, "structure_ocr_text", _boom)
        extracted = self._extracted(
            line_items=[{"name": "Espresso", "total_price": 3.0}]
        )
        assert recover_line_items(extracted) is False

    def test_recovered_garbage_is_reverified_and_rejected(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import recover_line_items

        monkeypatch.setattr(
            structurer,
            "structure_ocr_text",
            lambda *a, **kw: {
                "items": [{"name": "1", "quantity": 1, "total_price": 550.0}]
            },
        )
        extracted = self._extracted()
        assert recover_line_items(extracted) is False
        assert extracted["line_items"] == []

    def test_llm_failure_returns_false(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import recover_line_items

        def _fail(*a, **kw):
            raise RuntimeError("ollama down")

        monkeypatch.setattr(structurer, "structure_ocr_text", _fail)
        extracted = self._extracted()
        assert recover_line_items(extracted) is False


# ---------------------------------------------------------------------------
# NaN input and flag indices after removals
# ---------------------------------------------------------------------------


class TestNonFiniteAndIndexRemap:
    @pytest.mark.parametrize("bad", [float("nan"), "nan", float("inf"), "-Infinity"])
    @pytest.mark.parametrize("field", ["total_price", "quantity", "unit_price"])
    def test_non_finite_number_does_not_raise(self, field, bad):
        item = {"name": "Milk", "quantity": 1, "unit_price": 2.0, "total_price": 2.0}
        item[field] = bad
        extracted = {"line_items": [item], "total": 2.0}
        result = verify_items(extracted)
        assert len(extracted["line_items"]) == 1
        assert result.removed_indices == []
        assert cross_validate_receipt(extracted) is not None

    def test_flag_index_follows_removed_garbage_row(self):
        extracted = {
            "line_items": [
                {"name": "VAT 22.00 %", "quantity": 1, "total_price": 0.0},
                {"name": "Bread", "quantity": 1, "unit_price": 1.5, "total_price": 1.5},
                {
                    "name": "Cheese",
                    "quantity": 2,
                    "unit_price": 3.0,
                    "total_price": 7.0,
                },
            ]
        }
        result = verify_items(extracted)
        assert result.removed_indices == [0]
        flags = [f for f in result.flags if f.issue == "math_mismatch"]
        assert [f.item_index for f in flags] == [1]
        assert extracted["line_items"][flags[0].item_index]["name"] == "Cheese"

    def test_flag_on_a_removed_row_is_dropped(self):
        extracted = {
            "line_items": [
                {
                    "name": "VAT 22.00 %",
                    "quantity": 2,
                    "unit_price": 3.0,
                    "total_price": 7,
                },
                {"name": "Bread", "quantity": 1, "unit_price": 1.5, "total_price": 1.5},
            ]
        }
        result = verify_items(extracted)
        assert result.removed_indices == [0]
        assert result.flags == []
        assert result.items_flagged == 0

    def test_indices_shift_by_removals_before_them(self):
        garbage = {"name": "VAT 5.00 %", "quantity": 1, "total_price": 0.0}
        bad = {"quantity": 2, "unit_price": 3.0, "total_price": 7.0}
        extracted = {
            "line_items": [
                dict(garbage),
                {"name": "Cheese", **bad},
                dict(garbage),
                {"name": "Butter", **bad},
            ]
        }
        result = verify_items(extracted)
        assert sorted(f.item_index for f in result.flags) == [0, 1]
        assert [i["name"] for i in extracted["line_items"]] == ["Cheese", "Butter"]

    def test_no_removal_keeps_indices(self):
        extracted = {
            "line_items": [
                {"name": "Cheese", "quantity": 2, "unit_price": 3.0, "total_price": 7.0}
            ]
        }
        result = verify_items(extracted)
        assert [f.item_index for f in result.flags] == [0]

    def test_llm_correction_lands_on_the_right_row(self, monkeypatch):
        from alibi.extraction import structurer
        from alibi.extraction.item_verifier import verify_items_llm

        extracted = {
            "line_items": [
                {"name": "VAT 22.00 %", "quantity": 1, "total_price": 0.0},
                {"name": "Bread", "quantity": 1, "unit_price": 1.5, "total_price": 1.5},
                {
                    "name": "Cheese",
                    "quantity": 2,
                    "unit_price": 3.0,
                    "total_price": 7.0,
                },
            ]
        }
        result = verify_items(extracted)
        idx = result.flags[0].item_index
        monkeypatch.setattr(
            structurer,
            "structure_ocr_text",
            lambda *a, **kw: {"corrections": [{"index": idx, "total_price": 6.0}]},
        )
        verify_items_llm(extracted, result.flags, "Cheese 2 x 3.00 6.00")
        assert extracted["line_items"][0]["total_price"] == 1.5
        assert extracted["line_items"][-1]["name"] == "Cheese"
        assert extracted["line_items"][-1]["total_price"] == 6.0
