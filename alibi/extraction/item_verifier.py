"""3-layer item verification and correction.

Layer 1 (deterministic): fixes embedded weights, leading quantities,
math mismatches, header/garbage rows — zero LLM cost.

Layer 2 (targeted LLM): sends only flagged items to the LLM for
correction — minimal cost, called only when Layer 1 flags exist.

Layer 3 (cross-validation): checks sum(item totals) vs receipt total,
item count vs declared count, barcode-item cross-validation with auto-correction.

Injection point: _extract_to_yaml() in pipeline.py, between vendor/locale
gap fill and YAML write.
"""

import bisect
import difflib
import json
import itertools
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ItemCorrection:
    """A correction applied to a line item."""

    item_index: int
    field: str
    old_value: Any
    new_value: Any
    reason: str


@dataclass
class ItemFlag:
    """An item flagged for LLM review."""

    item_index: int
    issue: str
    context: str


@dataclass
class ItemVerificationResult:
    """Aggregate result from Layer 1 verification.

    ``flags`` and ``corrections`` index the list ``verify_items`` leaves in
    ``extracted["line_items"]``; ``removed_indices`` are original indices.
    """

    corrections: list[ItemCorrection] = field(default_factory=list)
    flags: list[ItemFlag] = field(default_factory=list)
    removed_indices: list[int] = field(default_factory=list)
    items_verified: int = 0
    items_corrected: int = 0
    items_flagged: int = 0
    items_removed: int = 0


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Pattern 1: "NAME 0.765 3.50" — 3-decimal measured qty + 2-decimal price at end
_EMBEDDED_WEIGHT_P1 = re.compile(r"^(.+?)\s+(\d+[.,]\d{3})\s+(\d+[.,]\d{2})\s*$")

# Pattern 2: "NAME 0.765 # 3.50 each" — already matched by parser after
# Phase 1 fix, but kept as safety net
_EMBEDDED_WEIGHT_P2 = re.compile(
    r"^(.+?)\s+(\d+[.,]\d{3})\s*[#@]\s*(\d+[.,]\d{2})\s*(?:each)?\s*$",
    re.IGNORECASE,
)

# Pattern 3: "0.765 12345 NAME 3.50" — weight + product code prefix
_EMBEDDED_WEIGHT_P3 = re.compile(
    r"^(\d+[.,]\d{3})\s+(\d{3,})\s+(.+?)\s+(\d+[.,]\d{2})\s*$"
)

# Leading quantity: "4 Red Bull 250ml 3.96"
_LEADING_QTY = re.compile(r"^(\d{1,2})\s+(.+)$")

# Deposit/discount/refund — exempt from zero-price flagging
_EXEMPT_NAMES = re.compile(
    r"deposit|pfand|rabatt|discount|refund|coupon|gutschein|εκπτωση|возврат",
    re.IGNORECASE,
)

# Header/garbage patterns
_HEADER_PATTERNS = [
    re.compile(
        r"^(QTY|QUANTITY|DESCRIPTION|PRICE|AMOUNT|UNIT|ITEM|CODE|VAT|TAX)"
        r"(\s+(QTY|QUANTITY|DESCRIPTION|PRICE|AMOUNT|UNIT|ITEM|CODE|VAT|TAX))+\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^VAT\s+\d+[.,]\d{2}\s*%", re.IGNORECASE),
    re.compile(r"^\s*[-=]{3,}\s*$"),
    # Receipt ticket/transaction metadata leaked as item names
    re.compile(r"^TICKET\s*:", re.IGNORECASE),
]

_MATH_TOLERANCE = Decimal("0.02")
# A printed line sum at least this share of qty * price is read as a discount.
_MAX_LINE_DISCOUNT_SHARE = Decimal("0.5")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_decimal(value: Any) -> Decimal | None:
    """Safely convert a value to Decimal; NaN and infinity count as missing.

    LLM JSON and YAML can carry NaN / Infinity; a non-finite Decimal makes
    every comparison and ``quantize`` raise ``InvalidOperation``.
    """
    if value is None:
        return None
    try:
        d = Decimal(str(value).replace(",", "."))
    except InvalidOperation, ValueError:
        return None
    return d if d.is_finite() else None


def _parse_embedded(s: str) -> Decimal | None:
    """Parse a number string from regex match into Decimal."""
    return _to_decimal(s.replace(",", "."))


# ---------------------------------------------------------------------------
# Layer 1 sub-functions
# ---------------------------------------------------------------------------


def _is_header_or_garbage(item: dict[str, Any]) -> bool:
    """Detect column headers, VAT lines, short/all-digit names."""
    name = str(item.get("name") or "").strip()

    # Too short
    if len(name) < 2:
        return True

    # All digits (product codes leaked as items)
    if name.replace(" ", "").isdigit():
        return True

    # Multi-word header combos
    for pat in _HEADER_PATTERNS:
        if pat.match(name):
            return True

    return False


def _fix_embedded_weight(
    item: dict[str, Any], index: int, result: ItemVerificationResult
) -> bool:
    """Fix weight embedded in item name. Returns True if fixed."""
    name = str(item.get("name") or "")
    qty = _to_decimal(item.get("quantity"))
    unit = str(item.get("unit_raw") or item.get("unit") or "").lower()

    # Only fix qty=1 items without a weight/volume unit already set
    if qty is not None and qty != Decimal("1"):
        return False
    if unit in ("kg", "g", "gr", "lb", "lbs", "ml", "l", "lt", "ltr", "cl", "oz"):
        return False

    # Pattern 1: "NAME 0.765 3.50"
    m = _EMBEDDED_WEIGHT_P1.match(name)
    if m:
        weight = _parse_embedded(m.group(2))
        price = _parse_embedded(m.group(3))
        if weight and price and Decimal("0.001") <= weight <= Decimal("50"):
            clean_name = m.group(1).strip()
            old_name = name
            item["name"] = clean_name
            item["quantity"] = str(weight)
            # Don't assume unit — could be kg or L. Leave for
            # atom parser / LLM to resolve from item name context.
            item.pop("unit_raw", None)
            item.pop("unit", None)
            item["unit_price"] = str(price)
            total = (weight * price).quantize(Decimal("0.01"))
            printed = _to_decimal(item.get("total_price"))
            if (
                printed is not None
                and total * _MAX_LINE_DISCOUNT_SHARE
                <= printed
                < total - _MATH_TOLERANCE
            ):
                # "SMETANA 1.000 2.28 1.37": the line's own sum is below
                # qty * price, a discount taken on this line. The printed sum
                # is what was charged and what the receipt total adds up. A
                # sum below half of qty * price is more likely a misread digit
                # than a discount, so qty * price is used as before.
                item["total_price"] = str(printed)
                item["discount_amount"] = str(total - printed)
            else:
                item["total_price"] = str(total)
            result.corrections.append(
                ItemCorrection(
                    index,
                    "name",
                    old_name,
                    clean_name,
                    "embedded weight extracted from name",
                )
            )
            result.items_corrected += 1
            return True

    # Pattern 2: "NAME 0.765 # 3.50 each"
    m = _EMBEDDED_WEIGHT_P2.match(name)
    if m:
        weight = _parse_embedded(m.group(2))
        price = _parse_embedded(m.group(3))
        if weight and price and Decimal("0.001") <= weight <= Decimal("50"):
            clean_name = m.group(1).strip()
            old_name = name
            item["name"] = clean_name
            item["quantity"] = str(weight)
            # Don't assume unit — could be kg or L. Leave for
            # atom parser / LLM to resolve from item name context.
            item.pop("unit_raw", None)
            item.pop("unit", None)
            item["unit_price"] = str(price)
            total = (weight * price).quantize(Decimal("0.01"))
            item["total_price"] = str(total)
            result.corrections.append(
                ItemCorrection(
                    index,
                    "name",
                    old_name,
                    clean_name,
                    "embedded weight (# separator) extracted",
                )
            )
            result.items_corrected += 1
            return True

    # Pattern 3: "0.765 12345 NAME 3.50"
    m = _EMBEDDED_WEIGHT_P3.match(name)
    if m:
        weight = _parse_embedded(m.group(1))
        price = _parse_embedded(m.group(4))
        if weight and price and Decimal("0.001") <= weight <= Decimal("50"):
            clean_name = f"{m.group(2)} {m.group(3)}".strip()
            old_name = name
            item["name"] = clean_name
            item["quantity"] = str(weight)
            # Don't assume unit — could be kg or L. Leave for
            # atom parser / LLM to resolve from item name context.
            item.pop("unit_raw", None)
            item.pop("unit", None)
            item["unit_price"] = str(price)
            total = (weight * price).quantize(Decimal("0.01"))
            item["total_price"] = str(total)
            result.corrections.append(
                ItemCorrection(
                    index,
                    "name",
                    old_name,
                    clean_name,
                    "weight+code prefix extracted from name",
                )
            )
            result.items_corrected += 1
            return True

    return False


def _fix_leading_quantity(
    item: dict[str, Any], index: int, result: ItemVerificationResult
) -> bool:
    """Fix leading integer quantity like '4 Red Bull 250ml'. Returns True if fixed."""
    name = str(item.get("name") or "")
    unit_price = _to_decimal(item.get("unit_price"))
    total_price = _to_decimal(item.get("total_price"))

    if not unit_price or not total_price:
        return False

    m = _LEADING_QTY.match(name)
    if not m:
        return False

    candidate_qty = int(m.group(1))
    if candidate_qty < 2 or candidate_qty > 99:
        return False

    expected = (Decimal(str(candidate_qty)) * unit_price).quantize(Decimal("0.01"))
    if abs(expected - total_price) <= _MATH_TOLERANCE:
        clean_name = m.group(2).strip()
        old_qty = item.get("quantity")
        item["name"] = clean_name
        item["quantity"] = str(candidate_qty)
        result.corrections.append(
            ItemCorrection(
                index,
                "quantity",
                old_qty,
                str(candidate_qty),
                f"leading quantity {candidate_qty} extracted from name",
            )
        )
        result.items_corrected += 1
        return True

    return False


# Units whose package sizes (120 g, 330 ml, 33 cl) are never a count of packs
# (Latin, Greek and Cyrillic spellings).
_SMALL_SIZE_UNITS = frozenset(
    {"g", "gr", "grm", "gram", "grams", "ml", "cl", "γρ", "γρμ", "μλ", "г", "гр", "мл"}
)


# Most such items resolved together (2**10 price combinations), and the lowest
# pack price accepted (a size-divided price such as 0.03 is not a pack price).
_MAX_AMBIGUOUS_SIZES = 10
_MIN_PACK_PRICE = Decimal("0.10")


def _finite(value: Any) -> Decimal | None:
    """Alias of ``_to_decimal`` (which already rejects NaN and infinity)."""
    return _to_decimal(value)


def _size_taken_as_quantity(item: dict[str, Any]) -> Decimal | None:
    """The package size when it was copied into the quantity, else None.

    A whole-number quantity of at least 10 equal to ``unit_quantity`` in grams,
    millilitres or centilitres. A real multi-pack (6 x 120 g) has quantity 6.
    """
    unit = str(item.get("unit_raw") or item.get("unit") or "").strip().lower()
    if unit.rstrip(".") not in _SMALL_SIZE_UNITS:
        return None
    qty = _finite(item.get("quantity"))
    size = _finite(item.get("unit_quantity"))
    if qty is None or size is None or qty != size:
        return None
    if qty < 10 or qty != qty.to_integral_value():
        return None
    return qty


def _row_total(item: dict[str, Any]) -> Decimal:
    """A row's line total for the receipt sum: its total, else quantity x unit
    price, else 0 (a priceless heading or note)."""
    total = _finite(item.get("total_price"))
    if total is not None:
        return total
    unit_price = _finite(item.get("unit_price"))
    if unit_price is None:
        return Decimal("0")
    return (_finite(item.get("quantity")) or Decimal("1")) * unit_price


def _fix_sizes_as_quantity(
    items: list[Any],
    skip: set[int],
    receipt_total: Decimal | None,
    result: ItemVerificationResult,
) -> None:
    """Undo package sizes taken as the quantity ('Nut 120GR' -> quantity 120).

    Each such item gets quantity 1. When its two prices agree they stay. When
    one is the other times the size, either the total was multiplied (3.35 ->
    402.00) or the unit price divided (3.35 -> 0.03, rounded); the item alone
    cannot tell which. All such items on the receipt are resolved together:
    the pack prices are the one combination that makes every item add up to
    the receipt total. Without a receipt total, or when no single combination
    adds up, those items are left alone. With one price only (the other
    missing, or divided down to 0.00) that price is the pack price.
    ``skip`` holds rows verification removes (merged or header/garbage).
    """
    agreed: list[int] = []
    single: dict[int, Decimal] = {}
    ambiguous: dict[int, tuple[Decimal, Decimal]] = {}
    for i, item in enumerate(items):
        if i in skip or not isinstance(item, dict):
            continue
        qty = _size_taken_as_quantity(item)
        if qty is None:
            continue
        unit_price = _finite(item.get("unit_price"))
        total_price = _finite(item.get("total_price"))
        if not unit_price or not total_price:
            only = total_price or unit_price
            if only and only >= _MIN_PACK_PRICE:
                single[i] = only
            continue
        if abs(total_price - unit_price) <= _MATH_TOLERANCE:
            agreed.append(i)
        elif abs(qty * unit_price - total_price) <= (
            qty * Decimal("0.005") + _MATH_TOLERANCE
        ):
            ambiguous[i] = (unit_price, total_price)

    resolved: dict[int, Decimal] = {}
    if ambiguous and receipt_total is not None:
        rest = [
            single[i] if i in single else _row_total(item)
            for i, item in enumerate(items)
            if i not in skip and i not in ambiguous and isinstance(item, dict)
        ]
        if len(ambiguous) <= _MAX_AMBIGUOUS_SIZES:
            rest_sum = sum(rest, Decimal("0"))
            keys = list(ambiguous)
            fits = [
                combo
                for combo in itertools.product(*(ambiguous[k] for k in keys))
                if min(combo) >= _MIN_PACK_PRICE
                and abs(rest_sum + sum(combo) - receipt_total) <= _MATH_TOLERANCE
            ]
            if len(fits) == 1:
                resolved = dict(zip(keys, fits[0]))

    priced = {**single, **resolved}
    for i in sorted([*agreed, *priced]):
        item = items[i]
        if i in priced:
            item["unit_price"] = item["total_price"] = float(priced[i])
        old_qty = item.get("quantity")
        item["quantity"] = 1
        result.corrections.append(
            ItemCorrection(
                i,
                "quantity",
                old_qty,
                1,
                f"package size {item.get('unit_quantity')} "
                f"{item.get('unit_raw') or item.get('unit')} was taken as the quantity",
            )
        )
        result.items_corrected += 1


def _validate_item_math(
    item: dict[str, Any], index: int, result: ItemVerificationResult
) -> None:
    """Check qty * unit_price == total_price, try to fix from name numbers."""
    qty = _to_decimal(item.get("quantity"))
    unit_price = _to_decimal(item.get("unit_price"))
    total_price = _to_decimal(item.get("total_price"))

    if not qty or not unit_price or not total_price:
        return

    expected = (qty * unit_price).quantize(Decimal("0.01"))
    if abs(expected - total_price) <= _MATH_TOLERANCE:
        return  # Math checks out
    discount = _to_decimal(item.get("discount_amount") or item.get("discount"))
    if discount and abs(expected - discount - total_price) <= _MATH_TOLERANCE:
        return  # A line discount accounts for the difference

    # Detect net/gross confusion: unit_price is net, total_price is gross
    # This happens when LLM back-calculates net from total/VAT rate
    if qty == Decimal("1") and unit_price and total_price and unit_price < total_price:
        tax_rate_val = item.get("tax_rate")
        if tax_rate_val is not None:
            try:
                tax_rate = Decimal(str(tax_rate_val))
                if tax_rate > 0:
                    expected_gross = (unit_price * (1 + tax_rate / 100)).quantize(
                        Decimal("0.01")
                    )
                    if abs(expected_gross - total_price) <= Decimal("0.02"):
                        item["unit_price"] = float(total_price)
                        result.corrections.append(
                            ItemCorrection(
                                index,
                                "unit_price",
                                float(unit_price),
                                float(total_price),
                                f"unit_price {unit_price} was net "
                                f"(ex-VAT), corrected to gross {total_price}",
                            )
                        )
                        result.items_corrected += 1
                        return
            except InvalidOperation, ValueError:
                pass

    # Try numbers in the name as candidate quantity
    name = str(item.get("name") or "")
    candidates = re.findall(r"(\d+[.,]\d+)", name)
    for c_str in candidates:
        c = _to_decimal(c_str)
        if c and c > Decimal("0"):
            c_expected = (c * unit_price).quantize(Decimal("0.01"))
            if abs(c_expected - total_price) <= _MATH_TOLERANCE:
                old_qty = item.get("quantity")
                # Clean the number from the name
                cleaned = name.replace(c_str, "", 1).strip()
                cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
                if cleaned:
                    item["name"] = cleaned
                item["quantity"] = str(c)
                # 3-decimal number means measured quantity (kg or L);
                # clear unit so atom parser resolves from name context
                if re.match(r"\d+[.,]\d{3}$", c_str):
                    item.pop("unit_raw", None)
                    item.pop("unit", None)
                result.corrections.append(
                    ItemCorrection(
                        index,
                        "quantity",
                        old_qty,
                        str(c),
                        f"math fix: {c} * {unit_price} = {total_price}",
                    )
                )
                result.items_corrected += 1
                return

    # Unfixable — flag for LLM
    result.flags.append(
        ItemFlag(
            index,
            "math_mismatch",
            f"qty={qty} * unit_price={unit_price} = {expected}, "
            f"expected total_price={total_price}",
        )
    )
    result.items_flagged += 1


def _check_unreasonable_price(
    item: dict[str, Any], index: int, result: ItemVerificationResult
) -> None:
    """Flag unreasonable prices likely from OCR digit merge.

    OCR sometimes merges adjacent numbers (e.g., "5.50 11.00" -> "5011.0").
    Detect and flag items with total_price > 500 as likely OCR artifacts.
    """
    total_price = _to_decimal(item.get("total_price"))
    if total_price is None:
        return

    # Threshold: individual grocery item > 500 is almost certainly OCR error
    if total_price > Decimal("500"):
        name = str(item.get("name") or "")
        result.flags.append(
            ItemFlag(
                index,
                "unreasonable_price",
                f"item '{name}' total_price={total_price} exceeds 500 "
                f"(likely OCR digit merge)",
            )
        )
        result.items_flagged += 1


def _check_zero_price(
    item: dict[str, Any], index: int, result: ItemVerificationResult
) -> None:
    """Flag zero/null unit_price unless deposit/discount/refund."""
    unit_price = _to_decimal(item.get("unit_price"))
    total_price = _to_decimal(item.get("total_price"))
    name = str(item.get("name") or "")

    if unit_price is not None and unit_price != Decimal("0"):
        return
    if total_price is not None and total_price != Decimal("0"):
        return

    # Exempt categories
    if _EXEMPT_NAMES.search(name):
        return

    result.flags.append(
        ItemFlag(index, "zero_price", f"item '{name}' has zero/null price")
    )
    result.items_flagged += 1


def _detect_price_swap(
    items: list[dict[str, Any]], result: ItemVerificationResult
) -> None:
    """Detect and fix price/total swapping between adjacent items.

    When item[i].qty * item[i].unit_price != item[i].total_price,
    check if swapping total_price with item[i+1] fixes both items' math.
    """
    for i in range(len(items) - 1):
        a = items[i]
        b = items[i + 1]

        a_qty = _to_decimal(a.get("quantity"))
        a_up = _to_decimal(a.get("unit_price"))
        a_tp = _to_decimal(a.get("total_price"))
        b_qty = _to_decimal(b.get("quantity"))
        b_up = _to_decimal(b.get("unit_price"))
        b_tp = _to_decimal(b.get("total_price"))

        if not all([a_qty, a_up, a_tp, b_qty, b_up, b_tp]):
            continue

        # Narrowing for mypy (all() guard ensures non-None)
        assert a_qty is not None and a_up is not None and a_tp is not None
        assert b_qty is not None and b_up is not None and b_tp is not None

        a_expected = (a_qty * a_up).quantize(Decimal("0.01"))
        b_expected = (b_qty * b_up).quantize(Decimal("0.01"))
        a_ok = abs(a_expected - a_tp) <= _MATH_TOLERANCE
        b_ok = abs(b_expected - b_tp) <= _MATH_TOLERANCE

        if a_ok and b_ok:
            continue  # Both are fine

        # Try swap: does a's math work with b's total, and vice versa?
        if (
            abs(a_expected - b_tp) <= _MATH_TOLERANCE
            and abs(b_expected - a_tp) <= _MATH_TOLERANCE
        ):
            old_a_tp = str(a_tp)
            old_b_tp = str(b_tp)
            a["total_price"], b["total_price"] = b["total_price"], a["total_price"]
            result.corrections.append(
                ItemCorrection(
                    i,
                    "total_price",
                    old_a_tp,
                    str(b_tp),
                    f"price swap with adjacent item {i + 1}",
                )
            )
            result.corrections.append(
                ItemCorrection(
                    i + 1,
                    "total_price",
                    old_b_tp,
                    str(a_tp),
                    f"price swap with adjacent item {i}",
                )
            )
            result.items_corrected += 2


def _merge_continuation_items(
    items: list[dict[str, Any]], result: ItemVerificationResult
) -> list[int]:
    """Detect and merge continuation line items (no prices) into adjacent items.

    When LLM splits multi-line names (e.g. "EGGS JONIS" + "FARM (1X30)")
    into separate items where one has no prices, merge them.

    Returns indices to remove.
    """
    remove: list[int] = []
    i = 0
    while i < len(items):
        item = items[i]
        name = str(item.get("name") or "").strip()
        has_price = (
            _to_decimal(item.get("unit_price")) is not None
            or _to_decimal(item.get("total_price")) is not None
        )

        if has_price or not name or len(name) > 40:
            i += 1
            continue

        # This item has no prices — candidate for merge
        # Prefer merging into previous item
        if i > 0 and i - 1 not in remove:
            prev = items[i - 1]
            prev_has_price = (
                _to_decimal(prev.get("unit_price")) is not None
                or _to_decimal(prev.get("total_price")) is not None
            )
            if prev_has_price:
                old_name = str(prev.get("name") or "")
                prev["name"] = old_name + " " + name
                result.corrections.append(
                    ItemCorrection(
                        i - 1,
                        "name",
                        old_name,
                        prev["name"],
                        f"merged continuation item {i}: '{name}'",
                    )
                )
                result.items_corrected += 1
                remove.append(i)
                i += 1
                continue

        # Try next item
        if i + 1 < len(items):
            nxt = items[i + 1]
            nxt_has_price = (
                _to_decimal(nxt.get("unit_price")) is not None
                or _to_decimal(nxt.get("total_price")) is not None
            )
            if nxt_has_price:
                old_name = str(nxt.get("name") or "")
                nxt["name"] = name + " " + old_name
                result.corrections.append(
                    ItemCorrection(
                        i + 1,
                        "name",
                        old_name,
                        nxt["name"],
                        f"merged continuation item {i}: '{name}'",
                    )
                )
                result.items_corrected += 1
                remove.append(i)

        i += 1

    return remove


# ---------------------------------------------------------------------------
# Layer 1 entry point
# ---------------------------------------------------------------------------


def _remap_indices(result: ItemVerificationResult, removed: list[int]) -> None:
    """Point flags and corrections at the list left after the removals.

    The checks record original indices; once rows are removed, an original
    index no longer addresses the same row (``verify_items_llm`` indexes the
    shortened list). A flag on a removed row is dropped: that row is gone.
    """
    if not removed:
        return
    gone = set(removed)
    kept = [f for f in result.flags if f.item_index not in gone]
    result.items_flagged -= len(result.flags) - len(kept)
    result.flags = kept
    for f in result.flags:
        f.item_index -= bisect.bisect_left(removed, f.item_index)
    for c in result.corrections:
        if c.item_index not in gone:
            c.item_index -= bisect.bisect_left(removed, c.item_index)


def verify_items(extracted: dict[str, Any]) -> ItemVerificationResult:
    """Layer 1: deterministic item verification and correction.

    Mutates extracted["line_items"] in-place. Returns verification result.
    """
    result = ItemVerificationResult()
    items = extracted.get("line_items")
    if not items or not isinstance(items, list):
        return result

    # Phase 0: Merge continuation items (priceless lines → adjacent items)
    merge_remove = _merge_continuation_items(items, result)

    remove_indices: list[int] = list(merge_remove)

    # Phase 1: package sizes copied into the quantity (LLM merge), resolved
    # across the receipt before the per-item checks.
    garbage = {
        i
        for i, item in enumerate(items)
        if isinstance(item, dict) and _is_header_or_garbage(item)
    }
    _fix_sizes_as_quantity(
        items, set(remove_indices) | garbage, _finite(extracted.get("total")), result
    )

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if i in remove_indices:
            continue  # Skip merged items
        result.items_verified += 1

        # 1. Header/garbage removal
        if _is_header_or_garbage(item):
            remove_indices.append(i)
            result.items_removed += 1
            continue

        # 2. Embedded weight fix
        if _fix_embedded_weight(item, i, result):
            continue  # Already corrected, skip other fixes

        # 3. Leading quantity fix
        if _fix_leading_quantity(item, i, result):
            continue

        # 4. Math validation (may fix or flag)
        _validate_item_math(item, i, result)

        # 5. Unreasonable price check (OCR digit merge detection)
        _check_unreasonable_price(item, i, result)

        # 6. Zero price check
        _check_zero_price(item, i, result)

    # Phase 2: Cross-item price swap detection (after per-item checks)
    _detect_price_swap(items, result)

    # Remove merged/garbage items (reverse order to preserve indices)
    removed_sorted = sorted(set(remove_indices))
    for i in reversed(removed_sorted):
        removed = items.pop(i)
        result.removed_indices.append(i)
        logger.debug("Removed item %d: %s", i, removed.get("name", "?"))
    _remap_indices(result, removed_sorted)

    if result.items_corrected or result.items_removed:
        logger.info(
            "Item verification: %d verified, %d corrected, %d removed, %d flagged",
            result.items_verified,
            result.items_corrected,
            result.items_removed,
            result.items_flagged,
        )

    return result


# ---------------------------------------------------------------------------
# Layer 2: targeted LLM verification
# ---------------------------------------------------------------------------


def verify_items_llm(
    extracted: dict[str, Any],
    flags: list[ItemFlag],
    ocr_text: str,
    config: Any | None = None,
) -> list[ItemCorrection]:
    """Layer 2: send flagged items to LLM for targeted correction.

    Only called when Layer 1 produces flags. Builds a focused prompt
    with just the flagged items + receipt total + relevant OCR snippet.

    Returns list of corrections applied.
    """
    import json

    from alibi.config import get_config
    from alibi.extraction.structurer import structure_ocr_text

    config = config or get_config()
    corrections: list[ItemCorrection] = []

    items = extracted.get("line_items", [])
    if not items or not flags:
        return corrections

    # Build focused context
    flagged_indices = {f.item_index for f in flags}
    flagged_items = []
    for f in flags:
        if 0 <= f.item_index < len(items):
            flagged_items.append(
                {
                    "index": f.item_index,
                    "issue": f.issue,
                    "context": f.context,
                    "item": items[f.item_index],
                }
            )

    if not flagged_items:
        return corrections

    receipt_total = extracted.get("total") or extracted.get("total_amount")
    items_json = json.dumps(flagged_items, indent=2, ensure_ascii=False)

    # Truncate OCR text to relevant portion (body region)
    ocr_snippet = ocr_text[:2000] if len(ocr_text) > 2000 else ocr_text

    prompt = (
        "The following line items from a receipt have issues. "
        "Fix them based on the OCR text.\n\n"
        f"Receipt total: {receipt_total}\n\n"
        f"--- FLAGGED ITEMS ---\n{items_json}\n--- END ---\n\n"
        f"--- OCR TEXT ---\n{ocr_snippet}\n--- END ---\n\n"
        "For each flagged item, return the corrected version.\n"
        'Return ONLY a JSON object: {"corrections": [{"index": N, '
        '"name": "...", "quantity": N, "unit_raw": "...", '
        '"unit_price": N, "total_price": N}]}\n'
        "Use null for fields you cannot determine."
    )

    try:
        result = structure_ocr_text(
            raw_text=ocr_text,
            doc_type="receipt",
            emphasis_prompt=prompt,
            timeout=60.0,
        )

        llm_corrections = result.get("corrections", [])
        for corr in llm_corrections:
            idx = corr.get("index")
            if idx is None or idx < 0 or idx >= len(items):
                continue
            if idx not in flagged_indices:
                continue

            item = items[idx]
            for fld in ("name", "quantity", "unit_raw", "unit_price", "total_price"):
                new_val = corr.get(fld)
                if new_val is not None and str(new_val) != str(item.get(fld)):
                    old_val = item.get(fld)
                    item[fld] = new_val
                    corrections.append(
                        ItemCorrection(idx, fld, old_val, new_val, "LLM correction")
                    )

        if corrections:
            logger.info(
                "Layer 2 LLM verification: %d corrections applied",
                len(corrections),
            )

    except Exception as e:
        logger.warning("Layer 2 LLM verification failed: %s", e)

    return corrections


# JSON schema for the basket-recovery call: a bare item list, constrained so
# the local model cannot emit malformed JSON.
_RECOVERY_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "quantity": {"type": ["number", "null"]},
                    "unit_raw": {"type": ["string", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "total_price": {"type": ["number", "null"]},
                },
                "required": ["name", "total_price"],
            },
        },
    },
    "required": ["items"],
}


def recover_line_items(extracted: dict[str, Any]) -> bool:
    """Re-ask the LLM for the basket after verification emptied it.

    ``verify_items`` can legitimately remove every extracted row (all of them
    were column headers, VAT fragments, or bare numbers — the multi-line item
    layout where a product's name and its "qty amount" sit on separate OCR
    lines produces exactly that). A receipt whose OCR still shows amount lines
    has real items, so silently persisting an itemless basket loses data: ask
    once more with a prompt focused ONLY on line items.

    Mutates ``extracted["line_items"]`` on success. Returns True when at least
    one recovered item survived re-verification.
    """
    if extracted.get("line_items"):
        return False  # basket not empty — nothing to recover

    ocr_text = extracted.get("_ocr_text") or extracted.get("raw_text") or ""
    if not ocr_text or count_amount_lines(ocr_text) < 1:
        return False  # nothing item-like on the document — legitimately empty

    from alibi.extraction.structurer import structure_ocr_text

    receipt_total = extracted.get("total") or extracted.get("amount")
    prompt = (
        "Extract ONLY the purchased line items from this receipt OCR text.\n"
        "A line item is a product/service with a price. A product's name and "
        "its quantity/price often sit on SEPARATE lines — join them into one "
        "item. Never return column headers (Name/Qty/Amount), VAT/tax lines, "
        "totals, payment or loyalty lines as items.\n\n"
        f"Receipt total: {receipt_total}\n\n"
        f"--- OCR TEXT ---\n{ocr_text[:3000]}\n--- END ---\n\n"
        'Return ONLY a JSON object: {"items": [{"name": "...", "quantity": N, '
        '"unit_raw": "...", "unit_price": N, "total_price": N}]}\n'
        "Use null for fields you cannot determine."
    )

    try:
        result = structure_ocr_text(
            raw_text=ocr_text,
            doc_type="receipt",
            emphasis_prompt=prompt,
            timeout=90.0,
            response_format=_RECOVERY_RESPONSE_FORMAT,
        )
    except Exception as e:
        logger.warning("Basket recovery LLM call failed: %s", e)
        return False

    raw_items = result.get("items")
    if not isinstance(raw_items, list):
        return False

    line_items: list[dict[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        total_price = _to_decimal(raw.get("total_price"))
        if not name or total_price is None:
            continue
        line_items.append(
            {
                "name": name,
                "quantity": raw.get("quantity") or 1,
                "unit": "pcs",
                "unit_raw": raw.get("unit_raw") or "",
                "unit_price": raw.get("unit_price"),
                "total_price": float(total_price),
            }
        )

    if not line_items:
        return False

    # Re-verify the recovered basket so garbage cannot re-enter through this
    # path; accept only if something survives.
    candidate: dict[str, Any] = {
        "line_items": line_items,
        "total": extracted.get("total"),
    }
    verify_items(candidate)
    if not candidate["line_items"]:
        return False

    extracted["line_items"] = candidate["line_items"]
    logger.info(
        "Basket recovery: restored %d line item(s) after verification "
        "emptied the basket",
        len(candidate["line_items"]),
    )
    return True


# ---------------------------------------------------------------------------
# Barcode-item cross-validation (product_cache lookup)
# ---------------------------------------------------------------------------


def validate_barcode_items(
    extracted: dict[str, Any],
    db: Any = None,
) -> list[ItemFlag]:
    """Cross-validate barcode→item assignment using product_cache.

    For each item with a barcode, looks up the cached product name
    (from OFF/UPCitemdb) and compares it against the extracted item name.
    Returns flags for mismatches where the product name is significantly
    different from the item name.

    Args:
        extracted: Extraction dict with line_items.
        db: DatabaseManager instance. If None, skips validation.

    Returns:
        List of ItemFlag for barcode-item mismatches.
    """
    flags: list[ItemFlag] = []
    items = extracted.get("line_items")
    if not items or db is None:
        return flags

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        barcode = str(item.get("barcode") or "").strip()
        if not barcode or len(barcode) < 8:
            continue  # Only validate real barcodes (EAN-8+)

        item_name = str(item.get("name") or "").strip()
        if not item_name:
            continue

        # Look up product in cache (no API call — cache only)
        try:
            row = db.fetchone(
                "SELECT data FROM product_cache WHERE barcode = ?",
                (barcode,),
            )
        except Exception:
            continue

        if not row:
            continue

        try:
            product = json.loads(row["data"])
        except json.JSONDecodeError, TypeError:
            continue

        if product.get("_not_found"):
            continue

        product_name = str(product.get("product_name") or "").strip()
        if not product_name:
            continue

        # Fuzzy compare item name vs product name
        ratio = difflib.SequenceMatcher(
            None,
            item_name.lower(),
            product_name.lower(),
        ).ratio()

        if ratio < 0.40:
            # Auto-correct when barcode is a valid EAN (high trust)
            from alibi.extraction.barcode_detector import _is_valid_ean

            if _is_valid_ean(barcode):
                old_name = item_name
                items[i]["name"] = product_name
                flags.append(
                    ItemFlag(
                        i,
                        "barcode_item_corrected",
                        f"barcode {barcode}: corrected '{old_name}' → "
                        f"'{product_name}' (similarity: {ratio:.2f})",
                    )
                )
                logger.info(
                    "Barcode-item auto-corrected: barcode=%s, "
                    "'%s' → '%s' (similarity=%.2f)",
                    barcode,
                    old_name,
                    product_name,
                    ratio,
                )
            else:
                # Non-EAN barcode (product code) — flag only, don't correct
                flags.append(
                    ItemFlag(
                        i,
                        "barcode_item_mismatch",
                        f"barcode {barcode} maps to OFF product "
                        f"'{product_name}' but item name is "
                        f"'{item_name}' (similarity: {ratio:.2f})",
                    )
                )
                logger.info(
                    "Barcode-item mismatch: barcode=%s, item='%s', "
                    "product='%s', similarity=%.2f",
                    barcode,
                    item_name,
                    product_name,
                    ratio,
                )

    return flags


# ---------------------------------------------------------------------------
# Layer 3: cross-validation
# ---------------------------------------------------------------------------


@dataclass
class CrossValidationResult:
    """Result from cross-validation of item totals vs receipt total."""

    warnings: list[str] = field(default_factory=list)
    needs_review: bool = False
    mismatch_pct: Decimal | None = None
    item_count_mismatch: int = 0  # declared - actual (positive = items missing)
    # The document's own items fall short of its printed total (sum more than
    # ``ITEMS_MISMATCH_PCT`` off, or fewer items than the receipt declares with
    # a sum that does not agree). Weaker than ``needs_review``: the ingest
    # persists it as ``_cv_needs_review`` and the fact's status derivation
    # (``alibi.clouds.review``) drops it again when the fact's items reconcile.
    items_incomplete: bool = False


# A printed monetary value: 1.23 / 1,23 / -1.35 / 1.234,56 ending in 2 decimals.
_MONEY_RE = re.compile(r"-?\d[\d.,]*[.,]\d{2}(?!\d)")
# Lines that carry an amount but are NOT product rows (totals/tax/payment/footer).
_SUMMARY_MARKERS = (
    "total",
    "subtotal",
    "sub-total",
    "σύνολο",
    "συνολο",
    "υποσύνολο",
    "υποσυνολο",
    "mwst",
    "vat",
    "φπα",
    "φπa",
    "kdv",
    "tva",
    "iva",
    "gst",
    "hst",
    "ндс",
    "change",
    "cash",
    "card",
    "κάρτα",
    "καρτα",
    "tendered",
    "balance",
    "due",
    "payment",
    "αλλαγη",
    "ρεστα",
    "итого",
    "toplam",
    "ara toplam",
    "metpht",
)


def count_amount_lines(text: str) -> int:
    """Approximate the number of item rows by counting Amount-column lines.

    On a receipt the Amount/Price column has one entry per item (a product's
    Description may wrap across several lines, but its amount sits on one line),
    so the count of money-bearing lines -- minus the totals/tax/payment summary
    -- is a good proxy for the item count. Discount rows are real amount lines
    and are intentionally counted (they are negative line items).
    """
    if not text:
        return 0
    n = 0
    for line in text.splitlines():
        if not _MONEY_RE.search(line):
            continue
        low = line.lower()
        if any(m in low for m in _SUMMARY_MARKERS):
            continue
        n += 1
    return n


# The item sum "agrees" with the printed total within this tolerance (the
# larger of the two): a rounding cent or two, or 1 percent on large totals.
# A document whose items are further than this share of the printed total from
# it is flagged at ingest; a fact keeps that flag only while its items are too.
ITEMS_MISMATCH_PCT = Decimal("10")
SUM_AGREE_ABS = Decimal("0.05")
SUM_AGREE_REL = Decimal("0.01")
# A printed tax larger than this share of the total is not read as a tax the
# items leave out (a misread amount must not excuse items that are missing).
_MAX_EXCLUDED_TAX_SHARE = Decimal("0.3")


def expected_item_sums(extracted: dict[str, Any], total: Decimal) -> list[Decimal]:
    """The sums the items may add up to, given what the document prints.

    The printed total itself; the total less the printed tax (items priced net,
    the tax added below them: CY/GR invoices, US sales tax); the total plus a
    printed bill-level discount (items priced before it); and both.
    """
    targets = [total]
    tax = _to_decimal(extracted.get("tax") or extracted.get("tax_amount"))
    discount = _to_decimal(extracted.get("discount"))
    tax = abs(tax) if tax else None
    discount = abs(discount) if discount else None
    if tax is not None and tax > total * _MAX_EXCLUDED_TAX_SHARE:
        tax = None
    if tax is not None:
        targets.append(total - tax)
    if discount is not None:
        targets.append(total + discount)
    if tax is not None and discount is not None:
        targets.append(total - tax + discount)
    return targets


def cross_validate_receipt(extracted: dict[str, Any]) -> CrossValidationResult:
    """Layer 3: check sum(item.total_price) vs receipt total, and the extracted
    item count vs the number of Amount-column lines on the receipt.

    Returns CrossValidationResult with warnings and needs_review flag.
    When the amount mismatch > 50%, or far fewer items were extracted than the
    receipt has amount lines *and* their sum does not match the total (within
    ``SUM_AGREE_ABS`` / ``SUM_AGREE_REL``), sets needs_review=True.
    """
    result = CrossValidationResult()

    items = extracted.get("line_items")
    if not items:
        return result

    receipt_total = _to_decimal(extracted.get("total") or extracted.get("total_amount"))
    if not receipt_total or receipt_total == Decimal("0"):
        return result

    items_sum = Decimal("0")
    for item in items:
        tp = _to_decimal(item.get("total_price"))
        if tp:
            items_sum += tp

    if items_sum == Decimal("0"):
        return result

    pct = abs(items_sum - receipt_total) / receipt_total * 100
    # The items are judged against the closest sum the document's own printed
    # tax and discount allow, so a net-priced invoice or a receipt with a
    # bill-level discount whose figures agree is not a mismatch.
    diff = min(abs(items_sum - t) for t in expected_item_sums(extracted, receipt_total))
    best_pct = diff / receipt_total * 100
    result.mismatch_pct = best_pct
    sum_agrees = diff <= max(SUM_AGREE_ABS, receipt_total * SUM_AGREE_REL)
    if best_pct > ITEMS_MISMATCH_PCT:
        result.items_incomplete = True

    if pct > Decimal("50"):
        result.needs_review = True
        result.warnings.append(
            f"Item sum ({items_sum}) differs from receipt total "
            f"({receipt_total}) by {pct:.1f}% — flagged needs_review"
        )
        logger.warning(
            "Cross-validation CRITICAL: items_sum=%s, receipt_total=%s, "
            "diff=%s%% — fact flagged needs_review",
            items_sum,
            receipt_total,
            pct,
        )
    elif best_pct > Decimal("10"):
        result.warnings.append(
            f"Item sum ({items_sum}) differs from receipt total "
            f"({receipt_total}) by {best_pct:.1f}%"
        )
        logger.warning(
            "Cross-validation mismatch: items_sum=%s, receipt_total=%s, diff=%s%%",
            items_sum,
            receipt_total,
            best_pct,
        )

    # Item count validation: compare extracted count vs declared count
    declared = extracted.get("declared_item_count")
    if declared is not None and isinstance(declared, int) and declared > 0:
        actual_count = len(items)
        if actual_count != declared:
            result.item_count_mismatch = declared - actual_count
            if declared > actual_count and not sum_agrees:
                result.items_incomplete = True
            result.warnings.append(
                f"Extracted {actual_count} items but receipt declares "
                f"{declared} items"
            )
            logger.info(
                "Item count mismatch: extracted=%d, declared=%d",
                actual_count,
                declared,
            )
            # Investigate missing items when declared > actual
            if declared > actual_count:
                missed = investigate_missing_items(extracted, declared)
                if missed:
                    result.warnings.append(f"Possible missed items from OCR: {missed}")

    # Amount-line coverage: how many item rows does the OCR have vs how many we
    # extracted? Works even when the receipt does not print an item count.
    ocr_text = extracted.get("raw_text") or extracted.get("ocr_text") or ""
    amount_lines = count_amount_lines(ocr_text)
    n_items = len(items)
    if amount_lines >= 4 and n_items < amount_lines * Decimal("0.6"):
        result.warnings.append(
            f"Extracted {n_items} items but the receipt has ~{amount_lines} "
            f"amount lines — likely missing items"
        )
        logger.info(
            "Amount-line coverage low: extracted=%d amount_lines=%d",
            n_items,
            amount_lines,
        )
        # A line count is weaker evidence than the sum: the OCR's money lines
        # include VAT tables, weights, "qty x price" rows and RU/KZ fiscal
        # fields, so a receipt whose items add up to its printed total is not
        # missing items however many amount-like lines it has.
        if n_items < amount_lines * Decimal("0.4") and not sum_agrees:
            result.needs_review = True

    return result


# ---------------------------------------------------------------------------
# Item count mismatch investigation
# ---------------------------------------------------------------------------

_PRICE_LINE_RE = re.compile(r"\d+[.,]\d{2}")
_TOTAL_KEYWORDS = re.compile(
    r"\b(?:total|subtotal|tax|vat|change|cash|card|balance|"
    r"σύνολο|φπα|gesamt|mwst|итого|ндс)\b",
    re.IGNORECASE,
)


def investigate_missing_items(
    extracted: dict[str, Any],
    declared_count: int,
) -> list[str]:
    """Scan OCR text for potential missed items when count mismatch detected.

    Returns list of OCR lines that look like items but weren't extracted.
    """
    ocr_text = extracted.get("_ocr_text", "")
    if not ocr_text:
        return []

    items = extracted.get("line_items") or []
    actual_count = len(items)
    max_missed = declared_count - actual_count
    if max_missed <= 0:
        return []

    # Build set of extracted item names (lowered) for matching
    extracted_names = {
        (item.get("name") or "").strip().lower() for item in items if item.get("name")
    }

    candidates: list[str] = []
    for line in ocr_text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) < 4:
            continue
        # Must contain a price-like pattern
        if not _PRICE_LINE_RE.search(stripped):
            continue
        # Skip total/tax/footer lines
        if _TOTAL_KEYWORDS.search(stripped):
            continue
        # Check if this line matches any extracted item
        low = stripped.lower()
        matched = any(
            difflib.SequenceMatcher(None, low, name).ratio() > 0.6
            for name in extracted_names
            if name
        )
        if not matched:
            candidates.append(stripped)
        if len(candidates) >= max_missed:
            break

    return candidates
