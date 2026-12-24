"""Fact collapse — convert clouds into confirmed facts.

Rules:
- Single-bundle clouds (standalone receipt) collapse immediately.
- Multi-bundle clouds need corroborating evidence (matching amounts,
  vendor, dates from different documents).
- Split payments: multiple payment atoms summing to invoice total.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import combinations
from typing import Any, Mapping
from uuid import uuid4

from alibi.atoms.parser import is_card_method
from alibi.db.models import (
    AtomType,
    BundleType,
    Cloud,
    CloudStatus,
    Fact,
    FactItem,
    FactStatus,
    FactType,
    TaxType,
    UnitType,
)
from alibi.clouds.dedup import select_item_atoms
from alibi.enrichment.taxonomy import leaf_of
from alibi.extraction.historical import make_vendor_key
from alibi.identities.matching import _strip_country_prefix
from alibi.normalizers.currency import normalize_currency
from alibi.normalizers.vendors import (
    clean_registration,
    is_generic_legal_name,
    is_payment_intermediary,
    normalize_vendor_slug,
    sole_trader_names_match,
)

_MERCHANT_BUNDLE_TYPES = {BundleType.BASKET.value, BundleType.INVOICE.value}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum confidence for a cloud to collapse into a fact
_SINGLE_BUNDLE_THRESHOLD = Decimal("0")  # Always collapses
_MULTI_BUNDLE_THRESHOLD = Decimal("0.5")

# Sum-of-parts tolerance (for split payments)
_SUM_TOLERANCE = Decimal("0.02")  # 2 cents

# Item name cleanup patterns
_TRAILING_EA_PATTERN = re.compile(r"\s+ea$", re.IGNORECASE)
_BARCODE_SUFFIX_PATTERN = re.compile(r"\s*Barcode:\s*(\S+)\s*$", re.IGNORECASE)
# Leading SKU: 3-6 digits + "ea" + whitespace, lookahead for non-digit
_LEADING_SKU_PATTERN = re.compile(r"^\d{3,6}\s+ea\s+(?=\D)", re.IGNORECASE)

# Non-product line patterns — discount/annotation lines that are not real items
_NON_PRODUCT_PATTERNS = [
    re.compile(r"^FROM\s+[\d.,]+\s+TO\s+[\d.,]+", re.IGNORECASE),  # price change
    re.compile(r"\d+%\s*OFF\b", re.IGNORECASE),  # percentage discount
    re.compile(r"^\d+\s+ea\s+[\d.,]+$", re.IGNORECASE),  # qty-price metadata
    re.compile(r"^VAT\d?\s+\d+", re.IGNORECASE),  # VAT summary line
    re.compile(r"^Subtotal$", re.IGNORECASE),  # subtotal line
]
_NON_PRODUCT_KEYWORDS = {"discount", "coupon"}
# Parser-assigned (category, subcategory) of tip, service, fee and deposit lines
# -> taxonomy path.
_ADJUSTMENT_PATHS = {
    ("adjustment", "tip"): "adjustment > tip",
    ("adjustment", "service"): "adjustment > service_charge",
    ("adjustment", "fee"): "adjustment > fee",
}
# Anchored classes of text that is printed on a receipt or card slip but is no
# product: value summaries, payment lines, "Amount" labels. Each pattern must
# match the WHOLE name (a trailing number, mask or currency is allowed), so a
# product that merely starts with the same word ("Net Value Water Bottle",
# "Amount Bar") stays.
_NON_PRODUCT_WHOLE_NAME = [
    re.compile(r"^(Net|Gross|Goods|Sub)\s*Value:?\s*[\d.,]*$", re.IGNORECASE),
    re.compile(r"^Balance(\s+due)?:?\s*[\d.,]*$", re.IGNORECASE),
    re.compile(r"^(Credit|Debit)\s+Cards?\b[\s*xX#\d]*$", re.IGNORECASE),
    re.compile(
        r"^(Visa|Mastercard|Master\s*Card|Amex|Maestro)\b[\s*xX#\d]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^Mobile\s+Card$", re.IGNORECASE),
    # A sales-tax or subtotal row the extraction took for an item (a US
    # receipt adds tax on top of its items): "Tax", "Sales Tax 8.25%", "TAX 1.42".
    re.compile(
        r"^(Sales\s+|State\s+|City\s+|County\s+)?Tax\s*\(?[\d.,]*\s*%?\)?:?\s*[\d.,]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^Sub\s*-?\s*total:?\s*[\d.,]*$", re.IGNORECASE),
    re.compile(r"^(Custom\s+)?Amount:?$", re.IGNORECASE),
    re.compile(r"^Ticket\s+Summary$", re.IGNORECASE),
    re.compile(r"^(Total\s+)?Savings?:?$", re.IGNORECASE),
    re.compile(
        r"^(total|σύνολο|συνολο|итого|всего)\s+(eur|euro|€|usd|cad|rub|руб)\.?$",
        re.IGNORECASE,
    ),
]
# Classes that are annotations when they carry no amount but can stand in for a
# purchase when they do: a weighed item whose name the OCR lost is printed as
# "Qty:0,375 @ 2,30 each" with the line total, and a tax line has its amount.
# Prod holds such priced lines today, so they are skipped only without a price.
_NON_PRODUCT_WHEN_UNPRICED = [
    re.compile(r"^Qty:?\s*[\d.,]+\s*@\s*[\d.,]+(\s*each)?$", re.IGNORECASE),
    re.compile(
        r"^(HST|TVQ|TVO|TPS|TVH|GST|QST|PST)\b[\s:#(]*[\d.,]*\s*\)?\s*%?\s*[\d.,]*$",
        re.IGNORECASE,
    ),
]
# Transaction-type words a card slip prints as its "item": upper case only,
# whole name only ("Purchase" or "Purchase Order Pad" are not matched).
_NON_PRODUCT_SLIP_WORDS = frozenset({"PURCHASE", "SALE"})
# Exact-match totals (Greek + English + Russian OCR variants:
# ИТОГО/ВСЕГО/СУММА/ИТОГ = total/sum)
_TOTAL_LINE_NAMES = {
    "total",
    "σynoao",
    "σynοδο",
    "συνολο",
    "σύνολο",
    "итого",
    "итог",
    "всего",
    "сумма",
}


# ---------------------------------------------------------------------------
# Collapse result
# ---------------------------------------------------------------------------


@dataclass
class CollapseResult:
    """Result of attempting to collapse a cloud into a fact."""

    collapsed: bool = False
    fact: Fact | None = None
    items: list[FactItem] = field(default_factory=list)
    cloud_status: CloudStatus = CloudStatus.FORMING


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def try_collapse(
    cloud: Cloud,
    bundles: list[dict[str, Any]],
    registry_ids: Mapping[str, str | None] | None = None,
    *,
    vendor_corroborated: bool = False,
) -> CollapseResult:
    """Attempt to collapse a cloud into a confirmed fact.

    Args:
        cloud: The cloud to evaluate.
        bundles: List of bundle dicts, each containing:
            - bundle_id: str
            - bundle_type: str (BundleType value)
            - atoms: list of atom data dicts
        registry_ids: ``bundle_id -> vendor registry identity`` (see
            ``formation.cloud_registry_ids``). A cloud whose bundles all name
            one identity, or print one registration, has its vendor
            corroborated whatever names the documents print. Without it only
            names corroborate.
        vendor_corroborated: The caller knows the bundles are one merchant
            although the printed names differ (trade vs legal name, a
            card-terminal label): they share a registry identity. Counts as
            vendor corroboration in a multi-bundle cloud.

    Returns:
        CollapseResult with fact and items if collapsed.
    """
    if not bundles:
        return CollapseResult()

    # Single-bundle cloud: immediate collapse
    if len(bundles) == 1:
        return _collapse_single(cloud, bundles[0])

    # Multi-bundle cloud: check corroborating evidence
    return _collapse_multi(
        cloud, bundles, registry_ids, vendor_corroborated=vendor_corroborated
    )


def infer_fact_type(bundles: list[dict[str, Any]]) -> FactType:
    """Infer fact type from bundle composition.

    Mapping:
    - BASKET or INVOICE bundles → PURCHASE
    - PAYMENT_RECORD alone (no basket/invoice) → PURCHASE (card-only receipt)
    - STATEMENT_LINE alone → PURCHASE (bank transaction)
    - Mixed basket+payment → PURCHASE (corroborated)

    REFUND and SUBSCRIPTION_PAYMENT require explicit signals (negative amounts
    or subscription detection) and are set downstream, not inferred here.
    """
    types = set()
    for b in bundles:
        try:
            types.add(BundleType(b.get("bundle_type", "")))
        except ValueError:
            pass

    # Default: purchase covers baskets, invoices, payment records, statements
    return FactType.PURCHASE


# ---------------------------------------------------------------------------
# Internal collapse logic
# ---------------------------------------------------------------------------


def _collapse_single(cloud: Cloud, bundle: dict[str, Any]) -> CollapseResult:
    """Collapse a single-bundle cloud immediately."""
    atoms = bundle.get("atoms", [])

    vendor = _extract_vendor(atoms)
    total = _extract_total(atoms)
    currency = _extract_currency(atoms)
    country = _extract_country(atoms)
    event_date = _extract_date(atoms)
    event_time = _extract_time(atoms)
    # Two equal card parts of one split bill are two charges.
    payments = (
        _payment_entries(atoms)
        if _split_card_parts(bundle)
        else _extract_payments(atoms)
    )
    # Tag atoms with their (single) bundle so identical item lines on the same
    # receipt — e.g. four "Activia 1.80" lines — are kept as distinct purchases
    # and not collapsed by the cross-bundle de-duplicator.
    bundle_id = bundle.get("bundle_id")
    # A slip's Tip item counts only next to its receipt; alone (the receipt
    # changed or was removed) the slip is the payment, without items.
    item_source = [a for a in atoms if not (a.get("data") or {}).get("tip")]
    items = _extract_items(_tag_bundle(item_source, bundle_id), currency, total)

    registration = _extract_vendor_registration(atoms)
    vendor_key = make_vendor_key(registration, vendor)

    fact = Fact(
        id=str(uuid4()),
        cloud_id=cloud.id,
        fact_type=FactType.PURCHASE,
        vendor=vendor,
        vendor_key=vendor_key,
        total_amount=total,
        currency=currency,
        country=country,
        event_date=event_date,
        event_time=event_time,
        payments=payments,
        status=FactStatus.CONFIRMED,
    )

    return CollapseResult(
        collapsed=True,
        fact=fact,
        items=items,
        cloud_status=CloudStatus.COLLAPSED,
    )


def _one_vendor(vendors: list[str]) -> bool:
    """Whether a set of raw vendor names refers to a single vendor.

    Normalizes to slugs and treats names as the same vendor when slugs are equal
    or one contains the other (>= 4 chars) — e.g. "LIDL" and "LIDL Cyprus".
    Empty input is not corroboration.
    """
    slugs = sorted({s for s in (normalize_vendor_slug(v) for v in vendors) if s})
    if not slugs:
        return False
    base = slugs[0]
    for other in slugs[1:]:
        shorter, longer = (base, other) if len(base) <= len(other) else (other, base)
        if not (len(shorter) >= 4 and shorter in longer):
            return False
    return True


def _vendor_name_variants(bundle: dict[str, Any]) -> list[str]:
    """Trade and legal names printed on a bundle's vendor atoms.

    A payment intermediary (the card acquirer printed on many merchants' slips)
    and a generic legal name ("ООО", "ИП") are left out: they name no merchant.
    """
    names: list[str] = []
    for atom in bundle.get("atoms", []):
        atype = atom.get("atom_type", "")
        if atype == AtomType.VENDOR.value or atype == AtomType.VENDOR:
            data = atom.get("data", {})
            for key in ("name", "legal_name"):
                value = str(data.get(key) or "").strip()
                if (
                    value
                    and not is_payment_intermediary(value)
                    and not is_generic_legal_name(value)
                ):
                    names.append(value)
    return names


def _bundles_share_vendor(bundles: list[dict[str, Any]]) -> bool:
    """Whether every bundle names the first bundle's merchant under some name.

    Looks at trade AND legal names, so a goods receipt headed by a brand and
    a fiscal receipt headed by the legal entity still corroborate each other
    when they print the same legal name, or the same sole trader ("ИП Иванов
    П.С." / "ИП Иванов Пётр Сергеевич").
    """
    if len(bundles) < 2:
        return False
    anchor = _vendor_name_variants(bundles[0])
    if not anchor:
        return False
    for other in bundles[1:]:
        names = _vendor_name_variants(other)
        if not any(_names_same_merchant(a, b) for a in anchor for b in names):
            return False
    return True


def _bundle_registration(bundle: dict[str, Any]) -> str | None:
    """The registration a bundle prints for its merchant, country code aside.

    A payment intermediary's own registration (the acquirer on a card slip) is
    no merchant's, as in ``formation.extract_bundle_summary``.
    """
    for atom in bundle.get("atoms", []):
        atype = atom.get("atom_type", "")
        if atype != AtomType.VENDOR.value and atype != AtomType.VENDOR:
            continue
        data = atom.get("data", {})
        if is_payment_intermediary(str(data.get("name") or "")):
            return None
        reg = clean_registration(data.get("vat_number") or data.get("tax_id"))
        if reg:
            return _strip_country_prefix(reg.upper().replace(" ", ""))
    return None


_CY_TWIN_RE = re.compile(r"1[02](\d{6})[A-Z]")


def _registration_family(reg: str) -> str:
    """A registration number as compared across bundles.

    A Cypriot VAT (10xxxxxxL) and its TIC (12xxxxxxL) twin share their six
    middle digits and are one company's two numbers: both map to the same family.
    """
    m = _CY_TWIN_RE.fullmatch(reg)
    return f"CY{m.group(1)}" if m else reg


def _bundle_registration_families(bundle: dict[str, Any]) -> frozenset[str]:
    """The registrations (VAT and tax id) a bundle prints for its merchant."""
    found: set[str] = set()
    for atom in bundle.get("atoms", []):
        atype = atom.get("atom_type", "")
        if atype != AtomType.VENDOR.value and atype != AtomType.VENDOR:
            continue
        data = atom.get("data", {})
        if is_payment_intermediary(str(data.get("name") or "")):
            continue
        for key in ("vat_number", "tax_id"):
            reg = clean_registration(data.get(key))
            if reg:
                found.add(
                    _registration_family(
                        _strip_country_prefix(reg.upper().replace(" ", ""))
                    )
                )
    return frozenset(found)


def _bundles_print_conflicting_registrations(bundles: list[dict[str, Any]]) -> bool:
    """Two bundles print registrations and none of them is the same company's."""
    families = [f for f in map(_bundle_registration_families, bundles) if f]
    return any(a.isdisjoint(b) for a, b in combinations(families, 2))


def _bundles_share_registration(bundles: list[dict[str, Any]]) -> bool:
    """Every bundle prints a merchant registration and it is the same one."""
    regs = {_bundle_registration(b) for b in bundles}
    return len(regs) == 1 and None not in regs


def _bundles_share_registry_identity(
    bundles: list[dict[str, Any]], registry_ids: Mapping[str, str | None] | None
) -> bool:
    """Every bundle belongs to one vendor identity of the registry (a printed
    registration, or a name the owner linked to that merchant)."""
    if not registry_ids:
        return False
    ids = {registry_ids.get(str(b.get("bundle_id"))) for b in bundles}
    return len(ids) == 1 and None not in ids


def _tip_closes_gap(totals: list[Decimal], atoms: list[dict[str, Any]]) -> bool:
    """True when the smaller total plus the tip item equals the larger one."""
    tips = _tip_items(atoms)
    if not tips or len(set(totals)) != 2:
        return False
    low, high = min(totals), max(totals)
    return abs(low + sum(tips) - high) <= _SUM_TOLERANCE


def _names_same_merchant(a: str, b: str) -> bool:
    """Equal slugs, slug containment (>= 4 chars), or the same sole trader."""
    if sole_trader_names_match(a, b):
        return True
    return _one_vendor([a, b])


# A card slip prints its time when the card is read, a little after the
# receipt: within this many minutes (and an exact amount) it is that receipt's
# slip even when it names only the acquirer.
_SLIP_RECEIPT_MINUTES = 20


def _clock_minutes(value: str | None) -> int | None:
    """Minutes since midnight of an ``HH:MM[:SS]`` string, or None."""
    parts = str(value or "").split(":")
    if len(parts) < 2:
        return None
    try:
        hours, minutes = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return hours * 60 + minutes if 0 <= hours < 24 and 0 <= minutes < 60 else None


def _bundle_stamp(
    bundle: dict[str, Any],
) -> tuple[Decimal | None, date | None, int | None]:
    """A bundle's printed (total, date, clock minutes)."""
    atoms = bundle.get("atoms", [])
    return (
        _extract_total(atoms),
        _extract_date(atoms),
        _clock_minutes(_extract_time(atoms)),
    )


def _duplicate_copies_agree(bundles: list[dict[str, Any]]) -> bool:
    """Two or more bundles of one type that print the same total, date and time.

    A second photo of the same receipt (or slip) reading the same total, date
    and minute is corroboration, not weakness: the cloud holds two independent
    readings of one document. Different types are not counted here (a receipt
    and its slip get the multi-type bonus).
    """
    seen: Counter[tuple[Any, ...]] = Counter()
    for b in bundles:
        total, day, clock = _bundle_stamp(b)
        if total is None or day is None or clock is None:
            continue
        seen[(b.get("bundle_type"), total, day, clock)] += 1
    return any(n >= 2 for n in seen.values())


def _split_card_parts(bundle: dict[str, Any]) -> list[Decimal]:
    """The card parts of a receipt paid partly in cash and partly by card: its
    payment atoms are marked ``split`` and add up to its total."""
    parts: list[tuple[str, Decimal]] = []
    for atom in bundle.get("atoms", []):
        atype = atom.get("atom_type", "")
        if atype != AtomType.PAYMENT.value and atype != AtomType.PAYMENT:
            continue
        data = atom.get("data", {})
        if not data.get("split"):
            continue
        try:
            parts.append((str(data.get("method") or ""), Decimal(str(data["amount"]))))
        except InvalidOperation, ValueError, KeyError:
            return []
    total = _extract_total(bundle.get("atoms", []))
    if total is None or len(parts) < 2:
        return []
    if abs(sum(a for _, a in parts) - total) > _SUM_TOLERANCE:
        return []
    return [a for m, a in parts if is_card_method(m)]


def _tip_items(atoms: list[dict[str, Any]]) -> list[Decimal]:
    """The amounts of the tip items (``v2_store.add_tip_atom``) among atoms."""
    return [
        Decimal(str(a.get("data", {}).get("total_price")))
        for a in atoms
        if a.get("atom_type") in (AtomType.ITEM.value, AtomType.ITEM)
        and a.get("data", {}).get("tip")
        and a.get("data", {}).get("total_price") is not None
    ]


@dataclass
class _SplitTender:
    """A bill paid partly in cash, settled by the card slips of its cloud."""

    total: Decimal  # the bill's total plus the tip a slip added
    payments: list[dict[str, Any]]


def _split_tender(bundles: list[dict[str, Any]]) -> _SplitTender | None:
    """A bill paid partly in cash, and card slips that each pay a card part of
    it, with or without a tip: the totals disagree only because of the cash.

    Photos of one bill can disagree on its payments (one reading loses a row):
    the first photo whose card parts the slips pay decides.
    """
    receipts = [b for b in bundles if b.get("bundle_type") in _MERCHANT_BUNDLE_TYPES]
    slips = [
        b for b in bundles if b.get("bundle_type") == BundleType.PAYMENT_RECORD.value
    ]
    if not receipts or not slips:
        return None
    bill_total = _extract_total(receipts[0].get("atoms", []))
    if bill_total is None:
        return None
    for r in receipts[1:]:
        t = _extract_total(r.get("atoms", []))
        if t is None or abs(t - bill_total) > _SUM_TOLERANCE:
            return None
    tips = [t for s in slips for t in _tip_items(s.get("atoms", []))]
    slip_totals = [_extract_total(s.get("atoms", [])) for s in slips]
    for receipt in receipts:
        parts = _split_card_parts(receipt)
        paid = [_part_paid(t, parts, tips) for t in slip_totals]
        if not parts or any(p is None for p in paid):
            continue
        tipped = [p is not None and p[1] for p in paid]
        return _SplitTender(
            total=bill_total
            + (sum(tips, Decimal("0")) if any(tipped) else Decimal("0")),
            payments=_split_bill_payments(
                receipt, [(s, *p) for s, p in zip(slips, paid) if p is not None]
            ),
        )
    return None


def _part_paid(
    slip_total: Decimal | None, parts: list[Decimal], tips: list[Decimal]
) -> tuple[Decimal, bool] | None:
    """``(card part, with the tip)`` a slip's total pays, or None."""
    if slip_total is None:
        return None
    for extra in (Decimal("0"), *tips):
        for part in parts:
            if abs(slip_total - extra - part) <= _SUM_TOLERANCE:
                return part, extra > 0
    return None


def _split_bill_payments(
    receipt: dict[str, Any], slips: list[tuple[dict[str, Any], Decimal, bool]]
) -> list[dict[str, Any]]:
    """The bill's own parts, each completed by the slip that pays it. A slip
    paying a part plus the tip gives its own amount; a further copy of a slip
    (the same code: the one printed before the tip, a second photo) adds nothing."""
    payments = _payment_entries(receipt.get("atoms", []))
    amounts = [None if _is_cashlike(p) else _payment_amount(p) for p in payments]
    settled: set[int] = set()
    seen: set[Any] = set()
    for slip, part, with_tip in sorted(slips, key=lambda s: not s[2]):
        at = next(
            (i for i, a in enumerate(amounts) if a == part and i not in settled), None
        )
        own = _extract_payments(slip.get("atoms", []))
        code = own[0].get("auth_code") if own else None
        if at is None or (code and code in seen):
            continue
        settled.add(at)
        seen.add(code)
        if not own:  # the slip prints its total only
            own = [{"amount": str(_extract_total(slip.get("atoms", [])))}]
        if with_tip:
            payments[at] = _merge_payment(own[0], payments[at])
        else:
            payments[at] = _merge_payment(payments[at], own[0])
    return payments


def _slip_matches_receipt(bundles: list[dict[str, Any]]) -> bool:
    """A card slip naming only the acquirer, paying exactly a receipt's total
    within ``_SLIP_RECEIPT_MINUTES`` of it on the same day.

    Formation paired the two on amount and time because the slip's name can
    never agree with the receipt's; the pair is then one purchase.
    """
    receipts = [b for b in bundles if b.get("bundle_type") in _MERCHANT_BUNDLE_TYPES]
    slips = [
        b
        for b in bundles
        if b.get("bundle_type") == BundleType.PAYMENT_RECORD.value
        and is_payment_intermediary(_extract_vendor(b.get("atoms", [])) or "")
    ]
    # A second, unrelated merchant in the cloud makes the match a coincidence:
    # the slip would be credited to a receipt it may not belong to, and the
    # whole cloud with it.
    receipt_vendors = [
        v for v in (_extract_vendor(r.get("atoms", [])) for r in receipts) if v
    ]
    if len(receipt_vendors) > 1 and not _one_vendor(receipt_vendors):
        return False
    for slip in slips:
        s_total, s_day, s_clock = _bundle_stamp(slip)
        if s_total is None or s_clock is None:
            continue
        for receipt in receipts:
            r_total, r_day, r_clock = _bundle_stamp(receipt)
            if r_clock is None or s_total not in (
                r_total,
                *_split_card_parts(receipt),
            ):
                continue
            if s_day and r_day and s_day != r_day:
                continue
            if abs(s_clock - r_clock) <= _SLIP_RECEIPT_MINUTES:
                return True
    return False


def _collapse_multi(
    cloud: Cloud,
    bundles: list[dict[str, Any]],
    registry_ids: Mapping[str, str | None] | None = None,
    *,
    vendor_corroborated: bool = False,
) -> CollapseResult:
    """Attempt to collapse a multi-bundle cloud."""
    # Collect all atoms across bundles
    all_atoms: list[dict[str, Any]] = []
    for b in bundles:
        all_atoms.extend(b.get("atoms", []))

    # Check: do we have corroborating evidence?
    # Prefer the real merchant's vendor over a card-acquirer name when a basket/
    # invoice and a payment slip are merged (e.g. "The Nut Cracker House" wins
    # over "JCC PAYMENT SYSTEMS").
    vendor_atoms = _ordered_vendor_atoms(bundles)
    vendor = _extract_vendor(vendor_atoms)
    totals = _extract_all_totals(all_atoms)
    payment_amounts = _extract_payment_amounts(all_atoms)
    # The day most documents print (the merchant's own on a tie), so the fact's
    # date does not depend on the order the bundles come out of the database;
    # the time is the merchant receipt's (see _fact_time).
    event_date = _consensus_date(bundles)
    event_time = _fact_time(bundles, event_date)
    currency = _extract_currency(all_atoms)
    country = _extract_country(all_atoms)
    payments = _extract_payments(all_atoms)

    # Corroboration checks
    confidence = Decimal("0")

    # Same vendor across bundles. Compare normalized slugs, not raw names, so
    # OCR-variant names for one vendor ("LIDL" vs "LIDL Cyprus") on two scans of
    # the same receipt still corroborate — otherwise a merged duplicate-basket
    # cloud would score too low to collapse and lose its fact entirely.
    raw_vendors = [_extract_vendor(b.get("atoms", [])) for b in bundles]
    # Names are not the only evidence: one printed registration, or one
    # registry identity (a card terminal's label the owner linked to the
    # company), makes the documents one vendor under any names. It never
    # replaces the amount: that still scores on its own below.
    split = _split_tender(bundles)
    tip_paid = (
        split.total > max(totals)
        if split
        else bool(totals) and _tip_closes_gap(totals, all_atoms)
    )
    # A tip slip may pay another registration's unpaid bill (the join stays),
    # but two different registrations never corroborate the vendor.
    conflicting = _bundles_print_conflicting_registrations(bundles)
    vendor_ok = (
        _one_vendor([v for v in raw_vendors if v])
        or _bundles_share_vendor(bundles)
        or _bundles_share_registration(bundles)
        or _bundles_share_registry_identity(bundles, registry_ids)
        or vendor_corroborated
        or (tip_paid and not conflicting)  # formation paired them through the tip
        or (not conflicting and _slip_matches_receipt(bundles))
    )
    if vendor_ok:
        confidence += Decimal("0.3")

    # Amounts match or sum correctly
    if totals:
        max_total = max(totals)
        if len(set(totals)) == 1:
            # All bundles agree on total
            confidence += Decimal("0.4")
            # Two photos of one document reading the same total, date and
            # minute are a second reading, not a weaker cloud. Only with the
            # vendor corroborated: two unrelated shops can print one total in
            # one minute.
            if vendor_ok and _duplicate_copies_agree(bundles):
                confidence += Decimal("0.2")
        elif split:
            # The slips paid the card parts of a bill paid partly in cash.
            confidence += Decimal("0.4")
        elif tip_paid:
            # The card slip paid the receipt total plus its tip item.
            confidence += Decimal("0.4")
        elif payment_amounts and _amounts_sum_to(payment_amounts, max_total):
            confidence += Decimal("0.3")

    # Multiple document types = stronger evidence
    bundle_types = {b.get("bundle_type") for b in bundles}
    if len(bundle_types) > 1:
        confidence += Decimal("0.2")

    if confidence < _MULTI_BUNDLE_THRESHOLD:
        return CollapseResult(cloud_status=CloudStatus.FORMING)

    # Collapse
    total = max(totals) if totals else None
    if split:
        total, payments = split.total, split.payments
    elif BundleType.PAYMENT_RECORD.value not in bundle_types:
        # Photos of one bill: its own parts, two equal ones included.
        bill = next((b for b in bundles if _split_card_parts(b)), None)
        if bill is not None:
            payments = _payment_entries(bill.get("atoms", []))
    # Duplicate baskets (the same receipt scanned twice, now merged into one
    # cloud by the broadened formation candidate set) must not double the line
    # items: pick item atoms from non-duplicate bundles only.
    item_atoms = select_item_atoms(bundles)
    items = _extract_items(item_atoms, currency, total)
    # Note: select_item_atoms already drops duplicate-photo bundles and stamps
    # each surviving atom with its source "_bundle_id", so _extract_items can
    # keep within-bundle repeats while still collapsing any residual cross-bundle
    # duplicates.
    fact_type = infer_fact_type(bundles)
    # Registration follows the same merchant-first ordering as the vendor name.
    registration = _extract_vendor_registration(vendor_atoms)
    vendor_key = make_vendor_key(registration, vendor)

    fact = Fact(
        id=str(uuid4()),
        cloud_id=cloud.id,
        fact_type=fact_type,
        vendor=vendor,
        vendor_key=vendor_key,
        total_amount=total,
        currency=currency,
        country=country,
        event_date=event_date,
        event_time=event_time,
        payments=payments,
        status=(
            FactStatus.CONFIRMED
            if confidence >= Decimal("0.8") and not _point_of_sale_dates_differ(bundles)
            else FactStatus.PARTIAL
        ),
    )

    return CollapseResult(
        collapsed=True,
        fact=fact,
        items=items,
        cloud_status=CloudStatus.COLLAPSED,
    )


# A receipt and slip printed this far apart (minutes, across midnight) are one
# purchase whatever their dates say; the join window of cloud formation.
_SAME_PURCHASE_MINUTES = 45


def _bundle_datetime(bundle: dict[str, Any]) -> tuple[date, int | None] | None:
    """``(date, minutes since midnight or None)`` of a bundle's datetime atom."""
    for atom in bundle.get("atoms", []):
        atype = atom.get("atom_type", "")
        if atype != AtomType.DATETIME.value and atype != AtomType.DATETIME:
            continue
        value = str(atom.get("data", {}).get("value", "")).strip()
        try:
            day = date.fromisoformat(value[:10])
        except ValueError:
            continue
        parts = value[10:].strip().split(":")
        try:
            minutes = int(parts[0]) * 60 + int(parts[1])
        except ValueError, IndexError:
            minutes = None
        return day, minutes
    return None


def _point_of_sale_dates_differ(bundles: list[dict[str, Any]]) -> bool:
    """A receipt and its card slip (or two scans) print different days, and
    not because the purchase ran past midnight: one of the dates is wrong, so
    the fact stays partial for the owner to look at. (Invoices and bank lines
    are legitimately dated days after the purchase.)"""
    stamps = [
        dt
        for b in bundles
        if b.get("bundle_type")
        in (BundleType.BASKET.value, BundleType.PAYMENT_RECORD.value)
        and (dt := _bundle_datetime(b)) is not None
    ]
    for (day_a, min_a), (day_b, min_b) in combinations(stamps, 2):
        if day_a == day_b:
            continue
        if min_a is None or min_b is None:
            return True
        apart = abs((day_a - day_b).days * 1440 + min_a - min_b)
        if apart > _SAME_PURCHASE_MINUTES:
            return True
    return False


# ---------------------------------------------------------------------------
# Atom extraction helpers
# ---------------------------------------------------------------------------


def _ordered_vendor_atoms(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Concatenate bundle atoms, real-merchant bundles first (see
    ``_ranked_bundles``)."""
    atoms: list[dict[str, Any]] = []
    for b in _ranked_bundles(bundles):
        atoms.extend(b.get("atoms", []))
    return atoms


def _consensus_date(bundles: list[dict[str, Any]]) -> date | None:
    """The day most bundles print; on a tie the merchant bundle's (receipt
    before slip). A receipt photographed twice with one day misread, and its
    slip, give the day two of them agree on."""
    days = [dt[0] for b in _ranked_bundles(bundles) if (dt := _bundle_datetime(b))]
    if not days:
        return None
    counts = Counter(days)
    top = max(counts.values())
    return next(d for d in days if counts[d] == top)


# Whose clock is the purchase's when several documents print a time: the
# merchant's receipt (it prints when the sale is rung up), then an invoice,
# then the card slip, then a bank line (owner, 2026-12-11).
_TIME_SOURCE_RANK = {
    BundleType.BASKET.value: 0,
    BundleType.INVOICE.value: 1,
    BundleType.PAYMENT_RECORD.value: 2,
    BundleType.STATEMENT_LINE.value: 3,
}


def _fact_time(bundles: list[dict[str, Any]], event_date: date | None) -> str | None:
    """The purchase time of a multi-document fact, whatever the bundle order.

    The time printed under ``event_date`` by the highest-ranked document type
    (``_TIME_SOURCE_RANK``). Two documents of one type (two photos of one
    receipt) give the earlier minute, and of one minute the reading with
    seconds. A restaurant bill printed at 18:59 and paid by a slip at 20:36
    is the 18:59 purchase; a receipt at 14:09 and its slip at 14:09:48, 14:09.
    A morning time 12 hours before another document's is a 12-hour clock
    misread and is passed over.
    """
    candidates: list[tuple[int, int, int, str]] = []
    for b in bundles:
        t = _extract_time(b.get("atoms", []), event_date)
        if t is None:
            continue
        clock = _clock_minutes(t)
        candidates.append(
            (
                _TIME_SOURCE_RANK.get(
                    str(getattr(b.get("bundle_type"), "value", b.get("bundle_type"))),
                    len(_TIME_SOURCE_RANK),
                ),
                clock if clock is not None else 24 * 60,
                -len(t),
                t,
            )
        )
    # A reading that is no clock ("25:99") never gives the time.
    candidates.sort(key=lambda c: (c[1] >= 24 * 60, c))
    for rank, clock, _len, t in candidates:
        others = [c[1] for c in candidates if c[0] != rank]
        if clock < 12 * 60 and _twelve_hours_off(clock, others):
            continue  # "2:09:17" on a receipt whose slip prints 14:09:18
        return t
    return min(candidates)[3] if candidates else None


def _twelve_hours_off(clock: int, others: list[int]) -> bool:
    """A morning clock that a document of another kind prints 12 hours later
    (within the slip window), and none prints near it: a 12-hour clock read
    without its PM. Two photos of the one receipt agree on the misread, so
    only the other kinds of document count."""
    near = any(abs(c - clock) <= _SLIP_RECEIPT_MINUTES for c in others)
    later = any(abs(c - clock - 12 * 60) <= _SLIP_RECEIPT_MINUTES for c in others)
    return later and not near


def _ranked_bundles(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bundles with the real merchant's first.

    Ranks bundles so _extract_vendor / _extract_vendor_registration pick the
    real merchant's identity rather than a card acquirer's: a non-intermediary
    vendor on a basket/invoice ranks first, then any non-intermediary vendor,
    then anything with a vendor, then the rest.
    """

    def rank(b: dict[str, Any]) -> int:
        v = _extract_vendor(b.get("atoms", []))
        if not v:
            return 3
        intermediary = is_payment_intermediary(v)
        if not intermediary and b.get("bundle_type") in _MERCHANT_BUNDLE_TYPES:
            return 0
        if not intermediary:
            return 1
        return 2

    return sorted(bundles, key=rank)


def _extract_vendor(atoms: list[dict[str, Any]]) -> str | None:
    """Extract vendor name from atom list."""
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.VENDOR.value or atype == AtomType.VENDOR:
            name: str | None = atom.get("data", {}).get("name")
            return name
    return None


def _extract_vendor_registration(atoms: list[dict[str, Any]]) -> str | None:
    """Extract vendor VAT number (primary) or tax_id from atom list."""
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.VENDOR.value or atype == AtomType.VENDOR:
            data = atom.get("data", {})
            reg = clean_registration(data.get("vat_number") or data.get("tax_id"))
            if reg:
                return reg
    return None


def _extract_total(atoms: list[dict[str, Any]]) -> Decimal | None:
    """Extract total amount from atom list."""
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.AMOUNT.value or atype == AtomType.AMOUNT:
            data = atom.get("data", {})
            if data.get("semantic_type") == "total":
                try:
                    return Decimal(str(data["value"]))
                except InvalidOperation, ValueError, KeyError:
                    pass
    return None


def _extract_all_totals(atoms: list[dict[str, Any]]) -> list[Decimal]:
    """Extract all total amounts across atoms."""
    totals = []
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.AMOUNT.value or atype == AtomType.AMOUNT:
            data = atom.get("data", {})
            if data.get("semantic_type") == "total":
                try:
                    totals.append(Decimal(str(data["value"])))
                except InvalidOperation, ValueError, KeyError:
                    pass
    return totals


def _extract_payment_amounts(atoms: list[dict[str, Any]]) -> list[Decimal]:
    """Extract amounts from payment atoms."""
    amounts = []
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.PAYMENT.value or atype == AtomType.PAYMENT:
            data = atom.get("data", {})
            try:
                amounts.append(Decimal(str(data["amount"])))
            except InvalidOperation, ValueError, KeyError:
                pass
    return amounts


def _extract_currency(atoms: list[dict[str, Any]]) -> str:
    """Extract currency from atom list, normalized to an ISO code."""
    for atom in atoms:
        data = atom.get("data", {})
        if "currency" in data:
            return normalize_currency(str(data["currency"]))
    return "EUR"


def _extract_country(atoms: list[dict[str, Any]]) -> str | None:
    """Extract jurisdiction/country (stamped on the vendor atom) if present."""
    for atom in atoms:
        data = atom.get("data", {})
        if data.get("country"):
            return str(data["country"])
    return None


def _extract_time(
    atoms: list[dict[str, Any]], event_date: date | None = None
) -> str | None:
    """Extract the transaction time (HH:MM:SS) from the datetime atom.

    The datetime atom stores "YYYY-MM-DD HH:MM:SS" when a time was printed;
    return the time portion, or None when only a date is present. With
    ``event_date``, a time printed under another date is not the fact's.
    """
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.DATETIME.value or atype == AtomType.DATETIME:
            value = str(atom.get("data", {}).get("value", "")).strip()
            if event_date is not None and value[:10] != event_date.isoformat():
                continue
            if len(value) > 10:
                t = value[10:].strip()
                if t:
                    return t
    return None


def _extract_date(atoms: list[dict[str, Any]]) -> date | None:
    """Extract event date from atom list."""
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.DATETIME.value or atype == AtomType.DATETIME:
            date_str = atom.get("data", {}).get("value", "")
            if date_str and len(date_str) >= 10:
                try:
                    return date.fromisoformat(date_str[:10])
                except ValueError:
                    pass
    return None


def _extract_payments(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Payment details of an atom list, one entry per charge."""
    return _dedupe_payments(_payment_entries(atoms))


def _payment_entries(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The payment details of every payment atom."""
    payments = []
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype == AtomType.PAYMENT.value or atype == AtomType.PAYMENT:
            data = atom.get("data", {})
            payment = {}
            if "method" in data:
                payment["method"] = data["method"]
            if "card_last4" in data:
                payment["card_last4"] = data["card_last4"]
            if "amount" in data:
                payment["amount"] = data["amount"]
            if "auth_code" in data:
                payment["auth_code"] = data["auth_code"]
            if "amount_tendered" in data:
                payment["amount_tendered"] = data["amount_tendered"]
            if "change_due" in data:
                payment["change_due"] = data["change_due"]
            if payment:
                payments.append(payment)
    return payments


def _payment_amount(p: dict[str, Any]) -> Decimal | None:
    """Parse a payment entry's amount to Decimal, or None if unparseable."""
    try:
        return Decimal(str(p["amount"]))
    except KeyError, TypeError, InvalidOperation:
        return None


def _is_cashlike(p: dict[str, Any]) -> bool:
    """True if a payment entry looks like a cash tender (not a card charge)."""
    method = str(p.get("method") or "").lower()
    if any(w in method for w in ("cash", "nakit", "μετρητ")):
        return True
    return "amount_tendered" in p or "change_due" in p


def _same_charge(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two payment entries describe the same real charge.

    Same charge => same amount AND compatible card_last4 (equal or one absent)
    AND not an obvious cash-vs-card pairing. This keeps genuine split payments
    (different amounts, or different cards, or cash+card of equal value) apart
    while folding the receipt+slip duplicate of one charge together.
    """
    aa, ba = _payment_amount(a), _payment_amount(b)
    if aa is None or ba is None or aa != ba:
        return False
    la, lb = a.get("card_last4"), b.get("card_last4")
    if la and lb and la != lb:
        return False
    if _is_cashlike(a) != _is_cashlike(b):
        return False
    return True


def _merge_payment(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Union two same-charge payment entries, filling gaps in base from other."""
    merged = dict(base)
    for key, value in other.items():
        if merged.get(key) in (None, ""):
            merged[key] = value
    return merged


def _dedupe_payments(payments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse duplicate observations of the same charge across bundles.

    When a receipt and its own payment slip collapse into one fact, each
    contributes a payment atom for the SAME charge -- e.g. the receipt's
    {"method": "kredi karti", "amount": "1424.9"} and the slip's
    {"method": "credit card", "card_last4": "7201", "amount": "1424.9"}.
    Left as-is they double the reported "paid" total and trip the reconcile
    "paid != total" flag. We merge same-charge entries (preferring the one that
    carries card_last4) while preserving genuine split/partial payments.
    """
    kept: list[dict[str, Any]] = []
    for payment in payments:
        match = next((i for i, k in enumerate(kept) if _same_charge(k, payment)), None)
        if match is None:
            kept.append(dict(payment))
            continue
        base, other = kept[match], payment
        # Keep the richer card-bearing entry as the base.
        if not base.get("card_last4") and other.get("card_last4"):
            base, other = other, base
        kept[match] = _merge_payment(base, other)
    return kept


def _clean_item_name(name: str, item: FactItem) -> str:
    """Clean OCR artifacts from an item name.

    1. Strip leading SKU/article code (e.g. "10163 ea TILDEN BASMAT")
    2. Strip trailing "Barcode: NNNNN" suffix, move barcode to item if empty
    3. Strip trailing " ea" suffix
    """
    name = _LEADING_SKU_PATTERN.sub("", name)

    barcode_match = _BARCODE_SUFFIX_PATTERN.search(name)
    if barcode_match:
        extracted_barcode = barcode_match.group(1)
        name = name[: barcode_match.start()]
        if not item.barcode:
            item.barcode = extracted_barcode

    name = _TRAILING_EA_PATTERN.sub("", name)
    return name.strip()


def _tag_bundle(atoms: list[dict[str, Any]], bundle_id: Any) -> list[dict[str, Any]]:
    """Return shallow copies of ``atoms`` each tagged with its source bundle id.

    Used so :func:`_deduplicate_items` can tell within-bundle repeats (kept)
    from cross-bundle duplicates (merged).
    """
    return [{**a, "_bundle_id": bundle_id} for a in atoms]


# A tip or service line as a card slip names it, when the parser gave it no
# adjustment category ("TIP", "Tip Amount", "Gratuity").
_ADJUSTMENT_NAME = re.compile(
    r"^(?:tip(?:\s+amount)?|gratuity|service(?:\s+(?:charge|fee))?"
    r"|чаевые|φιλοδώρημα|φιλοδωρημα)\s*:?$",
    re.IGNORECASE,
)


def _is_adjustment_item(item: FactItem) -> bool:
    """A tip, service charge or fee line (not a purchased product)."""
    return item.category_path in _ADJUSTMENT_PATHS.values() or bool(
        _ADJUSTMENT_NAME.match(item.name.strip())
    )


# Upper bound on the filtered lines _restore_base_lines tries to restore.
_MAX_BASE_CANDIDATES = 12


def _restore_base_lines(
    kept: list[bool],
    items: list[FactItem],
    total: Decimal | None,
) -> list[bool]:
    """Keep the base amount line of a slip whose only other line is an adjustment.

    A card slip prints "Amount 70.50", "Tip Amount 7.05", "Total 77.55". The
    "Amount" row is filtered as a label, which leaves the tip as the only item
    and the items stop adding up to the total. When every line left is an
    adjustment, they do not add up to ``total``, and some of the filtered lines
    together with them do, those filtered lines are the purchase: keep them.
    Otherwise the filter stands (a receipt's items plus its slip's "Amount" row
    would count the purchase twice).
    """
    left = [it for it, k in zip(items, kept) if k]
    dropped = [i for i, k in enumerate(kept) if not k]
    if total is None or not left or not dropped:
        return kept
    if not all(_is_adjustment_item(it) for it in left):
        return kept
    left_sum = sum((it.total_price or Decimal("0")) for it in left)
    if abs(left_sum - total) <= _SUM_TOLERANCE:
        return kept
    candidates = [
        i for i in dropped if (items[i].total_price or Decimal("0")) > Decimal("0")
    ]
    # A slip prints its purchase on one line, two at most (PURCHASE and SALE);
    # the search stays bounded on a long document.
    if len(candidates) > _MAX_BASE_CANDIDATES:
        return kept
    for size in range(1, min(2, len(candidates)) + 1):
        for combo in combinations(candidates, size):
            base = sum(items[i].total_price or Decimal("0") for i in combo)
            if abs(left_sum + base - total) <= _SUM_TOLERANCE:
                restored = list(kept)
                for i in combo:
                    restored[i] = True
                return restored
    return kept


def _extract_items(
    atoms: list[dict[str, Any]], currency: str, total: Decimal | None = None
) -> list[FactItem]:
    """Extract and denormalize item atoms into FactItem objects.

    ``total`` is the document total, used to keep a slip's base amount line when
    the filter would leave only an adjustment (see ``_restore_base_lines``).
    """
    items = []
    item_bundles: list[Any] = []
    for atom in atoms:
        atype = atom.get("atom_type", "")
        if atype != AtomType.ITEM.value and atype != AtomType.ITEM:
            continue

        data = atom.get("data", {})
        atom_id = atom.get("id", str(uuid4()))
        name = data.get("name")
        if not name:
            continue
        if data.get("excluded"):
            # Removed by a person (``excluded: true`` on the YAML line). The
            # atom stays so the other lines keep their ``line_index``.
            continue

        item = FactItem(
            id=str(uuid4()),
            fact_id="",  # Set after fact creation
            atom_id=atom_id,
            name=name,
            name_normalized=data.get("name_normalized") or name,
            comparable_name=data.get("comparable_name"),
        )

        # Quantity
        try:
            item.quantity = Decimal(str(data.get("quantity", "1")))
        except InvalidOperation, ValueError:
            pass

        # Unit quantity (weight/volume per unit)
        if "unit_quantity" in data:
            try:
                item.unit_quantity = Decimal(str(data["unit_quantity"]))
            except InvalidOperation, ValueError:
                pass

        # Unit
        unit_str = data.get("unit", "pcs")
        try:
            item.unit = UnitType(unit_str)
        except ValueError:
            item.unit = UnitType.PIECE

        # Prices
        if "unit_price" in data:
            try:
                item.unit_price = Decimal(str(data["unit_price"]))
            except InvalidOperation, ValueError:
                pass
        if "total_price" in data:
            try:
                item.total_price = Decimal(str(data["total_price"]))
            except InvalidOperation, ValueError:
                pass

        # Metadata
        item.brand = data.get("brand")
        item.category = data.get("category")
        item.barcode = data.get("barcode")

        # Comparable price
        if "comparable_unit_price" in data:
            try:
                item.comparable_unit_price = Decimal(str(data["comparable_unit_price"]))
            except InvalidOperation, ValueError:
                pass
        if "comparable_unit" in data:
            try:
                item.comparable_unit = UnitType(data["comparable_unit"])
            except ValueError:
                pass

        # Tax
        if "tax_rate" in data:
            try:
                item.tax_rate = Decimal(str(data["tax_rate"]))
            except InvalidOperation, ValueError:
                pass
        if "tax_type" in data:
            try:
                item.tax_type = TaxType(data["tax_type"])
            except ValueError:
                pass

        # The tip a card slip added to the receipt (v2_store.add_tip_atom).
        if data.get("tip"):
            item.category = "Tip"
            item.category_path = "adjustment > tip"
            item.enrichment_source = "tip"
            item.enrichment_confidence = 1.0
        else:
            # A tip, service charge or fee the parser read off the receipt.
            adjustment = _ADJUSTMENT_PATHS.get(
                (
                    str(data.get("category") or "").lower(),
                    str(data.get("subcategory") or "").lower(),
                )
            )
            if adjustment:
                item.category_path = adjustment
                item.enrichment_source = "parser"
                item.enrichment_confidence = 1.0

        # Fields a person confirmed in the YAML: their values and the stamp
        # that keeps enrichment passes away from the row.
        confirmed = data.get("confirmed")
        if isinstance(confirmed, dict) and confirmed:
            item.confirmed_fields = list(confirmed)
            if "category_path" in confirmed:
                item.category_path = confirmed["category_path"]
                # The flat category is the path's leaf, unless a person
                # confirmed that one too: a machine's older guess never stays.
                if "category" not in confirmed:
                    item.category = leaf_of(confirmed["category_path"]).title()
            if "comparable_name" in confirmed:
                item.comparable_name = confirmed["comparable_name"]
            item.enrichment_source = "user_confirmed"
            item.enrichment_confidence = 1.0

        # Clean OCR artifacts from item name
        original_name = item.name
        cleaned_name = _clean_item_name(item.name, item)
        item.name = cleaned_name
        if item.name_normalized == original_name:
            item.name_normalized = cleaned_name

        items.append(item)
        item_bundles.append(atom.get("_bundle_id"))

    # Filter non-product lines (discounts, annotations, metadata), keeping the
    # parallel bundle-id list in sync.
    keep = _restore_base_lines(
        [not _is_non_product_item(it) for it in items], items, total
    )
    item_bundles = [bid for bid, k in zip(item_bundles, keep) if k]
    items = [it for it, k in zip(items, keep) if k]

    # Collapse duplicate item lines that come from DIFFERENT bundles (the same
    # receipt scanned twice). Repeats WITHIN one bundle are genuine multiple
    # purchases and are preserved.
    items = _deduplicate_items(items, item_bundles)

    return items


def is_non_product_name(name: str | None, total_price: Decimal | None = None) -> bool:
    """True when a line item's name is a discount, total, tax or payment line.

    The one rule for "this is not something that was bought": collapse skips
    such lines, and the cleanup commands delete them by the same test, so a
    deleted line is not restored by a re-collapse. A discount or coupon line is
    non-product only when its price is zero or negative.
    """
    name = (name or "").strip()
    if not name:
        return True
    for pat in _NON_PRODUCT_PATTERNS:
        if pat.search(name):
            return True
    if name in _NON_PRODUCT_SLIP_WORDS:
        return True
    for pat in _NON_PRODUCT_WHOLE_NAME:
        if pat.match(name):
            return True
    if (total_price or Decimal("0")) <= 0:
        for pat in _NON_PRODUCT_WHEN_UNPRICED:
            if pat.match(name):
                return True
    name_lower = name.lower()
    if name_lower in _TOTAL_LINE_NAMES:
        return True
    for kw in _NON_PRODUCT_KEYWORDS:
        if kw in name_lower and (total_price or Decimal("0")) <= 0:
            return True
    return False


def _is_non_product_item(item: FactItem) -> bool:
    """Check if an item name is a discount/annotation, not a real product."""
    if item.enrichment_source == "tip":
        return False  # a card slip's tip is a line of the purchase
    return is_non_product_name(item.name, item.total_price)


def _filter_non_product_items(items: list[FactItem]) -> list[FactItem]:
    """Remove non-product line items (discounts, annotations)."""
    return [i for i in items if not _is_non_product_item(i)]


def _item_metadata_score(item: FactItem) -> int:
    """Count populated metadata fields for dedup tie-breaking."""
    score = 0
    if item.confirmed_fields:
        score += 10  # a confirmed copy outranks any machine metadata
    if item.barcode:
        score += 1
    if item.brand:
        score += 1
    if item.category:
        score += 1
    if item.unit_quantity:
        score += 1
    if item.comparable_unit_price:
        score += 1
    return score


def _deduplicate_items(
    items: list[FactItem],
    bundle_ids: list[Any] | None = None,
) -> list[FactItem]:
    """Collapse cross-bundle duplicate items, preserving within-bundle repeats.

    When two bundles carry the same receipt content (the same receipt scanned
    twice, merged into one cloud), collapse would otherwise emit duplicate
    fact_items. But a single receipt legitimately lists the same product on
    several lines — four "Activia 1.80" lines are four purchases, not one.

    ``bundle_ids`` is a parallel list giving each item's source bundle. For a
    given (name, price, quantity) the true count is the MAXIMUM number of copies
    seen in any single bundle: duplicate-photo bundles replicate the same
    per-bundle multiset (so the max, not the sum, is correct), while repeats
    within one bundle are kept. When ``bundle_ids`` is omitted each item is
    treated as its own bundle, so identical items collapse to one (legacy
    behaviour for callers without bundle context).
    """
    if bundle_ids is None:
        bundle_ids = [object() for _ in items]

    groups: dict[
        tuple[str, Decimal | None, Decimal | None], list[tuple[FactItem, Any]]
    ] = {}
    for item, bid in zip(items, bundle_ids):
        key = (
            (item.name or "").lower().strip(),
            item.total_price,
            item.quantity,
        )
        groups.setdefault(key, []).append((item, bid))

    result = []
    for group in groups.values():
        if len(group) == 1:
            result.append(group[0][0])
            continue
        # True count = the most copies seen in any single bundle.
        per_bundle: Counter[Any] = Counter(bid for _, bid in group)
        true_count = max(per_bundle.values())
        # Keep the richest-metadata copies up to that count.
        ranked = sorted((it for it, _ in group), key=_item_metadata_score, reverse=True)
        result.extend(ranked[:true_count])
    return result


def _amounts_sum_to(amounts: list[Decimal], target: Decimal) -> bool:
    """Check if amounts sum to target within tolerance."""
    if not amounts:
        return False
    total = sum(amounts)
    return abs(total - target) <= _SUM_TOLERANCE
