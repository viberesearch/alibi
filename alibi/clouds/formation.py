"""Cloud formation engine — unified cross-document clustering.

Replaces find_complementary_match() and _explode_statement_transactions()
with a single probabilistic clustering mechanism. Bundles from different
documents are matched into clouds based on vendor, amount, date, and item
overlap.

Temporal matching is asymmetric: receipt↔card_slip is tight (hours),
receipt↔bank_statement allows 1-3 business days, invoice↔payment allows
days to weeks.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from itertools import combinations
from typing import Any, Callable
from uuid import uuid4

from alibi.atoms.parser import is_card_method
from alibi.db.connection import DatabaseManager
from alibi.db.models import (
    AtomType,
    BundleType,
    Cloud,
    CloudBundle,
    CloudMatchType,
    CloudStatus,
)
from alibi.identities.matching import _strip_country_prefix
from alibi.normalizers.currency import normalize_currency
from alibi.normalizers.tax_ids import both_checksum_valid
from alibi.normalizers.vendors import (
    clean_registration,
    has_legal_form,
    is_generic_legal_name,
    is_payment_intermediary,
    normalize_vendor_slug,
    sole_trader_names_match,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum substring length for fuzzy vendor matching
_MIN_VENDOR_SUBSTRING = 4

# Minimum SequenceMatcher ratio for fuzzy vendor_key match (OCR typo tolerance)
_VENDOR_KEY_FUZZY_THRESHOLD = 0.85

# Lower vendor_key ratio accepted as an OCR variant when the trade/legal names
# also match exactly. Looser than the key-alone threshold because the matching
# name is corroborating evidence; still high enough to reject unrelated keys.
_VENDOR_KEY_NAME_CORROBORATED_THRESHOLD = 0.70

# Maximum absolute difference for near-match amounts (OCR rounding tolerance)
_AMOUNT_TOLERANCE = Decimal("0.02")

# normalize_vendor_slug imported from alibi.normalizers.vendors (canonical source)

# Date tolerances per bundle-type pair
_DATE_TOLERANCE: dict[tuple[BundleType, BundleType], int] = {
    # Same-type pairs: only cluster if same day (duplicate scans)
    (BundleType.BASKET, BundleType.BASKET): 0,
    (BundleType.INVOICE, BundleType.INVOICE): 0,
    (BundleType.PAYMENT_RECORD, BundleType.PAYMENT_RECORD): 0,
    (BundleType.STATEMENT_LINE, BundleType.STATEMENT_LINE): 0,
    # Receipt ↔ Payment record (card slip): tight, same day
    (BundleType.BASKET, BundleType.PAYMENT_RECORD): 1,
    (BundleType.PAYMENT_RECORD, BundleType.BASKET): 1,
    # Receipt ↔ Statement line: 1-3 business days for settlement
    (BundleType.BASKET, BundleType.STATEMENT_LINE): 5,
    (BundleType.STATEMENT_LINE, BundleType.BASKET): 5,
    # Invoice ↔ Payment: days to weeks
    (BundleType.INVOICE, BundleType.PAYMENT_RECORD): 60,
    (BundleType.PAYMENT_RECORD, BundleType.INVOICE): 60,
    # Invoice ↔ Statement: days to weeks
    (BundleType.INVOICE, BundleType.STATEMENT_LINE): 60,
    (BundleType.STATEMENT_LINE, BundleType.INVOICE): 60,
    # Payment ↔ Statement: 1-3 business days
    (BundleType.PAYMENT_RECORD, BundleType.STATEMENT_LINE): 5,
    (BundleType.STATEMENT_LINE, BundleType.PAYMENT_RECORD): 5,
}
_DEFAULT_DATE_TOLERANCE = 3  # days

# Time-conflict tolerances (minutes), used only when both bundles carry a time
# on the SAME calendar day. Same-type pairs (two receipts) should merge only
# when they are the same physical document re-scanned -> near-identical time;
# two same-venue purchases minutes apart (e.g. spouses at separate tills) are
# DISTINCT transactions. Cross-type pairs (receipt + its card slip) print a few
# minutes apart for one transaction, so they get a wider window.
_SAME_TYPE_TIME_TOLERANCE_MIN = 2
_CROSS_TYPE_TIME_TOLERANCE_MIN = 20


# Confidence thresholds
_VENDOR_MATCH_CONFIDENCE = Decimal("0.3")
_AMOUNT_MATCH_CONFIDENCE = Decimal("0.4")
_DATE_MATCH_CONFIDENCE = Decimal("0.2")
_ITEM_OVERLAP_CONFIDENCE = Decimal("0.5")
_LOCATION_MATCH_CONFIDENCE = Decimal("0.15")


# ---------------------------------------------------------------------------
# Bundle summary — lightweight representation for matching
# ---------------------------------------------------------------------------


@dataclass
class BundleSummary:
    """Lightweight summary of a bundle for matching purposes."""

    bundle_id: str
    bundle_type: BundleType
    vendor: str | None = None
    vendor_normalized: str | None = None
    vendor_key: str | None = None
    # vendor is a card acquirer / ATM, not the merchant
    vendor_is_intermediary: bool = False
    vendor_legal_name: str | None = None
    vendor_legal_normalized: str | None = None
    amount: Decimal | None = None
    tip: Decimal | None = None  # a tip the card slip prints (0: none for sure)
    has_tip_item: bool = False  # carries a "Tip" item atom (add_tip_atom)
    has_payment: bool = False  # prints how it was paid (a payment atom)
    card_paid: Decimal | None = None  # a non-cash payment amount it prints
    # A line names a card and prints that amount ("VISA : $34.31"), not only a
    # payment method (a footer "We accept VISA" sets one too).
    card_paid_printed: bool = False
    # The card parts of a bill paid partly in cash ("CASH 21.00 / CHARGE1
    # 102.18"): each card slip prints only one of these amounts.
    split_cards: tuple[Decimal, ...] = ()
    event_date: date | None = None
    event_time: str | None = None  # HH:MM:SS, if printed
    currency: str = "EUR"
    item_names: list[str] = field(default_factory=list)
    cloud_id: str | None = None  # Already assigned cloud
    identity_id: str | None = None  # Vendor identity from registry
    # The registry identity an exact member lookup gives (a vendor key, or a
    # name only one identity holds). It only ever upgrades a vendor match: a
    # card-terminal label merged into its company's identity pairs with the
    # company's receipts; two different values veto nothing.
    registry_identity_id: str | None = None
    lat: float | None = None  # Location latitude (from annotation)
    lng: float | None = None  # Location longitude (from annotation)
    # What the payment atom prints about the charge. Evidence for telling two
    # look-alike payments apart; absent on most receipts (see _same_code).
    card_last4: str | None = None
    auth_code: str | None = None
    terminal_id: str | None = None
    merchant_id: str | None = None


@dataclass
class MatchResult:
    """Result of matching a bundle against existing clouds."""

    cloud_id: str | None = None
    match_type: CloudMatchType | None = None
    confidence: Decimal = Decimal("0")
    is_new_cloud: bool = True
    # A card slip matched to its receipt through a tip: the tip and the
    # slip's bundle, which gets a "Tip" item atom (see add_tip_atom).
    tip: Decimal | None = None
    tip_bundle_id: str | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def find_cloud_for_bundle(
    bundle: BundleSummary,
    existing_bundles: list[BundleSummary],
    db: DatabaseManager | None = None,
    cloud_members: Callable[[str], list[BundleSummary]] | None = None,
) -> MatchResult:
    """Find the best matching cloud for a bundle.

    Compares the new bundle against all existing bundles (which are
    already assigned to clouds) and returns the best match. A cloud never
    contains two different registration IDs: a cloud with a member whose tax id
    clearly differs from the bundle's is skipped for the next best one, however
    well the names, amount and date match.

    Args:
        bundle: New bundle to place.
        existing_bundles: All bundles already assigned to clouds.
        db: Optional database manager for learned weight adjustments.
        cloud_members: Loads every member of a cloud. ``existing_bundles`` is
            often pre-filtered by vendor and may miss members that carry
            another tax id; without a loader only those listed are checked.

    Returns:
        MatchResult with cloud_id and confidence, or is_new_cloud=True.
    """
    ambiguous = _ambiguous_sole_traders(bundle, existing_bundles)

    # Best score per cloud, in first-seen order (ties keep the earlier cloud).
    per_cloud: dict[str, MatchResult] = {}
    # Seconds between the two times, for a cloud whose best candidate pairs by
    # the printed instant alone (names differ): see _same_instant_pair.
    instant_gap: dict[str, int] = {}
    for existing in existing_bundles:
        if existing.cloud_id is None:
            continue
        if existing.bundle_id == bundle.bundle_id:
            continue

        confidence, match_type = _score_match(
            bundle, existing, db=db, ambiguous_sole_traders=ambiguous
        )
        current = per_cloud.get(existing.cloud_id)
        if current is None or confidence > current.confidence:
            per_cloud[existing.cloud_id] = MatchResult(
                cloud_id=existing.cloud_id,
                match_type=match_type,
                confidence=confidence,
                is_new_cloud=False,
            )
            instant_gap.pop(existing.cloud_id, None)
            if (
                confidence > 0
                and match_type != CloudMatchType.SUM_OF_PARTS
                and _name_veto(bundle, existing, ambiguous)
            ):  # scored only because _same_instant_pair lifted the name veto
                instant_gap[existing.cloud_id] = _seconds_apart(bundle, existing) or 0

    _drop_ambiguous_instant_pairs(per_cloud, instant_gap)
    _resolve_tips(bundle, existing_bundles, per_cloud, cloud_members)

    ranked = sorted(per_cloud.values(), key=lambda m: m.confidence, reverse=True)
    for candidate in ranked:
        # Threshold: vendor+amount+date needed for confident match
        if candidate.confidence <= Decimal("0.5"):
            break
        cloud_id = candidate.cloud_id or ""
        if _registration_of(bundle) and cloud_members is not None:
            members = cloud_members(cloud_id)
        else:
            members = [e for e in existing_bundles if e.cloud_id == cloud_id]
        if any(
            _registrations_conflict(bundle, m)
            and not (
                candidate.match_type == CloudMatchType.SUM_OF_PARTS
                and _printed_tip_pays(bundle, m)
            )
            for m in members
        ):
            continue
        if any(_time_conflict(bundle, m) for m in members) and any(
            _same_kind(bundle, m) and not _copy_of(bundle, m) for m in members
        ):
            continue  # joined only through the late window: one of each kind
        if any(_other_day_of_same_kind(bundle, m) for m in members):
            continue  # a cloud holds one purchase: not two receipts of two days
        if any(_second_bill_of_a_split(bundle, m) for m in members):
            continue  # a bill paid partly in cash pays with its own slip only
        if bundle.bundle_type in _RECEIPT_TYPES and _closed_by_tip(bundle, members):
            continue
        return candidate

    return MatchResult()  # New cloud


def _resolve_tips(
    bundle: BundleSummary,
    existing_bundles: list[BundleSummary],
    per_cloud: dict[str, MatchResult],
    cloud_members: Callable[[str], list[BundleSummary]] | None,
) -> None:
    """Keep a tip match only when it is the only one and its cloud is free.

    A tip match (``SUM_OF_PARTS``) is dropped when two clouds offer one (two
    receipts the slip could pay), or when the cloud already holds a bundle of
    the new bundle's kind (the receipt already has its slip, or the slip its
    receipt). A bill with two or more card parts takes one slip for each. The
    kept one records the tip for ``add_tip_atom``.
    """
    real = [
        m
        for m in per_cloud.values()
        if m.match_type != CloudMatchType.SUM_OF_PARTS and m.confidence > Decimal("0.5")
    ]
    same_amount = any(
        e.cloud_id and (pair := tip_between(bundle, e)) is not None and pair[0] == 0
        # a card part that happens to equal another shop's slip is no match
        and (not _pays_a_part(bundle, e) or _can_pay_a_part(bundle, e))
        for e in existing_bundles
    )
    if real or same_amount:  # an amount match exists: no tip guessing
        for drop in [
            c
            for c, m in per_cloud.items()
            if m.match_type == CloudMatchType.SUM_OF_PARTS
        ]:
            del per_cloud[drop]
        return
    tips: dict[str, tuple[Decimal, str]] = {}
    for existing in existing_bundles:
        cid = existing.cloud_id
        if not cid or per_cloud.get(cid) is None:
            continue
        if per_cloud[cid].match_type != CloudMatchType.SUM_OF_PARTS:
            continue
        found = tip_between(bundle, existing)
        if found is not None:
            tips[cid] = found
    if not tips:
        return
    kind = (
        {BundleType.PAYMENT_RECORD}
        if bundle.bundle_type == BundleType.PAYMENT_RECORD
        else set(_RECEIPT_TYPES)
    )
    members_of = {
        cid: (
            cloud_members(cid)
            if cloud_members is not None
            else [e for e in existing_bundles if e.cloud_id == cid]
        )
        for cid in tips
    }
    crossing = {
        cid
        for cid in tips
        if any(_registrations_conflict(bundle, m) for m in members_of[cid])
    }
    for cid in crossing:  # another merchant's receipt is no offer, except ...
        own_offer = len(crossing) < len(tips)
        if own_offer or not all(
            _printed_tip_pays(bundle, m)
            for m in members_of[cid]
            if _registrations_conflict(bundle, m)
        ):
            del tips[cid]
            del per_cloud[cid]
    for cid in list(tips):
        if len(tips) > 1 or (
            any(
                m.bundle_type in kind and not _slip_copy(bundle, m)
                for m in members_of[cid]
            )
            and not _pays_an_open_part(bundle, members_of[cid])
        ):
            del per_cloud[cid]
            continue
        per_cloud[cid].tip, per_cloud[cid].tip_bundle_id = tips[cid]


def _slip_copy(a: BundleSummary, b: BundleSummary) -> bool:
    """Two card slips of one payment: the customer and the merchant copy (the
    same amount) or the copy with the tip filled in and the copy printed before
    it (``TIP ____``). Same auth code and day; the amounts are equal or differ
    by exactly the printed tip."""
    if a.bundle_type != BundleType.PAYMENT_RECORD or b.bundle_type != a.bundle_type:
        return False
    if not _same_code(a.auth_code, b.auth_code):
        return False
    if a.event_date is None or a.event_date != b.event_date:
        return False
    if (
        a.amount is not None
        and b.amount is not None
        and abs(a.amount - b.amount) <= _AMOUNT_TOLERANCE
    ):
        return True
    for tipped, blank in ((a, b), (b, a)):
        if (
            tipped.amount is not None
            and blank.amount is not None
            and tipped.tip is not None
            and tipped.tip > 0
            and blank.tip is None
            and abs(tipped.amount - tipped.tip - blank.amount) <= _AMOUNT_TOLERANCE
        ):
            return True
    return False


def _printed_tip_pays(a: BundleSummary, b: BundleSummary) -> bool:
    """One is a card slip that prints a tip and pays exactly the other's total.

    Such a slip pays that bill even when the terminal is registered to
    another company than the receipt (a hotel's terminal at a restaurant it
    leases out: owner, 2026-11-14). The fact keeps the receipt's registration
    (collapse orders the merchant's documents first). Only for a bill that
    prints no payment, a tip of at most 30%, and when no candidate of the
    slip's own registration offers a tip (``_resolve_tips``).
    """
    found = tip_between(a, b)
    if found is None or found[0] <= 0:
        return False
    slip, receipt = (a, b) if a.bundle_type == BundleType.PAYMENT_RECORD else (b, a)
    if slip.tip is None or slip.tip <= 0 or receipt.amount is None:
        return False
    # Only a bill still to be paid (it prints no payment of its own), and a
    # tip no larger than an unprinted one may be.
    return not receipt.has_payment and found[0] <= receipt.amount * _TIP_MAX_SHARE


def _closed_by_tip(bundle: BundleSummary, members: list[BundleSummary]) -> bool:
    """A purchase joined through a tip takes no further receipt, except a
    duplicate photo of its receipt (the same total)."""
    if not any(m.has_tip_item for m in members):
        return False
    totals = {m.amount for m in members if m.bundle_type in _RECEIPT_TYPES}
    return bool(totals) and bundle.amount not in totals


def _registration_of(summary: BundleSummary) -> str | None:
    """The bundle's real registration ID (a noid_ name hash is not one)."""
    key = summary.vendor_key
    if not key or key.upper().startswith("NOID_"):
        return None
    return key


def _registrations_conflict(a: BundleSummary, b: BundleSummary) -> bool:
    """Whether two bundles carry registration IDs of two different merchants."""
    if not (_registration_of(a) and _registration_of(b)):
        return False
    return _vendor_key_score(a, b) == Decimal("0")


def _ambiguous_sole_traders(
    bundle: BundleSummary, existing_bundles: list[BundleSummary]
) -> frozenset[str]:
    """Sole-trader names that fit two different traders among the candidates.

    "ИП Иванов И.И." fits both "ИП Иванов Иван Иванович" and "ИП Иванов Игорь
    Ильич". When both appear among the bundles with this bundle's amount and
    date, the initials cannot tell which trader is meant, so they link neither.
    """
    pool = [bundle] + [
        e
        for e in existing_bundles
        if e.bundle_id != bundle.bundle_id
        and _amount_score(bundle, e)[0] > 0
        and _date_score(bundle, e) > 0
    ]
    names = sorted(
        {n for s in pool for n in (s.vendor, s.vendor_legal_name) if n and n.strip()}
    )
    ambiguous: set[str] = set()
    for name in names:
        fits = [o for o in names if o != name and sole_trader_names_match(name, o)]
        if any(not sole_trader_names_match(x, y) for x, y in combinations(fits, 2)):
            ambiguous.add(name)
    return frozenset(ambiguous)


def create_cloud_for_bundle(bundle_id: str) -> tuple[Cloud, CloudBundle]:
    """Create a new single-bundle cloud.

    Args:
        bundle_id: The bundle to start the cloud with.

    Returns:
        Tuple of (Cloud, CloudBundle) for the new cloud.
    """
    cloud = Cloud(id=str(uuid4()), status=CloudStatus.FORMING)
    link = CloudBundle(
        cloud_id=cloud.id,
        bundle_id=bundle_id,
        match_type=CloudMatchType.EXACT_AMOUNT,
        match_confidence=Decimal("1.0"),
    )
    return cloud, link


def add_bundle_to_cloud(
    cloud_id: str,
    bundle_id: str,
    match_type: CloudMatchType,
    confidence: Decimal,
) -> CloudBundle:
    """Add a bundle to an existing cloud.

    Args:
        cloud_id: Target cloud.
        bundle_id: Bundle to add.
        match_type: How the match was determined.
        confidence: Match confidence score.

    Returns:
        CloudBundle link record.
    """
    return CloudBundle(
        cloud_id=cloud_id,
        bundle_id=bundle_id,
        match_type=match_type,
        match_confidence=confidence,
    )


def extract_bundle_summary(
    bundle_id: str,
    bundle_type: BundleType,
    atoms: list[dict[str, Any]],
    cloud_id: str | None = None,
) -> BundleSummary:
    """Build a BundleSummary from atom data for matching.

    Args:
        bundle_id: Bundle ID.
        bundle_type: Type of bundle.
        atoms: List of atom data dicts (each with atom_type and data).
        cloud_id: Cloud ID if already assigned.

    Returns:
        BundleSummary ready for matching.
    """
    summary = BundleSummary(
        bundle_id=bundle_id,
        bundle_type=bundle_type,
        cloud_id=cloud_id,
    )

    for atom in atoms:
        atype = atom.get("atom_type", "")
        data = atom.get("data", {})

        if atype == AtomType.VENDOR.value or atype == AtomType.VENDOR:
            summary.vendor = data.get("name")
            if summary.vendor:
                summary.vendor_normalized = normalize_vendor_name(summary.vendor)
                summary.vendor_is_intermediary = is_payment_intermediary(summary.vendor)
            legal = data.get("legal_name")
            if legal and str(legal).strip():
                summary.vendor_legal_name = str(legal).strip()
                summary.vendor_legal_normalized = normalize_vendor_name(
                    summary.vendor_legal_name
                )
            # A card slip's printed registration belongs to the acquirer, not
            # the merchant — keeping it as the bundle's vendor_key would make it
            # mismatch the receipt's real merchant VAT and veto a valid merge.
            reg = clean_registration(data.get("vat_number") or data.get("tax_id"))
            if reg and not summary.vendor_is_intermediary:
                summary.vendor_key = reg.upper().replace(" ", "")

        elif atype == AtomType.AMOUNT.value or atype == AtomType.AMOUNT:
            if data.get("semantic_type") == "total":
                try:
                    summary.amount = Decimal(str(data["value"]))
                except InvalidOperation, ValueError, KeyError:
                    pass
                summary.currency = normalize_currency(data.get("currency", "EUR"))
            elif data.get("semantic_type") == "tip":
                try:
                    summary.tip = Decimal(str(data["value"]))
                except InvalidOperation, ValueError, KeyError:
                    pass

        elif atype == AtomType.DATETIME.value or atype == AtomType.DATETIME:
            date_str = data.get("value", "")
            # Take the date portion (YYYY-MM-DD); keep the time if present.
            if date_str and len(date_str) >= 10:
                try:
                    summary.event_date = date.fromisoformat(date_str[:10])
                except ValueError:
                    pass
                if len(date_str) > 10:
                    t = str(date_str)[10:].strip()
                    if t:
                        summary.event_time = t

        elif atype == AtomType.PAYMENT.value or atype == AtomType.PAYMENT:
            summary.has_payment = True
            summary.card_last4 = summary.card_last4 or _last4(data.get("card_last4"))
            for attr, key in (
                ("auth_code", "auth_code"),
                ("terminal_id", "terminal_id"),
                ("merchant_id", "merchant_id"),
            ):
                value = str(data.get(key) or "").strip()
                if value and not getattr(summary, attr):
                    setattr(summary, attr, value)
            method = str(data.get("method") or "").strip().lower()
            if method and "cash" not in method and method not in ("kasa", "наличными"):
                try:
                    summary.card_paid = Decimal(str(data["amount"]))
                    summary.card_paid_printed = bool(data.get("paid_line"))
                    if data.get("split") and is_card_method(method):
                        summary.split_cards += (summary.card_paid,)
                except InvalidOperation, ValueError, KeyError, TypeError:
                    pass

        elif atype == AtomType.ITEM.value or atype == AtomType.ITEM:
            if data.get("tip"):
                summary.has_tip_item = True
                continue
            name = data.get("name")
            if name:
                summary.item_names.append(str(name).strip().lower())

    return summary


# ---------------------------------------------------------------------------
# Vendor matching (replaces matching/duplicates.py logic)
# ---------------------------------------------------------------------------


# Alias for backward compatibility — all callers import this name
normalize_vendor_name = normalize_vendor_slug


def vendors_match(name1: str, name2: str) -> bool:
    """Check if two normalized vendor names match.

    Uses exact match first, then substring containment (min 4 chars).
    """
    if not name1 or not name2:
        return False

    n1 = normalize_vendor_name(name1)
    n2 = normalize_vendor_name(name2)

    if n1 == n2:
        return True

    shorter, longer = (n1, n2) if len(n1) <= len(n2) else (n2, n1)
    if len(shorter) >= _MIN_VENDOR_SUBSTRING and shorter in longer:
        return True

    return False


# ---------------------------------------------------------------------------
# Matching logic
# ---------------------------------------------------------------------------


def _score_match(
    new: BundleSummary,
    existing: BundleSummary,
    db: DatabaseManager | None = None,
    ambiguous_sole_traders: frozenset[str] = frozenset(),
) -> tuple[Decimal, CloudMatchType]:
    """Score match between two bundles.

    Returns (confidence, match_type). Confidence is 0-1.

    Args:
        new: New bundle to score.
        existing: Existing bundle already assigned to a cloud.
        db: Optional database manager for learned weight adjustments and
            false-positive pair lookups.
        ambiguous_sole_traders: Sole-trader names that fit several traders
            among the candidates (see ``_ambiguous_sole_traders``).
    """
    score = Decimal("0")
    match_type = CloudMatchType.VENDOR_DATE

    # A card slip that pays its receipt plus a tip: the amounts and times
    # decide (owner, 2026-11-14); the slip often prints the legal name and
    # the receipt the trade name, so names are not required to agree.
    # It scores below any amount match, so a real match always wins (and
    # _resolve_tips drops tip matches when one exists).
    tip_pair = tip_between(new, existing)
    if tip_pair is not None and tip_pair[0] > 0:
        return _TIP_MATCH_SCORE, CloudMatchType.SUM_OF_PARTS

    # Same-day, times too far apart -> different transactions, never merge,
    # unless the receipt and slip are one payment the clocks (or an OCR'd
    # day digit) disagree about.
    if _time_conflict(new, existing) and not _late_join(new, existing):
        return Decimal("0"), CloudMatchType.VENDOR_DATE

    # Same-type bundles (two receipts, two slips) beyond their date tolerance are
    # DISTINCT transactions, never one purchase: a supermarket never issues one
    # payment for several days' receipts, and two scans of one receipt share a
    # date. Date is otherwise only a weighted bonus, so vendor+amount (0.7) would
    # merge same-vendor/same-amount receipts from different days (e.g. a 3.00
    # coffee bought weekly). _DATE_TOLERANCE already encodes the intent
    # (BASKET↔BASKET = 0 days); enforce it as a veto here. A receipt with its
    # card slip or bank line is vetoed the same way beyond its own tolerance
    # (1 and 5 days): vendor and amount alone (0.7) would otherwise join a
    # receipt to a slip nine or a hundred days away. Invoice↔payment pairs
    # (weeks) are only weighted by date.
    if new.event_date is not None and existing.event_date is not None:
        pair = (new.bundle_type, existing.bundle_type)
        if new.bundle_type == existing.bundle_type or frozenset(pair) in (
            _VETOED_CROSS_PAIRS
        ):
            tol = _DATE_TOLERANCE.get(pair, _DEFAULT_DATE_TOLERANCE)
            if abs((new.event_date - existing.event_date).days) > tol:
                return Decimal("0"), CloudMatchType.VENDOR_DATE

    # Check for known false-positive pair (early exit)
    if db is not None and new.vendor_key and existing.vendor_key:
        try:
            from alibi.clouds.learning import is_known_false_positive_pair

            if is_known_false_positive_pair(db, new.vendor_key, existing.vendor_key):
                return Decimal("0"), CloudMatchType.VENDOR_DATE
        except Exception:
            pass  # Table may not exist yet

    # Load learned weight adjustments
    weight_adj: dict[str, float] = {}
    if db is not None:
        try:
            from alibi.clouds.learning import get_weight_adjustments

            weight_adj = get_weight_adjustments(db, vendor_key=new.vendor_key)
        except Exception:
            pass

    # Compute effective weights (learned multipliers applied on top of defaults)
    vendor_w = _VENDOR_MATCH_CONFIDENCE * Decimal(str(weight_adj.get("vendor", 1.0)))
    amount_w = _AMOUNT_MATCH_CONFIDENCE * Decimal(str(weight_adj.get("amount", 1.0)))
    date_w = _DATE_MATCH_CONFIDENCE * Decimal(str(weight_adj.get("date", 1.0)))
    item_w = _ITEM_OVERLAP_CONFIDENCE * Decimal(
        str(weight_adj.get("item_overlap", 1.0))
    )

    # Vendor matching — required for cloud formation, EXCEPT when one side is a
    # payment intermediary (a card slip prints the acquirer "JCC PAYMENT
    # SYSTEMS", not the merchant). There the vendor name can never agree with
    # the receipt's, so we drop the veto and let amount + date corroborate the
    # receipt↔slip pair instead.
    vendor_score = _vendor_score(new, existing, ambiguous_sole_traders)
    if _name_veto(new, existing, ambiguous_sole_traders, vendor_score):
        # Two different names pair only when the payment itself is the same:
        # one amount to the second, a card payment on the receipt.
        if not _same_instant_pair(new, existing):
            return Decimal("0"), CloudMatchType.VENDOR_DATE
    score += vendor_score * vendor_w

    # Amount matching
    amount_score, amount_type = _amount_score(new, existing)
    score += amount_score * amount_w
    if amount_type:
        match_type = amount_type

    # Date matching (asymmetric per type pair)
    date_score = _date_score(new, existing)
    score += date_score * date_w

    # Item overlap bonus
    item_score = _item_overlap_score(new, existing)
    if item_score > 0:
        score += item_score * item_w
        match_type = CloudMatchType.ITEM_OVERLAP

    # Location proximity bonus (modest — not decisive alone)
    loc_score = _location_score(new.lat, new.lng, existing.lat, existing.lng)
    if loc_score > 0:
        score += loc_score * _LOCATION_MATCH_CONFIDENCE

    if _time_conflict(new, existing):  # joined through the late window only
        score -= _late_penalty(new, existing)  # an in-window pair wins a tie
    return min(score, Decimal("1.0")), match_type


def _vendor_score(
    a: BundleSummary,
    b: BundleSummary,
    ambiguous_sole_traders: frozenset[str] = frozenset(),
) -> Decimal:
    """Score vendor match (0, 0.8, or 1).

    Resolution order (strongest first):
    1. Identity registry: same identity_id = 1.0, different = 0.0 (a manual
       split, or franchisees sharing a trade name; no name or registration
       evidence overrides it)
    2. vendor_key (registration ID): exact = 1.0, fuzzy = 0.9
    3. Normalized name comparison with substring containment
    """
    # Strongest: identity registry match
    if a.identity_id and b.identity_id:
        if a.identity_id == b.identity_id:
            return Decimal("1")
        # Explicitly different identities
        return Decimal("0")

    if a.registry_identity_id and a.registry_identity_id == b.registry_identity_id:
        return Decimal("1")

    key_score = _vendor_key_score(a, b, ambiguous_sole_traders)
    if key_score is not None:
        return key_score

    return _vendor_name_score(a, b, ambiguous_sole_traders)


def _vendor_key_score(
    a: BundleSummary,
    b: BundleSummary,
    ambiguous_sole_traders: frozenset[str] = frozenset(),
) -> Decimal | None:
    """Score two registration IDs (None when either side has none)."""
    if not (a.vendor_key and b.vendor_key):
        return None
    if a.vendor_key == b.vendor_key:
        return Decimal("1")
    # Country-prefix-stripped comparison (e.g., "CY10370773Q" == "10370773Q")
    if _strip_country_prefix(a.vendor_key) == _strip_country_prefix(b.vendor_key):
        return Decimal("1")
    # Two ids that both pass their check digit and differ are two vendors; the
    # fuzzy tolerance below is only for an OCR misread.
    if both_checksum_valid(a.vendor_key, b.vendor_key):
        return Decimal("0")
    # Allow for OCR typos in registration IDs
    similarity = SequenceMatcher(None, a.vendor_key, b.vendor_key).ratio()
    if similarity >= _VENDOR_KEY_FUZZY_THRESHOLD:
        return Decimal("0.9")
    # Keys differ beyond plain typo tolerance. When the trade/legal names
    # still match exactly AND the keys remain a *plausible* OCR variant
    # (e.g. PAPAS "10355430K" vs "103055400K", ratio ~0.84), treat them as
    # one merchant rather than vetoing — this is the dominant cause of one
    # shop appearing as two rows. A genuinely different registration with a
    # coincidentally identical name (ratio far below threshold) still fails.
    if similarity >= _VENDOR_KEY_NAME_CORROBORATED_THRESHOLD and _vendor_name_score(
        a, b, ambiguous_sole_traders
    ) == Decimal("1"):
        return Decimal("0.85")
    # Clearly different registration IDs = different vendors
    return Decimal("0")


def _distinct_legal(summary: BundleSummary) -> str | None:
    """The normalized legal name, or None when the printed one is generic."""
    if summary.vendor_legal_name and is_generic_legal_name(summary.vendor_legal_name):
        return None
    return summary.vendor_legal_normalized


def _vendor_name_score(
    a: BundleSummary,
    b: BundleSummary,
    ambiguous_sole_traders: frozenset[str] = frozenset(),
) -> Decimal:
    """Score vendor match on trade/legal names alone (0, 0.8, or 1)."""
    # Collect all normalized names for each side (trade name + legal name). A
    # generic legal name ("ООО Торговый дом") is shared by unrelated firms and
    # gives no score.
    a_names = {n for n in (a.vendor_normalized, _distinct_legal(a)) if n}
    b_names = {n for n in (b.vendor_normalized, _distinct_legal(b)) if n}

    if not a_names or not b_names:
        return Decimal("0")

    # Exact match on any combination of trade/legal names
    if a_names & b_names:
        return Decimal("1")

    # Substring containment across all name combinations
    for na in a_names:
        for nb in b_names:
            shorter = min(na, nb, key=len)
            longer = max(na, nb, key=len)
            if len(shorter) >= _MIN_VENDOR_SUBSTRING and shorter in longer:
                return Decimal("0.8")

    # Sole trader printed with initials on one document and in full on another
    # ("ИП Иванов П.С." / "ИП Иванов Пётр Сергеевич"), unless the initials also
    # fit another trader among the candidates. Differing tax ids never get
    # here (the vendor_key branch decides them).
    legal_a = a.vendor_legal_name if _distinct_legal(a) else None
    legal_b = b.vendor_legal_name if _distinct_legal(b) else None
    for raw_a in (a.vendor, legal_a):
        for raw_b in (b.vendor, legal_b):
            if raw_a in ambiguous_sole_traders or raw_b in ambiguous_sole_traders:
                continue
            if sole_trader_names_match(raw_a, raw_b):
                return Decimal("0.8")

    return Decimal("0")


# Tip matching: the slip is printed after the bill, within this window.
_TIP_SLIP_BEFORE_MIN = 2
_TIP_SLIP_AFTER_MIN = 240
# A dollar check and the slip paying it, when the time proves no other
# purchase (``_check_then_slip``): a diner pays within the hour and a half;
# two same-amount checks of one day, two hours apart, are two purchases.
_CHECK_SLIP_AFTER_MIN = 90
_TIP_MAX_SHARE = Decimal("0.30")
# Just over the 0.5 threshold, below any amount match (exact + date >= 0.6).
_TIP_MATCH_SCORE = Decimal("0.51")
_RECEIPT_TYPES = (BundleType.BASKET, BundleType.INVOICE)


def tip_between(a: BundleSummary, b: BundleSummary) -> tuple[Decimal, str] | None:
    """``(tip, slip bundle id)`` when one is a receipt and the other its card
    slip paying the receipt total plus a tip, else None.

    - Printed tip: the slip's amount minus its printed tip equals the receipt
      total (within the OCR tolerance).
    - No printed tip: the slip is more than the receipt by at most 30%; the
      difference is the tip, both documents must print a time, and the
      receipt must not print a card payment of its own total. Names may
      differ (a legal name on the slip), but a slip naming another shop's
      trade name does not pay this receipt (``_trade_names_differ``). The same
      amount gives a tip of 0: no tip is guessed for the slip then
      (``_resolve_tips``); the pair is scored by the usual rules.

    A bill paid partly in cash prints its card part, so its slip pays that part
    plus a printed tip; an unprinted one is never guessed there.

    Either way: same currency and day, and the slip printed from 2 minutes
    before to 4 hours after the receipt (a bill is paid after it is printed).
    """
    pair = {a.bundle_type, b.bundle_type}
    if BundleType.PAYMENT_RECORD not in pair or not pair & set(_RECEIPT_TYPES):
        return None
    slip, receipt = (a, b) if a.bundle_type == BundleType.PAYMENT_RECORD else (b, a)
    if receipt.bundle_type not in _RECEIPT_TYPES:
        return None
    if slip.amount is None or receipt.amount is None or receipt.amount <= 0:
        return None
    if slip.currency != receipt.currency:
        return None
    if slip.event_date is None or slip.event_date != receipt.event_date:
        return None
    ts = _parse_hhmm(slip.event_time) if slip.event_time else None
    tr = _parse_hhmm(receipt.event_time) if receipt.event_time else None
    if ts is not None and tr is not None:
        if not (-_TIP_SLIP_BEFORE_MIN <= ts - tr <= _TIP_SLIP_AFTER_MIN):
            return None
    if receipt.split_cards:
        if _pays_the_card_part(slip, receipt):
            return Decimal("0"), slip.bundle_id
        if slip.tip is not None and any(
            slip.tip > 0 and abs(slip.amount - slip.tip - part) <= _AMOUNT_TOLERANCE
            for part in receipt.split_cards
        ):
            return slip.tip, slip.bundle_id
        return None
    if slip.tip is not None:  # printed: a tip, or 0 for a zero tip / a refund
        if slip.tip > 0 and (
            abs(slip.amount - slip.tip - receipt.amount) <= _AMOUNT_TOLERANCE
        ):
            return slip.tip, slip.bundle_id
        if slip.tip > 0 and abs(slip.amount - receipt.amount) <= _AMOUNT_TOLERANCE:
            return Decimal("0"), slip.bundle_id  # the receipt already holds it
        return None
    if ts is None or tr is None:
        return None
    tip = slip.amount - receipt.amount
    if abs(tip) <= _AMOUNT_TOLERANCE:
        return Decimal("0"), slip.bundle_id  # the same amount, names aside
    if (
        receipt.card_paid_printed
        and receipt.card_paid is not None
        and abs(receipt.card_paid - receipt.amount) <= _AMOUNT_TOLERANCE
    ):
        # The receipt prints its own card payment of its total ("PAYEE PAR :
        # VISA : $34.31"): that charge is done, and a larger one is another
        # purchase, not its tip.
        return None
    if _AMOUNT_TOLERANCE < tip <= receipt.amount * _TIP_MAX_SHARE and (
        not _trade_names_differ(slip, receipt)
    ):
        return tip, slip.bundle_id
    return None


# Words too common in shop names to tie a slip to a receipt.
_GENERIC_NAME_WORDS = frozenset(
    "ltd limited llc plc inc gmbh company trading services group cyprus "
    "cafe coffee restaurant taverna bar shop store market supermarket mini "
    "hotel hospitality food foods kiosk bakery the and".split()
)


def _name_words(summary: BundleSummary) -> set[str]:
    """Distinctive words of the names, Greek and Cyrillic transliterated."""
    words: set[str] = set()
    for name in (summary.vendor, summary.vendor_legal_name):
        if not name:
            continue
        for form in (name.lower(), normalize_vendor_slug(name).replace("-", " ")):
            for w in re.findall(r"[^\W\d_]{4,}", form):
                if w not in _GENERIC_NAME_WORDS:
                    words.add(w)
    return words


def _names_share_word(a: BundleSummary, b: BundleSummary) -> bool:
    """A distinctive name word on both ("ESPACE VEGO", "A!Espace pour la vie")."""
    return bool(_name_words(a) & _name_words(b))


def _trade_names_differ(slip: BundleSummary, receipt: BundleSummary) -> bool:
    """The slip names another shop: a trade name with no word of the receipt's.

    A slip printing a legal name ("SAMPLE HOSPITALITY LTD") may differ from the
    receipt's trade name; a slip printing another trade name ("STOP & SHOP
    C.T.M" against "Plus Discount Market") is another shop's payment.
    """
    if not slip.vendor or slip.vendor_is_intermediary:
        return False
    if _same_registration(slip, receipt) or _names_share_word(slip, receipt):
        return False
    if _vendor_name_score(slip, receipt) > 0:  # slugs: "Nando's" / "NANDOS"
        return False
    return not (has_legal_form(slip.vendor) or has_legal_form(slip.vendor_legal_name))


def _same_registration(a: BundleSummary, b: BundleSummary) -> bool:
    return bool(_registration_of(a) and _registration_of(b)) and not (
        _registrations_conflict(a, b)
    )


def _amount_score(
    a: BundleSummary, b: BundleSummary
) -> tuple[Decimal, CloudMatchType | None]:
    """Score amount match with small tolerance for OCR rounding."""
    if a.amount is None or b.amount is None:
        return Decimal("0"), None

    if a.currency != b.currency:
        return Decimal("0"), None

    if _pays_a_part(a, b):
        # Just below a whole-total match: a slip that pays another bill's
        # whole total that day pays that bill.
        return Decimal("0.9"), CloudMatchType.EXACT_AMOUNT

    diff = abs(a.amount - b.amount)

    if diff == Decimal("0"):
        return Decimal("1"), CloudMatchType.EXACT_AMOUNT

    if diff <= _AMOUNT_TOLERANCE:
        return Decimal("0.8"), CloudMatchType.NEAR_AMOUNT

    return Decimal("0"), None


def _second_bill_of_a_split(a: BundleSummary, b: BundleSummary) -> bool:
    """Two different bills, one of them paid partly in cash: never one
    purchase. A slip of the card part could otherwise bring a second bill of
    that amount (another table, another shop) into the cloud."""
    if a.bundle_type not in _RECEIPT_TYPES or b.bundle_type not in _RECEIPT_TYPES:
        return False
    if not a.split_cards and not b.split_cards:
        return False
    return not _receipt_copy(a, b)


def _pays_the_card_part(slip: BundleSummary, receipt: BundleSummary) -> bool:
    """A card slip paying exactly a card part of a bill paid partly in cash."""
    return (
        slip.bundle_type == BundleType.PAYMENT_RECORD
        and receipt.bundle_type in _RECEIPT_TYPES
        and slip.amount is not None
        and any(
            abs(slip.amount - part) <= _AMOUNT_TOLERANCE for part in receipt.split_cards
        )
    )


def _pays_a_part(a: BundleSummary, b: BundleSummary) -> bool:
    """One is the card slip of a card part of the other."""
    return _pays_the_card_part(a, b) or _pays_the_card_part(b, a)


def _can_pay_a_part(a: BundleSummary, b: BundleSummary) -> bool:
    """The card slip of a card part of the other, by the rules every pair of the
    same amount passes: no other shop's name, no other time."""
    return _pays_a_part(a, b) and not _name_veto(a, b) and not _time_conflict(a, b)


def _pays_an_open_part(slip: BundleSummary, members: list[BundleSummary]) -> bool:
    """The slip pays a card part, plus its printed tip, that no other slip of the
    cloud pays yet."""

    def part_of(s: BundleSummary, parts: list[Decimal]) -> Decimal | None:
        if s.amount is None:
            return None
        for paid in (s.amount, s.amount - (s.tip or 0)):
            for part in parts:
                if abs(paid - part) <= _AMOUNT_TOLERANCE:
                    return part
        return None

    if slip.bundle_type != BundleType.PAYMENT_RECORD:
        return False
    others: list[BundleSummary] = []
    for m in members:
        if m.bundle_type == BundleType.PAYMENT_RECORD and not any(
            _slip_copy(m, o) for o in [slip, *others]
        ):
            others.append(m)
    for receipt in members:
        left = list(receipt.split_cards)
        for other in others:
            if (part := part_of(other, left)) is not None:
                left.remove(part)
        if part_of(slip, left) is not None:
            return True
    return False


def _parse_hhmm(t: str) -> int | None:
    """Minutes-since-midnight from an 'HH:MM[:SS]' string, or None."""
    parts = t.strip().split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]) * 60 + int(parts[1])
    except ValueError:
        return None


# A receipt and a card slip of one registration with the exact amount may print
# further apart than other pairs: the till and the terminal keep their own
# clocks (a Plus Discount till printed 13:34, its JCC slip 14:01).
_SAME_PAYMENT_TIME_TOLERANCE_MIN = 45
# A late pair scores below an in-window one; the further apart, the lower (kept
# under 0.1 in all, so the 0.5 threshold never decides between them), and
# lowest of all when the slip and receipt print the same auth code or last4.
_LATE_PAIR_PENALTY = Decimal("0.05")
_LATE_PAIR_PENALTY_SPREAD = Decimal("0.04")
_LATE_PAIR_PENALTY_CORROBORATED = Decimal("0.01")
# A receipt and slip a calendar day apart: time-of-day window of one payment
# (slip minus receipt, seconds) and the closeness that vouches for it alone.
_MISDATED_SLIP_BEFORE_SEC = 120
_MISDATED_SLIP_AFTER_SEC = 20 * 60
_SAME_INSTANT_SEC = 90
# Two receipts offering one nameless pairing must differ by this much.
_INSTANT_AMBIGUITY_SEC = 30
# Printed terminal/merchant ids shorter than this are till numbers, not ids.
_MIN_TERMINAL_DIGITS = 4
# A pin pair further apart than this is two branches of one company.
_BRANCH_APART_METERS = 500
# Cross-type pairs vetoed beyond their _DATE_TOLERANCE (see _score_match).
_VETOED_CROSS_PAIRS = frozenset(
    {
        frozenset({BundleType.BASKET, BundleType.PAYMENT_RECORD}),
        frozenset({BundleType.BASKET, BundleType.STATEMENT_LINE}),
    }
)


_POINT_OF_SALE_PAIR = frozenset({BundleType.BASKET, BundleType.PAYMENT_RECORD})


def _minutes_apart(a: BundleSummary, b: BundleSummary) -> int | None:
    """Minutes between two printed dates and times (None if either is missing)."""
    if a.event_date is None or b.event_date is None:
        return None
    ma = _parse_hhmm(a.event_time or "")
    mb = _parse_hhmm(b.event_time or "")
    if ma is None or mb is None:
        return None
    days = (a.event_date - b.event_date).days
    return abs(days * 1440 + ma - mb)


def _same_payment_late(a: BundleSummary, b: BundleSummary) -> bool:
    """A receipt and its slip up to 45 min apart: same registration, same
    amount, and the receipt prints a card payment of that amount. The cloud
    must not hold a document of the newcomer's kind yet (``find_cloud_for_bundle``):
    two coffees of 2.80 forty minutes apart stay two purchases.

    Two branches of one company share the registration, so printed evidence
    that the two documents come from different places ends the pairing: pins
    more than 500 m apart, or terminal/merchant ids that differ
    (``_different_place``).
    """
    if not _receipt_and_slip(a, b):
        return False
    if a.amount is None or b.amount is None or a.amount != b.amount:
        return False
    if _vendor_key_score(a, b) != Decimal("1"):  # the same registration exactly
        return False
    receipt = b if a.bundle_type == BundleType.PAYMENT_RECORD else a
    if receipt.card_paid != receipt.amount:  # the receipt says: paid by card
        return False
    apart = _minutes_apart(a, b)
    if apart is None or apart > _SAME_PAYMENT_TIME_TOLERANCE_MIN:
        return False
    return not _different_place(a, b)


def _receipt_and_slip(a: BundleSummary, b: BundleSummary) -> bool:
    """One is a card slip, the other a receipt or invoice."""
    return a.bundle_type != b.bundle_type and (
        BundleType.PAYMENT_RECORD in {a.bundle_type, b.bundle_type}
    )


def _normalized_id(value: str | None) -> str:
    """A printed terminal or merchant id as digits without leading zeros."""
    return re.sub(r"\D", "", value or "").lstrip("0")


def _different_place(a: BundleSummary, b: BundleSummary) -> bool:
    """Printed evidence that two documents of one registration are two branches.

    Map pins are per-purchase evidence (never identity): two pins more than
    500 m apart. Terminal and merchant ids: both documents print one, each of
    at least 4 digits (a till number is shorter), of the same width, and they
    differ. Ids of one acquirer share a format, so two of different widths
    are not two terminals: a receipt's numeric junk ("5941891" read as a
    merchant id) must not split a late pair of one registration. A missing
    value on either side is no evidence. Addresses are not compared: a
    receipt prints the street, the slip the neighbourhood, of one branch.
    """
    if a.lat is not None and a.lng is not None:
        if b.lat is not None and b.lng is not None:
            from alibi.utils.map_url import haversine_distance

            if haversine_distance(a.lat, a.lng, b.lat, b.lng) > _BRANCH_APART_METERS:
                return True
    for x, y in ((a.terminal_id, b.terminal_id), (a.merchant_id, b.merchant_id)):
        nx, ny = _normalized_id(x), _normalized_id(y)
        if (
            len(nx) >= _MIN_TERMINAL_DIGITS
            and len(ny) >= _MIN_TERMINAL_DIGITS
            and len(nx) == len(ny)
            and nx != ny
        ):
            return True
    return False


def _last4(value: Any) -> str | None:
    """The last four digits of a printed card number, or None."""
    digits = re.sub(r"\D", "", str(value or ""))
    return digits[-4:] if len(digits) >= 4 else None


def _code(value: str | None) -> str:
    """A printed code without spacing, punctuation, case or leading zeros."""
    return re.sub(r"[^0-9A-Z]", "", (value or "").upper()).lstrip("0")


def _same_code(x: str | None, y: str | None) -> bool:
    """Both print a code and it is the same."""
    return bool(_code(x)) and _code(x) == _code(y)


def _different_code(x: str | None, y: str | None) -> bool:
    """Both print a code and the two differ."""
    return bool(_code(x)) and bool(_code(y)) and _code(x) != _code(y)


def _payment_corroborated(a: BundleSummary, b: BundleSummary) -> bool:
    """The same auth code, or the same card last4, printed on both.

    A receipt prints its own card digits rarely and often a loyalty number
    instead, so a last4 that differs proves nothing; only equal values count.
    """
    return _same_code(a.auth_code, b.auth_code) or (
        a.card_last4 is not None and a.card_last4 == b.card_last4
    )


def _seconds_of_day(t: str | None) -> int | None:
    """Seconds since midnight, only when the time prints real seconds.

    A time of ``HH:MM`` or ``HH:MM:00`` carries no seconds (the structuring
    step pads a missing value with 00), so it cannot show two prints to be
    the same moment.
    """
    parts = (t or "").strip().split(":")
    if len(parts) < 3:
        return None
    try:
        h, m, sec = int(parts[0]), int(parts[1]), int(float(parts[2]))
    except ValueError:
        return None
    return h * 3600 + m * 60 + sec if sec else None


def _seconds_apart(a: BundleSummary, b: BundleSummary) -> int | None:
    """Seconds between two times of day when both print seconds."""
    sa, sb = _seconds_of_day(a.event_time), _seconds_of_day(b.event_time)
    return None if sa is None or sb is None else abs(sa - sb)


def _receipt_slip(
    a: BundleSummary, b: BundleSummary
) -> tuple[BundleSummary, BundleSummary] | None:
    """``(receipt, slip)`` of a basket and a card slip, else None."""
    if {a.bundle_type, b.bundle_type} != _POINT_OF_SALE_PAIR:
        return None
    return (a, b) if a.bundle_type == BundleType.BASKET else (b, a)


def _same_registration_exactly(a: BundleSummary, b: BundleSummary) -> bool:
    """Both carry a real registration and it is the same (not a fuzzy match)."""
    return bool(
        _registration_of(a)
        and _registration_of(b)
        and _vendor_key_score(a, b) == Decimal("1")
    )


def _misdated_pair(a: BundleSummary, b: BundleSummary) -> bool:
    """A receipt and slip one calendar day apart that look like one payment
    whose day an OCR pass misread (08:38 on the 14th, 08:31 on the 15th is
    two purchases; 14:05:10 and 14:05:41 is one).

    Every one of these holds: a basket and a card slip; one day apart; the
    same real registration; the same amount, which the receipt shows paid by
    card; the slip printed from 2 minutes before to 20 minutes after the
    receipt in clock terms; and printed proof of one payment: both times with
    seconds at most 90 s apart, or the same auth code. The same card last4 is
    no proof: a habitual purchase with one card (a coffee at 08:31 every day)
    prints it on every day's slip, and a receipt whose own slip was never
    photographed would take the next day's. A different auth code on both
    ends it. A habitual purchase at the same hour stays two when the day's
    own slip is already in its cloud (``find_cloud_for_bundle`` takes one
    document of each kind).
    """
    pair = _receipt_slip(a, b)
    if pair is None or a.event_date is None or b.event_date is None:
        return False
    receipt, slip = pair
    if abs((a.event_date - b.event_date).days) != 1:
        return False
    if not _same_registration_exactly(a, b):
        return False
    if receipt.amount is None or slip.amount != receipt.amount:
        return False
    if receipt.card_paid != receipt.amount:
        return False
    if _different_code(receipt.auth_code, slip.auth_code):
        return False
    tr, ts = _parse_hhmm(receipt.event_time or ""), _parse_hhmm(slip.event_time or "")
    if tr is None or ts is None:
        return False
    sr, ss = _seconds_of_day(receipt.event_time), _seconds_of_day(slip.event_time)
    exact = sr is not None and ss is not None
    delta = (
        (ss - sr) if (exact and ss is not None and sr is not None) else ((ts - tr) * 60)
    )
    if not (-_MISDATED_SLIP_BEFORE_SEC <= delta <= _MISDATED_SLIP_AFTER_SEC):
        return False
    return (exact and abs(delta) <= _SAME_INSTANT_SEC) or _same_code(
        receipt.auth_code, slip.auth_code
    )


def _late_join(a: BundleSummary, b: BundleSummary) -> bool:
    """A receipt and slip whose printed times disagree by more than 20 minutes
    (or by a day) and still pay one purchase."""
    return _same_payment_late(a, b) or _misdated_pair(a, b)


def _late_penalty(a: BundleSummary, b: BundleSummary) -> Decimal:
    """What a late pair loses against an in-window one: more the further apart
    its times of day, least of all when the payments print equal evidence."""
    if _payment_corroborated(a, b):
        return _LATE_PAIR_PENALTY_CORROBORATED
    ma, mb = _parse_hhmm(a.event_time or ""), _parse_hhmm(b.event_time or "")
    gap = min(abs(ma - mb), 45) if ma is not None and mb is not None else 45
    return _LATE_PAIR_PENALTY + _LATE_PAIR_PENALTY_SPREAD * Decimal(gap) / Decimal(45)


def _name_veto(
    a: BundleSummary,
    b: BundleSummary,
    ambiguous_sole_traders: frozenset[str] = frozenset(),
    vendor_score: Decimal | None = None,
) -> bool:
    """Two real shop names that do not agree: a veto on joining, unless one
    side is a payment intermediary."""
    if a.vendor_is_intermediary or b.vendor_is_intermediary:
        return False
    if not (a.vendor_normalized and b.vendor_normalized):
        return False
    if vendor_score is None:
        vendor_score = _vendor_score(a, b, ambiguous_sole_traders)
    return vendor_score == Decimal("0")


def _same_instant_pair(a: BundleSummary, b: BundleSummary) -> bool:
    """A receipt and slip that name two shops but are one payment: the same
    amount, the same day, both times printing seconds within 90 s of each
    other, and the receipt shows a card payment of it.

    A trade name and a legal name often differ ("STARBUCKS GERMASOGIA" on the
    slip, "MURGAB CYPRUS LTD" on the receipt). Never against printed
    registrations that conflict, nor owner decisions that two names are
    different identities (``identity_id``, or two different registry
    identities: a label the owner linked to another company).
    """
    pair = _receipt_slip(a, b)
    if pair is None:
        return False
    receipt, slip = pair
    if a.identity_id and b.identity_id and a.identity_id != b.identity_id:
        return False
    if (
        a.registry_identity_id
        and b.registry_identity_id
        and a.registry_identity_id != b.registry_identity_id
    ):
        return False  # the registry (the owner's link_vendor_label) says: two companies
    if _registrations_conflict(a, b):
        return False
    if receipt.amount is None or slip.amount != receipt.amount:
        return False
    if receipt.card_paid != receipt.amount:
        return False
    if a.event_date is None or a.event_date != b.event_date:
        return False
    gap = _seconds_apart(a, b)
    return gap is not None and gap <= _SAME_INSTANT_SEC


def _drop_ambiguous_instant_pairs(
    per_cloud: dict[str, MatchResult], instant_gap: dict[str, int]
) -> None:
    """Pairing by the printed instant alone needs one clear winner: with two
    clouds offering it, the nearest is kept only when it is 30 s nearer."""
    offers = {c: g for c, g in instant_gap.items() if c in per_cloud}
    if len(offers) < 2:
        return
    ranked = sorted(offers.items(), key=lambda kv: kv[1])
    keep = ranked[0][0] if ranked[1][1] - ranked[0][1] >= _INSTANT_AMBIGUITY_SEC else ""
    for cloud_id in offers:
        if cloud_id != keep:
            del per_cloud[cloud_id]


def _same_kind(a: BundleSummary, b: BundleSummary) -> bool:
    """Both receipts (basket/invoice) or both card slips."""
    if a.bundle_type == BundleType.PAYMENT_RECORD:
        return b.bundle_type == BundleType.PAYMENT_RECORD
    return a.bundle_type in _RECEIPT_TYPES and b.bundle_type in _RECEIPT_TYPES


def _other_day_of_same_kind(a: BundleSummary, b: BundleSummary) -> bool:
    """Two bundles of one type (two receipts, two slips) dated on different
    days: distinct purchases (``_DATE_TOLERANCE`` is 0 for these pairs).

    ``_score_match`` applies this to the member it scores. A cloud joined by
    its other member (a slip a day off) must refuse it too, or the real
    receipt of the slip's day would take the cloud of another day's receipt.

    Two prints of one instant to the second are one document scanned twice
    with its day misread, not two purchases.
    """
    if (
        a.bundle_type != b.bundle_type
        or a.event_date is None
        or b.event_date is None
        or abs((a.event_date - b.event_date).days)
        <= _DATE_TOLERANCE.get((a.bundle_type, b.bundle_type), _DEFAULT_DATE_TOLERANCE)
    ):
        return False
    seconds = _seconds_of_day(a.event_time)
    return seconds is None or seconds != _seconds_of_day(b.event_time)


def _check_then_slip(a: BundleSummary, b: BundleSummary) -> bool:
    """A US restaurant check and the card slip that pays exactly its total.

    The diner pays after the check prints, so the slip's clock may be well
    past the 20-minute point-of-sale window (up to ``_CHECK_SLIP_AFTER_MIN``,
    shorter than the tip window of ``tip_between``: the amounts match with no
    tip to prove the pair, so a late slip may belong to another check). Only for a dollar check that prints no payment of
    its own (a till receipt does, and keeps the tight window), with both times
    printed.
    """
    pair = _receipt_slip(a, b)
    if pair is None:
        return False
    receipt, slip = pair
    if receipt.currency != "USD" or slip.currency != "USD" or receipt.has_payment:
        return False
    if receipt.amount is None or slip.amount is None:
        return False
    if abs(slip.amount - receipt.amount) > _AMOUNT_TOLERANCE:
        return False
    if not (receipt.event_time and slip.event_time):
        return False
    tr, ts = _parse_hhmm(receipt.event_time), _parse_hhmm(slip.event_time)
    if tr is None or ts is None:
        return False
    return -_TIP_SLIP_BEFORE_MIN <= ts - tr <= _CHECK_SLIP_AFTER_MIN


def _time_conflict(a: BundleSummary, b: BundleSummary) -> bool:
    """True if two same-day bundles have times too far apart to be the same
    transaction. Same-type pairs use a tight tolerance (only a re-scan of the
    one receipt merges); cross-type pairs (receipt + card slip) a wider one.

    A receipt and its card slip a calendar day apart (a purchase at midnight)
    are compared across the date change: a slip printed at 08:31 does not pay
    a receipt printed at 08:38 the day before.

    Returns False when either time is missing or the dates differ otherwise
    (the date logic handles those) — so this only ever *blocks* a merge, never
    forces one.
    """
    if a.event_date is None or b.event_date is None:
        return False
    if a.event_date != b.event_date:
        if (
            abs((a.event_date - b.event_date).days) != 1
            or {
                a.bundle_type,
                b.bundle_type,
            }
            != _POINT_OF_SALE_PAIR
        ):
            return False
        apart = _minutes_apart(a, b)
        return apart is not None and apart > _CROSS_TYPE_TIME_TOLERANCE_MIN
    if not a.event_time or not b.event_time:
        return False
    ma, mb = _parse_hhmm(a.event_time), _parse_hhmm(b.event_time)
    if ma is None or mb is None:
        return False
    if _check_then_slip(a, b):
        return False
    tol = (
        _SAME_TYPE_TIME_TOLERANCE_MIN
        if a.bundle_type == b.bundle_type
        else _CROSS_TYPE_TIME_TOLERANCE_MIN
    )
    return abs(ma - mb) > tol


def _date_score(a: BundleSummary, b: BundleSummary) -> Decimal:
    """Score date proximity with asymmetric tolerance."""
    if a.event_date is None or b.event_date is None:
        return Decimal("0.5")  # Unknown date — neutral

    pair = (a.bundle_type, b.bundle_type)
    tolerance = _DATE_TOLERANCE.get(pair, _DEFAULT_DATE_TOLERANCE)
    diff = abs((a.event_date - b.event_date).days)

    if diff == 0:
        return Decimal("1")
    if diff <= tolerance:
        # Linear decay
        return Decimal(str(1 - diff / (tolerance + 1))).quantize(Decimal("0.01"))

    return Decimal("0")


def _location_score(
    lat1: float | None,
    lng1: float | None,
    lat2: float | None,
    lng2: float | None,
) -> Decimal:
    """Score location proximity between two points.

    Returns 1.0 for <100m, 0.8 for <500m, 0.5 for <2km, 0.2 for <5km,
    0 otherwise. Returns 0 if either point has missing coordinates
    (no penalty — just no bonus).
    """
    if lat1 is None or lng1 is None or lat2 is None or lng2 is None:
        return Decimal("0")

    from alibi.utils.map_url import haversine_distance

    dist = haversine_distance(lat1, lng1, lat2, lng2)

    if dist < 100:
        return Decimal("1")
    if dist < 500:
        return Decimal("0.8")
    if dist < 2000:
        return Decimal("0.5")
    if dist < 5000:
        return Decimal("0.2")

    return Decimal("0")


def _item_overlap_score(a: BundleSummary, b: BundleSummary) -> Decimal:
    """Score item name overlap between two bundles.

    Most useful for invoice↔receipt matching where items should overlap.
    """
    if not a.item_names or not b.item_names:
        return Decimal("0")

    set_a = set(a.item_names)
    set_b = set(b.item_names)
    overlap = len(set_a & set_b)

    if overlap == 0:
        return Decimal("0")

    # Jaccard similarity
    union = len(set_a | set_b)
    if union == 0:
        return Decimal("0")

    return Decimal(str(overlap / union)).quantize(Decimal("0.01"))


# ---------------------------------------------------------------------------
# Registry identities and tipped slips
# ---------------------------------------------------------------------------


def registry_identity_ids(
    db: DatabaseManager, summaries: list[BundleSummary]
) -> dict[str, str | None]:
    """Set ``registry_identity_id`` on every summary; return ``bundle_id -> id``.

    The one lookup shared by ingest, correction and re-collapse, so every
    consumer of formation scoring and of ``try_collapse`` sees the same
    registry evidence. A failed lookup leaves the id unset (no evidence).
    """
    from alibi.identities.matching import exact_vendor_identity_id

    result: dict[str, str | None] = {}
    for summary in summaries:
        try:
            summary.registry_identity_id = exact_vendor_identity_id(
                db, summary.vendor_key, summary.vendor, summary.vendor_legal_name
            )
        except Exception as e:  # a lookup must never block formation
            logger.debug("Registry identity lookup skipped: %s", e)
            summary.registry_identity_id = None
        result[summary.bundle_id] = summary.registry_identity_id
    return result


def cloud_registry_ids(
    db: DatabaseManager, bundles: list[dict[str, Any]]
) -> dict[str, str | None]:
    """``bundle_id -> registry identity`` for a cloud's bundle dicts (as
    ``get_cloud_bundle_data`` returns them), for ``try_collapse``."""
    summaries = [
        extract_bundle_summary(
            b["bundle_id"], BundleType(b["bundle_type"]), b.get("atoms", [])
        )
        for b in bundles
    ]
    return registry_identity_ids(db, summaries)


def find_tipped_slip_for_receipt(
    receipt: BundleSummary,
    receipt_cloud_id: str,
    existing_bundles: list[BundleSummary],
    cloud_members: Callable[[str], list[BundleSummary]],
) -> BundleSummary | None:
    """The card slip a newly placed receipt pays for, if another shop's bill
    took it first.

    A slip printing a tip joins the first unpaid bill that tip explains, even
    one of another registration (``_printed_tip_pays``: the owner's hotel
    terminal). When the slip's own receipt arrives later, the same-registration
    pairing is the stronger evidence. Returns that slip when all of these hold:

    - the receipt's own cloud holds no card slip yet;
    - exactly one slip of the receipt's registration prints a tip that this
      receipt's total plus the tip explains;
    - the slip sits in a cloud with a receipt of another registration that the
      tip also explains (it joined through the exception);
    - no other unpaid receipt of that registration offers the same slip.
    """
    if receipt.bundle_type not in _RECEIPT_TYPES or not _registration_of(receipt):
        return None
    own = cloud_members(receipt_cloud_id)
    if any(m.bundle_type == BundleType.PAYMENT_RECORD for m in own):
        return None

    def prints_this_tip(slip: BundleSummary, bill: BundleSummary) -> bool:
        found = tip_between(slip, bill)
        return bool(
            found is not None
            and found[0] > 0
            and slip.tip is not None
            and slip.tip > 0
            and _same_registration_exactly(slip, bill)
        )

    candidates: list[BundleSummary] = []
    for slip in existing_bundles:
        if (
            slip.bundle_type != BundleType.PAYMENT_RECORD
            or slip.cloud_id is None
            or slip.cloud_id == receipt_cloud_id
            or not prints_this_tip(slip, receipt)
        ):
            continue
        members = cloud_members(slip.cloud_id)
        if any(
            m.bundle_type in _RECEIPT_TYPES
            and _registrations_conflict(slip, m)
            and _printed_tip_pays(slip, m)
            for m in members
        ):
            candidates.append(slip)
    if len(candidates) != 1:
        return None
    slip = candidates[0]

    for other in existing_bundles:  # another own receipt could take it
        if (
            other.bundle_id == receipt.bundle_id
            or other.bundle_type not in _RECEIPT_TYPES
            or other.cloud_id in (None, receipt_cloud_id)
            or not prints_this_tip(slip, other)
        ):
            continue
        if not any(
            m.bundle_type == BundleType.PAYMENT_RECORD
            for m in cloud_members(other.cloud_id or "")
        ):
            return None
    return slip


def _receipt_copy(a: BundleSummary, b: BundleSummary) -> bool:
    """Two photos of one receipt: the same total, day and minute (within the
    same-type window), or one of them prints no time."""
    if a.bundle_type not in _RECEIPT_TYPES or b.bundle_type not in _RECEIPT_TYPES:
        return False
    if a.amount is None or b.amount is None:
        return False
    if abs(a.amount - b.amount) > _AMOUNT_TOLERANCE or a.currency != b.currency:
        return False
    if a.event_date is None or a.event_date != b.event_date:
        return False
    ma = _parse_hhmm(a.event_time) if a.event_time else None
    mb = _parse_hhmm(b.event_time) if b.event_time else None
    return ma is None or mb is None or abs(ma - mb) <= _SAME_TYPE_TIME_TOLERANCE_MIN


def _copy_of(a: BundleSummary, b: BundleSummary) -> bool:
    """``b`` is ``a`` itself or another photo of the same document."""
    return a.bundle_id == b.bundle_id or _slip_copy(a, b) or _receipt_copy(a, b)


def find_split_tip_partner(
    bundle: BundleSummary,
    cloud_id: str,
    existing_bundles: list[BundleSummary],
    cloud_members: Callable[[str], list[BundleSummary]],
) -> str | None:
    """The cloud holding the other half of a tipped purchase split in two.

    A bill and the card slip paying it plus a tip (``tip_between``) sit in two
    clouds when each half joined a photo of itself first: a re-ingested slip
    matches its own copy exactly, and that real match keeps the weaker tip
    match out (``_resolve_tips``). So do a bill paid partly in cash and the
    slip of its card part, when the photo that shows the parts came last.
    Returns the other cloud when all hold:

    - the bundle's cloud holds only the bundle and photos of it (at least two
      documents: a cloud of one is formation's own decision);
    - exactly one other cloud offers a tip, and it holds only photos of one
      document of the partner kind (receipts for a slip, slips for a receipt);
    - no partner of the same amount is on offer, no third cloud of the
      bundle's kind pairs with that partner, and no two registrations differ.
    """
    if bundle.bundle_type == BundleType.PAYMENT_RECORD:
        partner_kind: tuple[BundleType, ...] = _RECEIPT_TYPES
    elif bundle.bundle_type in _RECEIPT_TYPES:
        partner_kind = (BundleType.PAYMENT_RECORD,)
    else:
        return None
    own = cloud_members(cloud_id)
    if len(own) < 2 or not all(_copy_of(bundle, m) for m in own):
        return None
    offers: set[str] = set()
    for e in existing_bundles:
        if e.cloud_id is None or e.cloud_id == cloud_id:
            continue
        found = tip_between(bundle, e)
        if found is None:
            continue
        if found[0] <= 0 and not _can_pay_a_part(bundle, e):
            return None  # a partner of the same amount: no tip guessing
        offers.add(e.cloud_id)
    if len(offers) != 1:
        return None
    other_id = next(iter(offers))
    other = cloud_members(other_id)
    if not other or not all(m.bundle_type in partner_kind for m in other):
        return None
    if not all(_copy_of(other[0], m) for m in other):
        return None
    if any(_registrations_conflict(a, b) for a in own for b in other):
        return None
    rivals = {
        e.cloud_id
        for e in existing_bundles
        if e.cloud_id not in (None, cloud_id, other_id)
        and e.bundle_type not in partner_kind
        and any(
            (t := tip_between(e, p)) is not None and (t[0] > 0 or _can_pay_a_part(e, p))
            for p in other
        )
    }
    return None if rivals else other_id


def cloud_tip(members: list[BundleSummary]) -> tuple[Decimal, str] | None:
    """``(tip, slip bundle id)`` a cloud's purchase still needs a Tip item for.

    A cloud holding a receipt (photos of one) and a card slip that pays it
    plus a tip (``tip_between``) lists the tip as an item of the slip, so the
    purchase's items add up to what was paid. None when a member already
    carries the Tip item (each slip of a bill with several card parts has its own), when the receipts disagree on the total, or when no
    slip pays more than the receipt. The lowest slip bundle id gets it, so
    the choice does not depend on the order the bundles were placed.
    """
    receipts = [m for m in members if m.bundle_type in _RECEIPT_TYPES]
    tipped = [m for m in members if m.has_tip_item]
    if tipped and (
        any(m in receipts for m in tipped) or not any(r.split_cards for r in receipts)
    ):
        return None
    slips = sorted(
        (
            m
            for m in members
            if m.bundle_type == BundleType.PAYMENT_RECORD
            # one tip per payment: not for a photo or a copy of a tipped slip
            and not any(
                _slip_copy(m, t) or (m.amount, m.tip) == (t.amount, t.tip)
                for t in tipped
            )
        ),
        key=lambda m: m.bundle_id,
    )
    if not receipts or not slips:
        return None
    if not all(_receipt_copy(receipts[0], r) for r in receipts):
        return None
    # Photos of one bill can disagree on its payments: any of them may show the
    # card part the slip pays.
    for slip in slips:
        for receipt in receipts:
            found = tip_between(slip, receipt)
            if found is not None and found[0] > 0:
                return found[0], slip.bundle_id
    return None
