"""Duplicate-fact detection and safe merging.

A single transaction can be ingested more than once (an archive copy plus a
later reprocess, or two photos of the same receipt). Cloud formation does not
always merge them — most often because OCR variance in the vendor registration
ID (``300108234`` vs ``30010823A``) keeps the twin out of the candidate set —
leaving two facts for one transaction.

This module finds those duplicate groups and resolves them *safely*. The hard
lesson behind the safety gate: grouping on extracted ``(vendor, date, total)``
alone false-merges when an extraction is wrong. A mis-read receipt once landed
on the same ``2025-12-29 / 85.10`` signature as a genuinely different receipt
and the two were merged, deleting the real one.

So a candidate pair is auto-merged **only** when an independent signal
corroborates that they are the same physical transaction:

* one twin has zero line items (a poor/empty extraction), and is not a card
  slip, OR
* their item *price multisets* substantially overlap on at least two distinct
  prices.

Both also require the event times, when both are known, to be within a few
minutes: a second purchase of the same single item at the same shop hours later
is not a duplicate. A perceptual-hash match is *not* a signal: dHash collides
for white-paper phone photos of different receipts (measured on prod: 2,387 of
2,402 pairs within distance 6 were different receipts). It only annotates a
REVIEW reason.

Price overlap is the workhorse: item *names* are garbled differently by OCR on
each scan (``bazania`` vs ``bazanta``), but the printed prices are stable. On
the confirmed regression pairs the price overlap is 0.71 and 1.00; on the known
false pair it is 0.08 — so a 0.5 threshold separates them cleanly. Anything that
does not clear the gate is flagged ``REVIEW`` rather than merged.

Resolving a MERGE never deletes a purchase or a slip: by default the redundant
twin's documents are attached to the keeper's cloud (both photos stay on one
fact) and only the redundant fact row is dropped. Deleting the redundant
document chain is an explicit opt-in (``delete_redundant=True``).
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Iterable

from alibi.db.connection import DatabaseManager
from alibi.identities.matching import _strip_country_prefix
from alibi.normalizers.vendors import normalize_vendor_slug

# ---------------------------------------------------------------------------
# Tunables (calibrated on the corpus regression pairs)
# ---------------------------------------------------------------------------

# Min Jaccard overlap of the two item price multisets to call a pair duplicates.
PRICE_OVERLAP_THRESHOLD = 0.5

# Max Hamming distance between two 64-bit dHash strings to treat two photos as
# a duplicate-photo *candidate* (the readings must then agree, see
# find_duplicate_photos) or to note similar photos in a REVIEW reason.
PHASH_MAX_DISTANCE = 6

# Two twins with known event times more than this many minutes apart are two
# purchases, whatever their items look like.
MAX_TIME_GAP_MINUTES = 5

# A price-overlap MERGE needs at least this many distinct prices in common: a
# one-item receipt's overlap equals its bucket key and corroborates nothing.
MIN_SHARED_DISTINCT_PRICES = 2

# Min SequenceMatcher ratio for two vendor registration IDs to be "compatible"
# (tolerates a one-character OCR slip). Mirrors formation's fuzzy key threshold.
_VENDOR_KEY_FUZZY_THRESHOLD = 0.85

# Min length for a normalized vendor-name substring containment match.
_MIN_VENDOR_SUBSTRING = 4


# ---------------------------------------------------------------------------
# Pure helpers — price multiset overlap and perceptual-hash distance
# ---------------------------------------------------------------------------


def _round_price(value: Any) -> Decimal | None:
    """Coerce a price (Decimal/float/str) to 2dp Decimal, or None."""
    if value is None:
        return None
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"))
    except InvalidOperation, ValueError:
        return None


def price_multiset(prices: Iterable[Any]) -> "collections.Counter[Decimal]":
    """Build a Counter of 2dp prices, dropping None/unparseable values."""
    counter: collections.Counter[Decimal] = collections.Counter()
    for p in prices:
        rp = _round_price(p)
        if rp is not None:
            counter[rp] += 1
    return counter


def price_multiset_overlap(prices_a: Iterable[Any], prices_b: Iterable[Any]) -> float:
    """Jaccard overlap of two price multisets (intersection / union by count).

    Robust to OCR name garbling because prices survive OCR far better than
    non-Latin item names. Returns 0.0 when either side has no priced items.
    """
    ca = price_multiset(prices_a)
    cb = price_multiset(prices_b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / union if union else 0.0


def hamming_distance(h1: str | None, h2: str | None) -> int | None:
    """Bit-level Hamming distance between two equal-length hex hash strings.

    Returns None when either hash is missing or they are not comparable
    (different length / not valid hex).
    """
    if not h1 or not h2 or len(h1) != len(h2):
        return None
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except ValueError:
        return None


def phash_near_match(
    hashes_a: Iterable[str | None],
    hashes_b: Iterable[str | None],
    max_distance: int = PHASH_MAX_DISTANCE,
) -> bool:
    """True if any cross pair of perceptual hashes is within ``max_distance``."""
    la = [h for h in hashes_a if h]
    lb = [h for h in hashes_b if h]
    for ha in la:
        for hb in lb:
            d = hamming_distance(ha, hb)
            if d is not None and d <= max_distance:
                return True
    return False


# ---------------------------------------------------------------------------
# Vendor compatibility (candidate gating — broad on purpose)
# ---------------------------------------------------------------------------


def vendors_compatible(
    vendor_a: str | None,
    key_a: str | None,
    vendor_b: str | None,
    key_b: str | None,
) -> bool:
    """Whether two facts could be the same vendor despite OCR variance.

    Deliberately permissive: registration-ID fuzzy match (one-char OCR slip),
    country-prefix-insensitive key equality, or normalized-name equality /
    substring containment. The duplicate *decision* gate does the real safety
    work; this only decides whether a pair is worth gating at all.
    """
    ka = (key_a or "").upper().replace(" ", "")
    kb = (key_b or "").upper().replace(" ", "")
    if ka and kb:
        if ka == kb:
            return True
        if _strip_country_prefix(ka) == _strip_country_prefix(kb):
            return True
        if SequenceMatcher(None, ka, kb).ratio() >= _VENDOR_KEY_FUZZY_THRESHOLD:
            return True
        # Two clearly different registration IDs => different vendors.
        return False

    na = normalize_vendor_slug(vendor_a or "")
    nb = normalize_vendor_slug(vendor_b or "")
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(shorter) >= _MIN_VENDOR_SUBSTRING and shorter in longer


# ---------------------------------------------------------------------------
# Duplicate decision gate
# ---------------------------------------------------------------------------


class DuplicateVerdict(str, Enum):
    """Outcome of comparing two candidate-duplicate facts."""

    MERGE = "merge"  # Safe to auto-merge (corroborated)
    REVIEW = "review"  # Looks like a dup but needs a human glance


@dataclass
class FactDupInfo:
    """Minimal fact view needed to decide and act on a duplicate."""

    fact_id: str
    cloud_id: str
    vendor: str | None
    vendor_key: str | None
    event_date: str | None
    event_time: str | None
    total_amount: Decimal | None
    currency: str | None
    n_items: int
    item_prices: list[Any] = field(default_factory=list)
    # Items the owner confirmed (enrichment_source = 'user_confirmed'); a merge
    # must never drop them.
    n_confirmed: int = 0
    perceptual_hashes: list[str | None] = field(default_factory=list)
    # Bundle types of the fact's cloud ("basket", "payment_record", ...).
    bundle_types: list[str] = field(default_factory=list)

    @property
    def is_card_slip(self) -> bool:
        """True when every bundle is a card slip (payment_record)."""
        return bool(self.bundle_types) and all(
            t == "payment_record" for t in self.bundle_types
        )

    @property
    def has_card_slip(self) -> bool:
        return "payment_record" in self.bundle_types


def _minutes(value: str | None) -> int | None:
    """Minutes since midnight of an ``HH:MM[:SS]`` string, or None."""
    parts = str(value or "").strip().split(":")
    if len(parts) < 2:
        return None
    try:
        hours, minutes = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hours < 24 and 0 <= minutes < 60):
        return None
    return hours * 60 + minutes


def decide_duplicate(
    a: FactDupInfo,
    b: FactDupInfo,
    *,
    price_threshold: float = PRICE_OVERLAP_THRESHOLD,
    max_time_gap: int = MAX_TIME_GAP_MINUTES,
    min_shared_prices: int = MIN_SHARED_DISTINCT_PRICES,
) -> tuple[DuplicateVerdict, str]:
    """Decide whether two candidate-duplicate facts may be auto-merged.

    Returns (verdict, reason). MERGE only when an independent signal
    corroborates the duplicate; otherwise REVIEW. A perceptual-hash match is
    never a signal (it only annotates the REVIEW reason).
    """
    ta, tb = _minutes(a.event_time), _minutes(b.event_time)
    if ta is not None and tb is not None and abs(ta - tb) > max_time_gap:
        return (
            DuplicateVerdict.REVIEW,
            f"event times {abs(ta - tb)} min apart (> {max_time_gap})",
        )

    if a.n_items == 0 or b.n_items == 0:
        empty = [f for f in (a, b) if f.n_items == 0]
        if any(f.is_card_slip for f in empty):
            return (
                DuplicateVerdict.REVIEW,
                "zero-item card-slip twin (join the clouds, do not delete)",
            )
        return DuplicateVerdict.MERGE, "zero-item twin"

    overlap = price_multiset_overlap(a.item_prices, b.item_prices)
    shared = set(price_multiset(a.item_prices) & price_multiset(b.item_prices))
    similar = phash_near_match(a.perceptual_hashes, b.perceptual_hashes)
    hint = "; photos look alike" if similar else ""
    if overlap >= price_threshold:
        if len(shared) >= min_shared_prices:
            return DuplicateVerdict.MERGE, f"price overlap {overlap:.2f}"
        return (
            DuplicateVerdict.REVIEW,
            f"price overlap {overlap:.2f} on {len(shared)} distinct price(s) "
            f"(< {min_shared_prices}){hint}",
        )

    return (
        DuplicateVerdict.REVIEW,
        f"price overlap {overlap:.2f} < {price_threshold}{hint}",
    )


# ---------------------------------------------------------------------------
# Collapse helper — pick item atoms from non-duplicate bundles
# ---------------------------------------------------------------------------


@dataclass
class _ItemBundle:
    """An item-bearing bundle viewed for duplicate-photo de-duplication."""

    atoms: list[dict[str, Any]]
    prices: "collections.Counter[Decimal]"
    signature: "_BundleSignature | None"
    # Distance of this bundle's priced item sum from its own stated total.
    # The faithful transcription of a duplicate photo is the one whose items
    # sum nearest the printed total; ``None`` when the total is unknown.
    coverage_distance: Decimal | None

    @property
    def n_items(self) -> int:
        return len(self.atoms)

    @property
    def n_confirmed(self) -> int:
        """Item atoms a person confirmed (a ``confirmed`` mapping in the YAML)."""
        return sum(1 for a in self.atoms if a.get("data", {}).get("confirmed"))


@dataclass(frozen=True)
class _BundleSignature:
    """A bundle's receipt identity — vendor slug + total, with an optional date.

    The date is corroborating only: a duplicate photo sometimes loses its date
    to OCR, so it may be ``None``. Two signatures with *conflicting* dates are
    never the same receipt; missing dates simply do not contradict.
    """

    vendor_slug: str
    total: Decimal
    event_date: str | None


def _atom_type(atom: dict[str, Any]) -> str:
    """Normalize an atom's type to its string value (enum or str accepted)."""
    t = atom.get("atom_type", "")
    return str(getattr(t, "value", t))


def _bundle_total(bundle: dict[str, Any]) -> Decimal | None:
    """The bundle's printed total (the ``total`` semantic amount atom)."""
    for atom in bundle.get("atoms", []):
        if _atom_type(atom) == "amount":
            data = atom.get("data", {})
            if data.get("semantic_type") == "total":
                return _round_price(data.get("value"))
    return None


def _bundle_date(bundle: dict[str, Any]) -> str | None:
    """The bundle's event date (YYYY-MM-DD) from its datetime atom."""
    for atom in bundle.get("atoms", []):
        if _atom_type(atom) == "datetime":
            value = str(atom.get("data", {}).get("value", "")).strip()
            if len(value) >= 10:
                return value[:10]
    return None


def _bundle_vendor_slug(bundle: dict[str, Any]) -> str | None:
    """The bundle's normalized vendor slug, from its vendor atom."""
    for atom in bundle.get("atoms", []):
        if _atom_type(atom) == "vendor":
            slug = normalize_vendor_slug(atom.get("data", {}).get("name") or "")
            return slug or None
    return None


def _bundle_signature(bundle: dict[str, Any]) -> _BundleSignature | None:
    """A bundle's identity (vendor + total, optional date), or None.

    Requires a vendor and a printed total; the date is optional corroboration.
    """
    slug = _bundle_vendor_slug(bundle)
    total = _bundle_total(bundle)
    if slug and total is not None:
        return _BundleSignature(
            vendor_slug=slug, total=total, event_date=_bundle_date(bundle)
        )
    return None


def _same_receipt(a: _BundleSignature, b: _BundleSignature) -> bool:
    """Whether two bundle signatures denote the same physical receipt.

    Same printed total, a compatible vendor (equal slug, or one a >= 4-char
    substring of the other for OCR variants like "LIDL" / "LIDL Cyprus"), and
    dates that do not conflict (equal, or at least one missing). This catches
    duplicate photos whose OCR prices diverged too far for price overlap and
    whose images differ too much for a perceptual-hash match.

    Same-vendor/same-total baskets from *different* days are not merged here —
    but they no longer share a cloud either: formation vetoes same-type merges
    across a date gap, so a surviving multi-basket cloud is same-date (or
    date-incomplete) by construction.
    """
    if a.total != b.total:
        return False
    if a.event_date and b.event_date and a.event_date != b.event_date:
        return False
    sa, sb = a.vendor_slug, b.vendor_slug
    if sa == sb:
        return True
    shorter, longer = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    return len(shorter) >= 4 and shorter in longer


def select_item_atoms(
    bundles: list[dict[str, Any]],
    *,
    price_threshold: float = PRICE_OVERLAP_THRESHOLD,
) -> list[dict[str, Any]]:
    """Choose which bundles' item atoms to use when collapsing a cloud.

    Complementary bundles (a basket plus its card slip) contribute distinct
    information and are all kept. But two *duplicate* baskets — the same receipt
    scanned twice, which a broadened formation candidate set now merges into one
    cloud — would otherwise double the line items. Among item-bearing bundles,
    keep one per physical receipt and drop the duplicates.

    A later bundle is a duplicate of an already-kept one when **either** their
    item price multisets overlap (>= ``price_threshold``) **or** they share a
    ``(vendor, date, total)`` signature. The signature catches duplicate photos
    whose OCR prices diverged so far that price overlap alone fails (e.g. one
    photo read 56.22 as a single line, the other as seventeen) and whose images
    differ too much in resolution for a perceptual-hash match.

    Keeper choice favours the faithful transcription: among duplicates, the
    bundle whose priced items sum nearest its printed total is kept (most items
    breaks ties, or stands in when the total is unknown).

    Returns the flat list of item atoms to feed to item extraction.
    """
    # Bundles that carry at least one item atom. Each atom is tagged with its
    # source bundle so downstream de-duplication can keep within-bundle repeats
    # while collapsing cross-bundle duplicates.
    item_bundles: list[_ItemBundle] = []
    tip_atoms: list[dict[str, Any]] = []
    for b in bundles:
        bundle_id = b.get("bundle_id")
        atoms = [
            {**a, "_bundle_id": bundle_id}
            for a in b.get("atoms", [])
            if _is_item_atom(a)
            and not _is_slip_junk_item(b, a)
            and not a.get("data", {}).get("excluded")
        ]
        # A card slip's tip item (v2_store.add_tip_atom) is never a duplicate
        # of a receipt line: it is kept whatever the photos look like.
        tip_atoms.extend(a for a in atoms if a.get("data", {}).get("tip"))
        atoms = [a for a in atoms if not a.get("data", {}).get("tip")]
        if not atoms:
            continue
        prices = price_multiset(a.get("data", {}).get("total_price") for a in atoms)
        total = _bundle_total(b)
        coverage_distance = (
            abs(sum(prices.elements(), Decimal("0")) - total)
            if total is not None
            else None
        )
        item_bundles.append(
            _ItemBundle(
                atoms=atoms,
                prices=prices,
                signature=_bundle_signature(b),
                coverage_distance=coverage_distance,
            )
        )

    # Keeper-best first: smallest coverage distance, then the photo carrying
    # confirmed lines (equal transcriptions: the person's work survives), then
    # most items. Bundles with an unknown total (distance None) sort after,
    # ranked the same way, which preserves the legacy "keep the richest"
    # behaviour. Confirmation never outranks a better transcription.
    _far = Decimal("Infinity")
    item_bundles.sort(
        key=lambda ib: (
            ib.coverage_distance if ib.coverage_distance is not None else _far,
            -ib.n_confirmed,
            -ib.n_items,
        )
    )

    if len(item_bundles) <= 1:
        # Fast path: nothing to dedup — keep every item atom.
        return [a for ib in item_bundles for a in ib.atoms] + tip_atoms

    kept: list[_ItemBundle] = []
    dropped: list[_ItemBundle] = []
    for ib in item_bundles:
        is_duplicate = False
        for keeper in kept:
            union = sum((ib.prices | keeper.prices).values())
            inter = sum((ib.prices & keeper.prices).values())
            price_dup = bool(union) and inter / union >= price_threshold
            signature_dup = (
                ib.signature is not None
                and keeper.signature is not None
                and _same_receipt(ib.signature, keeper.signature)
            )
            if price_dup or signature_dup:
                is_duplicate = True
                break
        if is_duplicate:
            dropped.append(ib)
        else:
            kept.append(ib)

    _carry_confirmations(kept, dropped)
    return [a for ib in kept for a in ib.atoms] + tip_atoms


def _carry_confirmations(kept: list[_ItemBundle], dropped: list[_ItemBundle]) -> None:
    """Move a person's confirmation from a dropped duplicate photo to the kept one.

    A confirmed line of a dropped photo is matched to an unconfirmed line of a
    kept photo with the same name and total (else the same total and one close
    name). Each kept line takes one confirmation, so two same-name same-price
    lines get only as many as were confirmed. The kept atom is replaced by a
    copy carrying the ``confirmed`` mapping and the values it names; a line
    that matches nothing is not invented.
    """
    pool = [(ib, i) for ib in kept for i in range(len(ib.atoms))]
    for gone in dropped:
        for atom in gone.atoms:
            data = atom.get("data", {})
            confirmed = data.get("confirmed")
            if not confirmed:
                continue
            target = _matching_atom(data, pool)
            if target is None:
                continue
            ib, i = target
            pool.remove(target)
            carried = {**ib.atoms[i].get("data", {}), "confirmed": dict(confirmed)}
            for name in ("brand", "category"):
                if name in confirmed:
                    if confirmed[name]:
                        carried[name] = confirmed[name]
                    else:
                        carried.pop(name, None)
            ib.atoms[i] = {**ib.atoms[i], "data": carried}


def _matching_atom(
    data: dict[str, Any], pool: list[tuple[_ItemBundle, int]]
) -> tuple[_ItemBundle, int] | None:
    """The unconfirmed kept line that is this confirmed line, or None."""

    def key(d: dict[str, Any]) -> str:
        return str(d.get("name") or "").strip().casefold()

    def total(d: dict[str, Any]) -> Decimal | None:
        try:
            return Decimal(str(d.get("total_price"))).quantize(Decimal("0.01"))
        except InvalidOperation, ValueError:
            return None

    want = total(data)
    if want is None:
        return None
    free = [
        (ib, i)
        for ib, i in pool
        if not ib.atoms[i].get("data", {}).get("confirmed")
        and total(ib.atoms[i].get("data", {})) == want
    ]
    same = [(ib, i) for ib, i in free if key(ib.atoms[i]["data"]) == key(data)]
    if same:
        return same[0]
    close = [
        (ib, i) for ib, i in free if _names_similar(key(ib.atoms[i]["data"]), key(data))
    ]
    return close[0] if len(close) == 1 else None


def _names_similar(a: str, b: str) -> bool:
    """Item names that are one line read twice (a cut or garbled spelling)."""
    if not a or not b:
        return False
    return (
        a.startswith(b)
        or b.startswith(a)
        or (SequenceMatcher(None, a, b).ratio() >= 0.75)
    )


# AtomType.ITEM may surface as the enum or its "item" value depending on the
# call site; accept either when scanning atoms.
try:  # pragma: no cover - trivial import guard
    from alibi.db.models import AtomType as _AtomType

    _ITEM_ATOM_TYPES: tuple[Any, ...] = (_AtomType.ITEM, _AtomType.ITEM.value)
except Exception:  # pragma: no cover
    _ITEM_ATOM_TYPES = ("item",)


def _is_item_atom(atom: dict[str, Any]) -> bool:
    return atom.get("atom_type") in _ITEM_ATOM_TYPES


def _is_slip_junk_item(bundle: dict[str, Any], atom: dict[str, Any]) -> bool:
    """A card slip's artifact "item" (commission line, amount row, bank text).

    Only on a payment_record bundle and only when the name is junk by the
    pipeline's own predicate: a one-item purchase typed payment_record keeps
    its real product, and a tip atom has a real name.
    """
    if bundle.get("bundle_type") != "payment_record":
        return False
    from alibi.processing.pipeline import ProcessingPipeline

    return ProcessingPipeline._is_slip_junk_name(
        str(atom.get("data", {}).get("name") or "")
    )


# ---------------------------------------------------------------------------
# Group discovery over the live fact table
# ---------------------------------------------------------------------------


def _load_fact_info(db: DatabaseManager, fact_row: dict[str, Any]) -> FactDupInfo:
    """Hydrate a FactDupInfo with item prices and document perceptual hashes."""
    fid = fact_row["id"]
    cloud_id = fact_row["cloud_id"]
    item_rows = db.fetchall(
        "SELECT total_price, enrichment_source FROM fact_items WHERE fact_id = ?",
        (fid,),
    )
    prices = [r["total_price"] for r in item_rows]
    n_confirmed = sum(
        1 for r in item_rows if r["enrichment_source"] == "user_confirmed"
    )
    phash_rows = db.fetchall(
        "SELECT DISTINCT d.perceptual_hash FROM documents d "
        "JOIN bundles b ON b.document_id = d.id "
        "WHERE b.cloud_id = ? AND d.perceptual_hash IS NOT NULL",
        (cloud_id,),
    )
    type_rows = db.fetchall(
        "SELECT DISTINCT bundle_type FROM bundles WHERE cloud_id = ?", (cloud_id,)
    )
    total = _round_price(fact_row["total_amount"])
    return FactDupInfo(
        fact_id=fid,
        cloud_id=cloud_id,
        vendor=fact_row["vendor"],
        vendor_key=fact_row["vendor_key"],
        event_date=fact_row["event_date"],
        event_time=fact_row["event_time"],
        total_amount=total,
        currency=fact_row["currency"],
        n_items=len(prices),
        item_prices=prices,
        n_confirmed=n_confirmed,
        perceptual_hashes=[r["perceptual_hash"] for r in phash_rows],
        bundle_types=[r["bundle_type"] for r in type_rows],
    )


def _components(facts: list[FactDupInfo]) -> list[list[FactDupInfo]]:
    """Group facts in one (date, amount, currency) bucket by vendor compatibility.

    Builds connected components over the "could be the same vendor" relation so a
    chain of OCR-variant keys (A~B, B~C) stays in one candidate group.
    """
    n = len(facts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if vendors_compatible(
                facts[i].vendor,
                facts[i].vendor_key,
                facts[j].vendor,
                facts[j].vendor_key,
            ):
                parent[find(i)] = find(j)

    groups: dict[int, list[FactDupInfo]] = {}
    for i, f in enumerate(facts):
        groups.setdefault(find(i), []).append(f)
    return [g for g in groups.values() if len(g) > 1]


def find_duplicate_groups(db: DatabaseManager) -> list[list[FactDupInfo]]:
    """Find candidate-duplicate fact groups.

    A candidate group shares an exact ``(event_date, total_amount, currency)``
    signature and a compatible vendor. Exact amount/date is just the *join* key;
    a wrong extraction can share it by coincidence, so the safety call is left to
    :func:`decide_duplicate`, not to the grouping.
    """
    buckets = db.fetchall(
        "SELECT event_date, total_amount, currency FROM facts "
        "WHERE total_amount IS NOT NULL "
        "GROUP BY event_date, total_amount, currency HAVING COUNT(*) > 1",
        (),
    )

    groups: list[list[FactDupInfo]] = []
    for bucket in buckets:
        rows = db.fetchall(
            "SELECT id, cloud_id, vendor, vendor_key, event_date, event_time, "
            "total_amount, currency FROM facts "
            "WHERE total_amount = ? AND currency = ? "
            "AND (event_date = ? OR (event_date IS NULL AND ? IS NULL))",
            (
                bucket["total_amount"],
                bucket["currency"],
                bucket["event_date"],
                bucket["event_date"],
            ),
        )
        facts = [_load_fact_info(db, dict(r)) for r in rows]
        groups.extend(_components(facts))
    return groups


# ---------------------------------------------------------------------------
# Document-level duplicate-PHOTO detection (proactive, read-only)
# ---------------------------------------------------------------------------


@dataclass
class DuplicatePhoto:
    """A document that is part of a duplicate-photo pair."""

    document_id: str
    file_path: str | None
    perceptual_hash: str | None
    cloud_id: str | None  # the doc's cloud (via its bundle), if assigned
    fact_id: str | None  # the collapsed fact for that cloud, if any


@dataclass
class DuplicatePhotoGroup:
    """Two documents that are photos of one receipt (a pair, never a chain)."""

    documents: list[DuplicatePhoto] = field(default_factory=list)
    evidence: str = ""  # why the pair is trusted: same file or agreeing readings

    @property
    def distinct_clouds(self) -> set[str]:
        return {d.cloud_id for d in self.documents if d.cloud_id}

    @property
    def collapsed_together(self) -> bool:
        """True when every document already resolves to one shared cloud.

        Such a pair is benign: formation/dedup already merged the duplicate.
        A pair spanning several clouds (or with unassigned documents) is the
        actionable case: the same receipt produced separate, un-merged facts.
        """
        clouds = {d.cloud_id for d in self.documents}
        return len(clouds) == 1 and None not in clouds


def _document_reading(raw: Any) -> tuple[str, dict[str, Any]]:
    """The stored OCR text and the YAML anchors (total, date, time) of a document."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return "", {}
    if not isinstance(raw, dict):
        return "", {}
    text = raw.get("raw_text") or ""
    return (text if isinstance(text, str) else ""), raw


def _readings_agree(
    a: tuple[str, dict[str, Any]], b: tuple[str, dict[str, Any]]
) -> bool:
    """Whether two stored readings describe one document, checked both ways."""
    from alibi.matching.same_document import compare

    if not a[0] or not b[0]:
        return False
    return compare(a[0], b[0], a[1]).same and compare(b[0], a[0], b[1]).same


def find_duplicate_photos(
    db: DatabaseManager,
    max_distance: int = PHASH_MAX_DISTANCE,
) -> list[DuplicatePhotoGroup]:
    """List pairs of documents that are photos of the same receipt (read-only).

    A pair is reported when the two documents have the same file hash, or their
    perceptual hashes are within ``max_distance`` *and* their stored OCR
    readings agree (``same_document.compare``: total, date and time anchors,
    no foreign dates, enough shared facts). A dHash near-match alone is not
    evidence: on prod 2,387 of 2,402 pairs within distance 6 were different
    receipts. Pairs are never chained into groups, so one lookalike cannot
    pull unrelated receipts into a cluster.

    Most actionable first: pairs spanning several clouds, then the rest.
    """
    rows = db.fetchall(
        "SELECT d.id AS id, d.file_path AS file_path, d.file_hash AS file_hash, "
        "       d.perceptual_hash AS perceptual_hash, "
        "       d.raw_extraction AS raw_extraction, "
        "       (SELECT b.cloud_id FROM bundles b "
        "        WHERE b.document_id = d.id AND b.cloud_id IS NOT NULL "
        "        LIMIT 1) AS cloud_id "
        "FROM documents d",
        (),
    )
    docs = [dict(r) for r in rows]
    n = len(docs)
    if n < 2:
        return []

    readings: dict[int, tuple[str, dict[str, Any]]] = {}

    def reading(i: int) -> tuple[str, dict[str, Any]]:
        if i not in readings:
            readings[i] = _document_reading(docs[i]["raw_extraction"])
        return readings[i]

    pairs: list[tuple[int, int, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            same_file = bool(docs[i]["file_hash"]) and (
                docs[i]["file_hash"] == docs[j]["file_hash"]
            )
            if same_file:
                pairs.append((i, j, "same file"))
                continue
            d = hamming_distance(docs[i]["perceptual_hash"], docs[j]["perceptual_hash"])
            if d is None or d > max_distance:
                continue
            if _readings_agree(reading(i), reading(j)):
                pairs.append((i, j, f"readings agree, photo distance {d}"))

    # Resolve each cloud's collapsed fact once.
    fact_by_cloud: dict[str, str] = {}
    for cloud_id in {d["cloud_id"] for d in docs if d["cloud_id"]}:
        fact = db.fetchone(
            "SELECT id FROM facts WHERE cloud_id = ? LIMIT 1", (cloud_id,)
        )
        if fact:
            fact_by_cloud[cloud_id] = fact["id"]

    def photo(i: int) -> DuplicatePhoto:
        doc = docs[i]
        return DuplicatePhoto(
            document_id=doc["id"],
            file_path=doc["file_path"],
            perceptual_hash=doc["perceptual_hash"],
            cloud_id=doc["cloud_id"],
            fact_id=fact_by_cloud.get(doc["cloud_id"]) if doc["cloud_id"] else None,
        )

    groups = [
        DuplicatePhotoGroup(documents=[photo(i), photo(j)], evidence=why)
        for i, j, why in pairs
    ]
    groups.sort(key=lambda g: g.collapsed_together)
    return groups


# ---------------------------------------------------------------------------
# Dedup pass — decide and (optionally) merge
# ---------------------------------------------------------------------------


def _keeper_sort_key(f: FactDupInfo) -> tuple[int, int, int, str]:
    """Owner work first, then richest: owner-confirmed items, most items,
    has-event_time, stable id."""
    return (-f.n_confirmed, -f.n_items, 0 if f.event_time else 1, f.fact_id)


@dataclass
class DedupAction:
    """A single keeper/redundant resolution within a duplicate group."""

    verdict: DuplicateVerdict
    reason: str
    keeper: FactDupInfo
    redundant: FactDupInfo
    applied: bool = False


@dataclass
class DedupReport:
    """Outcome of a dedup pass."""

    resolved: list[DedupAction] = field(default_factory=list)
    review: list[DedupAction] = field(default_factory=list)

    @property
    def resolved_count(self) -> int:
        return len(self.resolved)

    @property
    def review_count(self) -> int:
        return len(self.review)


def dedup_pass(
    db: DatabaseManager, *, apply: bool = False, delete_redundant: bool = False
) -> DedupReport:
    """Find duplicate facts and (optionally) resolve the safe ones.

    Each non-keeper fact in a group is compared against the group's richest
    (keeper) fact. A MERGE verdict resolves the duplicate; REVIEW verdicts are
    reported only.

    By default a MERGE *attaches* the redundant twin's documents to the keeper's
    cloud and drops only the redundant fact row, so both photos (and any card
    slip) stay on one fact and no document is deleted. A pair where either twin
    carries owner-confirmed items keeps those on the keeper (the sort key puts
    that twin first) and is sent to review when both do. With
    ``delete_redundant`` the
    redundant document chain is deleted as well; that is refused (reported for
    review) when the redundant twin holds a card slip the keeper lacks.

    Why the keeper fact is left alone rather than re-collapsed: surgical fact
    edits decouple ``fact_items`` from their bundle's item atoms (a fixed fact
    can have many items over a bundle with one stale atom). Re-collapsing such
    a keeper would regenerate items from the stale atoms and silently lose the
    correction.

    Idempotent: a clean corpus yields an empty report. ``apply=False`` mutates
    nothing.
    """
    report = DedupReport()
    for group in find_duplicate_groups(db):
        ordered = sorted(group, key=_keeper_sort_key)
        keeper = ordered[0]
        for redundant in ordered[1:]:
            verdict, reason = decide_duplicate(keeper, redundant)
            if verdict is DuplicateVerdict.MERGE and redundant.n_confirmed:
                # A merge drops the redundant fact's items. The sort key puts
                # the twin with the most owner-confirmed items first, so a
                # confirmed redundant twin means both carry owner work.
                verdict = DuplicateVerdict.REVIEW
                reason = "both twins carry owner-confirmed items"
            if (
                verdict is DuplicateVerdict.MERGE
                and delete_redundant
                and redundant.has_card_slip
                and not keeper.has_card_slip
            ):
                verdict = DuplicateVerdict.REVIEW
                reason = "redundant twin holds a card slip; not deleted"
            action = DedupAction(
                verdict=verdict, reason=reason, keeper=keeper, redundant=redundant
            )
            if verdict is DuplicateVerdict.MERGE:
                if apply:
                    if delete_redundant:
                        _delete_redundant(db, redundant)
                    else:
                        _attach_redundant(db, keeper, redundant)
                    action.applied = True
                report.resolved.append(action)
            else:
                report.review.append(action)
    return report


def _documents_for_cloud(db: DatabaseManager, cloud_id: str) -> list[str]:
    rows = db.fetchall(
        "SELECT DISTINCT d.id FROM documents d "
        "JOIN bundles b ON b.document_id = d.id "
        "WHERE b.cloud_id = ?",
        (cloud_id,),
    )
    return [r["id"] for r in rows]


def _attach_redundant(
    db: DatabaseManager, keeper: FactDupInfo, redundant: FactDupInfo
) -> None:
    """Move the redundant twin's bundles into the keeper's cloud, drop its fact.

    Nothing is deleted but the redundant fact row (and its items) and its now
    empty cloud: both documents stay attached to the keeper's cloud, and the
    keeper fact is not re-collapsed, so its items survive exactly. The pass
    keeps owner-confirmed items on the keeper and sends pairs where both twins
    carry them to review, so no owner work is dropped. The keeper's status is
    re-derived (column only). Annotations
    on the redundant fact move to the keeper fact. A later re-collapse of the
    cloud keeps one basket per physical receipt (``select_item_atoms``).
    """
    from alibi.db import v2_store
    from alibi.services.query import delete_fact

    bundles = db.fetchall(
        "SELECT id FROM bundles WHERE cloud_id = ?", (redundant.cloud_id,)
    )
    for row in bundles:
        v2_store.move_bundle_to_cloud(db, row["id"], keeper.cloud_id)
    v2_store.migrate_fact_annotations(db, redundant.fact_id, keeper.fact_id)
    delete_fact(db, redundant.fact_id)
    _refresh_keeper_status(db, keeper)


def _refresh_keeper_status(db: DatabaseManager, keeper: FactDupInfo) -> None:
    """Re-derive the keeper's status after documents joined its cloud.

    The cloud now holds the twin's documents (one may be flagged for review, or
    a card slip); only the status column is written, never the items.
    """
    from alibi.clouds.review import recomputed_status

    status = recomputed_status(db, keeper.cloud_id, keeper.fact_id)
    if status is None:
        return
    with db.transaction() as cursor:
        cursor.execute(
            "UPDATE facts SET status = ? WHERE id = ? AND status != ?",
            (status.value, keeper.fact_id, status.value),
        )


def _delete_redundant(db: DatabaseManager, redundant: FactDupInfo) -> None:
    """Remove the redundant twin: its source document chain, then its fact/cloud.

    The keeper fact is never touched (no re-collapse), so its items — including
    any surgical corrections — survive intact.
    """
    from alibi.services.query import delete_document, delete_fact

    for doc_id in _documents_for_cloud(db, redundant.cloud_id):
        delete_document(db, doc_id)
    delete_fact(db, redundant.fact_id)
