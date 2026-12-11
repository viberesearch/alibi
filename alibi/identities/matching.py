"""Identity matching and resolution.

Finds identities for extracted vendor names, item names, registration IDs,
and barcodes. Used during:
1. Cloud formation (vendor identity as scoring signal)
2. Display (resolve fact vendor/item to canonical name)
3. New document processing (identity-aware extraction)
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

from alibi.db.connection import DatabaseManager

logger = logging.getLogger(__name__)

# Fuzzy vendor-identity clustering thresholds. These mirror the cloud-formation
# vendor scorer (alibi/clouds/formation.py) so the identity registry and
# formation agree on "same merchant". The registry is stickier than a single
# formation match (it permanently unifies future scans), so EVERY fuzzy match
# here also requires name corroboration — a high VAT similarity alone (which
# could be two businesses with near-sequential registrations) is not enough.
_VAT_FUZZY_THRESHOLD = 0.85  # OCR-typo tolerance on the VAT digits
_VAT_FUZZY_NAME_FLOOR = 0.60  # ...with names that broadly agree
_VAT_CORROBORATED_THRESHOLD = 0.70  # weaker VAT match...
_VAT_CORROBORATED_NAME_FLOOR = 0.85  # ...needs a strong name match
_NAME_ONLY_THRESHOLD = 0.90  # cross-script / OCR-garbled name, VAT missing
_NAME_VAT_CONTRADICTION = 0.40  # block name-only merge if VATs clearly differ
_MIN_FUZZY_SLUG_LEN = 5  # don't fuzzy-match tiny/generic slugs


def find_vendor_identity(
    db: DatabaseManager,
    vendor_name: str | None = None,
    vendor_key: str | None = None,
    registration: str | None = None,
    legal_name: str | None = None,
) -> dict[str, Any] | None:
    """Find a vendor identity by any matching signal.

    Resolution priority (strongest first):
    1. vendor_key match
    2. registration match
    3. exact name match
    4. normalized_name match
    5. legal name / sole-trader match, with corroboration (see
       ``_find_by_legal_name``)
    6. fuzzy VAT / name match

    Passes 3 to 5 skip an identity whose registration IDs all differ from the
    document's. Legal names are stored as ``legal_name`` members, so passes 3
    and 4 only see trade names.

    Returns:
        Identity dict with members, or None.
    """
    identity, _ = _resolve_vendor_identity(
        db, vendor_name, vendor_key, registration, legal_name
    )
    return identity


def exact_vendor_identity_id(
    db: DatabaseManager,
    vendor_key: str | None = None,
    vendor_name: str | None = None,
    legal_name: str | None = None,
) -> str | None:
    """The vendor identity that exact members name, without the fuzzy passes.

    A registration ID (vendor key) wins; otherwise a trade or legal name that
    exactly one identity holds as the owner's decision (``link_vendor_label``).
    Names the system learned by itself never count here: a generic name or a
    card acquirer's name absorbed by one registered merchant would pair other
    shops' slips with it. Read-only. Cloud formation uses it to pair a card
    slip whose terminal label the owner linked to a merchant with that
    merchant's receipt (owner, 2026-12-10).
    """
    from alibi.normalizers.vendors import normalize_vendor_slug

    conn = db.get_connection()
    registration = vendor_key if _bare_registration(vendor_key) else None
    if registration:
        hit = _find_by_member(conn, "vendor", "vendor_key", registration)
        if hit is None:
            hit = _find_by_member(conn, "vendor", "vat_number", registration)
        return str(hit["id"]) if hit else None

    for name in (vendor_name, legal_name):
        if name and name.strip():
            linked = _find_owner_linked_identity(
                conn, name, normalize_vendor_slug(name)
            )
            if linked is not None:
                return str(linked["id"])
    return None


def _resolve_vendor_identity(
    db: DatabaseManager,
    vendor_name: str | None,
    vendor_key: str | None,
    registration: str | None,
    legal_name: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """``find_vendor_identity`` plus the pass that matched ("" when none)."""
    conn = db.get_connection()

    # Try vendor_key (strongest). A noid_ key is a hash of the name, so a match
    # on it is a name match.
    if vendor_key:
        result = _find_by_member(conn, "vendor", "vendor_key", vendor_key)
        if result:
            return result, "vendor_key" if _bare_registration(vendor_key) else "name"

    # Try registration (vat_number > tax_id)
    if registration:
        result = _find_by_member(conn, "vendor", "vat_number", registration)
        if not result:
            result = _find_by_member(conn, "vendor", "tax_id", registration)
        if result:
            return result, "registration"

    if not vendor_name and not legal_name:
        return None, ""

    from alibi.normalizers.vendors import normalize_vendor_slug

    doc_registration = registration or vendor_key
    if vendor_name:
        # Try exact name
        result = _find_by_name_member(conn, "name", vendor_name, doc_registration)
        if result:
            return result, _name_pass_label(result, doc_registration)

        # Try normalized name
        normalized = normalize_vendor_slug(vendor_name)
        if normalized:
            result = _find_by_name_member(
                conn, "normalized_name", normalized, doc_registration
            )
            if result:
                return result, _name_pass_label(result, doc_registration)

    # Legal name / sole trader: the same merchant printed under its brand on
    # one document and under its legal entity on another.
    result = _find_by_legal_name(conn, vendor_name, legal_name, doc_registration)
    if result:
        return result, _name_pass_label(result, doc_registration)

    if not vendor_name:
        return None, ""

    # Fuzzy fallback: catch OCR-variant VATs and cross-script / garbled name
    # variants that the exact passes above miss. This is what the 2026-06 manual
    # vendor-key reconciliation had to fix by hand; clustering them here makes
    # future ingests auto-assign the canonical identity (and, via
    # get_canonical_vendor_key, the canonical vendor_key).
    result = _find_vendor_fuzzy(conn, vendor_name, doc_registration)
    if result:
        return result, (
            "fuzzy_vat" if _vat_corroborates(result, doc_registration) else "name"
        )

    return None, ""


def _name_pass_label(identity: dict[str, Any], registration: str | None) -> str:
    """A name pass counts as a registration link when the tax ids also match."""
    return "registration" if _registration_matches(identity, registration) else "name"


def _vat_corroborates(identity: dict[str, Any], registration: str | None) -> bool:
    """Whether the document's VAT is an OCR variant of one the identity carries."""
    bare = _bare_registration(registration)
    return bool(bare) and any(
        _vat_similarity(bare, known) >= _VAT_CORROBORATED_THRESHOLD
        for known in _registrations(identity)
    )


def _vat_similarity(a: str, b: str) -> float:
    """Similarity of two bare ids; 0 when both pass their check digit and differ.

    Fuzzy id matching exists for OCR misreads, which break the check digit. Two
    valid ids that differ are two vendors, however alike they look.
    """
    from alibi.normalizers.tax_ids import both_checksum_valid

    if a == b:
        return 1.0
    if both_checksum_valid(a, b):
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _resolve_registered_identity(
    db: DatabaseManager,
    vendor_name: str | None,
    vendor_key: str | None,
    registration: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """Find the identity of a document that carries a registration id.

    Only id evidence: vendor_key, VAT/tax id (country prefix ignored), then an
    OCR variant of a VAT confirmed by the name. Name passes do not run, so a
    name-only namesake cannot shadow the registered identity.
    """
    conn = db.get_connection()
    if vendor_key and _bare_registration(vendor_key):
        result = _find_by_member(conn, "vendor", "vendor_key", vendor_key)
        if result:
            return result, "vendor_key"
    if registration:
        for member_type in ("vat_number", "tax_id"):
            result = _find_by_member(conn, "vendor", member_type, registration)
            if result:
                return result, "registration"
    result = _find_vendor_fuzzy(
        conn, vendor_name, registration or vendor_key, require_vat=True
    )
    if result:
        return result, "fuzzy_vat"
    return None, ""


# Passes whose match rests on a registration ID on both sides. Only these may
# link a document to an existing identity; a name match is evidence for cloud
# formation, not identity.
_REGISTRATION_PASSES = frozenset({"vendor_key", "registration", "fuzzy_vat"})
# Sources that are a person's explicit decision, not an automatic name match.
_MANUAL_SOURCES = frozenset({"correction", "user"})


def _find_by_name_member(
    conn: Any, member_type: str, value: str, registration: str | None
) -> dict[str, Any] | None:
    """First vendor identity with this name member whose tax ids do not conflict.

    Two merchants may share a trade name (franchisees, a common word); a
    document whose registration differs from every one the identity carries
    belongs to another merchant.
    """
    rows = conn.execute(
        "SELECT DISTINCT i.id FROM identities i "
        "JOIN identity_members m ON i.id = m.identity_id "
        "WHERE i.entity_type = 'vendor' AND i.active = 1 "
        "AND m.member_type = ? AND m.value = ?",
        (member_type, value),
    ).fetchall()
    for row in rows:
        identity = _hydrate_identity(conn, row["id"])
        if identity is not None and not _registration_conflicts(identity, registration):
            return identity
    return None


_NAME_ONLY_KEY_PREFIX = "NOID_"  # make_vendor_key's name hash, not a tax id


def _registrations(identity: dict[str, Any]) -> list[str]:
    """An identity's registration IDs, upper-case and without country prefix.

    A ``noid_`` vendor_key is a hash of the name, not a registration, and is
    left out.
    """
    return [
        bare
        for m in identity.get("members", [])
        if m["member_type"] in ("vat_number", "tax_id", "vendor_key") and m["value"]
        for bare in (_bare_registration(str(m["value"])),)
        if bare
    ]


def _bare_registration(registration: str | None) -> str:
    """Upper-case registration without spaces or country prefix ("" for noid_)."""
    if not registration:
        return ""
    value = registration.upper().replace(" ", "")
    if value.startswith(_NAME_ONLY_KEY_PREFIX):
        return ""
    return _strip_country_prefix(value)


def _registration_conflicts(identity: dict[str, Any], registration: str | None) -> bool:
    """Whether an identity carries registration IDs that all differ from this one."""
    bare = _bare_registration(registration)
    known = _registrations(identity)
    return bool(bare) and bool(known) and bare not in known


def _registration_matches(identity: dict[str, Any], registration: str | None) -> bool:
    """Whether the identity carries this registration ID."""
    bare = _bare_registration(registration)
    return bool(bare) and bare in _registrations(identity)


def _merchant_slugs(name: str | None) -> set[str]:
    """Slugs of a name, with and without a leading "ИП", usable as a link.

    Payment intermediaries, generic legal names ("ООО", "ИП") and short slugs
    give nothing: they are printed by many merchants.
    """
    from alibi.normalizers.vendors import (
        is_generic_legal_name,
        is_payment_intermediary,
        normalize_vendor_slug,
        strip_sole_trader_prefix,
    )

    if not name or not name.strip():
        return set()
    if is_payment_intermediary(name) or is_generic_legal_name(name):
        return set()
    return {
        slug
        for slug in (
            normalize_vendor_slug(name),
            normalize_vendor_slug(strip_sole_trader_prefix(name)),
        )
        if len(slug) >= _MIN_FUZZY_SLUG_LEN
    }


def _find_by_legal_name(
    conn: Any,
    vendor_name: str | None,
    legal_name: str | None,
    registration: str | None,
) -> dict[str, Any] | None:
    """Find a vendor identity through the legal name or the sole-trader person.

    Names are compared as slugs, with and without a leading "ИП"; payment
    intermediaries and generic names never take part. Identities whose
    registration IDs all differ from ``registration`` are skipped. Otherwise an
    identity is returned when:
    - it carries the document's registration ID (any name signal then links),
    - the trade names match once "ИП" is dropped (as in the normalized-name
      pass), or
    - the document's legal name equals the identity's trade name and the
      identity has a tax id the document lacks.
    The document itself must carry the link: its trade name alone, without a
    tax id, never reaches an identity through that identity's legal name. A
    legal-name or sole-trader match alone never matches.

    This is a lookup (templates, display, search). ``ensure_vendor_identity``
    never links a document to an identity found here: that needs a matching
    registration ID.
    """
    from alibi.normalizers.vendors import (
        is_generic_legal_name,
        is_payment_intermediary,
        sole_trader_names_match,
    )

    doc_trade = _merchant_slugs(vendor_name)
    doc_legal = _merchant_slugs(legal_name)
    doc_people = [
        n.strip()
        for n in (vendor_name, legal_name)
        if n and not is_payment_intermediary(n) and not is_generic_legal_name(n)
    ]
    if not doc_trade and not doc_legal and not doc_people:
        return None

    rows = conn.execute(
        "SELECT i.id AS identity_id, m.member_type, m.value "
        "FROM identities i JOIN identity_members m ON i.id = m.identity_id "
        "WHERE i.entity_type = 'vendor' AND i.active = 1 "
        "AND m.member_type IN ('name', 'normalized_name', 'legal_name')"
    ).fetchall()

    candidates: dict[str, dict[str, Any]] = {}
    for r in rows:
        value = str(r["value"] or "")
        if not value:
            continue
        slot = candidates.setdefault(
            r["identity_id"], {"trade": set(), "legal": set(), "raw": []}
        )
        if r["member_type"] == "normalized_name":
            if len(value) >= _MIN_FUZZY_SLUG_LEN:
                slot["trade"].add(value)
        elif r["member_type"] == "name":
            slot["trade"] |= _merchant_slugs(value)
            slot["raw"].append(value)
        else:
            slot["legal"] |= _merchant_slugs(value)
            slot["raw"].append(value)

    doc_has_registration = bool(_bare_registration(registration))
    for identity_id, known in candidates.items():
        by_trade_name = bool(doc_trade & known["trade"])
        by_doc_legal = bool(doc_legal & known["trade"])
        by_identity_legal = bool(doc_trade & known["legal"])
        by_legal_name = bool(doc_legal & known["legal"])
        by_person = any(
            sole_trader_names_match(n, v) for n in doc_people for v in known["raw"]
        )
        if not (
            by_trade_name
            or by_doc_legal
            or by_identity_legal
            or by_legal_name
            or by_person
        ):
            continue
        identity = _hydrate_identity(conn, identity_id)
        if identity is None or _registration_conflicts(identity, registration):
            continue
        if _registration_matches(identity, registration) or by_trade_name:
            return identity
        if by_doc_legal and _registrations(identity) and not doc_has_registration:
            return identity
    return None


def _find_vendor_fuzzy(
    conn: Any,
    vendor_name: str | None,
    registration: str | None,
    unregistered_only: bool = False,
    require_vat: bool = False,
) -> dict[str, Any] | None:
    """Last-resort fuzzy vendor-identity match.

    Resolves a merchant whose VAT is OCR'd differently scan-to-scan (PAPAS
    10355430K vs 103055400K) or whose name is captured in a different script /
    garbled by OCR, to its existing identity instead of spawning a new one. Every
    rule requires name corroboration (see the module thresholds), so a high VAT
    similarity between two genuinely different businesses won't merge them.

    Returns the hydrated identity dict of the best match, or None.
    """
    from alibi.normalizers.vendors import normalize_vendor_slug

    query_slug = normalize_vendor_slug(vendor_name) if vendor_name else ""
    query_vat = ""
    if registration:
        query_vat = _strip_country_prefix(registration.upper().replace(" ", ""))
    if not query_slug and not query_vat:
        return None

    rows = conn.execute(
        "SELECT i.id AS identity_id, m.member_type, m.value "
        "FROM identities i JOIN identity_members m ON i.id = m.identity_id "
        "WHERE i.entity_type = 'vendor' AND i.active = 1 "
        "AND m.member_type IN "
        "('vat_number', 'tax_id', 'vendor_key', 'normalized_name')"
    ).fetchall()

    # Group each candidate identity's comparable members.
    candidates: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        slot = candidates.setdefault(r["identity_id"], {"vat": [], "slug": []})
        value = str(r["value"]) if r["value"] is not None else ""
        if not value:
            continue
        if r["member_type"] == "normalized_name":
            slot["slug"].append(value)
        else:
            bare = _bare_registration(value)  # "" for a noid_ name hash
            if bare:
                slot["vat"].append(bare)

    best_id: str | None = None
    best_score = 0.0
    from alibi.normalizers.tax_ids import both_checksum_valid

    for identity_id, mem in candidates.items():
        if unregistered_only and mem["vat"]:
            continue
        # A valid id on both sides that differs: another vendor, whatever the
        # name says.
        if query_vat and any(
            v != query_vat and both_checksum_valid(query_vat, v) for v in mem["vat"]
        ):
            continue
        name_ratio = (
            max((SequenceMatcher(None, query_slug, s).ratio() for s in mem["slug"]))
            if query_slug and mem["slug"]
            else 0.0
        )
        vat_ratio = (
            max((_vat_similarity(query_vat, v) for v in mem["vat"]))
            if query_vat and mem["vat"]
            else 0.0
        )
        has_both_vat = bool(query_vat) and bool(mem["vat"])

        by_vat = (
            vat_ratio >= _VAT_FUZZY_THRESHOLD and name_ratio >= _VAT_FUZZY_NAME_FLOOR
        ) or (
            vat_ratio >= _VAT_CORROBORATED_THRESHOLD
            and name_ratio >= _VAT_CORROBORATED_NAME_FLOOR
        )
        if require_vat and not by_vat:
            continue
        matched = by_vat or (
            name_ratio >= _NAME_ONLY_THRESHOLD
            and len(query_slug) >= _MIN_FUZZY_SLUG_LEN
            and not (has_both_vat and vat_ratio < _NAME_VAT_CONTRADICTION)
        )
        if matched and (vat_ratio + name_ratio) > best_score:
            best_score = vat_ratio + name_ratio
            best_id = identity_id

    if best_id is None:
        return None
    return _hydrate_identity(conn, best_id)


def find_registered_lookalike(
    db: DatabaseManager,
    registration: str | None,
) -> str | None:
    """The one held registration a misread Cypriot number is a digit away from.

    For a Cypriot-shaped registration that fails its check letter or lost it
    (``tax_ids.cy_registration_candidates``): the registration some vendor
    identity already holds among the numbers one OCR-confusable digit away, or
    the same eight digits with the right letter (a misread letter). None when
    no candidate is held, or when two different candidates are held
    (ambiguous). The misread number may itself be held (an identity an earlier
    misread created): that does not make it a known vendor, so a repeat of the
    misread is flagged again. A suggestion for a person to confirm; callers
    never rewrite the number from it.
    """
    from alibi.normalizers.tax_ids import cy_check_letter, cy_registration_candidates

    shape = re.fullmatch(r"(\d{8})([A-Z])", _bare_registration(registration))
    right = shape.group(1) + cy_check_letter(shape.group(1)) if shape else None
    if right is not None and right == _bare_registration(registration):
        return None  # a valid number
    candidates = cy_registration_candidates(registration)
    if not candidates and right is None:
        return None
    rows = (
        db.get_connection()
        .execute(
            "SELECT m.value FROM identity_members m "
            "JOIN identities i ON i.id = m.identity_id "
            "WHERE i.entity_type = 'vendor' AND i.active = 1 "
            "AND m.member_type IN ('vat_number', 'tax_id', 'vendor_key')"
        )
        .fetchall()
    )
    held = {_bare_registration(str(r["value"])) for r in rows if r["value"]}
    if right in held:
        return right
    hits = [c for c in candidates if c in held]
    return hits[0] if len(hits) == 1 else None


def suggest_vendor_correction(
    db: DatabaseManager,
    vendor_name: str,
    min_similarity: float = 0.82,
) -> str | None:
    """Suggest a corrected vendor name from the identity database.

    Compares the extracted vendor_name against all known vendor names
    (canonical_name + name members) using SequenceMatcher. Returns
    the best match if similarity >= min_similarity and the name is
    not already an exact match.

    Returns:
        Corrected vendor name (canonical_name), or None if no good match.
    """
    if not vendor_name or len(vendor_name) < 3:
        return None

    # If already an exact identity match, no correction needed
    existing = find_vendor_identity(db, vendor_name=vendor_name)
    if existing:
        return None

    conn = db.get_connection()

    # Load all active vendor canonical names
    canonical_rows = conn.execute(
        "SELECT id, canonical_name FROM identities "
        "WHERE entity_type = 'vendor' AND active = 1"
    ).fetchall()

    if not canonical_rows:
        return None

    # Build candidate map: candidate_value → canonical_name
    candidates: dict[str, str] = {}
    for row in canonical_rows:
        identity_id = row["id"]
        canonical = row["canonical_name"]
        if canonical:
            candidates[canonical] = canonical

        member_rows = conn.execute(
            "SELECT value FROM identity_members "
            "WHERE identity_id = ? AND member_type = 'name'",
            (identity_id,),
        ).fetchall()
        for mrow in member_rows:
            candidates[mrow["value"]] = canonical

    # Find best fuzzy match
    vendor_lower = vendor_name.lower()
    best_canonical: str | None = None
    best_ratio = 0.0
    best_candidate: str | None = None

    for candidate, canonical in candidates.items():
        candidate_lower = candidate.lower()

        # Skip exact match (already handled above)
        if vendor_lower == candidate_lower:
            return None

        ratio = difflib.SequenceMatcher(None, vendor_lower, candidate_lower).ratio()

        if ratio > best_ratio:
            best_ratio = ratio
            best_canonical = canonical
            best_candidate = candidate

    if best_ratio < min_similarity or best_canonical is None:
        return None

    # Guard: must differ by at most 3 characters
    if best_candidate and abs(len(vendor_name) - len(best_candidate)) > 3:
        return None

    logger.info(
        "Vendor name corrected via identity: '%s' -> '%s' (similarity: %.2f)",
        vendor_name,
        best_canonical,
        best_ratio,
    )
    return best_canonical


# An item line that is a quantity/price text, not a product name: never respelt.
_PRICE_TEXT_RE = re.compile(r"@|\bqty\b|%|\d[.,]\d{2}\b", re.IGNORECASE)
_TYPO_MIN_TOKEN = 5  # a shorter word differing is another word (CASH, HAZE, ALMO)
_TYPO_LONG_TOKEN = 8  # from this length two slips may be one misread
_TYPO_TARGET_SEEN = 2  # a spelling is a target only once the vendor printed it twice

# Letters a receipt OCR reads for one another (lower case, same script). Two
# spellings of a word that differ in anything else (TORTELLINI / TORTELLONI,
# BANANA / BANANAS, RIGATE / RIGATI) are two words, not one misread.
_OCR_LETTER_GROUPS = (
    "ocqdg",  # round letters
    "aeo",
    "cegs",
    "efpr",
    "uvy",
    "nmhr",
    "ilj",
    "bh",
    "ktx",
    "zs",
    "αλδ",
    "νηπμ",
    "οσ",
)
_OCR_LETTER_PAIRS = {
    (a, b) for group in _OCR_LETTER_GROUPS for a in group for b in group if a != b
}
_ENDING_VOWELS = "aeiouyαεηιουω"


def _ocr_confusable(a: str, b: str) -> bool:
    """Whether letter ``a`` is a letter OCR reads as ``b``."""
    from alibi.normalizers.scripts import are_lookalikes

    return (a, b) in _OCR_LETTER_PAIRS or are_lookalikes(a, b)


def is_item_typo_of(printed: str, known: str) -> bool:
    """Whether ``printed`` is ``known`` with one word misread by OCR.

    Same number of words, exactly one of them different, that word at least
    five letters long and of the same length in both spellings, no digit in it,
    with every differing letter one that OCR reads for the other (``o``/``c``,
    ``f``/``r``, ``v``/``y``, a Latin letter for its Greek look-alike): one such
    letter, two from eight letters. A word that differs by an added or lost letter
    or by an unrelated one is another word (ROASTED PLAIN CASH is not ROASTED
    PLAIN CASHEW, TORTELLONI is not TORTELLINI, BANANAS is not BANANA), and so
    is one whose only difference is its final vowel (ROSSA, ROSSO). A quantity
    or price text ("Qty:2,000 @ 2,20 each") is never a name to respell.
    Whole-string similarity is not enough: a long shared prefix makes two
    products look alike.
    """
    a = printed.lower().split()
    b = known.lower().split()
    if not a or len(a) != len(b):
        return False
    if _PRICE_TEXT_RE.search(printed) or _PRICE_TEXT_RE.search(known):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return False
    x, y = diffs[0]
    if any(ch.isdigit() for ch in x + y):
        return False
    if len(x) != len(y) or len(x) < _TYPO_MIN_TOKEN:
        return False
    slips = [(p, q) for p, q in zip(x, y) if p != q]
    if len(slips) > (2 if len(x) >= _TYPO_LONG_TOKEN else 1):
        return False
    if not all(_ocr_confusable(p, q) for p, q in slips):
        return False
    last_only = len(slips) == 1 and x[-1] != y[-1]
    return not (last_only and x[-1] in _ENDING_VOWELS and y[-1] in _ENDING_VOWELS)


def suggest_item_correction(
    db: DatabaseManager,
    item_name: str,
    vendor_name: str | None = None,
    vendor_keys: Sequence[str] | None = None,
    min_similarity: float = 0.82,
) -> str | None:
    """Suggest a corrected item name from the identity database.

    Scoped to one vendor: only item names this vendor's facts already carry
    (``v2_store.get_vendor_item_names``), through the item identity that holds
    them, are candidates. Without a vendor nothing is corrected. A candidate
    must be a one-word OCR typo of the printed name (``is_item_typo_of``), at
    least ``min_similarity`` alike as a whole, and carried by two or more of
    the vendor's item rows (one stray row may be the misread itself). A name
    the vendor already carries as printed is never respelt.

    Returns:
        The vendor's own spelling of the item, or None if no good match.
    """
    if not item_name or len(item_name) < 3:
        return None
    if not (vendor_name or vendor_keys):
        return None

    from alibi.db import v2_store

    vendor_names = v2_store.get_vendor_item_names(db, vendor_name, vendor_keys)
    item_lower = item_name.lower().strip()
    if not vendor_names or item_lower in vendor_names:
        return None

    conn = db.get_connection()
    canonical_rows = conn.execute(
        "SELECT id, canonical_name FROM identities "
        "WHERE entity_type = 'item' AND active = 1"
    ).fetchall()

    best: str | None = None
    best_ratio = 0.0
    for row in canonical_rows or []:
        canonical = row["canonical_name"]
        names = {canonical} if canonical else set()
        for mrow in conn.execute(
            "SELECT value FROM identity_members "
            "WHERE identity_id = ? AND member_type = 'name'",
            (row["id"],),
        ).fetchall():
            names.add(mrow["value"])
        for candidate in names:
            cand_lower = (candidate or "").lower().strip()
            if vendor_names.get(cand_lower, 0) < _TYPO_TARGET_SEEN:
                continue
            if not is_item_typo_of(item_lower, cand_lower):
                continue
            ratio = difflib.SequenceMatcher(None, item_lower, cand_lower).ratio()
            if ratio >= min_similarity and ratio > best_ratio:
                best_ratio = ratio
                best = candidate

    if best is None or best.lower().strip() == item_lower:
        return None
    logger.info(
        "Item name corrected via identity: '%s' -> '%s' (similarity: %.2f)",
        item_name,
        best,
        best_ratio,
    )
    return best


def find_item_identity(
    db: DatabaseManager,
    item_name: str | None = None,
    barcode: str | None = None,
) -> dict[str, Any] | None:
    """Find an item identity by barcode or name.

    Resolution priority:
    1. barcode match (strongest)
    2. exact name match
    3. normalized_name match

    Returns:
        Identity dict with members, or None.
    """
    conn = db.get_connection()

    # Try barcode (strongest)
    if barcode:
        result = _find_by_member(conn, "item", "barcode", barcode)
        if result:
            return result

    if not item_name:
        return None

    # Try exact name
    result = _find_by_member(conn, "item", "name", item_name)
    if result:
        return result

    # Try normalized name
    normalized = _normalize_item_name(item_name)
    if normalized:
        result = _find_by_member(conn, "item", "normalized_name", normalized)
        if result:
            return result

    return None


def resolve_vendor(
    db: DatabaseManager,
    vendor_name: str | None = None,
    vendor_key: str | None = None,
    registration: str | None = None,
) -> str | None:
    """Resolve a vendor to its canonical identity name.

    Returns:
        Canonical name if identity found and active, else None.
    """
    identity = find_vendor_identity(db, vendor_name, vendor_key, registration)
    if identity and identity.get("active"):
        return str(identity["canonical_name"])
    return None


def resolve_item(
    db: DatabaseManager,
    item_name: str | None = None,
    barcode: str | None = None,
) -> str | None:
    """Resolve an item to its canonical identity name.

    Returns:
        Canonical name if identity found and active, else None.
    """
    identity = find_item_identity(db, item_name, barcode)
    if identity and identity.get("active"):
        return str(identity["canonical_name"])
    return None


def find_identities_for_fact(
    db: DatabaseManager,
    vendor: str | None,
    vendor_key: str | None,
    item_names: list[str] | None = None,
) -> dict[str, Any]:
    """Find all relevant identities for a fact (vendor + items).

    Returns:
        Dict with 'vendor_identity' and 'item_identities' keys.
    """
    result: dict[str, Any] = {
        "vendor_identity": None,
        "item_identities": {},
    }

    # Vendor identity
    if vendor or vendor_key:
        result["vendor_identity"] = find_vendor_identity(
            db, vendor_name=vendor, vendor_key=vendor_key
        )

    # Item identities
    if item_names:
        for name in item_names:
            identity = find_item_identity(db, item_name=name)
            if identity:
                result["item_identities"][name] = identity

    return result


def _find_by_member(
    conn: Any,
    entity_type: str,
    member_type: str,
    value: str,
) -> dict[str, Any] | None:
    """Find an active identity by member type + value."""
    row = conn.execute(
        "SELECT i.* FROM identities i "
        "JOIN identity_members m ON i.id = m.identity_id "
        "WHERE i.entity_type = ? AND i.active = 1 "
        "AND m.member_type = ? AND m.value = ? "
        "LIMIT 1",
        (entity_type, member_type, value),
    ).fetchone()

    if not row and member_type in ("vat_number", "vendor_key", "tax_id"):
        bare = _strip_country_prefix(value)
        rows = conn.execute(
            "SELECT i.*, m.value AS _member_value FROM identities i "
            "JOIN identity_members m ON i.id = m.identity_id "
            "WHERE i.entity_type = ? AND i.active = 1 "
            "AND m.member_type = ?",
            (entity_type, member_type),
        ).fetchall()
        for candidate in rows:
            if _strip_country_prefix(candidate["_member_value"]) == bare:
                row = candidate
                break

    if not row:
        return None

    identity = dict(row)
    identity.pop("_member_value", None)
    return _hydrate_identity(conn, identity["id"], row=identity)


def _hydrate_identity(
    conn: Any,
    identity_id: str,
    row: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load an identity row plus its members into a dict (decoding metadata)."""
    if row is None:
        fetched = conn.execute(
            "SELECT * FROM identities WHERE id = ?",
            (identity_id,),
        ).fetchone()
        if not fetched:
            return None
        row = dict(fetched)

    if row.get("metadata") and isinstance(row["metadata"], str):
        row["metadata"] = json.loads(row["metadata"])

    members = conn.execute(
        "SELECT * FROM identity_members WHERE identity_id = ?",
        (identity_id,),
    ).fetchall()
    row["members"] = [dict(m) for m in members]

    return row


def ensure_vendor_identity(
    db: DatabaseManager,
    vendor_name: str | None = None,
    vendor_key: str | None = None,
    vat_number: str | None = None,
    tax_id: str | None = None,
    source: str = "extraction",
    legal_name: str | None = None,
) -> str | None:
    """Find or create a vendor identity from extraction data.

    Called after extraction to auto-register vendors in the identity system.
    Names are evidence for clustering; the registration ID is identity. Two
    kinds of identity never mix:
    - registered (carries a VAT/tax id): a document joins it, and adds its
      members to it, only when the identity carries the document's vendor_key,
      VAT or tax id (or an OCR variant of that VAT, see ``_find_vendor_fuzzy``).
      A document with a registration ID that matched only by name gets a new
      registered identity.
    - name-only (no VAT/tax id): a document without a registration ID joins one
      by trade name, as before, or creates one (``_ensure_name_only_identity``).
      It never gains a registration ID, and a generic name gets none.
    Manual sources ("correction", "user") are a person's decision and keep
    linking by name.

    Returns:
        The identity_id, or None if no usable vendor signal.
    """
    from alibi.identities.store import add_member, create_identity
    from alibi.normalizers.vendors import normalize_vendor, normalize_vendor_slug

    manual = source in _MANUAL_SOURCES
    if not manual and not _has_registration(vendor_key, vat_number, tax_id):
        return _ensure_name_only_identity(
            db, vendor_name, vendor_key, legal_name, source
        )

    # Try to find existing identity: by id evidence only for an automatic
    # source, by any signal for a person's correction.
    if manual:
        existing, matched_by = _resolve_vendor_identity(
            db, vendor_name, vendor_key, vat_number or tax_id, legal_name
        )
    else:
        existing, matched_by = _resolve_registered_identity(
            db, vendor_name, vendor_key, vat_number or tax_id
        )
    if existing and not (matched_by in _REGISTRATION_PASSES or manual):
        existing = None

    if existing:
        identity_id = existing["id"]

        # When correcting, update canonical_name to the corrected value
        if source == "correction" and vendor_name:
            from alibi.identities.store import update_identity

            display = normalize_vendor(vendor_name)
            if display != existing.get("canonical_name"):
                update_identity(db, identity_id, canonical_name=display)

        existing_values = {
            (m["member_type"], m["value"]) for m in existing.get("members", [])
        }

        # Add any new members not already present
        if vendor_name:
            if ("name", vendor_name) not in existing_values:
                add_member(db, identity_id, "name", vendor_name, source=source)
            slug = normalize_vendor_slug(vendor_name)
            if slug and ("normalized_name", slug) not in existing_values:
                add_member(db, identity_id, "normalized_name", slug, source=source)
        if legal_name:
            for member in _legal_name_members(legal_name):
                if member not in existing_values:
                    add_member(db, identity_id, *member, source=source)
        # An id matched only as an OCR variant and failing its check digit is a
        # misread: storing it would let the next misread match it, and so on.
        from alibi.normalizers.tax_ids import registration_checksum_valid

        for member_type, value in (
            ("vendor_key", vendor_key),
            ("vat_number", vat_number),
            ("tax_id", tax_id),
        ):
            if not value or (member_type, value) in existing_values:
                continue
            if matched_by == "fuzzy_vat" and (
                registration_checksum_valid(value) is False
            ):
                continue
            add_member(db, identity_id, member_type, value, source=source)

        return str(identity_id)

    # No existing identity — create one if we have enough signal
    if not vendor_name and not vendor_key:
        return None

    display_name = normalize_vendor(vendor_name) if vendor_name else vendor_key
    new_id = str(create_identity(db, "vendor", display_name or ""))

    # Add all available members
    if vendor_name:
        add_member(db, new_id, "name", vendor_name, source=source)
        slug = normalize_vendor_slug(vendor_name)
        if slug:
            add_member(db, new_id, "normalized_name", slug, source=source)
    if legal_name:
        for member in _legal_name_members(legal_name):
            add_member(db, new_id, *member, source=source)
    if vendor_key:
        add_member(db, new_id, "vendor_key", vendor_key, source=source)
    if vat_number:
        add_member(db, new_id, "vat_number", vat_number, source=source)
    if tax_id:
        add_member(db, new_id, "tax_id", tax_id, source=source)

    return new_id


def _ensure_name_only_identity(
    db: DatabaseManager,
    vendor_name: str | None,
    vendor_key: str | None,
    legal_name: str | None,
    source: str,
) -> str | None:
    """Find or create the name-only identity of a document without a tax id.

    Matched by trade name (exact, slug, then fuzzy) among identities that carry
    no registration ID, so registered and name-only merchants never mix. A
    generic name ("ООО Торговый дом", "Магазин") gets no identity.
    """
    from alibi.identities.store import add_member, create_identity
    from alibi.normalizers.vendors import (
        is_generic_legal_name,
        normalize_vendor,
        normalize_vendor_slug,
    )

    if not vendor_name or not vendor_name.strip():
        return None
    if is_generic_legal_name(vendor_name):
        return None

    conn = db.get_connection()
    slug = normalize_vendor_slug(vendor_name)
    # A name the owner linked to a registered merchant (a card-terminal label,
    # see services.identity.link_vendor_label) is that merchant's.
    linked = _find_owner_linked_identity(conn, vendor_name, slug)
    if linked is not None:
        return str(linked["id"])
    identity = _find_name_only_identity(conn, vendor_name, slug)

    members: list[tuple[str, str]] = [("name", vendor_name)]
    if slug:
        members.append(("normalized_name", slug))
    if legal_name:
        members.extend(_legal_name_members(legal_name))
    if vendor_key:  # a noid_ name hash here: the caller found no registration
        members.append(("vendor_key", vendor_key))

    if identity is None:
        identity_id = str(create_identity(db, "vendor", normalize_vendor(vendor_name)))
        known: set[tuple[str, str]] = set()
    else:
        identity_id = str(identity["id"])
        known = {(m["member_type"], m["value"]) for m in identity.get("members", [])}
    for member in members:
        if member not in known:
            add_member(db, identity_id, *member, source=source)
    return identity_id


def _find_owner_linked_identity(
    conn: Any, vendor_name: str, slug: str
) -> dict[str, Any] | None:
    """The one identity holding this trade name as a person's decision."""
    ids: set[str] = set()
    for member_type, value in (("name", vendor_name), ("normalized_name", slug)):
        if not value:
            continue
        rows = conn.execute(
            "SELECT DISTINCT i.id FROM identities i "
            "JOIN identity_members m ON i.id = m.identity_id "
            "WHERE i.entity_type = 'vendor' AND i.active = 1 "
            "AND m.member_type = ? AND m.value = ? AND m.source IN (%s)"
            % ",".join("?" * len(_MANUAL_SOURCES)),
            (member_type, value, *sorted(_MANUAL_SOURCES)),
        ).fetchall()
        ids.update(str(r["id"]) for r in rows)
    if len(ids) != 1:
        return None
    return _hydrate_identity(conn, ids.pop())


def _find_name_only_identity(
    conn: Any, vendor_name: str, slug: str
) -> dict[str, Any] | None:
    """An identity without a registration ID that carries this trade name."""
    for member_type, value in (("name", vendor_name), ("normalized_name", slug)):
        if not value:
            continue
        rows = conn.execute(
            "SELECT DISTINCT i.id FROM identities i "
            "JOIN identity_members m ON i.id = m.identity_id "
            "WHERE i.entity_type = 'vendor' AND i.active = 1 "
            "AND m.member_type = ? AND m.value = ?",
            (member_type, value),
        ).fetchall()
        for row in rows:
            identity = _hydrate_identity(conn, row["id"])
            if identity is not None and not _registrations(identity):
                return identity
    return _find_vendor_fuzzy(conn, vendor_name, None, unregistered_only=True)


def _has_registration(*values: str | None) -> bool:
    """Whether any value is a real registration ID (not empty, not noid_)."""
    from alibi.normalizers.vendors import clean_registration

    return any(_bare_registration(clean_registration(v)) for v in values)


def _legal_name_members(legal_name: str) -> list[tuple[str, str]]:
    """Identity members that let a later document find this merchant by legal name.

    Stored as a ``legal_name`` member, never as a ``name``: the exact-name
    lookups must not link through it (see ``_find_by_legal_name``). A payment
    intermediary's name and a generic legal name ("ООО", "ИП") are skipped,
    since they would tie unrelated merchants together.
    """
    from alibi.normalizers.vendors import is_generic_legal_name, is_payment_intermediary

    name = legal_name.strip()
    if not name or is_payment_intermediary(name) or is_generic_legal_name(name):
        return []
    return [("legal_name", name)]


def ensure_item_identity(
    db: DatabaseManager,
    item_name: str | None = None,
    barcode: str | None = None,
    source: str = "extraction",
) -> str | None:
    """Find or create an item identity from extraction data.

    Called after fact creation to auto-register items in the identity system.
    If an identity already exists (by barcode or name), adds any new members.
    Otherwise creates a new identity.

    Returns:
        The identity_id, or None if no usable item signal.
    """
    from alibi.identities.store import add_member, create_identity

    # Try to find existing identity
    existing = find_item_identity(db, item_name=item_name, barcode=barcode)

    if existing:
        identity_id = existing["id"]

        existing_values = {
            (m["member_type"], m["value"]) for m in existing.get("members", [])
        }

        # Add any new members not already present
        if item_name:
            if ("name", item_name) not in existing_values:
                add_member(db, identity_id, "name", item_name, source=source)
            normalized = _normalize_item_name(item_name)
            if normalized and ("normalized_name", normalized) not in existing_values:
                add_member(
                    db, identity_id, "normalized_name", normalized, source=source
                )
        if barcode and ("barcode", barcode) not in existing_values:
            add_member(db, identity_id, "barcode", barcode, source=source)

        return str(identity_id)

    # No existing identity — create one if we have enough signal
    if not item_name and not barcode:
        return None

    display_name = item_name or barcode or ""
    new_id = str(create_identity(db, "item", display_name))

    # Add all available members
    if item_name:
        add_member(db, new_id, "name", item_name, source=source)
        normalized = _normalize_item_name(item_name)
        if normalized:
            add_member(db, new_id, "normalized_name", normalized, source=source)
    if barcode:
        add_member(db, new_id, "barcode", barcode, source=source)

    return new_id


def get_canonical_vendor_key(
    db: DatabaseManager,
    identity_id: str,
) -> str | None:
    """Get the canonical vendor_key for an identity.

    Picks the best VAT number from identity members and builds a
    vendor_key from it. Falls back to existing vendor_key members.

    Returns:
        Canonical vendor_key string, or None.
    """
    from alibi.identities.store import get_members_by_type
    from alibi.extraction.historical import make_vendor_key

    # Prefer vat_number members (strongest signal)
    vat_members = get_members_by_type(db, identity_id, "vat_number")
    if vat_members:
        values = [m["value"] for m in vat_members]
        canonical_vat = _pick_canonical_vat(values, _document_counts(db, values))
        return make_vendor_key(canonical_vat, None)

    # Fall back to existing vendor_key members
    vk_members = get_members_by_type(db, identity_id, "vendor_key")
    if vk_members:
        return str(vk_members[0]["value"])

    return None


def _document_counts(db: DatabaseManager, values: list[str]) -> dict[str, int]:
    """How many documents print each VAT value (vendor atoms, spaces ignored)."""
    out: dict[str, int] = {}
    for v in values:
        row = db.fetchone(
            "SELECT COUNT(DISTINCT document_id) AS n FROM atoms "
            "WHERE atom_type = 'vendor' "
            "AND UPPER(REPLACE(json_extract(data, '$.vat_number'), ' ', '')) = ?",
            (v.upper().replace(" ", ""),),
        )
        out[v] = int(row["n"]) if row else 0
    return out


def _pick_canonical_vat(values: list[str], counts: dict[str, int] | None = None) -> str:
    """Pick the canonical VAT number from multiple variants.

    Handles EU country-prefixed variants (e.g., CY10180201N == 10180201N).
    Groups by bare number (prefix stripped), then picks best representative.

    Preference within a group: prefixed form (official EU VIES format).
    Preference across groups:
    1. A number in its country's VAT format (``_vat_format_score``): a
       misread that drops or adds a digit fails it (CY1043131S against
       CY10431313S).
    2. The number printed on more documents (``counts``), when given.
    3. Bare number ending with a letter (Cyprus VAT format)
    4. Shorter bare number
    5. Alphabetical (deterministic tie-break)
    """
    if len(values) == 1:
        return values[0]
    counts = counts or {}

    # Group by bare number (strip country prefix for comparison)
    groups: dict[str, list[str]] = {}
    for v in values:
        bare = _strip_country_prefix(v)
        groups.setdefault(bare, []).append(v)

    # Pick best representative from each group (prefer prefixed = longer)
    ranked = []
    for bare, variants in groups.items():
        best = sorted(variants, key=lambda v: (-len(v), v))[0]
        ranked.append(
            (
                -max(_vat_format_score(v) for v in variants),
                -sum(counts.get(v, 0) for v in variants),
                0 if any(ch.isdigit() for ch in bare) else 1,
                0 if bare[-1:].isalpha() else 1,
                len(bare),
                best,
            )
        )
    return sorted(ranked)[0][-1]


def _vat_format_score(vat: str) -> int:
    """2 when ``vat`` passes its format check, 0 when it fails, 1 when unknown.

    EU numbers are checked by format (and the Cypriot check letter); RU/KZ
    ids by check digit.
    """
    from alibi.normalizers.tax_ids import eu_vat_valid, registration_checksum_valid

    if not any(ch.isdigit() for ch in vat):
        return 0  # "null", "N/A": not a number at all
    valid = eu_vat_valid(vat)
    if valid is None:
        valid = registration_checksum_valid(vat)
    return 1 if valid is None else (2 if valid else 0)


# EU country codes for VAT prefix detection (ISO 3166-1 alpha-2)
_EU_COUNTRY_CODES = frozenset(
    {
        "AT",
        "BE",
        "BG",
        "HR",
        "CY",
        "CZ",
        "DK",
        "EE",
        "FI",
        "FR",
        "DE",
        "EL",
        "GR",
        "HU",
        "IE",
        "IT",
        "LV",
        "LT",
        "LU",
        "MT",
        "NL",
        "PL",
        "PT",
        "RO",
        "SK",
        "SI",
        "ES",
        "SE",
    }
)


def _strip_country_prefix(vat: str) -> str:
    """Strip 2-letter EU country code prefix from VAT number if present."""
    if len(vat) > 2 and vat[:2].upper() in _EU_COUNTRY_CODES:
        return vat[2:]
    return vat


def _normalize_item_name(name: str) -> str:
    """Normalize item name for matching.

    Lowercases, strips extra whitespace, removes common suffixes
    like unit quantities.
    """
    import re

    normalized = name.lower().strip()
    # Remove trailing unit quantities: "milk 1l", "bread 500g"
    normalized = re.sub(r"\s+\d+\s*(ml|l|g|kg|cl|oz|lb)$", "", normalized)
    # Collapse whitespace
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def registered_vendor_identity_id(
    db: DatabaseManager, vendor_name: str | None, vendor_key: str | None
) -> str | None:
    """The registered identity a fact's vendor belongs to (read-only).

    The same id evidence ``ensure_vendor_identity`` uses for an automatic
    source: vendor key, then an OCR variant of a VAT confirmed by the name.
    A name-only match never counts, and nothing is created.
    """
    if not _has_registration(vendor_key):
        return None
    identity, _ = _resolve_registered_identity(db, vendor_name, vendor_key, None)
    return str(identity["id"]) if identity else None


def _same_vendor_key(fact_key: str | None, canonical: str) -> bool:
    """Whether an identity's canonical key may replace the fact's key.

    It may when the fact has no registration of its own (a ``noid_`` name
    hash) or the two are one registration written differently ("10420020"
    and "CY10420020R"). A different registration stays: a hotel's slip that
    joined a restaurant's bill does not turn the purchase into the hotel's.
    """
    if not fact_key or fact_key.upper().startswith("NOID_"):
        return True

    def bare(k: str) -> str:
        k = re.sub(r"[^0-9A-Za-z]", "", k).upper()
        return k[2:] if len(k) > 2 and k[:2].isalpha() and k[2].isdigit() else k

    a, b = bare(fact_key), bare(canonical)
    return a == b or (min(len(a), len(b)) >= 7 and (a in b or b in a))


def _identity_holds_key(db: DatabaseManager, identity_id: str, key: str | None) -> bool:
    """Whether ``key`` is one of the identity's registrations (its VAT, TIC or
    an earlier vendor_key), so the canonical key names the same company."""
    if not key:
        return False
    row = db.fetchone(
        "SELECT 1 FROM identity_members WHERE identity_id = ?"
        " AND member_type IN ('vat_number', 'tax_id', 'vendor_key')"
        " AND REPLACE(UPPER(value), ' ', '') = ?",
        (identity_id, key.upper().replace(" ", "")),
    )
    return row is not None


def apply_canonical_vendor_key(
    db: DatabaseManager, fact: Any, identity_id: str
) -> None:
    """Replace a collapsed fact's vendor_key with its identity's canonical key.

    Ingestion and every re-collapse run this, so a misread registration on one
    photo does not leave the fact under a key the identity does not hold. The
    key is replaced only when it names the same registration (or none at all):
    a different company's key stays.
    """
    canonical_key = get_canonical_vendor_key(db, identity_id)
    if canonical_key and (
        _same_vendor_key(fact.vendor_key, canonical_key)
        or _identity_holds_key(db, identity_id, fact.vendor_key)
    ):
        fact.vendor_key = canonical_key
