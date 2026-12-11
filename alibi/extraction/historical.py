"""Historical verification: cross-reference extractions against existing DB data.

Uses prior extractions to improve consistency of new extractions:
- Vendor identity via registration ID (VAT number) — strongest identifier
- Fallback: vendor name matching when no registration is available
- Product name consistency for known vendors
- Vendor detail enrichment (address, phone, website)

A vendor chain shares the same registration across all stores, even if
addresses differ. Registration is therefore the primary lookup key.

When no registration is present, we fall back to normalized vendor name
matching against the facts table: the same name after case, punctuation and
legal-suffix normalization, never a name that merely contains it. A name is
evidence for clustering, never identity: it never copies a registration onto
facts, and what history fills in (phone, website, VAT) stays in
``extracted["_enriched"]``, apart from what the document prints.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from alibi.db.connection import DatabaseManager
from alibi.db import v2_store
from alibi.extraction.templates import clean_vendor_detail

logger = logging.getLogger(__name__)

# Minimum similarity ratio for fuzzy product name matching
_PRODUCT_NAME_SIMILARITY = 0.75

# A known product name is a respelling target once the vendor's facts carry it
# on this many item rows (one stray row may be an OCR misread itself)
_TARGET_MIN_SEEN = 2

# Minimum similarity ratio for vendor name suggestion
_VENDOR_NAME_SIMILARITY = 0.5


def make_vendor_key(
    registration: str | None,
    vendor_name: str | None,
) -> str | None:
    """Build a stable vendor key for historical lookups.

    Priority:
    1. Registration ID (VAT number) — strongest, same across all stores
    2. Fallback: "noid_<hash>" from normalized vendor name

    Returns None if neither registration nor name is available.
    """
    from alibi.normalizers.vendors import clean_registration, normalize_vendor_slug

    registration = clean_registration(registration)
    if registration:
        return registration.strip().upper().replace(" ", "")

    if vendor_name:
        normalized = normalize_vendor_slug(vendor_name)
        if not normalized:
            return None
        # Hash for stability (avoids issues with OCR variants)
        name_hash = hashlib.sha256(normalized.encode()).hexdigest()[:10]
        return f"noid_{name_hash}"

    return None


@dataclass
class HistoricalCorrection:
    """A single correction suggested by historical data."""

    field: str  # "vendor", "line_items[2].name", etc.
    original: str
    suggested: str
    reason: str  # "registration_match", "product_name_consistency", etc.
    confidence: float  # 0-1


@dataclass
class HistoricalResult:
    """Result of historical verification."""

    corrections: list[HistoricalCorrection] = field(default_factory=list)
    vendor_identified: bool = False
    known_vendor_name: str | None = None
    registration_id: str | None = None
    products_matched: int = 0
    products_total: int = 0

    @property
    def applied_count(self) -> int:
        return len(self.corrections)


def _best_product_match(
    name: str,
    known_names: list[str],
) -> tuple[str | None, float]:
    """Find the best fuzzy match for a product name in known names.

    Returns (best_match, similarity_ratio) or (None, 0.0) if no match.
    """
    if not name or not known_names:
        return None, 0.0

    name_lower = name.lower().strip()
    best_match: str | None = None
    best_ratio = 0.0

    for known in known_names:
        known_lower = known.lower().strip()

        # Exact match (normalized)
        if name_lower == known_lower:
            return known, 1.0

        ratio = SequenceMatcher(None, name_lower, known_lower).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_match = known

    return best_match, best_ratio


def check_vendor_identity(
    db: DatabaseManager,
    extracted: dict[str, Any],
) -> HistoricalResult:
    """Check if the vendor can be identified via registration ID or name.

    Lookup priority:
    1. Registration ID (VAT) — strongest, same across all stores in a chain
    2. Fallback: the same vendor name (normalized) among the facts

    A registration match suggests the most common historical name when the
    extracted name differs. A name match only identifies the vendor for scoping.

    Args:
        db: Database manager.
        extracted: Extraction dict with vendor, vendor_vat, etc.

    Returns:
        HistoricalResult with vendor identity info and corrections.
    """
    result = HistoricalResult()

    registration = (
        extracted.get("vendor_vat") or extracted.get("vendor_tax_id") or ""
    ).strip()
    extracted_vendor = (extracted.get("vendor") or "").strip()

    # Path 1: Registration-based lookup (strongest)
    if registration:
        result.registration_id = registration
        known_names = v2_store.get_known_vendor_names(db, registration)
        if known_names:
            result.vendor_identified = True
            result.known_vendor_name = known_names[0]
            return _suggest_vendor_correction(
                result, extracted_vendor, known_names, "registration_match"
            )

    # Path 2: Fallback — name-based lookup against facts table
    if extracted_vendor:
        # Same name after normalization: evidence that scopes later lookups. It
        # corrects nothing, since the printed name (or a person's edit of it)
        # only differs in case, punctuation or legal suffix.
        known_facts_vendors = v2_store.find_matching_fact_vendors(db, extracted_vendor)
        if known_facts_vendors:
            result.vendor_identified = True
            result.known_vendor_name = known_facts_vendors[0]

    return result


def _suggest_vendor_correction(
    result: HistoricalResult,
    extracted_vendor: str,
    known_names: list[str],
    reason: str,
) -> HistoricalResult:
    """Suggest a vendor name correction if extracted name differs from canonical."""
    canonical = known_names[0]

    if not extracted_vendor:
        # No vendor extracted but we know who it is
        confidence = 0.95 if reason == "registration_match" else 0.7
        result.corrections.append(
            HistoricalCorrection(
                field="vendor",
                original="",
                suggested=canonical,
                reason=reason,
                confidence=confidence,
            )
        )
        return result

    # Check if already correct
    if extracted_vendor.lower().strip() == canonical.lower().strip():
        return result

    # Registration match is definitive — always trust it
    if reason == "registration_match":
        result.corrections.append(
            HistoricalCorrection(
                field="vendor",
                original=extracted_vendor,
                suggested=canonical,
                reason=reason,
                confidence=0.95,
            )
        )
        return result

    # Name-based fallback: only suggest if similarity is high enough
    _, similarity = _best_product_match(extracted_vendor, known_names)
    if similarity >= _VENDOR_NAME_SIMILARITY:
        result.corrections.append(
            HistoricalCorrection(
                field="vendor",
                original=extracted_vendor,
                suggested=canonical,
                reason=reason,
                confidence=min(0.7, similarity + 0.1),
            )
        )

    return result


def check_product_names(
    db: DatabaseManager,
    extracted: dict[str, Any],
    vendor_name: str,
    vendor_keys: Sequence[str] | None = None,
) -> list[HistoricalCorrection]:
    """Check line item names against historical product names for this vendor.

    If a product name is a one-word OCR typo of a name this vendor's facts
    already carry (``is_item_typo_of``), suggests the known name for
    consistency. A name the vendor already carries as printed, a line the owner
    confirmed, and a name that differs by a short or numeric word are left alone.

    Args:
        db: Database manager.
        extracted: Extraction dict with line_items.
        vendor_name: Vendor name to look up products for.
        vendor_keys: The vendor's keys (a registered vendor is these alone).

    Returns:
        List of corrections for product names.
    """
    from alibi.identities.matching import is_item_typo_of

    line_items = extracted.get("line_items") or []
    if not line_items or not vendor_name:
        return []

    known_products = v2_store.get_known_product_names_for_vendor(
        db, vendor_name, vendor_keys, min_count=_TARGET_MIN_SEEN
    )
    if not known_products:
        return []
    printed = v2_store.get_vendor_item_names(db, vendor_name, vendor_keys)

    corrections: list[HistoricalCorrection] = []

    for i, item in enumerate(line_items):
        name = (item.get("name") or "").strip()
        if not name or item.get("confirmed"):
            continue
        if name.lower() in printed:
            continue

        best_match: str | None = None
        best_ratio = 0.0
        for known in known_products:
            if not is_item_typo_of(name, known):
                continue
            ratio = SequenceMatcher(None, name.lower(), known.lower()).ratio()
            if ratio > best_ratio:
                best_match, best_ratio = known, ratio

        if best_match is not None and best_ratio >= _PRODUCT_NAME_SIMILARITY:
            corrections.append(
                HistoricalCorrection(
                    field=f"line_items[{i}].name",
                    original=name,
                    suggested=best_match,
                    reason="product_name_consistency",
                    confidence=best_ratio,
                )
            )

    return corrections


def check_vendor_details(
    db: DatabaseManager,
    extracted: dict[str, Any],
    vendor_name: str,
    vendor_keys: Sequence[str] | None = None,
) -> list[HistoricalCorrection]:
    """Look up vendor details history for the details a document does not print.

    If vendor_phone or vendor_website are missing, suggests them from this
    vendor's history (its keys, or its exact name; see
    ``v2_store.get_vendor_details_history``). Does NOT suggest an address (it
    varies per store in a chain). The caller keeps the suggestions apart from
    the printed fields.

    Args:
        db: Database manager.
        extracted: Extraction dict.
        vendor_name: Vendor name to look up.
        vendor_keys: The vendor's keys.

    Returns:
        List of enrichment corrections.
    """
    if not vendor_name:
        return []

    history = v2_store.get_vendor_details_history(db, vendor_name, vendor_keys)
    corrections: list[HistoricalCorrection] = []

    for field_name, extraction_key in [
        ("phone", "vendor_phone"),
        ("website", "vendor_website"),
    ]:
        known_values = [
            v for v in history.get(field_name, []) if clean_vendor_detail(field_name, v)
        ]
        if not known_values:
            continue

        current = (extracted.get(extraction_key) or "").strip()
        if not current:
            corrections.append(
                HistoricalCorrection(
                    field=extraction_key,
                    original="",
                    suggested=known_values[0],
                    reason="vendor_detail_enrichment",
                    confidence=0.8,
                )
            )

    # VAT known in history for this vendor. It is only a hint: a name match is
    # not identity, so a document without a printed VAT must not join a
    # registered vendor or carry its id into cloud formation.
    known_regs = history.get("vat_number", [])
    current_reg = (extracted.get("vendor_vat") or "").strip()
    if not current_reg and known_regs:
        corrections.append(
            HistoricalCorrection(
                field="vendor_vat_inferred",
                original="",
                suggested=known_regs[0],
                reason="vendor_detail_enrichment",
                confidence=0.85,
            )
        )

    return corrections


def _vendor_keys(db: DatabaseManager, registration: str, vendor_name: str) -> list[str]:
    """The keys that are one vendor: its registration key and its identity's.

    Registered: the registration key plus the vendor keys of the identity that
    carries that registration. Without a registration: the name-hash key.
    """
    if not registration:
        key = make_vendor_key(None, vendor_name)
        return [key] if key else []
    keys = [k for k in (make_vendor_key(registration, None),) if k]
    try:
        from alibi.identities.matching import find_vendor_identity

        identity = find_vendor_identity(db, registration=registration)
        for m in (identity or {}).get("members", []):
            if m["member_type"] == "vendor_key" and m["value"] not in keys:
                keys.append(m["value"])
    except Exception as e:
        logger.debug(f"Vendor keys lookup skipped: {e}")
    return keys


def _flag_registration_lookalike(
    db: DatabaseManager, extracted: dict[str, Any]
) -> None:
    """Flag a misread Cypriot registration that a held one explains.

    A Cypriot-shaped number failing its check letter (or missing it) that is one
    OCR-confusable digit from a registration a vendor identity already holds:
    the document is marked for review and the suggestion logged. The number is
    never rewritten (digits and names are evidence; the owner decides).
    """
    from alibi.identities.matching import find_registered_lookalike

    for field_name in ("vendor_vat", "vendor_tax_id"):
        value = (extracted.get(field_name) or "").strip()
        if not value:
            continue
        try:
            suggestion = find_registered_lookalike(db, value)
        except Exception as e:
            logger.debug(f"Registration lookalike check skipped: {e}")
            return
        if suggestion:
            logger.warning(
                "Registration %r fails its check letter; %s is held by a known "
                "vendor (one misread digit?) - flagged for review",
                value,
                suggestion,
            )
            extracted["_cv_needs_review"] = True
            extracted["_registration_lookalike"] = suggestion
            return


def apply_historical_corrections(
    db: DatabaseManager,
    extracted: dict[str, Any],
    *,
    preserve_item_names: bool = False,
) -> HistoricalResult:
    """Run all historical checks and apply corrections to the extraction.

    Modifies extracted dict in-place with corrections. Returns a result
    describing what was found and changed.

    When ``preserve_item_names`` is True (re-ingestion from a hand-edited
    .alibi.yaml), line-item names are taken as authoritative and neither the
    vendor-history consistency pass nor the identity spell-correction pass may
    rewrite them — otherwise a human fix is silently reverted to the polluted
    historical spelling it was meant to repair. Vendor identity, vendor
    details, and the identity feedback still run.

    Correction priority:
    1. Vendor identity via registration ID (highest confidence)
    2. Vendor details enrichment
    3. Product name consistency

    Args:
        db: Database manager with existing v2 data.
        extracted: Extraction dict to verify and correct (modified in-place).

    Returns:
        HistoricalResult with all corrections made.
    """
    registration = (
        extracted.get("vendor_vat") or extracted.get("vendor_tax_id") or ""
    ).strip()
    if registration:
        _flag_registration_lookalike(db, extracted)

    result = check_vendor_identity(db, extracted)

    # OCR spell correction via identity database (before vendor name is used)
    if not result.vendor_identified:
        raw_vendor = (extracted.get("vendor") or "").strip()
        if raw_vendor:
            from alibi.identities.matching import suggest_vendor_correction

            corrected = suggest_vendor_correction(db, raw_vendor)
            if corrected:
                extracted["vendor"] = corrected
                result.corrections.append(
                    HistoricalCorrection(
                        field="vendor",
                        original=raw_vendor,
                        suggested=corrected,
                        reason="vendor_name_correction",
                        confidence=0.82,
                    )
                )
                # Re-run identity check with corrected name
                result = check_vendor_identity(db, extracted)

    # Determine the vendor name for further lookups
    vendor_name = result.known_vendor_name or (extracted.get("vendor") or "").strip()
    if not vendor_name:
        return result

    # Apply vendor name correction
    for correction in result.corrections:
        if correction.field == "vendor":
            extracted["vendor"] = correction.suggested
            logger.info(
                f"Historical: vendor corrected "
                f"'{correction.original}' → '{correction.suggested}' "
                f"(reason={correction.reason}, confidence={correction.confidence:.2f})"
            )

    # A registration the document prints is identity; a name match is not. The
    # facts of a vendor known only by name keep their name-hash vendor_key until
    # their own document prints a registration (or the owner links the label).
    vendor_keys = _vendor_keys(db, registration, vendor_name)

    # What history knows about the vendor, apart from what the document prints:
    # atoms, the YAML and the identity details must reflect the document.
    detail_corrections = check_vendor_details(db, extracted, vendor_name, vendor_keys)
    if detail_corrections:
        enriched = extracted.setdefault("_enriched", {})
        for correction in detail_corrections:
            enriched[correction.field] = correction.suggested
            logger.info(
                f"Historical: {correction.field} known from history "
                f"→ '{correction.suggested}' (not written to the document)"
            )
    result.corrections.extend(detail_corrections)

    # Check product name consistency
    line_items = extracted.get("line_items") or []
    result.products_total = len(line_items)
    if preserve_item_names:
        product_corrections = []
    else:
        product_corrections = check_product_names(
            db, extracted, vendor_name, vendor_keys
        )
    products_matched = 0

    for correction in product_corrections:
        # Parse "line_items[2].name" → index 2
        try:
            idx = int(correction.field.split("[")[1].split("]")[0])
            if 0 <= idx < len(line_items):
                line_items[idx]["name"] = correction.suggested
                products_matched += 1
                logger.debug(
                    f"Historical: product name corrected "
                    f"'{correction.original}' → '{correction.suggested}'"
                )
        except IndexError, ValueError:
            pass

    result.products_matched = products_matched
    result.corrections.extend(product_corrections)

    # OCR spell correction for item names via this vendor's item identities
    if not preserve_item_names:
        from alibi.identities.matching import suggest_item_correction

        for i, item in enumerate(line_items):
            item_name = (item.get("name") or "").strip()
            if not item_name or len(item_name) < 3 or item.get("confirmed"):
                continue

            corrected = suggest_item_correction(
                db, item_name, vendor_name=vendor_name, vendor_keys=vendor_keys
            )
            if corrected and corrected != item_name:
                line_items[i]["name"] = corrected
                result.corrections.append(
                    HistoricalCorrection(
                        field=f"line_items[{i}].name",
                        original=item_name,
                        suggested=corrected,
                        reason="item_name_correction",
                        confidence=0.82,
                    )
                )
                logger.info(
                    "Historical: item name corrected '%s' → '%s'",
                    item_name,
                    corrected,
                )

    # Feed discoveries back to identity system
    try:
        from alibi.identities.matching import ensure_vendor_identity

        ensure_vendor_identity(
            db,
            vendor_name=vendor_name,
            vendor_key=make_vendor_key(registration, None) if registration else None,
            vat_number=extracted.get("vendor_vat"),
            tax_id=extracted.get("vendor_tax_id"),
            legal_name=(extracted.get("vendor_legal_name") or "").strip() or None,
            source="historical",
        )
    except Exception as e:
        logger.debug(f"Identity feedback from historical skipped: {e}")

    return result
