"""YAML intermediary file support for extraction caching.

YAML caches live in a dedicated store tree, decoupled from source documents:

    ``<yaml_store>/<user_id>/<doc_type>/<stem>.alibi.yaml``

Default store: ``data/yaml_store/`` (configurable via ``ALIBI_YAML_STORE``).
Source files can be purged without affecting YAML caches.

On re-processing, reads from YAML if present (skips LLM). Users can edit
the YAML to correct OCR errors, add barcodes, fill missing fields before
re-ingestion.

Outputs all expected fields per document type with empty values for
unextracted fields, making the file a self-documenting template.
"""

import glob as _glob
import logging
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

YAML_SUFFIX = ".alibi.yaml"
YAML_VERSION = 5

# ---------------------------------------------------------------------------
# YAML store root
# ---------------------------------------------------------------------------
_yaml_store_root: Path | None = None
_yaml_store_initialized = False


def _get_yaml_store_root() -> Path | None:
    """Get the yaml store root directory, lazily initialized from config.

    Returns None only in testing when no explicit root is set.
    """
    global _yaml_store_root, _yaml_store_initialized
    if not _yaml_store_initialized:
        try:
            from alibi.config import get_config

            _yaml_store_root = get_config().get_yaml_store_path()
        except Exception:
            _yaml_store_root = None
        _yaml_store_initialized = True
    return _yaml_store_root


def set_yaml_store_root(root: Path | None) -> None:
    """Override the yaml store root (for testing)."""
    global _yaml_store_root, _yaml_store_initialized
    _yaml_store_root = root
    _yaml_store_initialized = True


def reset_yaml_store() -> None:
    """Reset to config-derived value on next access."""
    global _yaml_store_initialized
    _yaml_store_initialized = False


# ---------------------------------------------------------------------------
# Document-type field templates
# All expected fields per document type. Missing values are written as empty
# strings or None so users can fill them in.
# ---------------------------------------------------------------------------

_RECEIPT_FIELDS: dict[str, Any] = {
    "vendor": "",
    "vendor_legal_name": "",
    "vendor_address": "",
    "vendor_phone": "",
    "vendor_website": "",
    "vendor_vat": "",
    "vendor_tax_id": "",
    "date": "",
    "time": "",
    "currency": "",
    "language": "",
    "total": None,
    "subtotal": None,
    "tax_total": None,
    "discount": None,
    "payment_method": "",
    "amount_tendered": None,
    "change_due": None,
    "card_type": "",
    "card_last4": "",
    "authorization_code": "",
    "terminal_id": "",
    "merchant_id": "",
    "vat_analysis": {},
}

_RECEIPT_ITEM_FIELDS: dict[str, Any] = {
    "name": "",
    "quantity": 1,
    "unit": "pcs",
    "unit_raw": "",
    "unit_quantity": None,
    "unit_price": None,
    "total_price": None,
    "tax_code": "",
    "tax_rate": None,
    "discount": None,
    "brand": "",
    "category": "",
    "barcode": "",
}

_PAYMENT_FIELDS: dict[str, Any] = {
    "vendor": "",
    "vendor_legal_name": "",
    "vendor_vat": "",
    "vendor_tax_id": "",
    "date": "",
    "time": "",
    "currency": "",
    "total": None,
    "payment_method": "",
    "amount_tendered": None,
    "change_due": None,
    "card_type": "",
    "card_last4": "",
    "authorization_code": "",
    "terminal_id": "",
    "merchant_id": "",
}

_INVOICE_FIELDS: dict[str, Any] = {
    "issuer": "",
    "issuer_legal_name": "",
    "issuer_address": "",
    "issuer_phone": "",
    "issuer_website": "",
    "issuer_vat": "",
    "issuer_tax_id": "",
    "invoice_number": "",
    "issue_date": "",
    "due_date": "",
    "customer": "",
    "billing_address": "",
    "payment_terms": "",
    "po_number": "",
    "currency": "",
    "language": "",
    "amount": None,
    "subtotal": None,
    "tax_total": None,
    "discount": None,
    "vat_analysis": {},
}

_INVOICE_ITEM_FIELDS: dict[str, Any] = {
    "name": "",
    "quantity": 1,
    "unit": "pcs",
    "unit_price": None,
    "total_price": None,
    "tax_code": "",
    "tax_rate": None,
    "discount": None,
    "barcode": "",
}

_STATEMENT_FIELDS: dict[str, Any] = {
    "bank": "",
    "account_number": "",
    "iban": "",
    "statement_period_start": "",
    "statement_period_end": "",
    "opening_balance": None,
    "closing_balance": None,
    "currency": "",
}

_STATEMENT_TXN_FIELDS: dict[str, Any] = {
    "date": "",
    "description": "",
    "amount": None,
    "balance": None,
    "type": "",
}

_CONTRACT_FIELDS: dict[str, Any] = {
    "vendor": "",
    "vendor_legal_name": "",
    "vendor_vat": "",
    "vendor_tax_id": "",
    "date": "",
    "effective_date": "",
    "expiration_date": "",
    "payment_terms": "",
    "renewal_terms": "",
    "termination_terms": "",
    "total_value": None,
    "currency": "",
}

_WARRANTY_FIELDS: dict[str, Any] = {
    "vendor": "",
    "vendor_legal_name": "",
    "product": "",
    "serial_number": "",
    "purchase_date": "",
    "warranty_start": "",
    "warranty_end": "",
    "warranty_type": "",
    "coverage": "",
}

_TYPE_FIELDS: dict[str, dict[str, Any]] = {
    "receipt": _RECEIPT_FIELDS,
    "payment_confirmation": _PAYMENT_FIELDS,
    "invoice": _INVOICE_FIELDS,
    "statement": _STATEMENT_FIELDS,
    "contract": _CONTRACT_FIELDS,
    "warranty": _WARRANTY_FIELDS,
}

_TYPE_ITEM_FIELDS: dict[str, dict[str, Any]] = {
    "receipt": _RECEIPT_ITEM_FIELDS,
    "invoice": _INVOICE_ITEM_FIELDS,
    "statement": _STATEMENT_TXN_FIELDS,
}


SUPPORTED_DOCUMENT_TYPES = list(_TYPE_FIELDS.keys())


def generate_blank_template(
    document_type: str, include_meta: bool = True
) -> dict[str, Any]:
    """Generate a blank YAML template for a document type.

    Returns dict ready for yaml.dump() with all expected fields as empty defaults.
    Useful for manual YAML creation without running alibi extraction.

    Args:
        document_type: One of SUPPORTED_DOCUMENT_TYPES.
        include_meta: Whether to include the _meta block.

    Returns:
        Template dict.

    Raises:
        ValueError: If document_type is not supported.
    """
    if document_type not in _TYPE_FIELDS:
        raise ValueError(
            f"Unknown document type '{document_type}'. "
            f"Supported: {', '.join(SUPPORTED_DOCUMENT_TYPES)}"
        )

    output: dict[str, Any] = {}
    if include_meta:
        output["_meta"] = {
            "version": YAML_VERSION,
            "extracted_at": "",
            "source": "",
        }
    output["document_type"] = document_type

    for key, default in _TYPE_FIELDS[document_type].items():
        output[key] = default

    item_template = _TYPE_ITEM_FIELDS.get(document_type)
    if item_template is not None:
        items_key = "transactions" if document_type == "statement" else "line_items"
        output[items_key] = [dict(item_template)]

    return output


def get_yaml_path(
    source_path: Path,
    is_group: bool = False,
    *,
    user_id: str = "system",
    doc_type: str = "unsorted",
) -> Path:
    """Get the .alibi.yaml path for a source document.

    Returns ``<yaml_store>/<user_id>/<doc_type>/<stem>.alibi.yaml``.

    Falls back to sidecar placement (next to source) only when no store is
    configured (testing without explicit store setup).

    Args:
        source_path: Path to the source file or folder
        is_group: True if source_path is a folder (document group)
        user_id: Owner user ID (default "system")
        doc_type: Document type for store organization (default "unsorted")

    Returns:
        Path to the corresponding .alibi.yaml file
    """
    store = _get_yaml_store_root()
    if store is not None:
        stem = source_path.name if is_group else source_path.stem
        return store / user_id / doc_type / f"{stem}{YAML_SUFFIX}"
    # Test-only fallback: sidecar next to source
    if is_group:
        return source_path / YAML_SUFFIX
    return source_path.parent / f"{source_path.stem}{YAML_SUFFIX}"


def read_yaml_cache(
    source_path: Path,
    is_group: bool = False,
    *,
    user_id: str = "system",
    doc_type: str = "unsorted",
) -> dict[str, Any] | None:
    """Read cached extraction data from .alibi.yaml if it exists.

    Requires YAML_VERSION match. Stale caches are rejected — re-extract.

    Args:
        source_path: Path to the source file or folder
        is_group: True if source_path is a folder (document group)
        user_id: Owner user ID for store lookup
        doc_type: Document type for store lookup

    Returns:
        Extracted data dict if YAML exists and is valid, None otherwise
    """
    yaml_path = get_yaml_path(source_path, is_group, user_id=user_id, doc_type=doc_type)

    if not yaml_path.exists():
        return None

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            logger.warning(f"Invalid YAML structure in {yaml_path}")
            return None

        version = data.get("_meta", {}).get("version")
        if version != YAML_VERSION:
            logger.warning(
                f"YAML version {version} != required {YAML_VERSION} "
                f"in {yaml_path}, re-extract needed"
            )
            return None

        # Strip metadata, return the extraction data.
        extracted = {k: v for k, v in data.items() if k != "_meta"}

        logger.info(f"Loaded extraction from YAML cache: {yaml_path}")
        return extracted

    except yaml.YAMLError as e:
        logger.warning(f"Failed to parse YAML {yaml_path}: {e}")
        return None
    except Exception as e:
        logger.warning(f"Failed to read YAML cache {yaml_path}: {e}")
        return None


# Line-item keys only the owner's edits (alibi/services/confirmed_fields.py) may
# write: a `confirmed` list makes ingest stamp the item user_confirmed and
# `excluded` takes the line out of the fact, so a model's output (or text on
# the photographed receipt) must never carry one in.
OWNER_ONLY_ITEM_KEYS = ("confirmed", "reconciled_from", "excluded", "excluded_reason")

# The same for the document: `items_unreliable` takes its items out of analytics.
OWNER_ONLY_DOCUMENT_KEYS = ("items_unreliable", "items_unreliable_reason")


def drop_owner_only_keys(items: Any) -> None:
    """Remove ``OWNER_ONLY_ITEM_KEYS`` from extracted line items, in place.

    In place, so the data ingested right after the YAML is written matches it.
    """
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        for key in OWNER_ONLY_ITEM_KEYS:
            if item.pop(key, None) is not None:
                logger.warning(
                    "Dropped %r from extracted item %r", key, item.get("name")
                )


def drop_owner_only_document_keys(data: dict[str, Any]) -> None:
    """Remove ``OWNER_ONLY_DOCUMENT_KEYS`` from an extraction, in place."""
    for key in OWNER_ONLY_DOCUMENT_KEYS:
        if data.pop(key, None) is not None:
            logger.warning("Dropped %r from an extraction", key)


def write_yaml_cache(
    source_path: Path,
    extracted_data: dict[str, Any],
    document_type: str,
    is_group: bool = False,
    ocr_model: str | None = None,
    structure_model: str | None = None,
    confidence: float | None = None,
    ocr_text: str | None = None,
    pipeline: str | None = None,
    parser_confidence: float | None = None,
    parser_gaps: list[str] | None = None,
    file_hash: str | None = None,
    perceptual_hash: str | None = None,
    needs_review: bool = False,
    user_id: str = "system",
    ocr_route: str | None = None,
    ocr_cross_check: str | None = None,
) -> Path | None:
    """Write extraction data as .alibi.yaml.

    When yaml_store is configured, writes to the store tree.
    Otherwise writes as a sidecar alongside the source document.

    Outputs all expected fields per document type with empty/null values
    for unextracted fields. Users can fill in missing values (barcodes,
    vendor details, etc.) and re-process to update the database.

    Args:
        source_path: Path to the source file or folder
        extracted_data: Raw LLM extraction output
        document_type: Detected document type string
        is_group: True if source_path is a folder (document group)
        ocr_model: Engine or model that produced the kept OCR text (glm-ocr,
            apple-vision, or the fallback model)
        ocr_route: How the image was read (primary, apple_vision,
            fallback_crop_tiled, ...); optional, absent in older files
        ocr_cross_check: "agree" / "disagree" / "partial" when a second OCR
            reading was compared on the total ("partial": the totals agree but
            the kept reading lacks header fields the other one has); optional,
            absent in older files
        structure_model: Structure model name
        confidence: Verification confidence score (0-1)
        ocr_text: Raw OCR text
        pipeline: Pipeline identifier
        parser_confidence: Heuristic parser confidence
        parser_gaps: Fields the parser couldn't fill
        needs_review: If True, mark _meta.needs_review=true for human review
        file_hash: SHA-256 of source file (stored in _meta for source-less re-ingestion)
        perceptual_hash: dHash of source image (stored in _meta)
        user_id: Owner user ID for store path

    Returns:
        Path to the written YAML file, or None on failure
    """
    yaml_path = get_yaml_path(
        source_path, is_group, user_id=user_id, doc_type=document_type
    )
    # Another document's YAML at this stem path (same file name, other photo):
    # write ours beside it as <stem>.<hash8>.alibi.yaml instead of overwriting.
    if file_hash and yaml_path.exists():
        existing = read_yaml_meta(yaml_path)
        if (
            existing is not None
            and yaml_belongs_to(existing, source_path, file_hash) is False
        ):
            stem = yaml_path.name[: -len(YAML_SUFFIX)]
            yaml_path = yaml_path.with_name(f"{stem}.{file_hash[:8]}{YAML_SUFFIX}")

    # Build YAML-friendly output
    output: dict[str, Any] = {
        "_meta": {
            "version": YAML_VERSION,
            "extracted_at": datetime.now().isoformat(),
            "source": str(source_path),
            "source_path": str(source_path.resolve()),
            "is_group": is_group,
        },
        "document_type": document_type,
    }

    if file_hash:
        output["_meta"]["file_hash"] = file_hash
    if perceptual_hash:
        output["_meta"]["perceptual_hash"] = perceptual_hash
    if ocr_model:
        output["_meta"]["ocr_model"] = ocr_model
    if ocr_route:
        output["_meta"]["ocr_route"] = ocr_route
    if ocr_cross_check:
        output["_meta"]["ocr_cross_check"] = ocr_cross_check
    if structure_model:
        output["_meta"]["structure_model"] = structure_model
    if confidence is not None:
        output["_meta"]["confidence"] = round(confidence, 3)
    if ocr_text:
        output["_meta"]["ocr_text"] = ocr_text
    if pipeline:
        output["_meta"]["pipeline"] = pipeline
    if parser_confidence is not None:
        output["_meta"]["parser_confidence"] = round(parser_confidence, 3)
    if parser_gaps:
        output["_meta"]["parser_gaps"] = parser_gaps
    if needs_review:
        output["_meta"]["needs_review"] = True

    # Start with the template fields for this document type,
    # then overlay with extracted data.
    template = _TYPE_FIELDS.get(document_type, {})
    item_template = _TYPE_ITEM_FIELDS.get(document_type)

    # Write template fields first (provides structure for user editing)
    for key, default in template.items():
        value = extracted_data.get(key)
        if value is not None and value != "":
            output[key] = _yaml_safe_value(value)
        else:
            output[key] = default

    drop_owner_only_document_keys(extracted_data)
    # Write non-template fields from extraction (preserves any extra data)
    for key, value in extracted_data.items():
        if key == "document_type":
            continue
        if key.startswith("_"):
            continue
        if key in template:
            continue  # Already written above
        if key in ("line_items", "items", "transactions"):
            continue  # Handled below
        output[key] = _yaml_safe_value(value)

    # Write line items / transactions with complete field templates
    items_key = "transactions" if document_type == "statement" else "line_items"
    raw_items = extracted_data.get(items_key) or extracted_data.get("line_items") or []
    for list_key in ("line_items", "items", "transactions"):
        drop_owner_only_keys(
            extracted_data.get(list_key)
        )  # every list the parser reads

    if item_template is not None:
        complete_items = []
        for raw_item in raw_items:
            item: dict[str, Any] = {}
            # Template fields first
            for field, default in item_template.items():
                value = raw_item.get(field) if isinstance(raw_item, dict) else None
                if value is not None and value != "":
                    item[field] = _yaml_safe_value(value)
                else:
                    item[field] = default
            # Extra fields from extraction
            if isinstance(raw_item, dict):
                for field, value in raw_item.items():
                    if field not in item_template:
                        item[field] = _yaml_safe_value(value)
            complete_items.append(item)
        output[items_key] = complete_items
    elif raw_items:
        output[items_key] = [_yaml_safe_value(item) for item in raw_items]

    try:
        yaml_path.parent.mkdir(parents=True, exist_ok=True)

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(
                output,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
                width=120,
            )

        logger.info(f"Wrote extraction cache: {yaml_path}")

        # Track for git versioning (best-effort)
        try:
            from alibi.mycelium.yaml_versioning import get_yaml_versioner

            get_yaml_versioner().track(yaml_path)
        except Exception as ve:
            logger.debug(f"YAML git tracking skipped: {ve}")

        return yaml_path

    except Exception as e:
        logger.warning(f"Failed to write YAML cache {yaml_path}: {e}")
        return None


def read_yaml_with_meta(
    source_path: Path,
    is_group: bool = False,
    *,
    user_id: str = "system",
    doc_type: str = "unsorted",
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Read cached extraction data and _meta from .alibi.yaml.

    Like read_yaml_cache but returns (extracted_data, meta_dict) instead
    of stripping meta. Returns None on missing, invalid, or version mismatch.
    """
    yaml_path = get_yaml_path(source_path, is_group, user_id=user_id, doc_type=doc_type)

    if not yaml_path.exists():
        return None

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            logger.warning(f"Invalid YAML structure in {yaml_path}")
            return None

        meta = data.get("_meta", {})
        version = meta.get("version")
        if version != YAML_VERSION:
            logger.warning(
                f"YAML version {version} != required {YAML_VERSION} "
                f"in {yaml_path}, re-extract needed"
            )
            return None

        extracted = {k: v for k, v in data.items() if k != "_meta"}
        logger.info(f"Loaded extraction+meta from YAML: {yaml_path}")
        return extracted, meta

    except yaml.YAMLError as e:
        logger.warning(f"Failed to parse YAML {yaml_path}: {e}")
        return None
    except Exception as e:
        logger.warning(f"Failed to read YAML {yaml_path}: {e}")
        return None


def compute_yaml_hash(
    source_path: Path,
    is_group: bool = False,
    *,
    user_id: str = "system",
    doc_type: str = "unsorted",
) -> str | None:
    """Compute SHA-256 of the .alibi.yaml file bytes.

    Returns None if the YAML file doesn't exist.
    """
    import hashlib

    yaml_path = get_yaml_path(source_path, is_group, user_id=user_id, doc_type=doc_type)
    if not yaml_path.exists():
        return None

    try:
        return hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    except OSError as e:
        logger.warning(f"Failed to hash YAML {yaml_path}: {e}")
        return None


def resolve_source_from_yaml(yaml_path: Path) -> tuple[Path, bool] | None:
    """Reverse of get_yaml_path: find the source document for a YAML file.

    Reads ``_meta.source_path`` and ``_meta.is_group`` from the YAML.
    Returns ``(source_path, is_group)`` or None if the YAML is missing/invalid.
    """
    if not yaml_path.exists():
        return None

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return None
        meta = data.get("_meta", {})
        source_path_str = meta.get("source_path")
        if not source_path_str:
            logger.warning(f"YAML missing _meta.source_path: {yaml_path}")
            return None
        return Path(source_path_str), bool(meta.get("is_group", False))
    except Exception as e:
        logger.warning(f"Failed to resolve source from {yaml_path}: {e}")
        return None


def read_yaml_direct(
    yaml_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Read extracted data and _meta from a known .alibi.yaml path.

    Like read_yaml_with_meta but takes the YAML path directly instead of
    resolving it from a source path. Returns (extracted_data, meta) or None.
    """
    if not yaml_path.exists():
        return None
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return None
        meta = data.get("_meta", {})
        if meta.get("version") != YAML_VERSION:
            return None
        extracted = {k: v for k, v in data.items() if k != "_meta"}
        return extracted, meta
    except Exception as e:
        logger.warning(f"Failed to read YAML {yaml_path}: {e}")
        return None


def read_yaml_meta(yaml_path: Path) -> dict[str, Any] | None:
    """Return the ``_meta`` block of a YAML file ({} if absent), None if unreadable."""
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    meta = data.get("_meta")
    return meta if isinstance(meta, dict) else {}


def rewrite_yaml_file_hash(yaml_path: Path, old_hash: str, new_hash: str) -> bool:
    """Replace ``_meta.file_hash`` ``old_hash`` with ``new_hash`` in a YAML.

    Used when the source file changed after its YAML was written: the
    document now records the new hash, and the YAML must too, or the
    hash-first ownership check (``yaml_belongs_to``) disowns it and later
    edits are ignored. See ``rewrite_yaml_meta_value``.
    """
    return rewrite_yaml_meta_value(yaml_path, "file_hash", old_hash, new_hash)


def rewrite_yaml_meta_values(
    yaml_path: Path, values: dict[str, str]
) -> dict[str, str] | None:
    """Set several ``_meta`` string keys of a YAML that are present and differ.

    Only keys the YAML already records are changed (a key that is absent stays
    absent). Returns the values that were replaced, ``{}`` when nothing
    differed, or None when a write failed (the keys written before it are put
    back). Passing the returned dict undoes the change.
    """
    meta = read_yaml_meta(yaml_path)
    if meta is None:
        return None
    replaced: dict[str, str] = {}
    for key, new in values.items():
        old = meta.get(key)
        if not isinstance(old, str) or old == new:
            continue
        if not rewrite_yaml_meta_value(yaml_path, key, old, new):
            if replaced:
                rewrite_yaml_meta_values(yaml_path, replaced)
            return None
        replaced[key] = old
    return replaced


def rewrite_yaml_meta_value(
    yaml_path: Path, key: str, old: str, new: str, *, in_place_only: bool = False
) -> bool:
    """Replace ``_meta.<key>`` ``old`` with ``new`` in a YAML.

    The value text is replaced in place, so the owner's formatting, comments
    and line endings stay; the file is rewritten whole only when the old
    value does not appear exactly once (with ``in_place_only``, it is then
    left alone and False returned). The new content is written to a
    temporary file and renamed over the YAML, so a crash never leaves it half
    written. Returns True when written.
    """
    try:
        text = yaml_path.read_bytes().decode("utf-8")
        data = yaml.safe_load(text)
    except Exception as e:
        logger.warning(f"Cannot read {yaml_path} to update _meta.{key}: {e}")
        return False
    meta = data.get("_meta") if isinstance(data, dict) else None
    if not isinstance(meta, dict) or meta.get(key) != old:
        return False
    new_text: str | None = None
    # A value written bare can read back as a number ("6860696969696969");
    # then it is written quoted.
    for written in (new, f"'{new}'") if text.count(old) == 1 else ():
        candidate = text.replace(old, written)
        try:
            parsed = yaml.safe_load(candidate)
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict) and (parsed.get("_meta") or {}).get(key) == new:
            new_text = candidate
            break
    if new_text is None and in_place_only:
        return False
    if new_text is None:
        meta[key] = new
        new_text = yaml.dump(
            data,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
            width=120,
        )
        if "\r\n" in text:
            new_text = new_text.replace("\n", "\r\n")
    target = yaml_path.resolve()  # a symlinked YAML keeps its link
    tmp: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        tmp = Path(tmp_name)
        with os.fdopen(fd, "wb") as f:
            f.write(new_text.encode("utf-8"))
        shutil.copymode(target, tmp)
        os.replace(tmp, target)
    except OSError as e:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        logger.warning(f"Cannot write {yaml_path} to update _meta.{key}: {e}")
        return False
    logger.info(f"Updated _meta.{key} in {yaml_path}")
    return True


def yaml_belongs_to(
    meta: dict[str, Any], source_path: Path, file_hash: str | None
) -> bool | None:
    """Whether a YAML's ``_meta`` identifies it as the YAML of this document.

    YAMLs are named by file stem, which other documents can share. The content
    hash decides when both sides have one: a moved original keeps its hash, and
    a new file reusing an old name does not. Otherwise the recorded source path
    decides. None when the YAML records neither (cannot tell).
    """
    recorded_hash = meta.get("file_hash")
    if file_hash and recorded_hash:
        return bool(recorded_hash == file_hash)
    recorded = meta.get("source_path") or meta.get("source")
    if recorded:
        return str(recorded) in {str(source_path), str(source_path.resolve())}
    return None


def _stem_candidates(root: Path, stem: str) -> list[Path]:
    """``<stem>.alibi.yaml`` and the hash-suffixed ``<stem>.<hash8>.alibi.yaml``."""
    found = set(root.rglob(f"{_glob.escape(stem)}{YAML_SUFFIX}"))
    found |= {
        p
        for p in root.rglob(f"{_glob.escape(stem)}.*{YAML_SUFFIX}")
        if re.fullmatch(r"[0-9a-f]{8}", p.name[len(stem) + 1 : -len(YAML_SUFFIX)])
    }
    return sorted(found)


def find_yaml_in_store(
    source_path: Path,
    is_group: bool = False,
    *,
    user_id: str | None = "system",
    file_hash: str | None = None,
) -> Path | None:
    """Search the yaml_store for this document's YAML by file stem.

    Searches across all doc_type subdirectories under the user_id, or across
    the entire store when user_id is None (owner unknown, e.g. re-ingesting a
    document that was uploaded under a real user rather than "system").
    Use when the doc_type is unknown (e.g., before extraction determines it).

    Other documents can share the stem (``IMG_1191.jpeg`` from two folders), so
    a match must belong to this document (``yaml_belongs_to``). A source-path
    match wins over a hash-only match, then the newest file. A YAML recording
    no identity is accepted only when it is the sole candidate.

    Returns the matching YAML path, or None.
    """
    store = _get_yaml_store_root()
    if store is None:
        return None
    stem = source_path.name if is_group else source_path.stem
    search_root = store if user_id is None else store / user_id
    if not search_root.exists():
        return None
    candidates = _stem_candidates(search_root, stem)
    owned: list[tuple[bool, float, Path]] = []
    unverifiable: list[Path] = []
    paths = {str(source_path), str(source_path.resolve())}
    for cand in candidates:
        meta = read_yaml_meta(cand)
        if meta is None:
            continue
        belongs = yaml_belongs_to(meta, source_path, file_hash)
        if belongs:
            same_path = str(meta.get("source_path") or meta.get("source")) in paths
            owned.append((same_path, cand.stat().st_mtime, cand))
        elif belongs is None:
            unverifiable.append(cand)
    if owned:
        return max(owned, key=lambda t: (t[0], t[1]))[2]
    if len(candidates) == 1 and unverifiable:
        return unverifiable[0]
    return None


def scan_yaml_store() -> list[Path]:
    """Find all .alibi.yaml files in the yaml_store.

    Returns:
        Sorted list of paths to .alibi.yaml files.
    """
    store = _get_yaml_store_root()
    if store is None or not store.exists():
        return []
    return sorted(store.rglob(f"*{YAML_SUFFIX}"))


def _yaml_safe_value(value: Any) -> Any:
    """Convert value to YAML-safe type.

    Handles Decimal, date, datetime, and nested structures.
    """
    from datetime import date, datetime
    from decimal import Decimal

    if isinstance(value, Decimal):
        return float(value)
    elif isinstance(value, datetime):
        return value.isoformat()
    elif isinstance(value, date):
        return value.isoformat()
    elif isinstance(value, dict):
        return {k: _yaml_safe_value(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        return [_yaml_safe_value(item) for item in value]
    elif hasattr(value, "value"):
        # Enum-like objects
        return value.value
    return value
