"""Document processing pipeline."""

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from alibi.config import get_config
from alibi.atoms.parser import parse_extraction
from alibi.clouds.review import collapse_cloud
from alibi.clouds.formation import (
    BundleSummary,
    add_bundle_to_cloud,
    cloud_registry_ids,
    cloud_tip,
    create_cloud_for_bundle,
    extract_bundle_summary,
    find_cloud_for_bundle,
    find_split_tip_partner,
    find_tipped_slip_for_receipt,
    registry_identity_ids,
)
from alibi.db.connection import DatabaseManager
from alibi.db import v2_store
from alibi.extraction.fiscal_qr import find_fiscal_qr, reconcile_fiscal_qr
from alibi.normalizers.dates import canadian_date_from_text, us_date_from_text
from alibi.normalizers.jurisdiction import apply_jurisdiction
from alibi.normalizers.tax_ids import eu_vat_valid
from alibi.processing.trip_context import apply_trip_context
from alibi.normalizers.units import init_unit_mappings
from alibi.db.models import (
    BundleType,
    Document,
    DocumentType,
    RecordType,
)
from alibi.extraction.historical import apply_historical_corrections
from alibi.extraction.pdf import PDFExtractionError, extract_from_pdf
from alibi.extraction.prompts import classify_from_extraction
from alibi.extraction.verification import verify_extraction
from alibi.extraction.vision import (
    VisionExtractionError,
    detect_document_type as vision_detect_document_type,
    extract_from_image,
    extract_from_images,
)
from alibi.extraction.yaml_cache import (
    YAML_VERSION,
    compute_yaml_hash,
    find_yaml_in_store,
    get_yaml_path,
    yaml_belongs_to,
    read_yaml_cache,
    read_yaml_with_meta,
    rewrite_yaml_file_hash,
    rewrite_yaml_meta_values,
    write_yaml_cache,
)
from alibi.matching.same_document import compare as compare_readings
from alibi.matching.same_document import has_enough_facts
from alibi.matching.duplicates import (
    canonicalize_vendor,
    compute_file_hash,
    compute_perceptual_hash,
    init_vendor_mappings,
    is_image_file,
)
from alibi.extraction.templates import (
    ParserHints,
    extract_template_fingerprint,
    detect_pos_provider,
    ensure_pos_identity,
    find_template_for_vendor,
    identity_holds_registration,
    load_vendor_details,
    load_vendor_template,
    merge_template,
    record_extraction_observation,
    resolve_hints,
    save_vendor_details,
    save_vendor_template,
)
from alibi.processing.folder_router import FolderContext
from alibi.processing.watcher import is_supported_file
from alibi.refiners.registry import get_refiner

logger = logging.getLogger(__name__)

# Per-type skip-LLM thresholds when folder-routed (parser runs correct type
# from the start, so its confidence is more reliable).
_FOLDER_ROUTED_SKIP_THRESHOLD: dict[DocumentType, float] = {
    DocumentType.RECEIPT: 0.8,
    DocumentType.PAYMENT_CONFIRMATION: 0.8,
    DocumentType.STATEMENT: 0.85,
    DocumentType.INVOICE: 0.85,
}

# Single source-of-truth: string label → DocumentType.
# Used by vision detection, YAML cache type override, and LLM type override.
STR_TO_ARTIFACT_TYPE: dict[str, DocumentType] = {
    "receipt": DocumentType.RECEIPT,
    "invoice": DocumentType.INVOICE,
    "payment_confirmation": DocumentType.PAYMENT_CONFIRMATION,
    "statement": DocumentType.STATEMENT,
    "warranty": DocumentType.WARRANTY,
    "contract": DocumentType.CONTRACT,
}

# Types where LLM extraction document_type can override vision detection.
# Excludes receipt (would be a no-op).
_LLM_OVERRIDABLE_TYPES = {
    "invoice",
    "payment_confirmation",
    "contract",
    "warranty",
    "statement",
}

# Mapping from DocumentType to RecordType for refiner routing
ARTIFACT_TO_RECORD_TYPE: dict[DocumentType, RecordType] = {
    DocumentType.RECEIPT: RecordType.PURCHASE,
    DocumentType.INVOICE: RecordType.INVOICE,
    DocumentType.STATEMENT: RecordType.STATEMENT,
    DocumentType.WARRANTY: RecordType.WARRANTY,
    DocumentType.POLICY: RecordType.INSURANCE,
    DocumentType.PAYMENT_CONFIRMATION: RecordType.PAYMENT,
    DocumentType.CONTRACT: RecordType.CONTRACT,
}


def _is_pdf(path: Path) -> bool:
    return path.suffix.lower() == ".pdf"


class _RebuildFailed(Exception):
    """A re-ingest's rebuild stored no document; its transaction is undone."""


@dataclass
class ProcessingResult:
    """Result of processing a document."""

    success: bool
    file_path: Path
    document_id: str | None = None  # v2 document ID
    is_duplicate: bool = False
    duplicate_of: str | None = None
    error: str | None = None
    extracted_data: dict[str, Any] | None = None
    refined_data: dict[str, Any] | None = None
    line_items: list[dict[str, Any]] = field(default_factory=list)
    record_type: RecordType | None = None
    source: str | None = None  # Entry point provenance
    user_id: str | None = None  # User who submitted the document
    # The file was moved: the document's path was updated in place, nothing
    # was rebuilt (see ``ProcessingPipeline._relocate_document``).
    relocated: bool = False


@dataclass
class _ExtractionMeta:
    """Pipeline metadata stripped from extraction results."""

    confidence: float | None = None
    ocr_text: str | None = None
    pipeline_type: str = "two_stage"
    parser_confidence: float | None = None
    parser_gaps: list[str] | None = None
    ocr_model: str | None = None  # engine that produced the kept OCR text
    ocr_route: str | None = None  # how it was read (primary, apple_vision, ...)
    ocr_cross_check: str | None = None  # "agree" / "disagree" / "partial"


class ProcessingPipeline:
    """Document processing pipeline."""

    def __init__(
        self,
        db: DatabaseManager | None = None,
        space_id: str = "default",
        user_id: str = "system",
    ) -> None:
        """Initialize the pipeline.

        Args:
            db: Database manager (creates one if not provided)
            space_id: Space to store artifacts in
            user_id: User performing the processing
        """
        self.config = get_config()
        self.db = db
        self.space_id = space_id
        self.user_id = user_id
        self._owns_db = db is None

        # Load user unit alias overrides
        init_unit_mappings(self.config.get_unit_aliases_path())

        # Load user vendor alias overrides
        init_vendor_mappings(self.config.get_vendor_aliases_path())

    def _get_db(self) -> DatabaseManager:
        """Get or create database manager."""
        if self.db is None:
            self.db = DatabaseManager(self.config)
            if not self.db.is_initialized():
                self.db.initialize()
        return self.db

    # Alias for backward-compat; prefer module-level STR_TO_ARTIFACT_TYPE.
    _VISION_TYPE_MAP = STR_TO_ARTIFACT_TYPE

    def _detect_document_type(self, file_path: Path) -> DocumentType:
        """Detect document type from file.

        For images, uses the LLM vision model to classify the document.
        For PDFs, renders the first page to an image and uses vision detection.
        Falls back to extension-based defaults if vision detection fails.
        """
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return self._detect_pdf_type(file_path)

        if suffix in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}:
            return self._detect_image_type(file_path)

        return DocumentType.OTHER

    def _detect_image_type(self, file_path: Path) -> DocumentType:
        """Detect document type from an image file via vision model."""
        try:
            detected = vision_detect_document_type(file_path)
            mapped = STR_TO_ARTIFACT_TYPE.get(detected)
            if mapped is not None:
                logger.info(f"Vision detected {file_path.name} as {detected}")
                return mapped
            logger.debug(
                f"Vision returned '{detected}' for {file_path.name}, "
                f"defaulting to receipt"
            )
        except Exception as e:
            logger.warning(
                f"Vision type detection failed for {file_path.name}: {e}, "
                f"defaulting to receipt"
            )
        return DocumentType.RECEIPT

    def _detect_pdf_type(self, file_path: Path) -> DocumentType:
        """Detect document type from a PDF by rendering first page to image.

        Falls back to INVOICE if vision detection fails or pdf2image
        is unavailable.
        """
        import tempfile

        try:
            from pdf2image import convert_from_path
        except ImportError:
            logger.debug("pdf2image not available, defaulting PDF to invoice")
            return DocumentType.INVOICE

        try:
            images = convert_from_path(file_path, dpi=150, first_page=1, last_page=1)
            if not images:
                return DocumentType.INVOICE

            with tempfile.NamedTemporaryFile(
                suffix=".png", delete=False, prefix="alibi_pdf_type_"
            ) as tmp:
                images[0].save(tmp.name, "PNG")
                tmp_path = Path(tmp.name)

            try:
                detected = vision_detect_document_type(tmp_path)
                mapped = STR_TO_ARTIFACT_TYPE.get(detected)
                if mapped is not None:
                    logger.info(f"Vision detected PDF {file_path.name} as {detected}")
                    return mapped
                logger.debug(
                    f"Vision returned '{detected}' for PDF {file_path.name}, "
                    f"defaulting to invoice"
                )
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(
                f"PDF type detection failed for {file_path.name}: {e}, "
                f"defaulting to invoice"
            )

        return DocumentType.INVOICE

    # Phantom item names that card terminal slips produce
    _PHANTOM_ITEM_NAMES = {"PURCHASE", "PAYMENT", "SALE", "TOTAL"}

    # Total/tax/cash summary lines (anchored at start of the name). Covers
    # EN + Turkish (TOPLAM=total, KDV=VAT, TUTAR=amount, NAKIT=cash,
    # KREDI=credit). Anchored so a real product merely containing "tax" stays.
    #   + Russian: ИТОГО/ВСЕГО/СУММА=total, НДС=VAT, НАЛИЧНЫЕ=cash,
    #   СДАЧА=change, ОПЛАТА/ПЛАТЕЖ=payment, КАРТА=card, КОМИССИЯ=fee.
    _JUNK_ITEM_RE = re.compile(
        r"^\W*(?:TOPLAM|ARA\s*TOPLAM|TUTAR|KDV|TOTAL|SUB\s*-?\s*TOTAL|TAX|VAT|"
        r"NAKIT|KRED[İI]|CASH|CHANGE|BALANCE|"
        r"ИТОГО|ИТОГ|ВСЕГО|СУММА|НДС|НАЛИЧНЫЕ|СДАЧА|ОПЛАТА|ПЛАТЕЖ|КАРТА|"
        r"КОМИССИЯ|T\.?\s*G[İI]DA)\b",
        re.IGNORECASE,
    )

    # The amount rows of a card slip read as products by the structuring step:
    # "Amount", "Tip Amount", "Sale Amount". Whole name only, so a product that
    # merely starts with the word stays real. Not junk by name alone: a one-line
    # receipt (parking, a donation) can name its only row "Amount", so the rows
    # count as junk only on a document that is a slip (see ``_is_slip_junk_name``
    # and ``_looks_like_payment_confirmation``).
    _SLIP_AMOUNT_LABEL_RE = re.compile(
        r"^\W*(?:(?:sale|total|tip|base|net|gross)\s+)?amount\W*$", re.IGNORECASE
    )

    # Text only a card terminal slip prints: an approval or authorisation line,
    # a copy marker, a retrieval reference, the chip application id.
    _SLIP_EVIDENCE_RE = re.compile(
        r"\bAPPROVED\b|\bAUTH(?:ORI[SZ]ATION)?\b|\b(?:MERCHANT|CUSTOMER|"
        r"CARDHOLDER)\s+COPY\b|\bRRN\b|\bAID\s*:|\bTERMINAL\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _is_slip_amount_label(name: str) -> bool:
        return bool(
            ProcessingPipeline._SLIP_AMOUNT_LABEL_RE.match((name or "").strip())
        )

    @staticmethod
    def _has_slip_evidence(extracted_data: dict[str, Any]) -> bool:
        """Whether the extraction carries what only a card slip prints."""
        return bool(
            extracted_data.get("authorization_code")
            or extracted_data.get("terminal_id")
            or ProcessingPipeline._SLIP_EVIDENCE_RE.search(
                extracted_data.get("raw_text") or ""
            )
        )

    # Bank / terminal / card-network markers (matched ANYWHERE in the name).
    # Real product names virtually never contain these, so an item like
    # "TÜRKİYE BANKASI" or "ZIRAAT BANKASI Transaction" is a slip artifact.
    _JUNK_ITEM_ANYWHERE_RE = re.compile(
        r"\b(?:IBAN|RRN|BATCH|TERM[İI]NAL|[İI]SLEM|BANKAS[İI]|Z[İI]RAAT|"
        r"ONAY\s*KODU|AUTH\s*CODE|\bPOS\b|\bVISA\b|MASTERCARD|MAESTRO|"
        r"СБЕРБАНК)\b",
        re.IGNORECASE,
    )

    # Card / cash payment markers in raw OCR text. Presence of these alongside
    # no real items is the signal that a "receipt" is actually a payment slip.
    #   Russian slips: ОПЛАТА/ПЛАТЁЖ=payment, КАРТА=card, ТЕРМИНАЛ=terminal,
    #   КОД АВТОРИЗАЦИИ=auth code, МИР=Mir network, НАЛИЧНЫЕ=cash, СДАЧА=change,
    #   ОДОБРЕНО=approved (acquirer slips, e.g. Sberbank).
    _PAYMENT_SIGNAL_RE = re.compile(
        r"AUTH\s*CODE|CARDHOLDER|MERCHANT COPY|GOODS OR SERVICES|\bRRN\b|"
        r"BATCH\s*NO|payWave|\bVISA\b|MASTERCARD|MAESTRO|CONTACTLESS|TEMASS[İI]Z|"
        r"TERM[İI]NAL|[İI]SLEM|KRED[İI]|\bNAKIT\b|\bCASH\b|"
        r"ОПЛАТА|ПЛАТ[ЁЕ]Ж|КОД\s*АВТОРИЗАЦИИ|ТЕРМИНАЛ|\bКАРТА\b|\bМИР\b|"
        r"НАЛИЧНЫЕ|СДАЧА|ОДОБРЕНО",
        re.IGNORECASE,
    )

    # "Оплата парковки", "Платёж за услугу": a service named after the
    # payment word. Card-slip labels ("Оплата картой", "Оплата покупки",
    # "Платеж за товары и услуги") and anything with digits stay junk.
    _SERVICE_PAYMENT_RE = re.compile(
        r"^\W*(?:оплата|плат[её]ж)\s+(?:за\s+)?(?![^\d]*(?:карт|налич|терминал|"
        r"операци|покупк|товар|заказ|чек|банк|кредит))[^\W\d_]{4,}[^\d]*$",
        re.IGNORECASE,
    )

    @staticmethod
    def _is_slip_junk_name(name: str) -> bool:
        """Junk name on a card slip, sparing a one-word service payment."""
        n = (name or "").strip()
        if ProcessingPipeline._is_slip_amount_label(n):
            return True
        return ProcessingPipeline._is_junk_item(n) and not (
            ProcessingPipeline._SERVICE_PAYMENT_RE.match(n)
        )

    @staticmethod
    def _is_junk_item(name: str) -> bool:
        """True if a line-item name is a card-slip / summary artifact, not a product.

        Catches total/tax/bank lines, Turkish slip artifacts ending in '*'
        (e.g. "TOPLAM *", "M.GIDA %05 *"), bank-text blobs dumped as one item,
        and punctuation/number-only fragments (e.g. "*2.").
        """
        n = (name or "").strip()
        if not n:
            return True
        if n.upper() in ProcessingPipeline._PHANTOM_ITEM_NAMES:
            return True
        if ProcessingPipeline._JUNK_ITEM_RE.search(n):
            return True
        if ProcessingPipeline._JUNK_ITEM_ANYWHERE_RE.search(n):
            return True
        if n.rstrip().endswith("*"):  # Turkish terminal-slip tax/total lines
            return True
        # A whole bank slip dumped into one "item": long and carrying several
        # long number runs (card, terminal, RRN, merchant ids). Length alone is
        # no signal: Russian names and bilingual Kazakh "KZ / RU" names often
        # run past 50 characters.
        if len(n) > 50 and len(re.findall(r"\d{6,}", n)) >= 2:
            return True
        # No run of real letters (e.g. "*2.", "* *") -> not a product name
        if not re.search(r"[^\W\d_]{3,}", n):
            return True
        return False

    @staticmethod
    def _looks_like_payment_confirmation(extracted_data: dict[str, Any]) -> bool:
        """Check if extraction data looks like a payment confirmation.

        Heuristic safety net: if vision/parser classified a card terminal slip
        as "receipt", the extraction has no real line items (only total/tax/bank
        artifacts) and shows card/cash payment signals -- either as structured
        fields (card_last4, authorization_code, terminal_id, payment_method) or
        as markers in the raw OCR text (AUTH CODE, VISA, TOPLAM/KREDI, etc.).

        Rule: no real items + signs of card/cash payment => payment confirmation,
        not a purchase.
        """
        if not extracted_data:
            return False

        line_items = extracted_data.get("line_items") or []
        names = [
            item.get("name") or item.get("description") or "" for item in line_items
        ]
        # Amount rows are slip artifacts when the document shows slip markers or
        # has several of them ("Amount", "Tip Amount"); a lone "Amount" row on
        # a receipt with only card details is the purchase itself.
        amount_rows = sum(ProcessingPipeline._is_slip_amount_label(n) for n in names)
        amounts_are_junk = amount_rows >= 2 or (
            amount_rows > 0 and ProcessingPipeline._has_slip_evidence(extracted_data)
        )
        real_items = [
            n
            for n in names
            if not ProcessingPipeline._is_junk_item(n)
            and not (amounts_are_junk and ProcessingPipeline._is_slip_amount_label(n))
        ]
        if real_items:
            return False

        has_payment_details = bool(
            extracted_data.get("card_last4")
            or extracted_data.get("authorization_code")
            or extracted_data.get("terminal_id")
            or extracted_data.get("payment_method")
        )
        raw_text = extracted_data.get("raw_text") or ""
        has_payment_markers = bool(
            ProcessingPipeline._PAYMENT_SIGNAL_RE.search(raw_text)
        )

        return has_payment_details or has_payment_markers

    @staticmethod
    def _looks_like_statement(extracted_data: dict[str, Any]) -> bool:
        """Check if extraction data looks like a bank/card statement.

        Heuristic safety net: if vision classified a bank statement as
        "invoice", the raw text will contain account/IBAN markers and
        debit/credit patterns typical of statements.
        """
        if not extracted_data:
            return False
        import re

        raw_text = (extracted_data.get("raw_text") or "").lower()
        if not raw_text:
            return False
        has_account = bool(re.search(r"account\s*(?:no|number|activity)", raw_text))
        has_iban = "iban" in raw_text
        if not has_account and not has_iban:
            return False
        has_period = bool(re.search(r"period\s*:?\s*\d", raw_text))
        has_debit_credit = "debit" in raw_text and "credit" in raw_text
        has_statement = any(
            w in raw_text
            for w in ["statement", "account activity", "kontoauszug", "выписка"]
        )
        return has_period or has_debit_credit or has_statement

    @staticmethod
    def _looks_like_transaction_confirmation(
        extracted_data: dict[str, Any],
    ) -> bool:
        """Check if extraction data looks like a bank transaction confirmation.

        Heuristic safety net: if vision classified a bank payment confirmation
        as "invoice", the raw text will contain confirmation header and
        single-transaction markers (beneficiary, reference, debit account).
        """
        if not extracted_data:
            return False
        import re

        raw_text = (extracted_data.get("raw_text") or "").lower()
        if not raw_text:
            return False
        has_header = any(
            phrase in raw_text
            for phrase in [
                "transaction confirmation",
                "confirmation of transaction",
                "payment confirmation",
                "confirmation of payment",
            ]
        )
        if not has_header:
            return False
        # Exclude statements
        if (
            "debit" in raw_text
            and "credit" in raw_text
            and bool(re.search(r"period\s*:?\s*\d", raw_text))
        ):
            return False
        return any(
            phrase in raw_text
            for phrase in [
                "beneficiary",
                "transaction reference",
                "reference number",
                "debit account",
                "transaction amount",
                "amount debited",
                "value date",
                "transaction date",
            ]
        )

    @staticmethod
    def _extraction_failed(path: Path, reason: str | None) -> ProcessingResult:
        """Build the error result for a document that yielded no extraction."""
        message = f"Extraction failed: {reason or 'no data extracted'}"
        logger.error(f"{message} ({path})")
        return ProcessingResult(success=False, file_path=path, error=message)

    def _extract_document(
        self,
        file_path: Path,
        doc_type: DocumentType | None,
        skip_llm_threshold: float | None = None,
        country: str | None = None,
        hints: ParserHints | None = None,
    ) -> dict[str, Any]:
        """Extract data from document.

        When doc_type is None, extraction uses post-OCR text classification
        to determine the document type (eliminates separate vision call).

        Args:
            hints: Optional parser hints from vendor/POS template learning.
        """
        extraction_type = self._type_to_str(doc_type) if doc_type else None

        if file_path.suffix.lower() == ".pdf":
            return extract_from_pdf(
                file_path,
                doc_type=extraction_type,
                skip_llm_threshold=skip_llm_threshold,
                country=country,
                hints=hints,
            )
        else:
            return extract_from_image(
                file_path,
                doc_type=extraction_type,
                skip_llm_threshold=skip_llm_threshold,
                country=country,
                hints=hints,
            )

    @staticmethod
    def _extract_dates_from_text(
        raw_text: str, month_first: bool = False
    ) -> list[date]:
        """Extract all plausible date values from raw text.

        Finds date-like patterns (DD/MM/YYYY, DD.MM.YYYY, YYYY-MM-DD)
        and returns parsed date objects. ``month_first`` reads the slash
        patterns as MM/DD (a US document).
        """
        import re

        patterns = [
            (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", "dmy"),
            (r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", "dmy"),
            (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", "ymd"),
            # Two-digit year (RU/KZ fiscal receipts: "10.07.26 17:30").
            (r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{2})(?![\d.])", "dmy2"),
        ]

        dates: list[date] = []
        for pattern, fmt in patterns:
            for match in re.finditer(pattern, raw_text):
                try:
                    if fmt == "dmy":
                        d, m, y = (
                            int(match.group(1)),
                            int(match.group(2)),
                            int(match.group(3)),
                        )
                        if month_first and "/" in match.group(0):
                            d, m = m, d
                    elif fmt == "dmy2":
                        d, m, y = (
                            int(match.group(1)),
                            int(match.group(2)),
                            2000 + int(match.group(3)),
                        )
                    else:  # ymd
                        y, m, d = (
                            int(match.group(1)),
                            int(match.group(2)),
                            int(match.group(3)),
                        )
                    if 1 <= d <= 31 and 1 <= m <= 12 and 2000 <= y <= 2099:
                        dates.append(date(y, m, d))
                except ValueError, OverflowError:
                    continue
        return dates

    def _validate_date(
        self,
        parsed_date: date | None,
        raw_text: str | None,
        correct_from_raw_text: bool = True,
        month_first: bool = False,
    ) -> date | None:
        """Validate and correct an LLM-extracted date.

        Cross-references against dates found in raw_text. If the LLM
        date doesn't appear in the raw text but other dates do, use the
        most recent raw text date instead.

        Also applies a sanity range: reject dates more than 2 years in the
        past, or in the future beyond a small clock-skew tolerance. A receipt
        is issued in the past, so a future ``event_date`` (e.g. an OCR year
        misread like 2028) is never plausible even when it falls inside the
        two-year window -- and it breaks the historical FX lookup, which has no
        rate for a date that has not happened yet.

        With ``correct_from_raw_text=False`` (a date read from an existing
        ``.alibi.yaml``) only the sanity range applies: the date is never
        swapped for one found in raw_text, because the YAML may have been
        corrected by hand against the photo.
        """
        if parsed_date is None:
            return None

        today = date.today()
        max_age_days = 365 * 2
        # Allow a couple of days ahead for time-zone / clock skew only.
        future_skew_days = 2

        # Sanity check: not absurdly old, and not in the future.
        date_sane = (today - parsed_date).days <= max_age_days and (
            parsed_date - today
        ).days <= future_skew_days

        if not raw_text or not correct_from_raw_text:
            return parsed_date if date_sane else None

        raw_dates = self._extract_dates_from_text(raw_text, month_first)
        if not raw_dates:
            return parsed_date if date_sane else None

        # If the LLM date matches one found in raw text, trust it -- but only
        # when it is itself plausible. A future/ancient date the OCR also
        # misread (so it appears in raw_text too) must not be rubber-stamped.
        # An ambiguous numeric raw date (day and month both <= 12) also
        # matches its day/month swap: disambiguation may legitimately have
        # chosen the MM/DD reading, and validation must not undo it. The
        # swaps stay out of valid_raw below, so corrections still only pick
        # dates literally printed in DMY form.
        accepted = set(raw_dates)
        for d in raw_dates:
            if d.day <= 12 and d.month <= 12:
                try:
                    accepted.add(date(d.year, d.day, d.month))
                except ValueError:
                    pass
        if parsed_date in accepted and date_sane:
            return parsed_date

        # LLM date not in raw text — pick the most plausible raw text date
        # (most recent date within sanity range, excluding future dates)
        valid_raw = [
            d
            for d in raw_dates
            if (today - d).days <= max_age_days and (d - today).days <= future_skew_days
        ]
        if valid_raw:
            # Prefer the most recent date (likely the transaction date)
            best = max(valid_raw)
            logger.info(
                f"Date correction: LLM gave {parsed_date}, "
                f"raw text has {valid_raw}, using {best}"
            )
            return best

        # No valid raw text dates either — use LLM date if sane
        return parsed_date if date_sane else None

    # ------------------------------------------------------------------
    # Shared post-extraction pipeline steps
    # ------------------------------------------------------------------

    def _apply_type_overrides(
        self, doc_type: DocumentType, extracted_data: dict[str, Any]
    ) -> DocumentType:
        """Apply document type overrides and heuristic reclassification.

        Steps:
        1. Universal mode: classify from atom composition
        2. Specialized mode: LLM document_type field override
        3. Heuristic: receipt with no items + card details → payment_confirmation
        4. Heuristic: invoice with account/IBAN + statement markers → statement
        5. Heuristic: invoice with confirmation header → payment_confirmation
        6. Write final type back to extracted_data
        """
        if not extracted_data:
            return doc_type

        if self.config.prompt_mode == "universal":
            inferred_type = classify_from_extraction(extracted_data)
            if (
                inferred_type in STR_TO_ARTIFACT_TYPE
                and doc_type != STR_TO_ARTIFACT_TYPE[inferred_type]
            ):
                logger.info(
                    f"Universal extraction classified as "
                    f"{inferred_type}, overriding {doc_type.value}"
                )
                doc_type = STR_TO_ARTIFACT_TYPE[inferred_type]
        else:
            llm_type = extracted_data.get("document_type", "").lower()
            if (
                llm_type in _LLM_OVERRIDABLE_TYPES
                and llm_type in STR_TO_ARTIFACT_TYPE
                and doc_type != STR_TO_ARTIFACT_TYPE[llm_type]
            ):
                logger.info(f"LLM detected as {llm_type}, overriding {doc_type.value}")
                doc_type = STR_TO_ARTIFACT_TYPE[llm_type]

        if doc_type == DocumentType.RECEIPT and self._looks_like_payment_confirmation(
            extracted_data
        ):
            logger.info(
                "Heuristic reclassification: no real items + payment "
                "details → payment_confirmation"
            )
            doc_type = DocumentType.PAYMENT_CONFIRMATION

        if doc_type == DocumentType.PAYMENT_CONFIRMATION:
            self._clear_slip_junk_items(extracted_data)

        if doc_type == DocumentType.INVOICE and self._looks_like_statement(
            extracted_data
        ):
            logger.info(
                "Heuristic reclassification: account/IBAN + statement "
                "markers → statement"
            )
            doc_type = DocumentType.STATEMENT

        if (
            doc_type == DocumentType.INVOICE
            and self._looks_like_transaction_confirmation(extracted_data)
        ):
            logger.info(
                "Heuristic reclassification: confirmation header + "
                "transaction markers → payment_confirmation"
            )
            doc_type = DocumentType.PAYMENT_CONFIRMATION

        extracted_data["document_type"] = self._type_to_str(doc_type)
        return doc_type

    @staticmethod
    def _clear_slip_junk_items(extracted_data: dict[str, Any]) -> None:
        """Drop the line items of a card slip when every one is junk.

        A slip has no basket. Its parsed "items" are the commission line, the
        amount row or a bank-text blob ("Комиссия за операцию", "Сумма (Руб)"):
        left in the YAML they become item atoms that compete with the real
        basket in the fact. A slip with one real item (a one-line purchase, a
        tip) is left alone.
        """
        items = extracted_data.get("line_items") or []
        if items and all(
            ProcessingPipeline._is_slip_junk_name(
                i.get("name") or i.get("description") or ""
                if isinstance(i, dict)
                else ""
            )
            for i in items
        ):
            logger.info("Card slip: dropped %d junk line item(s)", len(items))
            extracted_data["line_items"] = []

    @staticmethod
    def _fill_vendor_gaps(
        extracted_data: dict[str, Any], folder_context: FolderContext | None
    ) -> None:
        """Fill missing vendor fields from folder context (_vendor.yaml).

        Document extraction is primary; vendor config only fills fields
        the document didn't provide (via setdefault).
        """
        if not folder_context or not folder_context.vendor_config or not extracted_data:
            return
        vc = folder_context.vendor_config
        if vc.trade_name:
            extracted_data.setdefault("vendor", vc.trade_name)
        if vc.legal_name:
            extracted_data.setdefault("vendor_legal_name", vc.legal_name)
        if vc.vat_number:
            extracted_data.setdefault("vendor_vat", vc.vat_number)
        if vc.tax_id:
            extracted_data.setdefault("vendor_tax_id", vc.tax_id)
        if vc.phone:
            extracted_data.setdefault("vendor_phone", vc.phone)
        if vc.website:
            extracted_data.setdefault("vendor_website", vc.website)
        if vc.locations:
            extracted_data.setdefault("vendor_address", vc.locations[0].address)
            extracted_data.setdefault("vendor_map_url", vc.locations[0].map_url)

    @staticmethod
    def _attach_fiscal_qr(extracted_data: dict[str, Any], file_path: Path) -> None:
        """Decode a fiscal QR code from the image into ``fiscal_qr`` (if any)."""
        if "fiscal_qr" in extracted_data or not is_image_file(file_path):
            return
        try:
            qr = find_fiscal_qr(file_path)
        except Exception:  # QR decoding is best-effort, never fatal
            logger.debug("Fiscal QR lookup failed for %s", file_path, exc_info=True)
            return
        if qr is not None:
            extracted_data["fiscal_qr"] = qr.to_dict()
            logger.info(
                "Fiscal QR (%s): total=%s ts=%s", qr.country, qr.total, qr.timestamp
            )

    @staticmethod
    def _fill_locale_gaps(
        extracted_data: dict[str, Any], folder_context: FolderContext | None
    ) -> None:
        """Resolve jurisdiction + currency, then fill remaining locale gaps.

        Jurisdiction inference (country + canonical currency) runs first and is
        independent of folder context -- it reads the document's own address,
        tax-term, and currency cues (so a Canadian receipt becomes CAD, a
        Northern-Cyprus receipt's Lira-or-EUR-or-USD total resolves to TRY).
        The folder-config defaults only fill values still missing afterwards.
        """
        if not extracted_data:
            return
        # A fiscal QR's total/date are authoritative; reconcile before the
        # jurisdiction step, which also reads the QR's country.
        reconcile_fiscal_qr(extracted_data)
        ic = folder_context.inbox_config if folder_context else None
        default_country = ic.default_country if ic else None
        apply_jurisdiction(extracted_data, default_country=default_country)
        if ic and ic.default_currency:
            extracted_data.setdefault("currency", ic.default_currency)
        # The USA has no VAT number: a model that read an EIN into the VAT
        # field gets it moved to the tax id (evidence, never a VAT).
        if extracted_data.get("country") == "US":
            for vat_key, tax_key in (
                ("vendor_vat", "vendor_tax_id"),
                ("issuer_vat", "issuer_tax_id"),
            ):
                vat = extracted_data.get(vat_key)
                if vat and not eu_vat_valid(str(vat)):
                    extracted_data.setdefault(tax_key, vat)
                    extracted_data[vat_key] = None
        # US tax is a sales tax added on top: record its type and printed rate
        # for extractions the US parser did not make (a model's reading).
        if extracted_data.get("country") == "US" and extracted_data.get("tax"):
            extracted_data.setdefault("tax_type", "sales_tax")
            if not extracted_data.get("tax_rate") and extracted_data.get("raw_text"):
                from alibi.extraction.us_receipt import us_tax_rate

                rate = us_tax_rate(str(extracted_data["raw_text"]))
                if rate is not None:
                    extracted_data["tax_rate"] = rate

        # Drop non-item pollution (totals, VAT-analysis rows, payment/footer,
        # bare 'N x' multipliers) that inflates cross-validation. Applied here
        # so every pipeline (parser_only / three_stage / micro_prompts) benefits.
        from alibi.extraction.text_parser import filter_pollution_items

        items = extracted_data.get("line_items")
        if isinstance(items, list) and items:
            cleaned = filter_pollution_items(items)
            if len(cleaned) != len(items):
                extracted_data["line_items"] = cleaned

    @staticmethod
    def _disambiguate_date(
        extracted_data: dict[str, Any], file_path: Path | None
    ) -> None:
        """Resolve ambiguous DD/MM vs MM/DD dates.

        The document's country convention decides first (day-first outside
        the US). Only when the country is unknown or mixed (CA) does the file
        modification date serve as a proximity reference: a document
        photographed in March with a date reading "03/05/2026" is more likely
        March 5 than May 3.
        Only acts on genuinely ambiguous numeric raw dates -- ISO and
        month-name formats pass through untouched (see disambiguate_date).
        """
        raw_date = extracted_data.get("date")
        if not raw_date:
            return

        from alibi.normalizers.dates import disambiguate_date, parse_date

        parsed = parse_date(raw_date)
        if not parsed:
            return

        # Get file modification date as reference (the file may no longer
        # exist for cached-YAML re-ingests; proximity rules then fall back
        # to the reference date).
        file_date = None
        if file_path is not None:
            try:
                stat = file_path.stat()
                file_date = date.fromtimestamp(stat.st_mtime)
            except OSError, ValueError:
                pass

        # The country's printed convention outranks the file date. A folder
        # default is only a guess, so it does not count.
        country = None
        if extracted_data.get("country_basis") != "folder":
            country = extracted_data.get("country")

        fixed = disambiguate_date(
            parsed,
            str(raw_date),
            reference_date=date.today(),
            file_date=file_date,
            country=str(country) if country else None,
        )

        if fixed != parsed:
            logger.info(
                "Date disambiguated: %s -> %s (file_date=%s)",
                parsed.isoformat(),
                fixed.isoformat(),
                file_date,
            )
            extracted_data["date"] = fixed.isoformat()

    def _validate_extracted_date(
        self,
        extracted_data: dict[str, Any],
        ocr_text: str | None,
        from_yaml: bool = False,
    ) -> None:
        """Sanity-check the extracted transaction date in place.

        Runs in every extraction path (via ``_strip_pipeline_meta``). Parses
        the date and passes it through ``_validate_date``, which cross-checks
        the raw OCR text and a +/-2yr range. Either it corrects an off-base
        date from the raw text, or -- when the date is implausible and
        uncorrectable (typically an OCR year misread like 2028) -- it flags the
        document for review so a corrupt ``event_date`` never lands silently in
        analytics (and never breaks the historical FX lookup).

        A *missing* date is flagged too: a dateless fact silently drops out of
        both the date-based and the EUR analytics, so it must surface for
        review rather than vanish. We deliberately do not guess from the file's
        mtime -- that is the upload time, not the transaction date, and a
        plausible-but-wrong date is worse than a flagged gap.
        """
        raw = extracted_data.get("date")
        if not raw:
            logger.warning("No transaction date extracted; flagging for review")
            extracted_data["_date_missing"] = True
            extracted_data["_cv_needs_review"] = True
            return
        from alibi.normalizers.dates import parse_date

        parsed = parse_date(raw)
        if parsed is None:
            logger.warning("Unparseable transaction date %r; flagging for review", raw)
            extracted_data["_date_unparseable"] = str(raw)
            extracted_data["_cv_needs_review"] = True
            return
        us = extracted_data.get("country") == "US"
        if us and not from_yaml and ocr_text:
            parsed = us_date_from_text(parsed, ocr_text)
            extracted_data["date"] = parsed.isoformat()
        elif extracted_data.get("country") == "CA" and not from_yaml and ocr_text:
            parsed = canadian_date_from_text(parsed, ocr_text)
            extracted_data["date"] = parsed.isoformat()
        validated = self._validate_date(
            parsed,
            ocr_text,
            correct_from_raw_text=not from_yaml,
            month_first=us,
        )
        if validated is None:
            logger.warning(
                "Implausible date %s (outside +/-2yr, no raw-text match); "
                "flagging document for review",
                parsed.isoformat(),
            )
            extracted_data["_date_out_of_range"] = parsed.isoformat()
            extracted_data["_cv_needs_review"] = True
        elif validated != parsed:
            logger.info(
                "Date corrected from raw text: %s -> %s",
                parsed.isoformat(),
                validated.isoformat(),
            )
            extracted_data["date"] = validated.isoformat()

    def _strip_pipeline_meta(
        self,
        extracted_data: dict[str, Any],
        file_path: Path | None = None,
        from_yaml: bool = False,
    ) -> _ExtractionMeta:
        """Pop pipeline metadata from extraction and run verification.

        This is the shared chokepoint every extraction path funnels through
        (fresh extraction, the cached-YAML branches, and document groups), so
        date disambiguation + validation both live here rather than in any
        one path.

        ``from_yaml`` marks data read from an existing ``.alibi.yaml``: its
        date is kept as written (range check only), never replaced by a
        raw-text date.
        """
        ocr_text = extracted_data.get("raw_text")
        self._disambiguate_date(extracted_data, file_path)
        self._validate_extracted_date(extracted_data, ocr_text, from_yaml=from_yaml)
        confidence = extracted_data.pop("_two_stage_confidence", None)
        pipeline_type = extracted_data.pop("_pipeline", "two_stage")
        p_confidence = extracted_data.pop("_parser_confidence", None)
        ocr_model = extracted_data.pop("_ocr_model", None)
        ocr_route = extracted_data.pop("_ocr_route", None)
        ocr_cross_check = extracted_data.pop("_ocr_cross_check", None)

        if confidence is None:
            v_result = verify_extraction(extracted_data, ocr_text=ocr_text)
            confidence = v_result.confidence
            if not v_result.passed:
                logger.warning(
                    f"Low confidence extraction: {confidence:.2f}, "
                    f"flags={v_result.flags}"
                )

        return _ExtractionMeta(
            confidence=confidence,
            ocr_text=ocr_text,
            pipeline_type=pipeline_type,
            parser_confidence=p_confidence,
            ocr_model=ocr_model,
            ocr_route=ocr_route,
            ocr_cross_check=ocr_cross_check,
        )

    @staticmethod
    def _missing_critical_fields(
        extracted_data: dict[str, Any], doc_type: DocumentType
    ) -> list[str]:
        """Vendor, date and total that a receipt or invoice extraction lacks.

        Other document types (payment slips, statements, warranties) carry no
        vendor/date gate. Invoices name their fields ``issuer`` / ``issue_date``
        / ``amount`` before normalisation.
        """
        if doc_type not in (DocumentType.RECEIPT, DocumentType.INVOICE):
            return []
        fields = {
            "vendor": ("vendor", "issuer", "vendor_name"),
            "date": ("date", "issue_date"),
            "total": ("total", "amount"),
        }
        return [
            name
            for name, keys in fields.items()
            if not any(extracted_data.get(k) for k in keys)
        ]

    def _write_cache(
        self,
        file_path: Path,
        extracted_data: dict[str, Any],
        doc_type: DocumentType,
        meta: _ExtractionMeta,
        is_group: bool = False,
        file_hash: str | None = None,
        perceptual_hash: str | None = None,
        user_id: str = "system",
    ) -> Path | None:
        """Write .alibi.yaml cache with standard parameters.

        Returns the path to the written YAML file, or None on failure.
        """
        _CRITICAL_GAPS = {"vendor", "date", "total"}
        from alibi.extraction.ocr_select import REVIEW_CONFIDENCE

        low_confidence = (
            meta.confidence is not None and meta.confidence < REVIEW_CONFIDENCE
        )
        gaps = meta.parser_gaps
        if gaps is None:
            gaps = self._missing_critical_fields(extracted_data, doc_type)
        critical_gaps = bool(gaps and _CRITICAL_GAPS.intersection(gaps))
        needs_review = (
            low_confidence
            or critical_gaps
            or meta.ocr_cross_check in ("disagree", "partial")
        )

        return write_yaml_cache(
            file_path,
            extracted_data,
            document_type=doc_type.value,
            is_group=is_group,
            ocr_model=meta.ocr_model or self.config.ollama_ocr_model,
            ocr_route=meta.ocr_route,
            ocr_cross_check=meta.ocr_cross_check,
            structure_model=self.config.ollama_structure_model,
            confidence=meta.confidence,
            ocr_text=meta.ocr_text,
            pipeline=meta.pipeline_type,
            parser_confidence=meta.parser_confidence,
            parser_gaps=meta.parser_gaps,
            file_hash=file_hash,
            perceptual_hash=perceptual_hash,
            needs_review=needs_review,
            user_id=user_id,
        )

    def _extract_to_yaml(
        self,
        db: DatabaseManager,
        file_path: Path,
        file_hash: str,
        perceptual_hash: str | None,
        doc_type: DocumentType,
        extracted_data: dict[str, Any],
        folder_context: FolderContext | None = None,
        is_group: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Phase A: extract document and write YAML.

        Applies type overrides, fills vendor gaps, strips pipeline meta,
        and writes .alibi.yaml with file_hash + perceptual_hash in _meta.

        Returns (extracted_data, meta_dict) or None on failure.
        """
        if not extracted_data:
            return None

        # 1. Type overrides + heuristic reclassification
        doc_type = self._apply_type_overrides(doc_type, extracted_data)

        # 1b. Fiscal QR (RU FNS / KZ OFD / AT RKSV): decoded once per image and
        # stored in the YAML; _fill_locale_gaps reconciles total/date with it.
        self._attach_fiscal_qr(extracted_data, file_path)

        # 2. Fill vendor gaps from folder context
        self._fill_vendor_gaps(extracted_data, folder_context)
        self._fill_locale_gaps(extracted_data, folder_context)
        # 2b. Script/folder-only country -> the country of neighbouring facts.
        apply_trip_context(db, extracted_data, label=Path(file_path).name)

        # 2a. Swap payment processor with actual merchant name; drop vendors
        # that are just the document's own heading ("Кассовый чек", "RECEIPT")
        from alibi.extraction.text_parser import (
            _swap_generic_title_vendor,
            _swap_processor_vendor,
            mark_declined_transaction,
        )

        _swap_processor_vendor(extracted_data)
        _swap_generic_title_vendor(extracted_data)
        if mark_declined_transaction(extracted_data):
            logger.info("Declined card transaction: %s (no fact)", file_path.name)

        # 2.5. Item verification (Layer 1 + optional Layer 2)
        if extracted_data.get("line_items"):
            from alibi.extraction.item_verifier import (
                recover_line_items,
                verify_items,
                verify_items_llm,
            )

            iv_result = verify_items(extracted_data)
            if iv_result.flags:
                ocr_text = extracted_data.get("_ocr_text", "")
                if ocr_text:
                    verify_items_llm(extracted_data, iv_result.flags, ocr_text)

            # Verification can empty the basket entirely (every extracted row
            # was a header / bare number — the split-line item layout). If the
            # OCR still shows amount lines, the receipt has real items: run
            # one focused recovery pass rather than persisting itemless data;
            # if recovery fails too, mark for review so it isn't silent.
            if iv_result.items_removed and not extracted_data.get("line_items"):
                if not recover_line_items(extracted_data):
                    extracted_data["_cv_needs_review"] = True
                    logger.warning(
                        "All %d extracted item(s) were removed as garbage and "
                        "recovery found none for %s; flagging for review",
                        iv_result.items_removed,
                        file_path.name,
                    )

        # 3. Verify extraction + extract pipeline metadata
        # (includes date disambiguation + validation at the shared chokepoint)
        meta = self._strip_pipeline_meta(extracted_data, file_path)

        # 4. Write .alibi.yaml cache
        user_id = (folder_context.user_id if folder_context else None) or "system"
        written_yaml = self._write_cache(
            file_path,
            extracted_data,
            doc_type,
            meta,
            is_group,
            file_hash=file_hash,
            perceptual_hash=perceptual_hash,
            user_id=user_id,
        )

        # Build meta dict matching what read_yaml_with_meta returns
        meta_dict: dict[str, Any] = {"version": YAML_VERSION}
        if file_hash:
            meta_dict["file_hash"] = file_hash
        if perceptual_hash:
            meta_dict["perceptual_hash"] = perceptual_hash
        if written_yaml is not None:
            meta_dict["yaml_path"] = str(written_yaml)

        return extracted_data, meta_dict

    @staticmethod
    def _commit_yaml_versioning() -> None:
        """Commit any pending YAML files to git (best-effort)."""
        try:
            from alibi.mycelium.yaml_versioning import get_yaml_versioner

            get_yaml_versioner().commit_pending()
        except Exception as e:
            logger.debug(f"YAML git commit skipped: {e}")

    def _migrate_saved_annotations(
        self,
        db: DatabaseManager,
        saved_annotations: list[dict[str, Any]],
        document_id: str,
    ) -> int:
        """Migrate saved annotations to the new fact created for a document.

        Finds the fact(s) created for the given document and re-attaches
        the saved annotations to them.
        """
        from alibi.annotations.store import (
            facts_for_annotations,
            migrate_annotations_to_fact,
        )

        # Find fact(s) for the newly created document
        facts = db.fetchall(
            "SELECT f.id, f.cloud_id, f.total_amount, f.event_date FROM facts f "
            "JOIN clouds c ON f.cloud_id = c.id "
            "JOIN bundles b ON b.cloud_id = c.id "
            "WHERE b.document_id = ? "
            "GROUP BY f.id",
            (document_id,),
        )
        if not facts:
            return 0

        # A document in several clouds has several facts: each takes only the
        # annotations of the fact it replaces.
        own = facts_for_annotations(saved_annotations, [dict(f) for f in facts])
        total_migrated = 0
        for fact_row in facts:
            fact_id = fact_row["id"]
            items = db.fetchall(
                "SELECT id, name FROM fact_items WHERE fact_id = ?",
                (fact_id,),
            )
            item_dicts = [dict(i) for i in items]
            total_migrated += migrate_annotations_to_fact(
                db, own[str(fact_id)], fact_id, item_dicts
            )
        return total_migrated

    def _ingest_from_yaml(
        self,
        db: DatabaseManager,
        file_path: Path,
        file_hash: str,
        perceptual_hash: str | None,
        extracted_data: dict[str, Any],
        doc_type: DocumentType,
        folder_context: FolderContext | None = None,
        is_group: bool = False,
        yaml_path: str | None = None,
        preserve_item_names: bool = False,
        dedup_by_hash: bool = True,
    ) -> ProcessingResult:
        """Phase B: ingest extracted data into DB from YAML.

        Applies historical corrections (without rewriting YAML), refines,
        canonicalizes vendor, runs v2 pipeline. Shared by fresh ingest
        and corrections. Pass ``preserve_item_names=True`` on the correction
        paths (hand-edited YAML) so historical name passes cannot revert the
        human's item-name fixes. ``dedup_by_hash=False`` stores a document
        even when another one has the same file hash (a re-ingest rebuilds
        the document it cleaned up).
        """
        # 1. Historical verification (cross-reference against DB)
        # NOTE: do NOT rewrite YAML — admin edits are preserved
        if extracted_data:
            try:
                hist_result = apply_historical_corrections(
                    db, extracted_data, preserve_item_names=preserve_item_names
                )
                if hist_result.applied_count > 0:
                    logger.info(
                        f"Historical verification for {file_path.name}: "
                        f"{hist_result.applied_count} corrections applied"
                    )
            except Exception as e:
                logger.warning(f"Historical verification skipped: {e}")

        # 2. Route through refiner
        refined_data: dict[str, Any] | None = None
        refined_line_items: list[dict[str, Any]] = []
        record_type = ARTIFACT_TO_RECORD_TYPE.get(doc_type)

        if extracted_data and record_type is not None:
            try:
                refined_data = self._refine_extraction(
                    extracted_data, record_type, artifact_id=None
                )
                refined_line_items = refined_data.get("line_items", [])
                logger.info(
                    f"Refined {file_path}: record_type={record_type.value}, "
                    f"line_items={len(refined_line_items)}"
                )
            except Exception as e:
                logger.warning(f"Refiner failed for {file_path}: {e}")

        # 2b. Alt-schema field normalization. The invoice schema uses
        # issuer/amount/issue_date instead of vendor/total/date. The atom parser
        # already maps these, but ProcessingResult/CLI/API/bot read
        # extracted_data directly, so an invoice would otherwise display
        # "Unknown / N/A". Surface the common fields here for all consumers.
        if not extracted_data.get("vendor") and extracted_data.get("issuer"):
            extracted_data["vendor"] = extracted_data["issuer"]
        if extracted_data.get("total") in (None, "") and (
            extracted_data.get("amount") is not None
        ):
            extracted_data["total"] = extracted_data["amount"]
        if not extracted_data.get("date") and extracted_data.get("issue_date"):
            extracted_data["date"] = extracted_data["issue_date"]

        # 3. Vendor canonicalization
        raw_vendor = extracted_data.get("vendor")
        if raw_vendor:
            canonical = canonicalize_vendor(raw_vendor)
            if canonical and canonical != raw_vendor:
                extracted_data["vendor"] = canonical
                logger.debug(f"Vendor canonicalized: {raw_vendor} -> {canonical}")

        # 4. Compute yaml_hash for change detection. Hash the YAML that was
        # read when its path is known: a type override (e.g. receipt ->
        # payment_confirmation) points the type folder away from where the
        # YAML sits, which left the hash NULL.
        yaml_hash: str | None = None
        if yaml_path and Path(yaml_path).is_file():
            yaml_hash = hashlib.sha256(Path(yaml_path).read_bytes()).hexdigest()
        else:
            _uid = (folder_context.user_id if folder_context else None) or "system"
            _doc_type_str = (
                folder_context.doc_type.value
                if folder_context and folder_context.doc_type
                else doc_type.value
            )
            yaml_hash = compute_yaml_hash(
                file_path, is_group, user_id=_uid, doc_type=_doc_type_str
            )

        # 4.5. Cross-validate item totals vs receipt total (Layer 3)
        if extracted_data.get("line_items"):
            from alibi.extraction.item_verifier import (
                cross_validate_receipt,
                validate_barcode_items,
            )

            cv_result = cross_validate_receipt(extracted_data)
            for w in cv_result.warnings:
                logger.warning("Cross-validation: %s (%s)", w, file_path.name)
            if cv_result.needs_review or cv_result.items_incomplete:
                # Persisted with the document: a later join or re-collapse
                # derives the fact's status from it (clouds.review), so a fact
                # built from items that fall short of the total is not
                # silently confirmed. The derivation drops the flag again when
                # the fact's own items reconcile.
                extracted_data["_cv_needs_review"] = True
            if cv_result.item_count_mismatch > 0:
                extracted_data["_items_missing"] = cv_result.item_count_mismatch

            # 4.6. Barcode-item cross-validation (auto-correct from product_cache)
            bc_flags = validate_barcode_items(extracted_data, db)
            for flag in bc_flags:
                logger.info("Barcode validation: %s (%s)", flag.issue, file_path.name)

        # 5. V2 atom-cloud-fact pipeline (sole storage path)
        _source = folder_context.source if folder_context else "cli"
        _user_id = folder_context.user_id if folder_context else "system"
        document_id: str | None = None
        if extracted_data:
            document_id = self._run_v2_pipeline(
                db,
                file_path,
                file_hash,
                perceptual_hash,
                extracted_data,
                source=_source,
                user_id=_user_id,
                yaml_hash=yaml_hash,
                folder_context=folder_context,
                yaml_path=yaml_path,
                dedup_by_hash=dedup_by_hash,
            )

        logger.info(f"Processed: {file_path} -> {document_id}")

        return ProcessingResult(
            success=True,
            file_path=file_path,
            document_id=document_id,
            extracted_data=extracted_data,
            refined_data=refined_data,
            line_items=refined_line_items,
            record_type=record_type,
            source=_source,
            user_id=_user_id,
        )

    def _post_extraction_pipeline(
        self,
        db: DatabaseManager,
        file_path: Path,
        file_hash: str,
        perceptual_hash: str | None,
        doc_type: DocumentType,
        extracted_data: dict[str, Any],
        folder_context: FolderContext | None = None,
        was_cached: bool = False,
        is_group: bool = False,
    ) -> ProcessingResult:
        """Shared post-extraction pipeline (backward compat wrapper).

        Delegates to Phase A (extract_to_yaml) if not cached, then Phase B
        (ingest_from_yaml).
        """
        if not was_cached and extracted_data:
            self._extract_to_yaml(
                db,
                file_path,
                file_hash,
                perceptual_hash,
                doc_type,
                extracted_data,
                folder_context=folder_context,
                is_group=is_group,
            )
        else:
            # Cached data: still apply type overrides + vendor/locale fill
            doc_type = self._apply_type_overrides(doc_type, extracted_data)
            self._fill_vendor_gaps(extracted_data, folder_context)
            self._fill_locale_gaps(extracted_data, folder_context)
            if extracted_data:
                self._strip_pipeline_meta(extracted_data, file_path, from_yaml=True)

        return self._ingest_from_yaml(
            db,
            file_path,
            file_hash,
            perceptual_hash,
            extracted_data,
            doc_type,
            folder_context=folder_context,
            is_group=is_group,
        )

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def process_file(
        self, file_path: Path, folder_context: FolderContext | None = None
    ) -> ProcessingResult:
        """Process a single document file (YAML-first pipeline).

        Flow: validate → hash → Phase A (ensure YAML) → duplicate/correction
        check → Phase B (YAML → DB).

        Args:
            file_path: Path to the document
            folder_context: Optional folder routing context (type, vendor, config)

        Returns:
            ProcessingResult with outcome
        """
        if not file_path.exists():
            return ProcessingResult(
                success=False,
                file_path=file_path,
                error=f"File not found: {file_path}",
            )

        if not is_supported_file(file_path):
            return ProcessingResult(
                success=False,
                file_path=file_path,
                error=f"Unsupported file type: {file_path.suffix}",
            )

        db = self._get_db()

        try:
            # 0. Image optimization (strip EXIF, resize, compress)
            if is_image_file(file_path) and self.config.optimize_images:
                from alibi.processing.image_optimizer import optimize_image

                opt_result = optimize_image(
                    file_path,
                    max_dim=self.config.image_max_dim,
                    quality=self.config.image_quality,
                )
                if opt_result.get("optimized"):
                    new_path = opt_result.get("new_path")
                    if new_path and new_path != file_path:
                        file_path = new_path

            # 1. Compute hashes
            file_hash = compute_file_hash(file_path)
            perceptual_hash = None
            if is_image_file(file_path):
                try:
                    perceptual_hash = compute_perceptual_hash(file_path)
                except Exception as e:
                    logger.warning(f"Failed to compute perceptual hash: {e}")

            # 2. Detect document type from folder context
            doc_type: DocumentType | None = None
            if folder_context and folder_context.doc_type is not None:
                doc_type = folder_context.doc_type
                logger.info(f"Folder-routed {file_path.name} as {doc_type.value}")

            # Derive user_id and doc_type_str for yaml_cache calls
            _user_id = (folder_context.user_id if folder_context else None) or "system"
            _doc_type_str = (
                folder_context.doc_type.value
                if folder_context and folder_context.doc_type
                else "unsorted"
            )

            # 3. Phase A: ensure YAML exists. The YAML at the stem path must
            # belong to this file: another photo with the same file name may
            # have written it.
            _found_yaml: Path | None = None
            yaml_result = read_yaml_with_meta(
                file_path, user_id=_user_id, doc_type=_doc_type_str
            )
            if yaml_result is not None:
                if yaml_belongs_to(yaml_result[1], file_path, file_hash) is False:
                    yaml_result = None
                else:
                    _found_yaml = get_yaml_path(
                        file_path, user_id=_user_id, doc_type=_doc_type_str
                    )
            # Fallback: YAML may live under a different doc_type
            # (written as "receipt" on first run, queried with "unsorted" now)
            if yaml_result is None:
                _found_yaml = find_yaml_in_store(
                    file_path, user_id=_user_id, file_hash=file_hash
                )
                if _found_yaml is not None:
                    from alibi.extraction.yaml_cache import read_yaml_direct

                    yaml_result = read_yaml_direct(_found_yaml)

            # yaml_path to store on Document (resolved after type is known)
            _yaml_path: str | None = None
            if yaml_result is not None:
                extracted_data, meta = yaml_result
                logger.info(f"Using YAML cache for {file_path}")
                cached_type = extracted_data.get("document_type", "").lower()
                if cached_type and cached_type in STR_TO_ARTIFACT_TYPE:
                    doc_type = STR_TO_ARTIFACT_TYPE[cached_type]
                    _doc_type_str = cached_type
                elif doc_type is None:
                    doc_type = DocumentType.RECEIPT
                # Apply type overrides + vendor/locale fill for cached data
                doc_type = self._apply_type_overrides(doc_type, extracted_data)
                self._fill_vendor_gaps(extracted_data, folder_context)
                self._fill_locale_gaps(extracted_data, folder_context)
                if extracted_data:
                    self._strip_pipeline_meta(extracted_data, file_path, from_yaml=True)
                # Resolve yaml_path for the cached document
                if _found_yaml is not None:
                    _yaml_path = str(_found_yaml)
                else:
                    _cached_yaml = get_yaml_path(
                        file_path, user_id=_user_id, doc_type=_doc_type_str
                    )
                    if _cached_yaml.exists():
                        _yaml_path = str(_cached_yaml)
            else:
                # Fresh extraction needed
                skip_threshold: float | None = None
                if folder_context and folder_context.doc_type is not None and doc_type:
                    skip_threshold = _FOLDER_ROUTED_SKIP_THRESHOLD.get(doc_type)

                extracted_data = {}
                _extraction_error: str | None = None
                country = folder_context.country if folder_context else None

                # Template learning: load hints from vendor/POS/location
                _hints: ParserHints | None = None
                _tpl_identity_id: str | None = None
                _fc_vat: str | None = None
                try:
                    _fc_vendor = folder_context.vendor_hint if folder_context else None
                    if folder_context and folder_context.vendor_config:
                        _fc_vat = folder_context.vendor_config.vat_number or None
                        if not _fc_vendor:
                            _fc_vendor = folder_context.vendor_config.trade_name or None
                    _fc_lat = folder_context.lat if folder_context else None
                    _fc_lng = folder_context.lng if folder_context else None
                    _hints, _tpl_identity_id = resolve_hints(
                        db,
                        vendor_name=_fc_vendor,
                        vendor_vat=_fc_vat,
                        lat=_fc_lat,
                        lng=_fc_lng,
                    )
                    if _hints and (_hints.layout_type or _hints.currency):
                        logger.info(
                            f"Template hints for {file_path.name}: "
                            f"layout={_hints.layout_type}, "
                            f"currency={_hints.currency}, "
                            f"vendor={_hints.vendor_name}"
                        )
                except Exception as e:
                    logger.debug(f"Template hint loading skipped: {e}")

                try:
                    extracted_data = self._extract_document(
                        file_path,
                        doc_type,
                        skip_llm_threshold=skip_threshold,
                        country=country,
                        hints=_hints,
                    )
                    if doc_type is None:
                        detected_type = extracted_data.get("document_type", "").lower()
                        doc_type = STR_TO_ARTIFACT_TYPE.get(
                            detected_type, DocumentType.RECEIPT
                        )
                        logger.info(
                            f"Post-OCR classified {file_path.name} as "
                            f"{doc_type.value}"
                        )
                except (VisionExtractionError, PDFExtractionError) as e:
                    logger.warning(f"Extraction failed for {file_path}: {e}")
                    _extraction_error = str(e) or type(e).__name__
                    if doc_type is None:
                        doc_type = DocumentType.RECEIPT

                # Gemini template bootstrapping for new vendors
                if extracted_data:
                    _doc_type_for_bootstrap = doc_type.value if doc_type else "receipt"
                    try:
                        from alibi.extraction.template_bootstrapper import (
                            apply_vendor_details,
                            bootstrap_with_gemini,
                            merge_extraction,
                            needs_bootstrapping,
                        )

                        # Check if bootstrapping needed
                        _existing_tpl = None
                        if _tpl_identity_id:
                            _existing_tpl = load_vendor_template(db, _tpl_identity_id)
                        _is_parser_only = (
                            extracted_data.get("_pipeline") == "parser_only"
                        )
                        if _is_parser_only and needs_bootstrapping(
                            _existing_tpl,
                            self.config.gemini_extraction_enabled,
                        ):
                            logger.info(
                                f"Bootstrapping template for "
                                f"{file_path.name} via Gemini"
                            )
                            _ocr = extracted_data.get("raw_text", "")
                            _gemini = bootstrap_with_gemini(
                                _ocr,
                                _doc_type_for_bootstrap,
                            )
                            if _gemini:
                                extracted_data = merge_extraction(
                                    extracted_data,
                                    _gemini,
                                    _doc_type_for_bootstrap,
                                )

                        # Known vendor's cached details: only for an identity
                        # found through a registration (printed on the document
                        # or set in the folder's vendor config). A name hint or
                        # map coordinates only choose parser hints.
                        elif _tpl_identity_id and identity_holds_registration(
                            db,
                            _tpl_identity_id,
                            [
                                extracted_data.get("vendor_vat"),
                                extracted_data.get("vendor_tax_id"),
                                _fc_vat,
                            ],
                        ):
                            _cached = load_vendor_details(db, _tpl_identity_id)
                            if _cached:
                                extracted_data = apply_vendor_details(
                                    extracted_data,
                                    _cached,
                                    _doc_type_for_bootstrap,
                                )
                    except Exception as e:
                        logger.debug(f"Template bootstrapping skipped: {e}")

                # A failed extraction stores nothing: report it as an error
                # instead of falling through to a "processed" empty document.
                if not extracted_data:
                    return self._extraction_failed(file_path, _extraction_error)

                # Write YAML (Phase A) — may update doc_type via overrides
                if extracted_data:
                    _extract_result = self._extract_to_yaml(
                        db,
                        file_path,
                        file_hash,
                        perceptual_hash,
                        doc_type,
                        extracted_data,
                        folder_context=folder_context,
                    )
                    if _extract_result is not None:
                        _yaml_path = _extract_result[1].get("yaml_path")
                    # Re-resolve doc_type (overrides may have changed it)
                    final_type = extracted_data.get("document_type", "").lower()
                    if final_type in STR_TO_ARTIFACT_TYPE:
                        doc_type = STR_TO_ARTIFACT_TYPE[final_type]
                        # Update doc_type_str after override
                        _doc_type_str = final_type

            # 4. Duplicate / correction check, on the YAML that was read
            saved_annotations: list[dict[str, Any]] = []
            yaml_hash: str | None
            if _yaml_path and Path(_yaml_path).is_file():
                yaml_hash = hashlib.sha256(Path(_yaml_path).read_bytes()).hexdigest()
            else:
                yaml_hash = compute_yaml_hash(
                    file_path, user_id=_user_id, doc_type=_doc_type_str
                )
            existing_doc = v2_store.get_document_by_hash(db, file_hash)
            if existing_doc:
                stored_yaml_hash = existing_doc.get("yaml_hash")
                if stored_yaml_hash == yaml_hash:
                    logger.info(
                        f"Duplicate detected: {file_path} matches "
                        f"document {existing_doc['id']}"
                    )
                    return ProcessingResult(
                        success=True,
                        file_path=file_path,
                        document_id=existing_doc["id"],
                        is_duplicate=True,
                        duplicate_of=existing_doc["id"],
                    )
                # YAML changed (correction) — cleanup old records
                logger.info(
                    f"YAML correction detected for {file_path.name}, " f"re-ingesting"
                )
                cleanup_result = v2_store.cleanup_document(db, existing_doc["id"])
                saved_annotations = cleanup_result.get("saved_annotations", [])

            # 5. Phase B: ingest from YAML. A surviving existing_doc means the
            # on-disk YAML hash diverged from the stored one — a hand edit —
            # so its item names are authoritative.
            result = self._ingest_from_yaml(
                db,
                file_path,
                file_hash,
                perceptual_hash,
                extracted_data,
                doc_type,
                folder_context=folder_context,
                yaml_path=_yaml_path,
                preserve_item_names=existing_doc is not None,
            )

            # 6. Migrate annotations from old fact to new
            if saved_annotations and result.success and result.document_id:
                self._migrate_saved_annotations(
                    db, saved_annotations, result.document_id
                )

            # 7. Commit pending YAML git changes
            self._commit_yaml_versioning()

            return result

        except Exception as e:
            logger.error(f"Processing failed for {file_path}: {e}")
            self._commit_yaml_versioning()
            return ProcessingResult(
                success=False,
                file_path=file_path,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # V2 atom-cloud-fact pipeline
    # ------------------------------------------------------------------

    def _run_v2_pipeline(
        self,
        db: DatabaseManager,
        file_path: Path,
        file_hash: str,
        perceptual_hash: str | None,
        extracted_data: dict[str, Any],
        source: str | None = None,
        user_id: str | None = None,
        yaml_hash: str | None = None,
        yaml_path: str | None = None,
        folder_context: FolderContext | None = None,
        dedup_by_hash: bool = True,
    ) -> str | None:
        """Run v2 atom-cloud-fact pipeline.

        1. Create v2 Document record
        2. Parse atoms + form bundle
        3. Store document, atoms, bundle
        4. Cloud formation: match against existing bundles
        5. Create/join cloud
        6. Try collapse → store fact + items

        Returns:
            The v2 document ID, or None on failure.
        """
        created_doc_id: str | None = None
        try:
            # 8.1. Check if document already exists (dedup by hash)
            existing_doc = (
                v2_store.get_document_by_hash(db, file_hash) if dedup_by_hash else None
            )
            if existing_doc:
                logger.debug(f"V2: document already exists for {file_path.name}")
                doc_id: str = existing_doc["id"]
                return doc_id

            # 8.2. Create and store Document
            doc = Document(
                id=str(uuid.uuid4()),
                file_path=str(file_path),
                file_hash=file_hash,
                perceptual_hash=perceptual_hash,
                raw_extraction=extracted_data,
                source=source,
                user_id=user_id,
                yaml_hash=yaml_hash,
                yaml_path=yaml_path,
            )
            v2_store.store_document(db, doc)
            created_doc_id = doc.id

            # 8.2b. A declined card payment is kept as a document only: no
            # atoms, bundle or fact, so it never counts as spend or merges
            # with the approved retry.
            if extracted_data.get("transaction_status") == "declined":
                logger.info(f"V2: declined transaction, no fact: {file_path.name}")
                return doc.id

            # 8.3. Parse atoms + bundles from extraction
            parse_result = parse_extraction(doc.id, extracted_data)
            if not parse_result.atoms:
                logger.debug(f"V2: no atoms parsed from {file_path.name}")
                return doc.id

            # 8.4. Store all atoms
            v2_store.store_atoms(db, parse_result.atoms)

            # 8.5. Process each bundle (one for receipts/invoices, many for statements)
            for bundle_result in parse_result.bundles:
                self._process_v2_bundle(
                    db,
                    file_path,
                    bundle_result.bundle,
                    bundle_result.bundle_atoms,
                    parse_result.atoms,
                    extracted_data=extracted_data,
                    folder_context=folder_context,
                )

            return doc.id

        except Exception as e:
            logger.warning(f"V2 pipeline failed for {file_path.name}: {e}")
            if created_doc_id:
                try:
                    v2_store.cleanup_document(db, created_doc_id)
                except Exception as cleanup_err:
                    logger.warning(f"V2 cleanup also failed: {cleanup_err}")
            return None

    def _process_v2_bundle(
        self,
        db: DatabaseManager,
        file_path: Path,
        bundle: Any,  # Bundle model
        bundle_atom_links: list[Any],  # BundleAtom models
        all_atoms: list[Any],  # Atom models
        extracted_data: dict[str, Any] | None = None,
        folder_context: FolderContext | None = None,
    ) -> None:
        """Process a single bundle: store, match cloud, try collapse."""
        from alibi.db.models import Cloud, CloudStatus

        # Store bundle + links
        v2_store.store_bundle(db, bundle, bundle_atom_links)

        bundle_id = bundle.id
        bundle_type = bundle.bundle_type

        # Build summary using only this bundle's atoms
        linked_atom_ids = {ba.atom_id for ba in bundle_atom_links}
        bundle_atoms = [a for a in all_atoms if a.id in linked_atom_ids]
        atom_dicts = [
            {"atom_type": a.atom_type.value, "data": a.data} for a in bundle_atoms
        ]
        new_summary = extract_bundle_summary(bundle_id, bundle_type, atom_dicts)

        # Populate lat/lng from folder context (user-provided map URL)
        if folder_context and folder_context.lat is not None:
            new_summary.lat = folder_context.lat
            new_summary.lng = folder_context.lng

        # Resolve vendor identity (auto-register if new)
        identity_id = None
        try:
            from alibi.identities.matching import ensure_vendor_identity

            vat = extracted_data.get("vendor_vat") if extracted_data else None
            tid = extracted_data.get("vendor_tax_id") if extracted_data else None
            identity_id = ensure_vendor_identity(
                db,
                vendor_name=new_summary.vendor,
                vendor_key=new_summary.vendor_key,
                vat_number=vat,
                tax_id=tid,
                legal_name=new_summary.vendor_legal_name,
                source="extraction",
            )
            new_summary.identity_id = identity_id
        except Exception as e:
            logger.debug(f"Identity resolution skipped: {e}")

        # Template learning: save fingerprint after successful extraction
        if identity_id and extracted_data:
            try:
                confidence = extracted_data.get("_parser_confidence", 0.0)
                ocr_text = extracted_data.get("raw_text", "")
                _was_bootstrapped = extracted_data.get("_gemini_bootstrapped", False)

                _doc_type_str_tpl = (
                    extracted_data.get("document_type", "receipt") or "receipt"
                )

                if _was_bootstrapped:
                    # Gemini-bootstrapped: use enhanced template
                    from alibi.extraction.template_bootstrapper import (
                        build_enhanced_template,
                        extract_vendor_details,
                    )

                    tpl = build_enhanced_template(
                        extracted_data, ocr_text, _doc_type_str_tpl
                    )
                    existing_tpl = load_vendor_template(db, identity_id)
                    if existing_tpl:
                        merged = merge_template(existing_tpl, tpl)
                        # Preserve Gemini schema insights
                        merged.gemini_bootstrapped = True
                        merged.language = tpl.language or merged.language
                        merged.has_barcodes = (
                            tpl.has_barcodes
                            if tpl.has_barcodes is not None
                            else merged.has_barcodes
                        )
                        merged.has_unit_quantities = (
                            tpl.has_unit_quantities
                            if tpl.has_unit_quantities is not None
                            else merged.has_unit_quantities
                        )
                        merged.typical_item_count = (
                            tpl.typical_item_count or merged.typical_item_count
                        )
                        save_vendor_template(db, identity_id, merged)
                    else:
                        save_vendor_template(db, identity_id, tpl)

                    # Store vendor details on identity
                    details = extract_vendor_details(extracted_data, _doc_type_str_tpl)
                    if details:
                        save_vendor_details(db, identity_id, details)

                    # Also learn POS provider template
                    if tpl.pos_provider:
                        ensure_pos_identity(db, tpl.pos_provider, tpl)
                else:
                    # Standard template learning (non-bootstrapped)
                    tpl = extract_template_fingerprint(
                        extracted_data, ocr_text, confidence
                    )
                    if tpl:
                        existing_tpl = load_vendor_template(db, identity_id)
                        if existing_tpl:
                            merged = merge_template(existing_tpl, tpl)
                            save_vendor_template(db, identity_id, merged)
                        else:
                            save_vendor_template(db, identity_id, tpl)

                        # Also learn POS provider template
                        if tpl.pos_provider:
                            ensure_pos_identity(db, tpl.pos_provider, tpl)

                    # Store vendor details even without bootstrapping
                    # (Gemini Stage 3 or parser may have extracted them)
                    from alibi.extraction.template_bootstrapper import (
                        extract_vendor_details,
                    )

                    details = extract_vendor_details(extracted_data, _doc_type_str_tpl)
                    if details:
                        save_vendor_details(db, identity_id, details)

                # Record extraction observation for adaptive learning
                saved_tpl = load_vendor_template(db, identity_id)
                if saved_tpl:
                    ocr_tier = 1 if extracted_data.get("_ocr_enhanced") else 0
                    # Feed correction history into template
                    correction_fields: list[str] = []
                    if new_summary.vendor_key:
                        try:
                            from alibi.services.correction_log import (
                                get_vendor_unreliable_fields,
                            )

                            correction_fields = get_vendor_unreliable_fields(
                                db, new_summary.vendor_key
                            )
                        except Exception:
                            pass
                    updated_tpl = record_extraction_observation(
                        saved_tpl,
                        confidence=confidence,
                        ocr_tier=ocr_tier,
                        fixes_applied=correction_fields or None,
                    )
                    # Derive vendor default category from item history
                    if new_summary.vendor_key:
                        from alibi.extraction.templates import (
                            derive_vendor_default_category,
                        )

                        default_cat = derive_vendor_default_category(
                            db, new_summary.vendor_key
                        )
                        if default_cat != updated_tpl.default_category:
                            updated_tpl.default_category = default_cat
                    save_vendor_template(db, identity_id, updated_tpl)
            except Exception as e:
                logger.debug(f"Template learning skipped: {e}")

        # Load existing bundles from DB for matching — pre-filtered by vendor
        existing_raw = v2_store.get_bundle_summaries_for_vendor(
            db,
            vendor_key=new_summary.vendor_key,
            vendor_name=new_summary.vendor,
            vendor_legal_name=new_summary.vendor_legal_name,
        )
        # Tip matching compares a card slip with the day's receipts (and a
        # receipt with the day's slips) whatever names they print.
        if new_summary.event_date is not None and new_summary.bundle_type in (
            BundleType.BASKET,
            BundleType.INVOICE,
            BundleType.PAYMENT_RECORD,
        ):
            partner_types = (
                ("basket", "invoice")
                if new_summary.bundle_type == BundleType.PAYMENT_RECORD
                else ("payment_record",)
            )
            seen_ids = {b["bundle_id"] for b in existing_raw}
            existing_raw = list(existing_raw) + [
                b
                for b in v2_store.get_bundle_summaries_on_date(
                    db, new_summary.event_date.isoformat(), partner_types
                )
                if b["bundle_id"] not in seen_ids
            ]
        existing_summaries = [
            extract_bundle_summary(
                b["bundle_id"],
                BundleType(b["bundle_type"]),
                b["atoms"],
                cloud_id=b["cloud_id"],
            )
            for b in existing_raw
            if b["bundle_id"] != bundle_id
        ]

        # Exact registry identities (merged terminal labels pair with the
        # company's receipts; see BundleSummary.registry_identity_id).
        registry_identity_ids(db, [new_summary, *existing_summaries])

        # Enrich existing summaries with location data from annotations
        cloud_ids_with_summaries = {
            s.cloud_id for s in existing_summaries if s.cloud_id
        }
        if cloud_ids_with_summaries:
            cloud_locs = v2_store.get_cloud_locations(db, cloud_ids_with_summaries)
            for s in existing_summaries:
                if s.cloud_id and s.cloud_id in cloud_locs:
                    s.lat, s.lng = cloud_locs[s.cloud_id]

        def _cloud_members(cid: str) -> list[BundleSummary]:
            return [
                extract_bundle_summary(
                    b["bundle_id"], BundleType(b["bundle_type"]), b["atoms"], cid
                )
                for b in v2_store.get_cloud_bundle_data(db, cid)
            ]

        match_result = find_cloud_for_bundle(
            new_summary, existing_summaries, cloud_members=_cloud_members
        )

        if match_result.is_new_cloud:
            cloud, cloud_bundle = create_cloud_for_bundle(bundle_id)
            v2_store.store_cloud(db, cloud, cloud_bundle)
            cloud_id = cloud.id
            logger.debug(f"V2: new cloud {cloud_id[:8]} for {file_path.name}")
        else:
            cloud_id = match_result.cloud_id  # type: ignore[assignment]
            cloud_bundle = add_bundle_to_cloud(
                cloud_id,
                bundle_id,
                match_result.match_type,  # type: ignore[arg-type]
                match_result.confidence,
            )
            v2_store.add_cloud_bundle(db, cloud_bundle)
            logger.debug(
                f"V2: bundle joined cloud {cloud_id[:8]} "
                f"(confidence={match_result.confidence})"
            )
            if match_result.tip is not None and match_result.tip_bundle_id:
                v2_store.add_tip_atom(db, match_result.tip_bundle_id, match_result.tip)
                logger.info(
                    "V2: card slip pays the receipt plus a tip of %s", match_result.tip
                )

        # A tipped slip another shop's bill took earlier belongs to this
        # receipt when it arrives (same registration, the tip explains it).
        try:
            new_summary.cloud_id = cloud_id
            tipped = find_tipped_slip_for_receipt(
                new_summary, cloud_id, existing_summaries, _cloud_members
            )
            if tipped is not None:
                from alibi.clouds.correction import move_bundle

                moved = move_bundle(db, tipped.bundle_id, cloud_id, learn=False)
                logger.info(
                    "V2: tipped slip %s moved to its own receipt's cloud %s (%s)",
                    tipped.bundle_id[:8],
                    cloud_id[:8],
                    "ok" if moved.success else moved.error,
                )
        except Exception as e:
            logger.warning(f"Tipped-slip re-pairing skipped: {e}")

        # A bill and its tipped slip split over two clouds (each half joined a
        # photo of itself first, as on a re-ingest) are one purchase again.
        try:
            partner = find_split_tip_partner(
                new_summary, cloud_id, existing_summaries, _cloud_members
            )
            if partner is not None:
                from alibi.clouds.correction import move_bundle

                for member in _cloud_members(partner):
                    moved = move_bundle(db, member.bundle_id, cloud_id, learn=False)
                    logger.info(
                        "V2: %s joins its tipped partner's cloud %s (%s)",
                        member.bundle_id[:8],
                        cloud_id[:8],
                        "ok" if moved.success else moved.error,
                    )
        except Exception as e:
            logger.warning(f"Split tip pairing skipped: {e}")

        # The purchase lists its tip as an item, whatever order its documents
        # arrived in (a re-ingested slip loses the Tip item atom it carried).
        try:
            tip = cloud_tip(_cloud_members(cloud_id))
            if tip is not None:
                v2_store.add_tip_atom(db, tip[1], tip[0])
                logger.info("V2: cloud %s lists a tip of %s", cloud_id[:8], tip[0])
        except Exception as e:
            logger.warning(f"Tip item check skipped: {e}")

        # Delete existing fact before re-collapse (prevents duplicates
        # when a second document joins an already-collapsed cloud)
        existing_fact = v2_store.get_fact_for_cloud(db, cloud_id)
        if existing_fact:
            v2_store.delete_fact(db, existing_fact["id"])

        # Try collapse
        # (canonical vendor key and review status are derived there from the
        # whole cloud, the same as on every re-collapse)
        collapse_result = collapse_cloud(db, cloud_id, identity_id=identity_id)

        if collapse_result.collapsed and collapse_result.fact:
            for item in collapse_result.items:
                item.fact_id = collapse_result.fact.id
            v2_store.store_fact(db, collapse_result.fact, collapse_result.items)

            # Carry user annotations (e.g. map_url) over from the fact this
            # re-collapse replaced, so a location sent right after the first
            # upload survives a later document joining the cloud.
            if existing_fact:
                v2_store.migrate_fact_annotations(
                    db, existing_fact["id"], collapse_result.fact.id
                )

            # Resolve item identities for each fact item
            try:
                from alibi.identities.matching import ensure_item_identity

                for item in collapse_result.items:
                    ensure_item_identity(
                        db,
                        item_name=item.name,
                        barcode=item.barcode,
                        source="extraction",
                    )
            except Exception as e:
                logger.debug(f"Item identity resolution skipped: {e}")

            # Store location annotation if map_url provided
            if folder_context and folder_context.map_url:
                try:
                    from alibi.services.correction import set_fact_location

                    set_fact_location(
                        db,
                        collapse_result.fact.id,
                        folder_context.map_url,
                    )
                except Exception as e:
                    logger.debug(f"Location annotation skipped: {e}")

            logger.info(
                f"V2: cloud {cloud_id[:8]} collapsed → "
                f"fact {collapse_result.fact.id[:8]} "
                f"({collapse_result.fact.vendor}, "
                f"{collapse_result.fact.total_amount} "
                f"{collapse_result.fact.currency})"
            )
        elif not match_result.is_new_cloud:
            v2_store.update_cloud_status(db, cloud_id, collapse_result.cloud_status)

    def _refine_extraction(
        self,
        extracted_data: dict[str, Any],
        record_type: RecordType,
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        """Route extraction through the appropriate refiner.

        Args:
            extracted_data: Raw extracted data dict
            record_type: RecordType for refiner lookup
            artifact_id: Source artifact ID for provenance

        Returns:
            Refined data dict with normalized fields and line items
        """
        refiner = get_refiner(record_type)
        return refiner.refine(extracted_data, artifact_id=artifact_id)

    def process_document_group(
        self,
        folder_path: Path,
        files: list[Path],
        folder_context: FolderContext | None = None,
    ) -> ProcessingResult:
        """Process multiple files as pages of a single document (YAML-first).

        Flow: combined hash → Phase A (ensure YAML) → duplicate/correction
        check → Phase B (YAML → DB).

        Args:
            folder_path: Path to the folder containing the pages
            files: Sorted list of page files
            folder_context: Optional folder routing context (type, vendor,
                source, user_id). When provided, doc_type and provenance
                are derived from context instead of vision detection.

        Returns:
            Single ProcessingResult for the grouped document
        """
        if not files:
            return ProcessingResult(
                success=False,
                file_path=folder_path,
                error="No supported files in folder",
            )

        db = self._get_db()

        try:
            # 1. Compute combined hash (hash of all file hashes)
            import hashlib

            hasher = hashlib.sha256()
            for f in files:
                hasher.update(compute_file_hash(f).encode())
            combined_hash = hasher.hexdigest()

            # 2. Detect document type from first page (or folder context)
            if folder_context and folder_context.doc_type:
                doc_type = folder_context.doc_type
            else:
                doc_type = self._detect_document_type(files[0])

            # Derive user_id and doc_type_str for yaml_cache calls
            _grp_user_id = (
                folder_context.user_id if folder_context else None
            ) or "system"
            _grp_doc_type_str = (
                folder_context.doc_type.value
                if folder_context and folder_context.doc_type
                else "unsorted"
            )

            # 3. Phase A: ensure YAML exists (and belongs to this group)
            _found_grp_yaml: Path | None = None
            yaml_result = read_yaml_with_meta(
                folder_path,
                is_group=True,
                user_id=_grp_user_id,
                doc_type=_grp_doc_type_str,
            )
            if yaml_result is not None:
                if yaml_belongs_to(yaml_result[1], folder_path, combined_hash) is False:
                    yaml_result = None
                else:
                    _found_grp_yaml = get_yaml_path(
                        folder_path,
                        is_group=True,
                        user_id=_grp_user_id,
                        doc_type=_grp_doc_type_str,
                    )
            if yaml_result is None:
                _found_grp_yaml = find_yaml_in_store(
                    folder_path,
                    is_group=True,
                    user_id=_grp_user_id,
                    file_hash=combined_hash,
                )
                if _found_grp_yaml is not None:
                    from alibi.extraction.yaml_cache import read_yaml_direct

                    yaml_result = read_yaml_direct(_found_grp_yaml)

            _grp_yaml_path: str | None = None
            if yaml_result is not None:
                logger.info(f"Using YAML cache for document group {folder_path}")
                extracted_data, meta = yaml_result
                cached_type = extracted_data.get("document_type", "").lower()
                if cached_type and cached_type in STR_TO_ARTIFACT_TYPE:
                    doc_type = STR_TO_ARTIFACT_TYPE[cached_type]
                    _grp_doc_type_str = cached_type
                # Apply type overrides + vendor/locale fill for cached data
                doc_type = self._apply_type_overrides(doc_type, extracted_data)
                self._fill_vendor_gaps(extracted_data, folder_context)
                self._fill_locale_gaps(extracted_data, folder_context)
                if extracted_data:
                    self._strip_pipeline_meta(
                        extracted_data, folder_path, from_yaml=True
                    )
                # Resolve yaml_path for the cached document group
                if _found_grp_yaml is not None:
                    _grp_yaml_path = str(_found_grp_yaml)
                else:
                    _cached_grp_yaml = get_yaml_path(
                        folder_path,
                        is_group=True,
                        user_id=_grp_user_id,
                        doc_type=_grp_doc_type_str,
                    )
                    if _cached_grp_yaml.exists():
                        _grp_yaml_path = str(_cached_grp_yaml)
            else:
                extracted_data = {}
                _grp_extraction_error: str | None = None
                image_files = [
                    f
                    for f in files
                    if f.suffix.lower()
                    in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}
                ]
                pdf_files = [f for f in files if f.suffix.lower() == ".pdf"]

                # Template hints for document groups
                _grp_hints: ParserHints | None = None
                try:
                    _gfc_vendor = folder_context.vendor_hint if folder_context else None
                    _gfc_vat: str | None = None
                    if folder_context and folder_context.vendor_config:
                        _gfc_vat = folder_context.vendor_config.vat_number or None
                        if not _gfc_vendor:
                            _gfc_vendor = (
                                folder_context.vendor_config.trade_name or None
                            )
                    _gfc_lat = folder_context.lat if folder_context else None
                    _gfc_lng = folder_context.lng if folder_context else None
                    _grp_hints, _ = resolve_hints(
                        db,
                        vendor_name=_gfc_vendor,
                        vendor_vat=_gfc_vat,
                        lat=_gfc_lat,
                        lng=_gfc_lng,
                    )
                except Exception as e:
                    logger.debug(f"Template hint loading (group) skipped: {e}")

                try:
                    if image_files and not pdf_files:
                        extracted_data = extract_from_images(
                            image_files,
                            doc_type=self._type_to_str(doc_type),
                            hints=_grp_hints,
                        )
                    elif pdf_files and not image_files:
                        extracted_data = extract_from_pdf(
                            pdf_files[0], hints=_grp_hints
                        )
                        for pdf in pdf_files[1:]:
                            extra = extract_from_pdf(pdf, hints=_grp_hints)
                            self._merge_extraction(extracted_data, extra)
                    else:
                        extracted_data = extract_from_images(
                            image_files,
                            doc_type=self._type_to_str(doc_type),
                            hints=_grp_hints,
                        )
                        for pdf in pdf_files:
                            extra = extract_from_pdf(pdf, hints=_grp_hints)
                            self._merge_extraction(extracted_data, extra)
                except (VisionExtractionError, PDFExtractionError) as e:
                    logger.warning(f"Extraction failed for {folder_path}: {e}")
                    _grp_extraction_error = str(e) or type(e).__name__

                if not extracted_data:
                    return self._extraction_failed(folder_path, _grp_extraction_error)

                # Write YAML (Phase A) — may update doc_type via overrides
                if extracted_data:
                    _grp_extract_result = self._extract_to_yaml(
                        db,
                        folder_path,
                        combined_hash,
                        None,
                        doc_type,
                        extracted_data,
                        folder_context=folder_context,
                        is_group=True,
                    )
                    if _grp_extract_result is not None:
                        _grp_yaml_path = _grp_extract_result[1].get("yaml_path")
                    # Re-resolve doc_type (overrides may have changed it)
                    final_type = extracted_data.get("document_type", "").lower()
                    if final_type in STR_TO_ARTIFACT_TYPE:
                        doc_type = STR_TO_ARTIFACT_TYPE[final_type]
                        # Update doc_type_str after override
                        _grp_doc_type_str = final_type

            # 4. Duplicate / correction check, on the YAML that was read
            saved_annotations_group: list[dict[str, Any]] = []
            yaml_hash: str | None
            if _grp_yaml_path and Path(_grp_yaml_path).is_file():
                yaml_hash = hashlib.sha256(
                    Path(_grp_yaml_path).read_bytes()
                ).hexdigest()
            else:
                yaml_hash = compute_yaml_hash(
                    folder_path,
                    is_group=True,
                    user_id=_grp_user_id,
                    doc_type=_grp_doc_type_str,
                )
            existing_doc = v2_store.get_document_by_hash(db, combined_hash)
            if existing_doc:
                stored_yaml_hash = existing_doc.get("yaml_hash")
                if stored_yaml_hash == yaml_hash:
                    logger.info(f"Duplicate document group: {folder_path}")
                    return ProcessingResult(
                        success=True,
                        file_path=folder_path,
                        document_id=existing_doc["id"],
                        is_duplicate=True,
                        duplicate_of=existing_doc["id"],
                    )
                logger.info(
                    f"YAML correction detected for group {folder_path}, "
                    f"re-ingesting"
                )
                cleanup_result = v2_store.cleanup_document(db, existing_doc["id"])
                saved_annotations_group = cleanup_result.get("saved_annotations", [])

            # 5. Phase B: ingest from YAML
            result = self._ingest_from_yaml(
                db,
                folder_path,
                combined_hash,
                None,
                extracted_data,
                doc_type,
                folder_context=folder_context,
                is_group=True,
                yaml_path=_grp_yaml_path,
            )

            # 6. Migrate annotations from old fact to new
            if saved_annotations_group and result.success and result.document_id:
                self._migrate_saved_annotations(
                    db, saved_annotations_group, result.document_id
                )

            # 7. Commit pending YAML git changes
            self._commit_yaml_versioning()

            return result

        except Exception as e:
            logger.error(f"Processing failed for document group {folder_path}: {e}")
            self._commit_yaml_versioning()
            return ProcessingResult(
                success=False,
                file_path=folder_path,
                error=str(e),
            )

    def ingest_from_yaml(
        self,
        db: DatabaseManager,
        source_path: Path,
        is_group: bool = False,
    ) -> ProcessingResult:
        """Public entry: re-ingest a document from its edited .alibi.yaml.

        Reads YAML, cleans up existing DB records, runs Phase B.
        Source file is optional (file_hash read from YAML _meta).

        Args:
            db: Database manager
            source_path: Path to the source file or folder
            is_group: True if source_path is a folder (document group)

        Returns:
            ProcessingResult with outcome
        """
        # The YAML recorded on the document comes first: it sits under the
        # owner's user and type folders, while the default path and the
        # store-wide search go by file stem, which another document can share.
        from alibi.extraction.yaml_cache import read_yaml_direct

        _doc = v2_store.get_document_by_path(db, str(source_path.resolve()))
        if _doc is None:
            _doc = v2_store.get_document_by_path(db, str(source_path))
        _own_hash = (_doc or {}).get("file_hash")
        _file_hash_now = (
            compute_file_hash(source_path)
            if not is_group and source_path.is_file()
            else None
        )
        if not _own_hash:
            _own_hash = _file_hash_now
        # The YAML may already record the file's new hash: a re-ingest after a
        # source change rewrites it, and a crash after that leaves the
        # document with the old one.
        _own_hashes = {h for h in (_own_hash, _file_hash_now) if h}

        def _own(result: Any) -> Any:
            # A YAML at a stem path may be another document's (same file name).
            if result is None:
                return None
            verdicts = [
                yaml_belongs_to(result[1], source_path, h)
                for h in (_own_hashes or {None})
            ]
            if all(v is False for v in verdicts):
                return None
            return result

        yaml_result = None
        _read_from: Path | None = None
        _stored = (_doc or {}).get("yaml_path")
        if _stored and Path(_stored).exists():
            yaml_result = _own(read_yaml_direct(Path(_stored)))
            _read_from = Path(_stored)
        if yaml_result is None:
            yaml_result = _own(read_yaml_with_meta(source_path, is_group))
            _read_from = get_yaml_path(source_path, is_group)
        if yaml_result is None:
            _found = find_yaml_in_store(
                source_path,
                is_group=is_group,
                user_id=None,
                file_hash=_own_hash,
            )
            if _found is not None:
                yaml_result = read_yaml_direct(_found)
                _read_from = _found
        if yaml_result is None:
            return ProcessingResult(
                success=False,
                file_path=source_path,
                error="No valid .alibi.yaml found (missing or version mismatch)",
            )

        extracted_data, meta = yaml_result

        # Resolve file_hash: from source file if it exists, else from YAML _meta
        file_hash = meta.get("file_hash")
        perceptual_hash = meta.get("perceptual_hash")

        if not is_group and source_path.exists() and source_path.is_file():
            file_hash = compute_file_hash(source_path)
            if is_image_file(source_path):
                try:
                    perceptual_hash = compute_perceptual_hash(source_path)
                except Exception:
                    pass

        if not file_hash:
            return ProcessingResult(
                success=False,
                file_path=source_path,
                error="Cannot determine file_hash: source missing and no "
                "file_hash in YAML _meta",
            )

        # Resolve doc_type from extracted data
        cached_type = extracted_data.get("document_type", "").lower()
        doc_type = STR_TO_ARTIFACT_TYPE.get(cached_type, DocumentType.RECEIPT)

        existing_doc = v2_store.get_document_by_hash(db, file_hash)
        refusal = self._source_change_refusal(
            _doc, existing_doc, file_hash, source_path, meta, extracted_data
        )
        if refusal:
            logger.warning(f"Re-ingest of {source_path} refused: {refusal}")
            return ProcessingResult(success=False, file_path=source_path, error=refusal)

        if _doc is None and existing_doc is not None and not is_group:
            # Same bytes, new path, old path gone: a moved file. The document
            # keeps its facts, annotations and confirmed rows; only its path
            # (and the YAML's recorded source) change. A YAML edited in the
            # same go is applied by the rebuild below as usual.
            relocated = self._relocate_document(
                db, existing_doc, source_path, _read_from
            )
            if relocated is not None:
                return relocated

        to_clean = [existing_doc] if existing_doc else []
        if _doc is not None:
            # The document at this path is the one re-ingested. The hash
            # lookup can miss it: two documents can share a file hash, and a
            # source re-saved after its YAML was written leaves the document
            # with the old hash (another picture or another document's file
            # was refused above). Left in place it would sit beside the
            # rebuilt one.
            to_clean = [_doc]
            existing_doc = _doc

        # The YAML still records the old file hash; the rebuilt document
        # records the new one. Bring the YAML in line, or the hash-first
        # ownership check disowns it and later edits are never picked up.
        # Done before Phase B, which hashes the YAML for change detection;
        # undone below when the rebuild fails.
        _meta_hash = meta.get("file_hash")
        _rewrote_hash = False
        if (
            not is_group
            and _read_from is not None
            and _meta_hash
            and _meta_hash != file_hash
        ):
            _rewrote_hash = rewrite_yaml_file_hash(_read_from, _meta_hash, file_hash)

        # Strip pipeline meta keys from extracted data
        for key in (
            "_two_stage_confidence",
            "_pipeline",
            "_parser_confidence",
            "_ocr_model",
            "_ocr_route",
            "_ocr_cross_check",
        ):
            extracted_data.pop(key, None)

        # Preserve ownership and YAML linkage across the re-ingest — without
        # this the rebuilt document is reassigned to "system"/"cli" and loses
        # its yaml_path, breaking future correction detection.
        reingest_context: FolderContext | None = None
        if existing_doc:
            if existing_doc.get("user_id") or existing_doc.get("source"):
                reingest_context = FolderContext(
                    source=existing_doc.get("source"),
                    user_id=existing_doc.get("user_id"),
                )

        # Cleanup, rebuild and annotation transfer commit together: a rebuild
        # that fails or is interrupted leaves the old document, its facts and
        # its annotations as they were.
        try:
            with db.atomic():
                saved_annotations_reingest: list[dict[str, Any]] = []
                for _old in to_clean:
                    logger.info(f"Re-ingestion: cleaning up document {_old['id'][:8]}")
                    cleanup_result = v2_store.cleanup_document(db, _old["id"])
                    saved_annotations_reingest.extend(
                        cleanup_result.get("saved_annotations", [])
                    )

                result = self._ingest_from_yaml(
                    db,
                    source_path,
                    file_hash,
                    perceptual_hash,
                    extracted_data,
                    doc_type,
                    folder_context=reingest_context,
                    is_group=is_group,
                    yaml_path=str(_read_from) if _read_from else None,
                    preserve_item_names=True,
                    dedup_by_hash=False,
                )
                if extracted_data and not result.document_id:
                    raise _RebuildFailed()

                # Migrate annotations from old fact to new
                if saved_annotations_reingest and result.document_id:
                    self._migrate_saved_annotations(
                        db, saved_annotations_reingest, result.document_id
                    )
        except BaseException as e:
            if _rewrote_hash and _read_from is not None and _meta_hash:
                rewrite_yaml_file_hash(_read_from, file_hash, _meta_hash)
            if not isinstance(e, _RebuildFailed):
                raise
            logger.warning(f"Re-ingest of {source_path} failed; nothing was changed")
            return ProcessingResult(
                success=False,
                file_path=source_path,
                error="the document could not be rebuilt from its YAML; the "
                "old document was kept and nothing was changed",
            )

        return result

    def _relocate_document(
        self,
        db: DatabaseManager,
        doc: dict[str, Any],
        source_path: Path,
        yaml_path: Path | None,
    ) -> ProcessingResult | None:
        """Point a document at the new path of its moved file, in place.

        Called when no document sits at ``source_path`` and the file's bytes
        belong to ``doc`` whose own file is gone. Updates ``documents.file_path``
        and the YAML's ``_meta.source`` / ``_meta.source_path``, then refreshes
        the stored YAML hash (the rewrite changes the YAML's bytes), so the
        change detection does not read the move as an edit. Nothing is deleted.

        Returns None when the document must be rebuilt instead: its YAML is
        unknown, was edited since it was ingested (the edit is what a re-ingest
        applies) or cannot be rewritten.
        """
        if yaml_path is None or not yaml_path.is_file():
            return None
        try:
            current_hash = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
        except OSError:
            return None
        if not doc.get("yaml_hash") or doc["yaml_hash"] != current_hash:
            return None

        replaced = rewrite_yaml_meta_values(
            yaml_path,
            {
                "source": str(source_path),
                "source_path": str(source_path.resolve()),
            },
        )
        if replaced is None:
            return None
        try:
            new_yaml_hash = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
            with db.atomic():
                db.execute(
                    "UPDATE documents SET file_path = ?, yaml_hash = ?, "
                    "yaml_path = ? WHERE id = ?",
                    (str(source_path), new_yaml_hash, str(yaml_path), doc["id"]),
                )
        except BaseException:
            if replaced:
                rewrite_yaml_meta_values(yaml_path, replaced)
            raise
        logger.info(
            f"Re-ingest: {doc.get('file_path')} moved to {source_path}; "
            f"document {doc['id'][:8]} updated in place"
        )
        return ProcessingResult(
            success=True,
            file_path=source_path,
            document_id=doc["id"],
            relocated=True,
        )

    def _source_change_refusal(
        self,
        doc: dict[str, Any] | None,
        hash_doc: dict[str, Any] | None,
        file_hash: str,
        source_path: Path,
        meta: dict[str, Any],
        extracted_data: dict[str, Any],
    ) -> str | None:
        """Why a re-ingest after the source file changed must not run, or None.

        The YAML describes the file it was extracted from (the document at
        this path, recorded with the old hash). Re-ingesting it under new
        bytes is right for a re-save or another photo of the same document,
        wrong when the file is now another document: the old extraction would
        replace the document and the new picture would never be read.

        Image hashes cannot tell these apart (on prod, hundreds of pairs of
        different receipts are within dHash distance 2, and a crop or a
        rotation moves a re-save further than that). The new picture is read
        instead and compared with the stored reading of the original and the
        YAML's total, date and time (``alibi.matching.same_document``).
        """
        if doc is None:
            # No document at this path. When the bytes belong to a document at
            # another path, that is a move only if the other file is gone; two
            # live files with the same bytes make this one a duplicate, and
            # rebuilding it would delete the other path's document.
            if hash_doc is not None and self._still_exists_elsewhere(
                hash_doc, source_path
            ):
                return (
                    f"the file has the same content as document "
                    f"{hash_doc['id'][:8]} ({hash_doc.get('file_path')}), "
                    f"whose file still exists: this is a duplicate, not a move; "
                    f"nothing was changed"
                )
            return None
        if doc.get("file_hash") == file_hash:
            return None  # source unchanged
        if hash_doc is not None and hash_doc["id"] != doc["id"]:
            return (
                f"the file now has the same content as document "
                f"{hash_doc['id'][:8]} ({hash_doc.get('file_path')}); "
                f"nothing was changed"
            )
        if not (is_image_file(source_path) or _is_pdf(source_path)):
            return None
        tail = (
            "nothing was changed and the YAML's edits were not applied. If it "
            "is the same receipt, put the original file back and re-ingest; "
            "otherwise process it as a new document (lt process)"
        )
        old_text = meta.get("ocr_text") or extracted_data.get("raw_text") or ""
        if not has_enough_facts(old_text):
            return (
                f"the file changed and its YAML keeps too little of the "
                f"original's text to check it is the same document; {tail}"
            )
        new_text = self._read_source_text(source_path, extracted_data.get("country"))
        if not new_text:
            return (
                f"the file changed and could not be read to check it is the "
                f"same document; {tail}"
            )
        verdict = compare_readings(old_text, new_text, extracted_data)
        logger.info(
            f"Changed source {source_path.name} against its stored reading: "
            f"{verdict.describe()}"
        )
        if not verdict.same:
            return (
                f"the file is a different picture from the one its YAML was "
                f"extracted from ({verdict.describe()}); {tail}"
            )
        return None

    @staticmethod
    def _still_exists_elsewhere(doc: dict[str, Any], source_path: Path) -> bool:
        """Whether a document's own file is another path that is still there."""
        other = doc.get("file_path")
        if not other:
            return False
        try:
            other_path = Path(other)
            return (
                other_path.is_file() and other_path.resolve() != source_path.resolve()
            )
        except OSError:
            return False

    def _read_source_text(self, path: Path, country: str | None) -> str | None:
        """Text of a changed source file, or None when it cannot be read.

        A PDF is read through its text layer (a scan without one reads as
        empty, so it is refused rather than compared on nothing).
        """
        if _is_pdf(path):
            from alibi.extraction.pdf import PDFExtractionError, extract_text_from_pdf

            try:
                text, _ = extract_text_from_pdf(path)
            except PDFExtractionError as e:
                logger.warning(f"Cannot read changed source {path.name}: {e}")
                return None
            return text if text.strip() else None

        from alibi.extraction.ocr import ocr_image_with_retry

        try:
            text, _ = ocr_image_with_retry(
                path,
                ollama_url=getattr(self.config, "ollama_url", None),
                timeout=getattr(self.config, "ocr_timeout", 60.0),
                country=country,
            )
        except Exception as e:
            logger.warning(f"Cannot read changed source {path.name}: {e}")
            return None
        return text

    @staticmethod
    def _type_to_str(doc_type: DocumentType) -> str:
        """Convert DocumentType to extraction type string."""
        return (
            doc_type.value if doc_type in STR_TO_ARTIFACT_TYPE.values() else "receipt"
        )

    @staticmethod
    def _merge_extraction(base: dict[str, Any], extra: dict[str, Any]) -> None:
        """Merge extra extraction data into base (in-place).

        Appends line items and raw_text, keeps first non-null values for
        scalar fields.
        """
        # Merge line items
        base_items = base.get("line_items", [])
        extra_items = extra.get("line_items", [])
        base["line_items"] = base_items + extra_items

        # Append raw text
        base_text = base.get("raw_text", "")
        extra_text = extra.get("raw_text", "")
        if extra_text:
            base["raw_text"] = (
                f"{base_text}\n---\n{extra_text}" if base_text else extra_text
            )

        # Fill in missing scalar fields from extra
        for key in (
            "vendor",
            "document_date",
            "date",
            "total",
            "amount",
            "currency",
            "document_id",
            "vendor_id",
        ):
            if not base.get(key) and extra.get(key):
                base[key] = extra[key]

    def process_batch(
        self,
        files: list[Path],
        folder_contexts: list[FolderContext] | None = None,
    ) -> list[ProcessingResult]:
        """Process multiple files.

        Args:
            files: List of file paths
            folder_contexts: Optional per-file folder contexts (same length as files)

        Returns:
            List of ProcessingResult for each file
        """
        results = []
        for i, file_path in enumerate(files):
            ctx = folder_contexts[i] if folder_contexts else None
            result = self.process_file(file_path, folder_context=ctx)
            results.append(result)

        # Post-batch dedup: collapse any newly-ingested duplicate of an
        # already-stored transaction (opt-in; safe merges only).
        if self.config.dedup_after_batch and self.db is not None:
            try:
                from alibi.services.dedup import deduplicate_after_batch

                deduplicate_after_batch(self.db)
            except Exception as e:  # never let cleanup fail a batch
                logger.warning(f"Post-batch dedup skipped: {e}")

        return results

    def close(self) -> None:
        """Close database connection if we own it."""
        if self._owns_db and self.db is not None:
            self.db.close()
