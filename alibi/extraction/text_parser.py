"""Heuristic text parser for OCR output (Stage 2a).

Converts raw OCR text into structured data deterministically, before
sending to the LLM for correction. This avoids the LLM having to
generate ~5800 tokens of structured JSON from scratch — instead it only
needs to correct OCR errors and fill gaps (translations, categories).

Supported document types:
- receipt / invoice: full parsing (header, dates, line items, totals, tax)
- payment_confirmation: simpler parsing (vendor, amount, card details)
- statement: dedicated parsing (institution, account, transactions)
- warranty / contract: minimal, needs_llm=True

Multilingual support: EN, DE, EL, RU markers for totals, tax, discounts.
"""

import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from alibi.normalizers.dates import parse_date as _parse_date
from alibi.normalizers.dates import canadian_date
from alibi.normalizers.jurisdiction import is_north_american_text, is_us_text
from alibi.extraction.fiscal_receipt import apply_fiscal_receipt
from alibi.extraction.templates import ParserHints
from alibi.extraction.us_receipt import apply_us_receipt
from alibi.normalizers.tax_ids import eu_vat_valid

logger = logging.getLogger(__name__)


@dataclass
class TextRegions:
    """Named regions of OCR text with line ranges.

    Materializes header/body/footer boundaries for targeted LLM repair.
    Handles mixed-content documents (e.g., payment header + receipt body).
    """

    header: str  # Vendor info, date, registration numbers
    body: str  # Line items / transaction details
    footer: str  # Totals, tax summary, payment info
    header_end: int  # Line index where header ends (exclusive)
    footer_start: int  # Line index where footer begins (inclusive)


@dataclass
class ParseResult:
    """Result of heuristic OCR text parsing."""

    data: dict[str, Any]
    confidence: float  # 0.0-1.0
    field_confidence: dict[str, float] = field(default_factory=dict)
    line_item_count: int = 0
    needs_llm: bool = True
    regions: TextRegions | None = None

    @property
    def gaps(self) -> list[str]:
        """Fields with zero confidence (backward compat)."""
        return [k for k, v in self.field_confidence.items() if v == 0.0]


# ---------------------------------------------------------------------------
# Header noise — lines to skip when looking for vendor name
# ---------------------------------------------------------------------------
_HEADER_NOISE = {
    # EN — payment terminal / POS noise
    "legal receipt",
    "jcc payment systems",
    "aid:",
    "versions:",
    "cardholder",
    "customer copy",
    "merchant copy",
    "sale",
    "purchase",
    "contactless",
    "chip and pin",
    "approved",
    "auth no",
    "payments",
    "worldline",
    "verifone",
    "ingenico",
    "member of",
    # EN — payment processors (should not be picked as vendor)
    "viva.com",
    "viva wallet",
    "sumup",
    "sum up",
    "square",
    "squareup",
    "stripe",
    "adyen",
    "fiserv",
    "toast",
    "clover",
    "zettle",
    "mypos",
    # EN — bank document titles
    "payment order",
    "credit transfer",
    "credit transfer order",
    "wire transfer",
    "wire transfer confirmation",
    "payment instruction",
    "funds transfer",
    # DE
    "kartenzahlung",
    "kundenbeleg",
    "händlerbeleg",
    "genehmigt",
    "zahlungsauftrag",
    "überweisung",
    # EL
    "αντιγραφο πελατη",
    "εγκεκριμενη",
    "αιτηση μεταφορας",
    "αιτηση μεταφορας κεφαλαιων",
    "εντολη πληρωμης",
    "εμβασμα",
    # RU
    "копия клиента",
    "одобрено",
    "платежная система",
    "платежное поручение",
    "перевод средств",
    # Barcode / metadata noise
    "barcode",
}

# Payment processor names — when detected as vendor, prefer vendor_legal_name
_PAYMENT_PROCESSORS = {
    "viva.com",
    "viva wallet",
    "viva",
    "sumup",
    "sum up",
    "square",
    "squareup",
    "stripe",
    "adyen",
    "fiserv",
    "toast",
    "clover",
    "zettle",
    "mypos",
    "worldline",
    "verifone",
    "ingenico",
    "jcc payment systems",
    "jcc",
}


# Generic document titles — a receipt's own heading, never a vendor name.
# Multi-word entries are safe as substrings; the single-word entries are
# matched only against the entire (stripped, lowered) value.
_GENERIC_DOC_TITLES = {
    "кассовый чек",
    "товарный чек",
    "фискальный чек",
    "fiscal receipt",
    "cash receipt",
    "sales receipt",
    "kassenbon",
    "kassenbeleg",
    "απόδειξη λιανικής",
    "απόδειξη λιανικής πώλησης",
    # RU/KZ headings and card-slip headers printed above the merchant name
    "онлайн-касса",
    "онлайн касса",
    "гостевой счет",
    "гостевой счёт",
    "продажа №",
    "код ответа",
    "оплата одобрено",
    "кассовый чек приход",
    "чек возврата",
}
_GENERIC_DOC_TITLE_EXACT = {
    "чек",
    "счет",
    "счёт",
    "пречек",
    "предчек",
    "оплата",
    "приход",
    # Cash-register (POS) brands printed as the first line on RU receipts
    "атол",
    "эвотор",
    "evotor",
    "штрих-м",
    "квитанция",
    "receipt",
    "invoice",
    "ticket",
    "απόδειξη",
}


# Greek till headings, compared without accents and case ("ΦΟΡΟΛΟΓΙΚΗ ΝΟΜΙΜΗ
# ΑΠΟΔΕΙΞΗ" = "tax-legal receipt", printed above the shop name).
_GENERIC_DOC_TITLES_FOLDED = (
    "φορολογικη νομιμη αποδειξη",
    "φορολογικη αποδειξη",
    "νομιμη αποδειξη",
    "αποδειξη λιανικης",
)


def _is_generic_doc_title(value: str) -> bool:
    """True when the value is a document heading rather than a vendor name."""
    low = value.strip().lower()
    if not low:
        return False
    if low in _GENERIC_DOC_TITLE_EXACT:
        return True
    if any(t in low for t in _GENERIC_DOC_TITLES):
        return True
    folded = _strip_greek_accents(low)
    return any(t in folded for t in _GENERIC_DOC_TITLES_FOLDED)


_MONEY = r"\d+[.,]\d{2}"
_WELCOME_TO = re.compile(r"^welcome\s+to\b[\s:!]*", re.IGNORECASE)
# The order block of a restaurant check ("Check #26  Table 304", "Table 5"): a
# check torn off below the header starts with it.
_CHECK_META_LINE = re.compile(
    r"^(?:(?:check|chk|tab|table)\s*#?|receipt\s+(?:number|no\.?)\s*:?)\s*\d+\b",
    re.IGNORECASE,
)
# A terminal logo printed above the slip's own header (date, then the merchant).
_TERMINAL_LOGO = re.compile(r"^payabl?[\s._-]*$", re.IGNORECASE)


def _is_decoration_line(value: str) -> bool:
    """True for separator/decoration rows (asterisk runs, ruled lines).

    Receipts frame their header in ``****``/``----`` rows; OCR or the LLM
    sometimes promotes one to vendor. A value with no word characters at all
    can never be a name.
    """
    stripped = value.strip()
    return bool(stripped) and re.match(r"^[\W_]+$", stripped) is not None


# Banner rows: a name or label wrapped in asterisks ("* ΣΚΛΑΒΕΝΙΤΗΣ COLUMBIA *",
# "** SEATIN **"). The stars are decoration. The inner text is a vendor
# candidate only when it is a plausible shop name.
_STAR_BANNER_RE = re.compile(r"^\s*\*+\s*([^*]*?\w[^*]*?)\s*\*+\s*$")

# Words and phrases that make a banner a label (terminal copy marker, receipt
# kind, payment mode) rather than a shop name. Matched on whole words after
# lowering and stripping Greek accents.
_NON_VENDOR_BANNER_RE = re.compile(
    r"\b(?:seatin|copy|duplicate|reprint|original|customer|costumer|cardholder|"
    r"merchant|receipt|invoice|test|void|refund|approved|declined|sale|"
    r"split\s+payment|credit\s+card|debit\s+card|thank\s+you|welcome|"
    r"αποδειξη|αποδειξις|αντιγραφο|"
    r"копия|дубликат|чек|квитанция|спасибо)\b"
)


def _strip_greek_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def _mixes_scripts(value: str) -> bool:
    """True when one word mixes Latin, Greek and Cyrillic letters (OCR garble)."""
    for word in value.split():
        scripts = set()
        for ch in word:
            if not ch.isalpha():
                continue
            name = unicodedata.name(ch, "")
            for script in ("LATIN", "GREEK", "CYRILLIC"):
                if name.startswith(script):
                    scripts.add(script)
        if len(scripts) > 1:
            return True
    return False


def _unwrap_star_banner(line: str) -> str | None:
    """Return the shop name inside a star banner, "" for a non-vendor banner.

    Returns None when ``line`` is not a banner at all.
    """
    m = _STAR_BANNER_RE.match(line)
    if not m:
        return None
    inner = m.group(1).strip()
    folded = _strip_greek_accents(inner.lower())
    if _NON_VENDOR_BANNER_RE.search(folded) or _mixes_scripts(inner):
        return ""
    return inner


# A card-terminal slip for a declined/failed payment: a short standalone line
# saying so. Not spend -- the approved retry is usually photographed too.
_DECLINED_LINE_RE = re.compile(
    r"^\W*(?:transaction\s+|операция\s+|συναλλαγη\s+|συναλλαγή\s+)?"
    r"(?:declined|rejected|not\s+approved|not\s+authori[sz]ed|"
    r"отклонена|отклонено|отказ|не\s+одобрено|"
    r"απορριφθηκε|απορρίφθηκε|abgelehnt)\W*$",
    re.IGNORECASE,
)


def mark_declined_transaction(data: dict[str, Any]) -> bool:
    """Set ``transaction_status: declined`` on an item-less declined slip.

    Returns True when the document was marked. Receipts with line items are
    never marked (a fiscal receipt documents a completed sale).
    """
    if data.get("line_items"):
        return False
    raw = str(data.get("raw_text") or "")
    for line in raw.splitlines():
        stripped = line.strip()
        if 0 < len(stripped) <= 40 and _DECLINED_LINE_RE.match(stripped):
            data["transaction_status"] = "declined"
            return True
    return False


_SPACED_LETTERS_RE = re.compile(r"^(?:\w ){2,}\w$")


def _swap_generic_title_vendor(data: dict[str, Any]) -> None:
    """Clear or replace a vendor that is a heading or decoration, not a name.

    OCR/LLM extraction sometimes promotes the receipt title ("Кассовый чек",
    "RECEIPT") or a ``****`` separator row to vendor, which then becomes a
    bogus vendor identity and vendor_key. Prefer the legal name when present;
    otherwise drop the value — an empty vendor routes to the tax-id/vendor-key
    path and review, which is strictly better than a fake vendor shared by
    every receipt of that layout.
    """
    vendor = (data.get("vendor") or "").strip()
    if not vendor:
        return
    # Letter-spaced shop names ("М А Г Н И Т") -> "МАГНИТ".
    if _SPACED_LETTERS_RE.match(vendor):
        vendor = vendor.replace(" ", "")
        data["vendor"] = vendor
    if not (_is_generic_doc_title(vendor) or _is_decoration_line(vendor)):
        return
    legal = (data.get("vendor_legal_name") or "").strip()
    if legal and not (_is_generic_doc_title(legal) or _is_decoration_line(legal)):
        data["vendor"] = legal
    else:
        data["vendor"] = ""


def _swap_processor_vendor(data: dict[str, Any]) -> None:
    """Swap vendor with vendor_legal_name when vendor is a payment processor.

    Falls back to extracting the merchant from vendor_address when
    vendor_legal_name is empty (common on JCC/viva terminal slips where the
    LLM puts the actual merchant into the address field).
    """
    vendor = (data.get("vendor") or "").strip()
    if not vendor:
        return
    vendor_lower = vendor.lower()
    if not any(proc in vendor_lower for proc in _PAYMENT_PROCESSORS):
        return

    legal = (data.get("vendor_legal_name") or "").strip()
    if legal:
        data["vendor"] = legal
        data["vendor_legal_name"] = vendor
        return

    # Fallback: extract merchant from vendor_address.
    # JCC slips format: "24 HR KIOSK/CAVA AMPELAKION 1 LIMASSOL"
    # The merchant name is the first segment before a street-like token.
    address = (data.get("vendor_address") or "").strip()
    if not address:
        return

    # Split on commas first; if no commas, try to find where the street starts.
    parts = [p.strip() for p in address.split(",") if p.strip()]
    if len(parts) >= 2:
        merchant = parts[0]
    else:
        # Heuristic: street addresses typically have a number after the name.
        # Split at the first token that looks like "STREETNAME NUMBER".
        words = address.split()
        merchant_words = []
        for i, w in enumerate(words):
            # A bare number (street number) or a known city signals end of merchant name.
            if i > 0 and re.match(r"^\d+$", w):
                break
            merchant_words.append(w)
        merchant = " ".join(merchant_words) if merchant_words else ""

    if merchant and merchant.lower() not in _PAYMENT_PROCESSORS:
        data["vendor_legal_name"] = vendor
        data["vendor"] = merchant


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Month name abbreviations → month number
_MONTH_NAMES = {
    "jan": "01",
    "feb": "02",
    "mar": "03",
    "apr": "04",
    "may": "05",
    "jun": "06",
    "jul": "07",
    "aug": "08",
    "sep": "09",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}

# AM/PM markers after a time: "PM", "p.m.", Greek "μ.μ." (PM) / "π.μ." (AM),
# and the OCR look-alikes of "μ.μ." ("ú.Ú.", "u.u.", "µ.µ."). A marker stays on
# the time's line and is not the start of a longer word ("Amount", "ΜΜΕ").
_MERIDIEM = (
    r"(?:(?:[AaPp]\.?[ \t]?[Mm]\.?"
    r"|[μµΜ]\.?[ \t]?[μµΜ]\.?"
    r"|[πΠ]\.?[ \t]?[μµΜ]\.?"
    r"|[uúùµUÚÙ]\.[ \t]?[uúùµUÚÙ]\.)(?![^\W\d_]))"
)

# A clock time right after a date: "H:MM", "H:MM:SS", or the mixed-separator
# "H.MM:SS" that some Cypriot card slips print ("13/11/2026 11.59:48").
_CLOCK_AFTER_DATE = r"\d{1,2}(?::\d{2}(?::\d{2})?|\.\d{2}:\d{2})"

# Date patterns
_DATE_PATTERNS = [
    # DD/MM/YYYY HH:MM:SS or DD/MM/YYYY HH:MM (optional AM/PM)
    (
        r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})\s+"
        r"(" + _CLOCK_AFTER_DATE + r"(?:[ \t]*" + _MERIDIEM + r")?)",
        "dmy_time",
    ),
    # DD/MM/YYYY or DD.MM.YYYY
    (r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})", "dmy"),
    # DD.MM.YY HH:MM -- two-digit year, standard on Russian/Kazakh fiscal
    # receipts ("ПРИХОД 10.07.26 17:30"). Digit/dot guards keep it from
    # matching inside DD.MM.YYYY or amounts.
    (
        r"(?<![\d.])(\d{1,2})[/.](\d{1,2})[/.](\d{2})(?![\d.])\s+"
        r"(" + _CLOCK_AFTER_DATE + r"(?:[ \t]*" + _MERIDIEM + r")?)",
        "dmy2_time",
    ),
    (r"(?<![\d.])(\d{1,2})[/.](\d{1,2})[/.](\d{2})(?![\d.])", "dmy2"),
    # YYYY-MM-DD
    (r"(\d{4})-(\d{2})-(\d{2})", "ymd"),
    # Mon DD, YYYY or Month DD, YYYY (e.g. "Feb 12, 2026")
    (
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+"
        r"(\d{1,2}),?\s+(\d{4})",
        "mdy_en",
    ),
    # DD Mon YYYY or DD Month YYYY (e.g. "12 Feb 2026")
    (
        r"(\d{1,2})\s+"
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{4})",
        "dmy_en",
    ),
    # DD-Mon-YY or DD-Mon-YYYY (e.g. "13-Nov-26", a Cyprus vet receipt). The
    # day comes first: "13-Nov-26" is 13 November 2026, never 2013-11-26.
    (
        r"(?<![\d-])(\d{1,2})-"
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(\d{4}|\d{2})(?![\d-])",
        "dmy_en_dash",
    ),
]

# Time pattern (standalone, when not captured with date).
# Matches HH:MM or HH:MM:SS with an optional AM/PM marker. The hour and minute
# are range-checked, and the match may not start inside a longer clock or
# decimal ("11.59:48" must not give "59:48"; "T13:27:04" keeps its hour).
_TIME_PATTERN = re.compile(
    r"(?:(?<![\w.])|(?<=T))(?<!\d:)"
    r"((?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)(?:[ \t]*" + _MERIDIEM + r")?)"
)


def _meridiem_is_pm(marker: str) -> bool | None:
    """True for a PM marker, False for AM, None when there is none."""
    m = marker.strip().lower()
    if not m:
        return None
    if m[0] in "aπ":
        return False
    return True  # p.m., μ.μ. and its OCR look-alikes


def apply_printed_meridiem(extracted: dict[str, Any], ocr_text: str) -> None:
    """Make ``extracted["time"]`` 24-hour when the text prints it with AM/PM.

    A Greek till prints "TIME:: 01:34 μ.μ." (1:34 PM); OCR and the cloud model
    keep 01:34, which then conflicts with the card slip's 14:01.
    """
    t = str(extracted.get("time") or "")
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(:\d{2})?", t)
    if not m or not ocr_text:
        return
    hour = int(m.group(1))
    printed = re.search(
        rf"(?<![\d:])0?{hour}:{m.group(2)}(?::\d{{2}})?(?!\d)[ \t]*({_MERIDIEM})",
        ocr_text,
    )
    if not printed:
        return
    pm = _meridiem_is_pm(printed.group(1))
    if pm and hour < 12:
        hour += 12
    elif pm is False and hour == 12:
        hour = 0
    else:
        return
    extracted["time"] = f"{hour:02d}:{m.group(2)}{m.group(3) or ''}"


def finalize_time(extracted: dict[str, Any], ocr_text: str | None) -> None:
    """Make ``extracted["time"]`` a valid 24-hour time after every extraction path.

    One hook for all paths (single image, multi-page, PDF, fallbacks, Gemini):
    applies the printed AM/PM marker, zero-pads, and rejects an impossible
    time ("26:44" from "14:44 PM"). An impossible time is replaced by the
    guarded parser time of ``ocr_text`` when there is one, otherwise dropped.
    Without OCR text (Gemini-only results) the model's hour stays as it is.
    """
    if not isinstance(extracted, dict) or not extracted.get("time"):
        return
    if ocr_text:
        apply_printed_meridiem(extracted, ocr_text)
    valid = normalize_time_value(extracted["time"])
    if valid is None and ocr_text:
        probe: dict[str, Any] = {}
        _extract_date_time(ocr_text, probe, [])
        valid = probe.get("time")
    if valid:
        extracted["time"] = valid
    else:
        extracted.pop("time", None)


# Payment patterns
_CARD_TYPE_PATTERN = re.compile(
    r"\b(VISA|MASTERCARD|MASTER\s*CARD|AMEX|AMERICAN\s*EXPRESS|MAESTRO|DINERS)\b",
    re.IGNORECASE,
)
_CARD_LAST4_PATTERNS = [
    # ****-1234, ***1234; OCR stars ★★★1234, but not a rating ("★★★★★ 2026")
    re.compile(r"(?:\*{3,}\s*-?\s*|★{3,})(\d{4})"),
    re.compile(r"VISA\s+(\d{4})\b"),  # VISA 7201
    re.compile(r"MASTERCARD\s+(\d{4})\b"),
    re.compile(r"<(\d{4})>"),  # <7201>
    re.compile(r"x{3,}(\d{4})", re.IGNORECASE),  # xxxx7201
]
_AUTH_CODE_PATTERN = re.compile(
    r"AUTH(?:ORISATION|ORIZATION)?\.?\s*(?:NO\.?|CODE)?:?\s*(\w+)", re.IGNORECASE
)
# The code itself: "Auth. Code: 100200", "Approval Code 100300", "Auth # 100400".
# It has a digit, so "Authorization Approved" and "AUTHORIZATION MODE:" are none.
_AUTH_CODE_VALUE = re.compile(
    r"\b(?:AUTH(?:ORI[SZ]ATION)?|APPROVAL)\.?[ \t]*"
    # the code may stand on the line under an explicit label
    r"(?:(?:NO\b\.?|CODE|#)[ \t]*:?[ \t]*\n[ \t]*(?=\w{4,8}\b)"
    r"|(?:NO\b\.?|CODE|#)?[ \t]*:?[ \t]*)"
    r"(?=\w*\d)(\w+)\b(?![/.\-:]\d)",
    re.IGNORECASE,
)
_TERMINAL_ID_PATTERN = re.compile(r"TERMINAL\s*(?:ID)?:?\s*([\w\-]+)", re.IGNORECASE)
_MERCHANT_ID_PATTERN = re.compile(
    r"(?:\bMERCHANT\s*(?:ID|NO\.?|NUMBER)?|\bMID)\s*:?\s*([\w\-]+)",
    re.IGNORECASE,
)
# Labels that tag a masked number as a terminal/merchant id, not the card.
_ID_LABEL = re.compile(
    r"\b(?:TID|MID|TERMINAL|MERCHANT(?!\s+COPY)|POS(?!\s+(?:PURCHASE|SALE))"
    r"|ТЕРМИНАЛ|ТЕРМ)\b",
    re.IGNORECASE,
)
# A word only a payment card carries; plain "CARD" may be a loyalty card.
_PAYMENT_CARD = re.compile(
    r"\b(?:PAN|VISA|MASTER\s*CARD|MC|MAESTRO|AMEX|AMERICAN\s*EXPRESS|DINERS|MIR|МИР"
    r"|INTERAC|TROY|CREDIT|DEBIT)\b",
    re.IGNORECASE,
)
_CARD_LABEL = re.compile(
    _PAYMENT_CARD.pattern + r"|\b(?:CARD|KART|КАРТА|ΚΑΡΤΑ)\b", re.IGNORECASE
)


# A loyalty or gift number is no payment card, masked or not. A payment word after
# it ("Member VISA ****1234", "Gift/Credit Card") names the card again. "Bonus" is
# left out: it is a Turkish card brand.
_LOYALTY_LABEL = re.compile(
    r"\b(?:loyalty|member(?:ship)?|rewards?|points|gift|club\s+card)\b"
    r"|\bбонус\w*|\bлояльност\w*|\bπιστότητας\b|\bμέλους\b",
    re.IGNORECASE,
)


def _label_kind(prefix: str) -> str | None:
    """What the text before a number on its line says the number is: ``"id"``
    (terminal, merchant), ``"loyalty"``, ``"card"`` or None (no label)."""
    loyalty = [m.end() for m in _LOYALTY_LABEL.finditer(prefix)]
    if loyalty and not _PAYMENT_CARD.search(prefix, loyalty[-1]):
        return "loyalty"
    labels = [(x.start(), "id") for x in _ID_LABEL.finditer(prefix)] + [
        (x.start(), "card") for x in _CARD_LABEL.finditer(prefix)
    ]
    return max(labels)[1] if labels else None


# The printed number a reading ends with, with the mask before its digits.
_MASK_BEFORE = re.compile(r"(?:[*•★☆●∗＊]|[xXхХ#]{2,}|\.{3,})[\s-]*$")
_LONG_NUMBER_BEFORE = re.compile(r"\d(?:[ -]?\d)*[ -]?$")
# "4000 00 1234": the first six digits and the last four, the mask lost in OCR
_BIN_BEFORE = re.compile(r"(?<!\d)(?<!\d[ -])[2-6]\d{3} ?\d{2} +$")


def finalize_card(extracted: dict[str, Any], ocr_text: str | None) -> None:
    """Drop card digits the model took from a number that is not the card.

    A till prints the customer's loyalty number as ``CARD NUMBER: 12345678``
    and a slip prints ``TID: *****9876``; the model returns their last four
    digits as ``card_last4``, which then looks like a second payment card. The
    digits are kept when the text prints them masked, alone (four digits), under a
    payment word (brand, PAN, debit) on the line or the one above, or as the end
    of a full card number (15 digits or more, or first six and last four) under a
    card label, and also when it does not print them at all (nothing to check
    against). Otherwise, and when the value has no four digits at all, the parser's
    own reading of the card replaces it, or the field is dropped.
    """
    if not isinstance(extracted, dict) or not ocr_text:
        return
    value = str(extracted.get("card_last4") or "").strip()
    if not value:
        return
    digits = re.sub(r"\D", "", value)[-4:]
    if value.isdigit() and len(value) < 4:  # 0045 returned as a number
        padded = value.zfill(4)
        if re.search(rf"(?<!\d){padded}(?!\d)", ocr_text):
            digits = extracted["card_last4"] = padded
    # "CB30" (a misread) has no four digits: nothing in the text can confirm it
    printed = len(digits) < 4
    for m in () if printed else re.finditer(rf"{digits}(?!\d|-\d)", ocr_text):
        line_start = ocr_text.rfind("\n", 0, m.start()) + 1
        prefix = ocr_text[line_start : m.start()]
        kind = _label_kind(prefix)
        if kind not in ("id", "loyalty"):
            tail = prefix[-40:]  # a printed number is shorter; bounds the search
            number = _LONG_NUMBER_BEFORE.search(tail)
            if _MASK_BEFORE.search(tail) or not number:
                return
            above = ocr_text[: max(line_start - 1, 0)].rsplit("\n", 1)[-1]
            bare = not re.search(r"[^\W\d_]", prefix)
            if _PAYMENT_CARD.search(prefix) or (bare and _PAYMENT_CARD.search(above)):
                return
            full = len(re.sub(r"\D", "", number.group())) >= 11
            if kind == "card" and (full or _BIN_BEFORE.search(tail)):
                return
        printed = True
    if not printed:
        return
    card = _find_card_last4(ocr_text)
    if card:
        extracted["card_last4"] = card
    else:
        extracted.pop("card_last4", None)


def finalize_reading(extracted: dict[str, Any], ocr_text: str | None) -> None:
    """The checks against the printed text every extraction path ends with."""
    finalize_time(extracted, ocr_text)
    finalize_card(extracted, ocr_text)


def _find_card_last4(raw_text: str) -> str | None:
    """The last four digits of the card, not of a terminal or merchant id.

    Slips print "Terminal ID: *****6247" above "PAN: ****5679". A masked
    number is skipped when the nearest label before it is a terminal/merchant
    label, or its line names a loyalty card; numbers under a card label win
    over unlabelled ones.
    """
    for pat in _CARD_LAST4_PATTERNS:  # pattern priority, as before
        neutral: str | None = None
        for m in pat.finditer(raw_text):
            # The label is on the line where the match starts; the digits may
            # follow on the next line ("PAN:************" then "5985").
            prefix = raw_text[raw_text.rfind("\n", 0, m.start()) + 1 : m.start(1)]
            kind = _label_kind(prefix)
            if kind in ("id", "loyalty"):
                continue
            if kind == "card":
                return m.group(1)
            if neutral is None:
                neutral = m.group(1)
        if neutral:
            return neutral
    return None


def _first_id_value(pattern: re.Pattern[str], raw_text: str) -> str | None:
    """First captured id that looks like one: four or more characters with a digit.

    Rejects the word after the label ("TERMINAL ID" -> "ID", "MERCHANT COPY").
    """
    for m in pattern.finditer(raw_text):
        value = m.group(1)
        if len(value) >= 4 and any(c.isdigit() for c in value):
            return value
    return None


# Cash change tracking
_CHANGE_DUE_PATTERN = re.compile(
    r"(?:change\s*(?:due)?|wechselgeld|r[eé]sto)\s*[:.]?\s*(\d+[.,]\d{2})",
    re.IGNORECASE,
)
_CASH_TENDERED_PATTERN = re.compile(
    r"(?:cash|tendered|bar(?:zahlung)?)\s*[:.]?\s*(\d+[.,]\d{2})",
    re.IGNORECASE,
)

# Currency detection
_CURRENCY_PATTERNS = [
    re.compile(r"\bAMOUNT\s+(EUR|USD|GBP|CHF|CZK|PLN|RUB)\b", re.IGNORECASE),
    re.compile(r"\b(EUR|USD|GBP|CHF|CZK|PLN|RUB)\d", re.IGNORECASE),
    re.compile(r"\b(EUR|USD|GBP|CHF|CZK|PLN|RUB)\b"),
    # Russian: руб/RUB (Cyrillic)
    re.compile(r"\b(\d+[.,]\d{2})\s*(?:руб|рублей)\b"),
]

# Combined VAT + TIC on one line:
# - "VAT no. 10057000Y - TIC no. 12057000A" (dash-separated)
# - "VAT 10336127M TIC 123361270" (space-separated)
# - "VAT:10009897G TIC:12009897I" (colon after each label)
_VAT_TIC_COMBINED = re.compile(
    r"VAT\s*(?:REGISTRATION(?:\s*(?:NO\.?|NUMBER))?|REG(?:\.|(?![A-Z]))|NO\.?|NUMBER)?"
    r"\s*\.?\s*:?\s*([\w]+)"
    r"\s+[-–—]?\s*"
    r"TIC\s*(?:NO\.?|NUMBER)?\s*\.?\s*:?\s*([\w]+)",
    re.IGNORECASE,
)

# The label after "VAT": "No.", "Reg", "Number", "N.", "Registration No" ...
# "Reg" must end there: inside "Registration" it left "istration" to capture
# (a value may follow with no space: "VAT REG10370773Q").
_VAT_LABEL = (
    r"(?:REGISTRATION(?:\s*(?:NO\.?|NUMBER))?"
    r"|REG(?:\.|(?![A-Z]))(?:\s*(?:NO\.?|NUMBER))?|NO\.?|NUMBER|N\.?)"
)

# VAT registration patterns (primary identifier on purchase documents)
_VAT_PATTERNS = [
    # "VAT: 10154482 N", "ΑΦΜ 10154482 Ν": no label word, the check letter after
    # a space (the next pattern would keep the digits and drop the letter)
    re.compile(
        r"(?<![\w.])(?:VAT|ΑΦΜ)\s*:?\s*(\d{8}\s(?-i:[A-ZΑ-Ω]))(?![\w/])",
        re.IGNORECASE,
    ),
    # "VAT NO:", "VAT REG:", "VAT NUMBER", "VAT N.:" (abbreviated)
    # NB: NUMBER must precede N\.? — otherwise N\.? matches just "n" from "number"
    # and the capture group grabs "umber" (e.g. "VAT number : CY10370773Q" → "umber")
    # "VAT REG : 10420020 R": eight digits and the check letter after a space
    re.compile(
        r"VAT\s*" + _VAT_LABEL + r"\s*:?\s*(\d{8}\s(?-i:[A-Z]))(?![\w/])",
        re.IGNORECASE,
    ),
    re.compile(r"VAT\s*" + _VAT_LABEL + r"\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # With country prefix: "VAT REG: CY - 99000110 H" → capture everything after label
    re.compile(
        r"VAT\s*" + _VAT_LABEL + r"\s*:?\s*"
        r"(?:[A-Z]{2}\s*[-–—]?\s*)?"  # optional country prefix (CY -)
        r"(\d[\d\s]{4,}\w)",  # digit-start, allow internal spaces, end with alnum
        re.IGNORECASE,
    ),
    # CY: "V.A.T. No.: 10154482 N" -- eight digits, the check letter after a space
    re.compile(
        r"V\.?\s*A\.?\s*T\.?\s*N[Oo]\.?\s*:?\s*(\d{8}\s(?-i:[A-Z]))(?![\w/])",
        re.IGNORECASE,
    ),
    # CY: "V.A.T. No.:" or "V. A. T. No. :" (spaced/dotted format)
    re.compile(r"V\.?\s*A\.?\s*T\.?\s*N[Oo]\.?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    re.compile(r"REG\.?\s*(?:NO\.?|NUMBER)\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # DE: USt-IdNr. (VAT ID)
    re.compile(r"USt[\-.]?(?:Id)?(?:Nr\.?)\s*:?\s*([\w/-]{5,})", re.IGNORECASE),
    # EL: ΑΦΜ (Greek VAT/TIN — serves as VAT on purchase documents). OCR prints
    # the label with Latin or Cyrillic look-alikes ("AΦΜ", "АФМ") or as "AFM".
    re.compile(
        r"(?<!\w)(?:[\u0391A\u0410]\.?\s?[\u03a6\u0424]\.?\s?[\u039cM\u041c]|AFM)"
        r"\.?\s*:?\s*([\w-]{5,})"
    ),
    # CY/generic: "VAT 10336127M" (bare VAT + number, no qualifier)
    re.compile(r"^VAT\s+(\w{5,})", re.IGNORECASE),
    # "VAT: CY10433540H" -- a number after the colon ("VAT: Included" is not)
    re.compile(r"^VAT\s*:\s*([A-Z]{0,2}\d\w{4,})\b(?![.,]\d)", re.IGNORECASE),
    # CY bare: card terminal slips (JCC, viva.com) print VAT as a standalone line
    # with no label — exactly 8 digits followed by 1 uppercase letter.
    # e.g. "99000110H" or "10057000Y" or "10154482 N" (OCR space).
    # Anchored to full line to avoid false positives.
    re.compile(r"^(\d{8}\s*[A-Z])$"),
]

# The same bare line with a stray separator glyph after the number ("10226732M /"
# on a printed form). Only accepted when the Cypriot check letter is right, so a
# misread digit or a barcode fragment does not become a VAT number.
_BARE_CY_VAT_WITH_JUNK = re.compile(r"^(\d{8}\s*[A-Z])\s*[/|\\.,;:-]+\s*$")

# TIC under its OCR/print variants ("T.L.C. No.: 12154482 P", "FIT C NO 12154482P"),
# accepted only as eight digits and a check letter.
_TIC_VARIANT = re.compile(
    r"\b(?:T\.?\s*[LIT]\.?\s*C|FIT\s*C)\.?\s*(?:N[Oo]\.?)?\s*:?\s*"
    r"(\d{8}\s?(?-i:[A-Z]))(?![\w/])",
    re.IGNORECASE,
)

# A payabl. slip prints the company number and the TIC with no label:
# "HE123456 12123456P" (the TIC of a company is 12 + its number + a letter).
_HE_TIC_LINE = re.compile(r"^HE\s?(\d{6})\s+(12\1[A-Z])$")

# Tax ID patterns (income tax / general tax identification)
# US employer identification number (EIN): "EIN: 12-3456789", "Fed ID 12-3456789",
# "Federal Tax ID 123456789". Kept as the vendor's tax id (evidence), never as a
# VAT number; stored as printed with the dash ("12-3456789").
_EIN_PATTERNS = [
    re.compile(
        r"\b(?:EIN|FEIN)\b\s*(?:No\.?|Number|#)?\s*[:#]?\s*(\d{2}-?\d{7})\b", re.I
    ),
    re.compile(
        r"\bFed(?:eral)?\.?\s*(?:Tax\s*)?(?:ID|I\.D\.)\s*(?:No\.?|Number|#)?\s*[:#]?"
        r"\s*(\d{2}-?\d{7})\b",
        re.I,
    ),
    re.compile(
        r"\bEmployer\s+(?:ID|Identification)\s*(?:No\.?|Number|#)?\s*[:#]?"
        r"\s*(\d{2}-?\d{7})\b",
        re.I,
    ),
]

_TAX_ID_PATTERNS = [
    # "Tax ID HE 452255": a registry prefix of one to three capitals, a space
    # and the digits (Cypriot company number). Kept as printed, one space.
    re.compile(
        r"Tax\s*ID\.?\s*(?:No\.?|Number)?\s*:?\s*((?-i:[A-Z]{1,3})\s?\d{5,9})\b",
        re.IGNORECASE,
    ),
    # CY: TIC (Tax Identification Code)
    re.compile(r"(?<!\w)TIC\s*(?:NO\.?|NUMBER)?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    re.compile(r"(?<!\w)T\.?I\.?C\.?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # CY: "T.T.C. No.:" variant (same as TIC)
    re.compile(r"T\.?\s*T\.?\s*C\.?\s*N[Oo]\.?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # Generic TIN (Tax Identification Number)
    re.compile(r"(?<!\w)(?:GS)?T\.?I\.?N\.?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # Generic "Tax ID" spelled out (e.g. Cyprus restaurant slips: "Tax ID 10379360B")
    re.compile(r"Tax\s*ID\.?\s*(?:No\.?|Number)?\s*:?\s*([\w-]{5,})", re.IGNORECASE),
    # DE: Steuernummer (tax number, distinct from USt-IdNr VAT)
    re.compile(r"Steuernummer\s*:?\s*([\w/-]{5,})", re.IGNORECASE),
    # RU: ИНН (taxpayer identification number)
    re.compile(r"ИНН\s*:?\s*(\d{10,12})"),
]


# The ΑΦΜ label (Greek, Latin or Cyrillic look-alikes, or "AFM") at the start of a
# matched span, and the Cypriot TIC shape: 12 + six digits + a check letter (the
# twin of a 10xxxxxxL VAT). A Greek ΑΦΜ is nine digits and is the VAT; a number of
# the TIC shape under that label is the Cypriot tax identification code.
_AFM_SPAN = re.compile(
    r"^(?:[\u0391A\u0410]\.?\s?[\u03a6\u0424]\.?\s?[\u039cM\u041c]|AFM)",
    re.IGNORECASE,
)
_CY_TIC_SHAPE = re.compile(r"12\d{6}[A-Z]")


def _plausible_vat(value: str) -> bool:
    """Whether a captured VAT value can be a registration number.

    Five or more digits, letters (any script: Greek AFM ends in Α) and digits only
    (hyphens between groups allowed), 6-16 characters. Rejects a slash-separated fragment ("0M/1342M/1342" taken from
    a form footer) and a word captured after a label.
    """
    v = value.strip()
    return bool(re.fullmatch(r"[^\W_]+(?:-[^\W_]+)*", v)) and (
        6 <= len(v) <= 16 and sum(c.isdigit() for c in v) >= 5
    )


def _clean_vat_value(raw: str) -> str:
    """Normalize extracted VAT value — collapse internal spaces.

    Preserves country prefixes that are part of the number (CY99000110H)
    but strips separated ones (from "CY - 99000110 H" → "99000110H").
    """
    v = raw.strip()
    # Strip separated country prefix: "CY - 99000110 H" or "CY 99000110H"
    # Only strip when there's a space/dash between country code and number
    v = re.sub(r"^[A-Z]{2}[\s-]+", "", v)
    # Collapse internal spaces: "99000110 H" → "99000110H"
    v = re.sub(r"\s+", "", v)
    return v


# Legal entity suffixes — for detecting legal names in header
_LEGAL_NAME_SUFFIXES = {
    "ltd",
    "limited",
    "llc",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "gmbh",
    "ag",
    "sa",
    "s.a.",
    "sarl",
    "s.a.r.l",
    "srl",
    "s.r.l.",
    "bv",
    "b.v.",
    "nv",
    "n.v.",
    "plc",
    "oy",
    "oyj",
    "ab",
    "a/s",
    "as",
    "aps",
    "co",
    "company",
    # Greek
    "εε",
    "ε.ε.",
    "επε",
    "ε.π.ε.",
    "αε",
    "α.ε.",
    "ike",
    "ικε",
}
_LEGAL_NAME_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(s) for s in sorted(_LEGAL_NAME_SUFFIXES, key=len, reverse=True)
    )
    + r")\.?\s*$",
    re.IGNORECASE,
)

# Phone pattern (EN: Tel., DE: Tel., EL: ΤΗΛ, RU: Тел.)
_PHONE_PATTERN = re.compile(
    r"(?:TEL|ΤΗΛ|Тел)\.?\s*:?\s*([\d\s\-+()]{7,})", re.IGNORECASE
)

# A Cypriot phone printed alone on its line in the header ("Limassol\n96746414"):
# eight digits starting 2 (landline) or 9 (mobile), optional +357.
_BARE_CY_PHONE = re.compile(r"(?:\+?357[ -]?)?([29]\d{7})")
_BARE_PHONE_MAX_LINE = 10  # an 8-digit line further down is a barcode or PLU
# A line label that makes a following number an id, not a phone: a terminal,
# registration, receipt or table label, or any line ending in a colon.
_ID_LABEL_LINE = re.compile(
    r"\b(?:(?:no|id|tid|mid|terminal|merchant|shift|ref|vat|reg|tic|tin|tax|"
    r"receipt|invoice|order|table|bill|check|ticket|date|time|"
    r"αφμ|τιμολόγιο|απόδειξη|παραγγελία|τραπέζι|ημερομηνία|ώρα)\b"
    r"|φ\.?\s*π\.?\s*α\.?)"
    r"[\s.:#/-]*(?:id|no|number|nr|reg)?\.?:?\s*$"
    r"|:\s*$",
    re.IGNORECASE,
)
_EMAIL_LINE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

# Total-section markers (case-insensitive, multilingual)
_TOTAL_MARKERS = [
    # EN
    "total before disc",
    "subtotal",
    "sub total",
    "sub-total",
    "total",
    "amount due",
    "balance due",
    "grand total",
    "net total",
    "total payable",
    # DE
    "gesamt",
    "summe",
    "zwischensumme",
    "endbetrag",
    "zu zahlen",
    "gesamtbetrag",
    # EL
    "συνολο",  # SYNOLO
    "μερικο συνολο",  # MERIKO SYNOLO (subtotal)
    "γενικο συνολο",  # GENIKO SYNOLO
    # RU
    "итого",
    "всего",
    "к оплате",
    "всего к оплате",
    "промежуточный итог",
    # Section breaks that terminate item listing (EN + DE + EL + RU)
    "bank details",
    "payment details",
    "bankverbindung",
    "bankdaten",
    "τραπεζικα στοιχεια",
    "банковские реквизиты",
    "on behalf of",
    "im namen von",
    "εκ μερους",  # EK MEROUS
    "εκ μρους",  # OCR variant (μρους vs μέρους)
    "от имени",
]

# Discount markers
_DISCOUNT_MARKERS = [
    "discount",
    "member disc",
    "loyalty disc",
    "coupon",
    # DE
    "rabatt",
    "nachlass",
    # EL
    "εκπτωση",
    # RU
    "скидка",
]

# Item-level subtotal pattern: "Subtotal 3.00 eur" or "Subtotal 3.00"
# Distinct from section-level totals — used per item in some receipt formats.
_ITEM_SUBTOTAL_PATTERN = re.compile(
    r"^(?:subtotal|sub\s*total)\s+([\d,.]+)\s*(?:eur|usd|gbp|czk|rub|€|\$|£)?$",
    re.IGNORECASE,
)

# Tax markers
_TAX_MARKERS = [
    re.compile(
        r"(?:TOTAL\s+)?VAT(?:\s+AMOUNT)?(?:\s+\(?\d+(?:\.\d+)?%?\)?)?", re.IGNORECASE
    ),
    re.compile(r"TAX(?:\s+AMOUNT)?", re.IGNORECASE),
    # DE: MwSt (Mehrwertsteuer)
    re.compile(r"MwSt\.?(?:\s+\d+(?:[.,]\d+)?%?)?", re.IGNORECASE),
    re.compile(r"Mehrwertsteuer", re.IGNORECASE),
    # EL: ΦΠΑ
    re.compile(r"ΦΠΑ(?:\s+\d+(?:[.,]\d+)?%?)?"),
    # RU: НДС
    re.compile(r"НДС(?:\s+\d+(?:[.,]\d+)?%?)?"),
]

# Tax summary patterns: T1=19%, Taxable 1 VAT @ 19.00%
_TAX_SUMMARY_PATTERNS = [
    re.compile(
        r"(?:Taxable\s+)?(\d+)\s+(?:VAT\s+)?@\s*(\d+(?:\.\d+)?)\s*%", re.IGNORECASE
    ),
    re.compile(r"T(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
    re.compile(r"T(\d+)\s+.*?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
    # DE: "A 19,0%" or "B  7,0%" — letter codes
    re.compile(r"^([A-E])\s+(\d+(?:[.,]\d+)?)\s*%", re.IGNORECASE | re.MULTILINE),
    # DE: "MwSt. A 19,0%"
    re.compile(r"MwSt\.?\s+([A-E])\s+(\d+(?:[.,]\d+)?)\s*%", re.IGNORECASE),
    # RU: "А 20,0%" or "Б 10,0%" — Cyrillic letter codes
    re.compile(r"^([АБВ])\s+(\d+(?:[.,]\d+)?)\s*%", re.MULTILINE),
]

# Tax code on line items (trailing T1, T2, TZ, A, B, etc., or raw 0/5/19)
_TAX_CODE_TRAILING = re.compile(r"\s+(T[0-9Z]|[A-EА-В]|\d{1,2})\s*$")

# Markdown table patterns (OCR sometimes renders tables as markdown)
_MD_TABLE_HEADER = re.compile(
    r"^\|?\s*(?:qty|quantity)\s*\|\s*(?:description|item|name)\s*\|"
    r"\s*(?:price|unit.?price)\s*\|.*\|\s*(?:total|amount)\s*\|?\s*$",
    re.IGNORECASE,
)
_MD_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-+:?\s*\|")
_MD_TABLE_ROW = re.compile(r"^\|(.+)\|\s*$")

# Columnar table header (no pipe delimiters): "Qty Description Price Disc. Total"
_COLUMNAR_HEADER = re.compile(
    r"^\s*(?:qty|quantity)\s+(?:description|item|name)\s+(?:price|unit.?price)"
    r"\s+.*(?:total|amount)\s*$",
    re.IGNORECASE,
)
# Columnar row: leading qty + name + trailing price columns
# Matches: "1 Blue Green Wave 4.09 0.00 4.09" or "0.83 Lotoi 5.99 0.00 4.97"
_COLUMNAR_ROW = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s+(.+?)\s+(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s*$"
)
# 4-column variant (no discount column): "Qty Description Price Total"
# Matches: "1 Double Espresso 2.80 2.80" or "2 Latte 3.50 7.00"
_COLUMNAR_ROW_4 = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s+(.+?)\s+(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s*$"
)
# Guard: reject 4-col matches where "name" contains % (tax/VAT summary lines)
_TAX_LINE_GUARD = re.compile(r"\d+[.,]?\d*\s*%")


def _match_columnar(text: str) -> tuple[re.Match[str] | None, bool]:
    """Try 5-col columnar match first, then 4-col fallback.

    Returns (match, is_4col). 4-col rejects tax summary lines containing %.
    """
    m5 = _COLUMNAR_ROW.match(text)
    if m5:
        return m5, False
    m4 = _COLUMNAR_ROW_4.match(text)
    if m4 and not _TAX_LINE_GUARD.search(m4.group(2)):
        return m4, True
    return None, False


# Item-first columnar header: "Item Qty Price Disc Sub Total"
# Two-line format: name on line N, barcode+qty+prices on line N+1
_ITEM_FIRST_COLUMNAR_HEADER = re.compile(
    r"^\s*(?:item|description|name)\s+(?:qty|quantity)\s+(?:price|unit.?price)"
    r"\s+.*(?:total|amount|sub\s*total)\s*$",
    re.IGNORECASE,
)
# Two-line data row: barcode qty price disc subtotal (all numbers)
# Matches: "3886 1 9.45 0.00 9.45" or "90747 1 39.00 0.00 39.00"
_ITEM_FIRST_DATA_ROW = re.compile(
    r"^\s*(\d+)\s+(\d+(?:[.,]\d+)?)\s+(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s*$"
)

# Simple 3-column: "Name Qty Amount" (name-first, like MIRADAR UNION receipts)
_NAME_QTY_AMOUNT_HEADER = re.compile(
    r"^\s*(?:name|description|item)\s+(?:qty|quantity)\s+(?:amount|total|sum)\s*$",
    re.IGNORECASE,
)
# NQA row patterns: extract trailing price, optional qty in name part
# Matches any line ending with a price (dd.dd): "Salmon cold smoked 0.339 27.12"
_NQA_ROW = re.compile(r"^(.+?)\s+(\d+[.,]\d{2})\s*$")
# Trailing bare number before price in name part (weighed or integer qty):
# "Salmon cold smoked 0.339" → name="Salmon cold smoked", qty=0.339
_NQA_TRAILING_QTY = re.compile(r"^(.+?)\s+(\d+(?:[.,]\d+)?)\s*$")
# Unit+qty pattern: "Mustard 1pcs 2" → name="Mustard", qty=2
# Handles "Npcs N", "Npc N", "Nшт N" variants
_NQA_UNIT_QTY = re.compile(
    r"^(.+?)\s+\d+\s*(?:pcs|pc|шт)\s+(\d+(?:[.,]\d+)?)\s*$",
    re.IGNORECASE,
)

# Line item patterns
# Standard: NAME  PRICE [TAX_CODE]
# Tax codes: T1, T2, TZ, A-E, or raw numbers (0, 5, 19, 05)
_PRICE_PATTERN = re.compile(r"(\d+[.,]\d{2})\s*(T[0-9Z]|[A-EА-В]|\d{1,2})?\s*$")

# Weighed item: Qty 1.341 @ 2.99 each ("Qty:1,000 @ 3,70 each" on Greek tills)
_WEIGHED_PATTERN = re.compile(
    r"Qty\s*:?\s*(\d+[.,]\d+)\s*[@#]\s*(\d+[.,]\d+)\s*each", re.IGNORECASE
)

# Broader weighed pattern: "1.535 kg @ 2.99" or "1.535kg @ 2.99" (no "Qty" prefix)
_WEIGHED_NO_QTY_PATTERN = re.compile(
    r"^(\d+[.,]\d+)\s*(?:kg|g)\s*[@#x×]\s*(\d+[.,]\d+)", re.IGNORECASE
)

# Multi-quantity: Qty 3.000 @ 1.99 each 5.97 T1
_MULTI_QTY_PATTERN = re.compile(
    r"Qty\s+(\d+[.,]\d+)\s*[@#]\s*(\d+[.,]\d+)\s*each\s+(\d+[.,]\d+)\s*(T[0-9Z]|[A-EА-В])?\s*$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Invoice-specific patterns
# ---------------------------------------------------------------------------

# Invoice number
_INVOICE_NUMBER_PATTERNS = [
    re.compile(r"INVOICE\s*(?:NO\.?|NUMBER|#)\s*:?\s*([\w/-]+)", re.IGNORECASE),
    re.compile(r"INV\.?\s*(?:NO\.?|#)\s*:?\s*([\w/-]+)", re.IGNORECASE),
    re.compile(r"INVOICE\s*:\s*([\w/-]{4,})", re.IGNORECASE),
]

# Due date
_DUE_DATE_PATTERNS = [
    re.compile(
        r"DUE\s*(?:DATE|BY|ON)?\s*:?\s*(\d{1,2}[/.]\d{1,2}[/.]\d{4})", re.IGNORECASE
    ),
    re.compile(r"PAYMENT\s*DUE\s*:?\s*(\d{1,2}[/.]\d{1,2}[/.]\d{4})", re.IGNORECASE),
    re.compile(r"PAY\s*BY\s*:?\s*(\d{1,2}[/.]\d{1,2}[/.]\d{4})", re.IGNORECASE),
    re.compile(r"DUE\s*(?:DATE)?\s*:?\s*(\d{4}-\d{2}-\d{2})", re.IGNORECASE),
]

# Payment terms
_PAYMENT_TERMS_PATTERNS = [
    re.compile(r"PAYMENT\s*TERMS?\s*:?\s*(.{4,40}?)(?:\n|$)", re.IGNORECASE),
    re.compile(
        r"TERMS?\s*:?\s*(NET\s*\d+|DUE\s*ON\s*RECEIPT|IMMEDIATE|COD)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(NET\s*\d+|NET-\d+)\b", re.IGNORECASE),
    re.compile(
        r"\b(DUE\s*ON\s*RECEIPT|IMMEDIATE\s*PAYMENT|CASH\s*ON\s*DELIVERY)\b",
        re.IGNORECASE,
    ),
]

# PO / Purchase Order number
_PO_NUMBER_PATTERNS = [
    re.compile(r"P\.?O\.?\s*(?:NO\.?|NUMBER|#)\s*:?\s*([\w/-]+)", re.IGNORECASE),
    re.compile(r"PURCHASE\s*ORDER\s*(?:NO\.?|#)?\s*:?\s*([\w/-]+)", re.IGNORECASE),
]

# Customer / Bill-To block label
_CUSTOMER_LABEL_PATTERN = re.compile(
    r"^(BILL\s*TO|SHIP\s*TO|CLIENT|CUSTOMER|SOLD\s*TO)\s*:?", re.IGNORECASE
)

# Barcode-prefix line: "Barcode: 5290036000111" (no price, precedes product)
_BARCODE_PREFIX_PATTERN = re.compile(r"^Barcode\s*:\s*(\d{7,14})\s*$", re.IGNORECASE)

# Standalone EAN barcode: exactly 8 or 13 digits on their own line
_STANDALONE_BARCODE_PATTERN = re.compile(r"^\s*(\d{8}|\d{13})\s*$")

# Quantity detail under an item: "2 x 3,85" (count times unit price). The
# OCR may read the Latin x as Greek chi.
_COUNT_X_PRICE_PATTERN = re.compile(
    r"^(\d{1,3})\s*[x×Χχ]\s*(\d+[.,]\d{2})\s*['’`.,]?\s*$"
)

# A price-only line ("24,55 B"): in two-line layouts the item name is the line
# above it.
_BARE_PRICE_LINE_PATTERN = re.compile(r"^\s*\d+[.,]\d{2}\s*(?:T[0-9Z]|[A-EА-В])?\s*$")
_HEADER_LINE_PATTERN = re.compile(r"\b(?:vat|tic|afm|αφμ|τηλ|tel)\b", re.IGNORECASE)

# Greek "ΣΥΝΟΛΟ" (total) as OCR prints it: Latin look-alikes mixed in, and
# Λ read as Α, Δ or Latin D, Σ read as Ε ("ΣΥΝΟΛO", "ΣYNOAO", "ΣYNDAO",
# "ΕΥΝΟΔΑ"). Matched on the
# line start after mapping Latin look-alikes to Greek and dropping accents.
_LATIN_TO_GREEK = str.maketrans("abehikmnoptxyz", "αβεηικμνορτχυζ")
_GREEK_TOTAL_OCR_PATTERN = re.compile(r"^[σε]υν[οd][λδαd][οα](?![^\W\d_])")

# Weight line whose leading zero OCR read as a letter: "Q.666 kg x 5,95".
_OCR_ZERO_WEIGHT_PATTERN = re.compile(r"^[QOoОΟ](?=[.,]\d+\s*k?g\b)", re.IGNORECASE)

# Per-item discount line printed under the item it reduces, e.g. LIDL's
# "Extremo -0,70": a short label with no digits, then a minus sign directly
# before the amount. The space-free "-0,70" keeps "Name - 2,50" item lines out.
_ITEM_DISCOUNT_LINE_PATTERN = re.compile(
    r"^(?P<label>[^\d\-]{2,30}?)\s*-(?P<amount>\d+[.,]\d{2})\s*[A-Z]?\s*$"
)

# Parenthetical product annotation at the end of an item name.
# Matches suffixes like "(takeaway)", "(250g, Ethiopia)", "(Cold pressed juice)".
# Minimum 2 chars inside parens; maximum 40 to avoid matching legal suffixes or
# long embedded clauses.
_PRODUCT_NOTE_PATTERN = re.compile(r"\s+(\([^)]{2,40}\))\s*$")


def _is_valid_ean(digits: str) -> bool:
    """Validate EAN-8 or EAN-13 check digit (GS1 mod-10 algorithm).

    Iterates from right to left: the check digit (rightmost) gets weight 1,
    then weights alternate 3, 1, 3, 1 ... going left.  The total must be
    divisible by 10.  This is the standard GS1 algorithm that works
    consistently for both EAN-8 and EAN-13.
    """
    if len(digits) not in (8, 13):
        return False
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        weight = 1 if i % 2 == 0 else 3
        total += int(ch) * weight
    return total % 10 == 0


# ---------------------------------------------------------------------------
# Invoice item name cleaning patterns
# ---------------------------------------------------------------------------

# Leading line number + product code: "1 20026 " or "12 6048234 "
_INVOICE_ITEM_LEADING_CODE = re.compile(r"^\d{1,3}\s+\d{4,13}\s+")

# Trailing metadata block: qty + unit_price + remaining text (preservation
# method, vat rate, currency) -- the whole tail starting at qty decimal
_INVOICE_ITEM_TRAILING_META = re.compile(r"\s+\d+[.,]\d{2,3}\s+\d+[.,]\d{2}\s+.*$")

# Species/product code suffix: " - SAL", " - SOC", " - OCC", " - NIP"
_INVOICE_ITEM_SPECIES_SUFFIX = re.compile(r"\s*-\s*[A-Z]{2,4}\s*$")

# Trailing qty + EUR currency marker: " 5.00 EUR"
_INVOICE_ITEM_TRAILING_EUR = re.compile(r"\s+[\d.,]+\s+EUR\s*$", re.IGNORECASE)


def _clean_invoice_item_name(name: str) -> str:
    """Strip embedded invoice table metadata from item names.

    Handles OCR-wrapped invoice table rows where columns bleed into
    the item name field (line numbers, product codes, qty, unit price,
    currency, species codes).

    Example input:
        "1 20026 Salmon Steak (Salino Salar) - SAL 0.364 23.80 SomeText 5.00 EUR"
    Example output:
        "Salmon Steak (Salino Salar)"
    """
    if not name:
        return name

    # Strip leading line number + product code: "1 20026 "
    name = _INVOICE_ITEM_LEADING_CODE.sub("", name)

    # Strip trailing qty + unit_price + description + vat + EUR
    # Match: " 0.364 23.80 SomeText 5.00 EUR"
    name = _INVOICE_ITEM_TRAILING_EUR.sub("", name)

    # Strip trailing quantity + price pair: " 0.526 19.04 ..."
    # Only when followed by non-digit content (preservation method text)
    name = _INVOICE_ITEM_TRAILING_META.sub("", name)

    # Strip species code suffix: "- SAL", "- SOC", "- OCC", "- NIP"
    name = _INVOICE_ITEM_SPECIES_SUFFIX.sub("", name)

    return name.strip()


def _is_integer_qty(value: float) -> bool:
    """Check if a Qty value is effectively an integer (e.g. 3.000, 2.0).

    Used to distinguish multi-quantity (Qty 3.000 @ 1.99 each = buy 3)
    from weighed items (Qty 1.341 @ 2.99 each = 1.341 kg).
    """
    return abs(value - round(value)) < 0.01


def _parse_decimal(s: str) -> float | None:
    """Parse a decimal string, handling European comma format."""
    if not s:
        return None
    s = s.strip()
    # European format: comma as decimal separator (when no period present)
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Grouped amounts: "1 500,00", "1.330,00", "1,234.56"
# ---------------------------------------------------------------------------
#
# Every amount regex in this module reads digits with one decimal separator.
# Receipts print thousands too, so the text is normalised once, before parsing:
# a grouped amount becomes plain digits ("1 500,00" -> "1500,00").
#  - dot groups with a decimal comma and comma groups with a decimal point are
#    unambiguous ("1.330,00", "1,234.56");
#  - space groups ("1 500,00") are read only on Cyrillic or RUB/KZT/UAH text
#    (EN receipts print "Qty 2 350.00"), and only one group deep, so a phone
#    number like "8 800 555,35" is not an amount.
# A space group can also be a quantity followed by a price ("Молоко 3 250,00":
# 3 pcs, 250.00). Such rows are returned as an alternative text; the receipt
# parser keeps the reading whose items add up to the total.
_SPACE_GROUP_AMOUNT = re.compile(
    r"(?<![\d.,])(-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+)([.,]\d{2})(?!\d)"
)
_DOT_GROUP_AMOUNT = re.compile(r"(?<![\d.,])(-?\d{1,3}(?:\.\d{3})+),(\d{2})(?!\d)")
_COMMA_GROUP_AMOUNT = re.compile(r"(?<![\d.,])(-?\d{1,3}(?:,\d{3})+)\.(\d{2})(?!\d)")
_SPACE_GROUP_SCRIPT = re.compile(r"[А-Яа-яЁё]|\b(?:RUB|KZT|UAH|BYN)\b|[₽₸₴]")


def _group_amounts(raw_text: str) -> tuple[str, dict[int, str]]:
    """Plain-digit text for grouped amounts, and the rows that may be "qty price".

    Returns ``(text, as_printed)``: ``as_printed`` maps the index of a row
    whose space group may be a quantity and a price ("Молоко 3 250,00",
    "1 550,00" under a name) to that row with only its dot/comma groups
    joined, the quantity reading.
    """
    spaced = bool(_SPACE_GROUP_SCRIPT.search(raw_text))
    out: list[str] = []
    as_printed: dict[int, str] = {}
    for idx, line in enumerate(raw_text.split("\n")):
        a = _DOT_GROUP_AMOUNT.sub(
            lambda m: m.group(1).replace(".", "") + "," + m.group(2), line
        )
        a = _COMMA_GROUP_AMOUNT.sub(
            lambda m: m.group(1).replace(",", "") + "." + m.group(2), a
        )
        if spaced:
            pre = a
            first_lens: list[int] = []

            def _join(m: re.Match[str]) -> str:
                head = re.split(r"[ \u00a0\u202f]", m.group(1))
                if len(head) != 2:  # two groups or more: a phone number, an id
                    return m.group(0)
                first_lens.append(len(head[0].lstrip("-")))
                return head[0] + head[1] + m.group(2)

            a = _SPACE_GROUP_AMOUNT.sub(_join, a)
            if (
                first_lens
                and first_lens[0] <= 2
                and not _is_total_marker(line)
                and not _is_non_item_line(line)
            ):
                as_printed[idx] = pre
        out.append(a)
    return "\n".join(out), as_printed


def _resolve_grouped_receipt(
    grouped: str,
    as_printed: dict[int, str],
    parse: Callable[[str], ParseResult],
) -> ParseResult:
    """Parse the grouped reading; switch rows to "qty price" when that fits the total.

    A reading that makes the items add up to the printed total wins; with no
    total, or no better fit, the grouped reading stays.
    """
    best = parse(grouped)
    if not as_printed:
        return best
    best_cost = _reading_cost(best.data)
    rows = sorted(as_printed)
    if len(rows) > 6:
        subsets = [rows]  # too many to try one by one: all rows or none
    else:
        subsets = [
            [r for bit, r in enumerate(rows) if mask >> bit & 1]
            for mask in range(1, 1 << len(rows))
        ]
    lines = grouped.split("\n")
    for subset in subsets:
        if best_cost[0] <= 0.005 and best_cost[1] == 0:
            break
        variant = list(lines)
        for r in subset:
            variant[r] = as_printed[r]
        result = parse("\n".join(variant))
        cost = _reading_cost(result.data)
        if cost[0] < best_cost[0] - 0.005 or (
            abs(cost[0] - best_cost[0]) <= 0.005 and cost[1] < best_cost[1]
        ):
            best, best_cost = result, cost
    return best


def _is_noise_line(line: str) -> bool:
    """Check if a line is header noise (not a vendor name candidate)."""
    low = line.strip().lower()
    if not low or len(low) < 3:
        return True
    for noise in _HEADER_NOISE:
        if noise in low:
            return True
    # Generic document titles ("Кассовый чек", "RECEIPT") are headings, not
    # vendor candidates
    if _is_generic_doc_title(low):
        return True
    # Decoration/separator rows (asterisk runs, ruled lines)
    if _is_decoration_line(low):
        return True
    # Lines that are just numbers or codes
    if re.match(r"^[\d\s\-/.]+$", low):
        return True
    # Lines starting with ALL-CAPS keyword prefix (AID:, APP:, BARCODE:, TERMINAL:, etc.)
    if re.match(r"^[A-Z]{2,}:", line.strip()):
        return True
    # Page separators from multi-page OCR text
    if re.match(r"^---\s*page\s+\d+\s*---$", low):
        return True
    return False


# Patterns that should not be captured as vendor address
_ADDRESS_POLLUTION = {
    "customer receipt",
    "customer copy",
    "merchant copy",
    "dine in",
    "dine-in",
    "take away",
    "takeaway",
    "take-away",
    "eat in",
    "table no",
    "table:",
    "server:",
    "cashier:",
    "operator:",
    "pos:",
    "till:",
    "receipt",
    # DE
    "kundenbeleg",
    "händlerbeleg",
    "vor ort",
    "zum mitnehmen",
    "kassierer:",
    "tisch:",
    # EL
    "αντιγραφο πελατη",
    "ταμειο:",
    "τραπεζι:",
    # RU
    "копия клиента",
    "кассир:",
    "стол:",
}


def _is_address_pollution(line: str) -> bool:
    """Check if a line should NOT be captured as vendor address."""
    low = line.strip().lower()
    # Exact or substring matches for non-address content
    for term in _ADDRESS_POLLUTION:
        if term in low:
            return True
    # A receipt / transaction id ("ID 0001100761909", "No: 12345678"): a short
    # label and one long digit run.
    if _ID_LINE.fullmatch(low):
        return True
    # Registration lines (VAT, TIC) that weren't caught by regex
    if re.search(r"\bvat\b", low, re.IGNORECASE):
        return True
    if re.search(r"\btic\b", low, re.IGNORECASE):
        return True
    if re.search(r"\breg\b", low, re.IGNORECASE):
        return True
    return False


# Street/locality words that mark a line as a plausible address even
# without a house number (multi-language, matching the supported corpora).
_ADDRESS_KEYWORDS = re.compile(
    r"\b(street|str|st|ave|avenue|road|rd|lane|blvd|boulevard|drive|dr"
    r"|platz|weg|allee"
    r"|οδος|οδός|λεωφ|λεωφορος|λεωφόρος"
    r"|ул|улица|просп|проспект|пер|переулок"
    r"|sok|sokak|cad|caddesi|mah|mahallesi)\b\.?",
    re.IGNORECASE,
)


_ID_LINE = re.compile(
    r"(?:id|no|nr|#|№|receipt|rcpt|slip|invoice|inv|ticket|trans(?:action)?|txn"
    r"|ref|rrn|doc|чек|док|αρ)\.?\s*[#:№.]?\s*\d{8,}"
)

# Words that make text before a phone label a service line, not a town.
_NOT_LOCALITY = re.compile(
    r"\b(customer|service|care|info|support|call|fax|mob|mobile|order|orders"
    r"|delivery|hotline|reservations?|whatsapp|email|e-mail|office|head|shop"
    r"|store|branch|total|thank|thanks|hotel|market|bar|restaurant|cafe|kiosk"
    r"|горячая|линия|бухгалтерия|офис|магазин|γραφεία|γραφειο|κατάστημα)\b",
    re.IGNORECASE,
)


_DATE_LABEL = re.compile(r"(?:date|дата|ημερομηνία|ημερομηνια)\b", re.IGNORECASE)

# "Profiti Elia 8z, 4046,": an address line that the next line continues.
_ADDRESS_ENDS_OPEN = re.compile(r"(?:,|\b\d{4,5})\s*,?\s*$")


def _locality_before_phone(prefix: str) -> str | None:
    """A town printed before a phone label on one line, or None.

    One to three words, starting with a letter, with no digits and no
    service words ("Customer care Tel." is not a place).
    """
    if prefix and not prefix[-1].isspace() and prefix[-1] not in ",.;:-|":
        return None  # the label is inside a word ("Hotel 2522...")
    text = prefix.strip(" ,.;:-|")
    if not text or any(ch.isdigit() for ch in text):
        return None
    if not text[0].isalpha() or len(text.split()) > 3:
        return None
    if _NOT_LOCALITY.search(text) or _is_address_pollution(text):
        return None
    return text


def _looks_like_address(line: str) -> bool:
    """Check that a header line plausibly IS an address before capturing it.

    The pollution denylist cannot enumerate every slogan or brand tagline
    ("Rolls'n' Bowls", "HUNGRY"), so require a positive signal instead: a
    digit (house/street number, postcode), a comma-separated locality, or a
    street keyword. A missing address is better than slogan junk.
    """
    stripped = line.strip()
    if any(ch.isdigit() for ch in stripped):
        return True
    if "," in stripped:
        return True
    if "straße" in stripped.lower() or "strasse" in stripped.lower():
        return True
    return bool(_ADDRESS_KEYWORDS.search(stripped))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _preprocess_single_line(raw_text: str) -> str:
    """Re-insert line breaks if OCR text is a single long line.

    Some YAML caches or OCR backends produce a single continuous string.
    This attempts to re-insert newlines at item/section boundaries.
    """
    lines = raw_text.strip().split("\n")
    if len(lines) > 3 or len(raw_text) < 200:
        return raw_text  # Already multi-line or short

    text = raw_text

    # --- Header splits ---
    text = re.sub(r"\s+(TEL\.?\s*:?\s*\d)", r"\n\1", text)
    text = re.sub(r"\s+(T\.?I\.?N\.?\s)", r"\n\1", text)
    text = re.sub(r"\s+(VAT\s+NO)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(AID:\s)", r"\n\1", text)
    text = re.sub(r"\s+(AMOUNT\s)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(AUTH\s+NO)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Versions:)", r"\n\1", text)
    text = re.sub(r"\s+(CARDHOLDER)", r"\n\1", text, flags=re.IGNORECASE)
    # Split "Item Price" header from first item
    text = re.sub(r"\s+(Item\s+Price)\s+", r"\n\1\n", text, flags=re.IGNORECASE)

    # --- Item splits ---
    # Split after price + tax code (T1/T2/TZ) before next item
    text = re.sub(r"(\d+[.,]\d{2}\s+T[0-9Z])\s+(?!Qty\b)", r"\1\n", text)
    # Split before Qty lines
    text = re.sub(r"\s+(Qty\s+)", r"\n\1", text)
    # Split after "Qty ... each [price tax]" when followed by non-digit (next item)
    text = re.sub(r"(each(?:\s+\d+[.,]\d{2}\s+T[0-9Z])?)\s+(?=[A-Z])", r"\1\n", text)

    # --- Footer splits ---
    text = re.sub(r"\s+(\(\s*\d+\s+Items?\))", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Total Before)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(LESS DISCOUNT)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(TOTAL\s)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(VISA\s+Card)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Change\s)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Taxable\s)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Total VAT)", r"\n\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(Salesperson:)", r"\n\1", text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------------------
# Post-OCR text-based document classification
# ---------------------------------------------------------------------------

# Classification signal patterns
_INVOICE_SIGNALS = [
    re.compile(r"invoice\s*(?:no\.?|number|#)", re.IGNORECASE),
    re.compile(r"bill\s*to\b", re.IGNORECASE),
    re.compile(r"due\s*date\b", re.IGNORECASE),
    re.compile(r"payment\s*terms?\b", re.IGNORECASE),
    re.compile(r"purchase\s*order\b", re.IGNORECASE),
    re.compile(r"rechnung(?:snummer)?\b", re.IGNORECASE),  # DE
    re.compile(r"τιμολ[οό]γιο\b", re.IGNORECASE),  # EL
    re.compile(r"счет[- ]?фактура\b", re.IGNORECASE),  # RU
]

_STATEMENT_SIGNALS = [
    re.compile(r"account\s*(?:no\.?|number|activity|statement)", re.IGNORECASE),
    re.compile(r"\bIBAN\b"),
    re.compile(r"\bBIC\b"),
    re.compile(r"period\s*:?\s*\d", re.IGNORECASE),
    re.compile(r"\bdebit\b.*\bcredit\b", re.IGNORECASE),
    re.compile(r"kontoauszug\b", re.IGNORECASE),  # DE
    re.compile(r"выписка\b", re.IGNORECASE),  # RU
]

_PAYMENT_CONFIRMATION_SIGNALS = [
    re.compile(r"transaction\s*confirmation\b", re.IGNORECASE),
    re.compile(r"payment\s*confirmation\b", re.IGNORECASE),
    re.compile(r"confirmation\s*of\s*(?:transaction|payment)\b", re.IGNORECASE),
    re.compile(r"beneficiary\b", re.IGNORECASE),
    re.compile(r"debit\s*account\b", re.IGNORECASE),
    re.compile(r"transaction\s*reference\b", re.IGNORECASE),
    # Multilingual bank transfer document titles
    re.compile(r"αιτηση\s*μεταφορας\b", re.IGNORECASE),  # EL: request for transfer
    re.compile(r"εντολη\s*πληρωμης\b", re.IGNORECASE),  # EL: payment order
    re.compile(r"δικαιουχος\b", re.IGNORECASE),  # EL: beneficiary
    re.compile(r"платежное\s*поручение\b", re.IGNORECASE),  # RU: payment order
    re.compile(r"zahlungsauftrag\b", re.IGNORECASE),  # DE: payment order
    re.compile(r"payment\s*order\b", re.IGNORECASE),
    re.compile(r"wire\s*transfer\b", re.IGNORECASE),
]

# Bank/wire transfer document title prefixes — if _extract_header() picks one of
# these as the vendor, we discard it and look for the actual payee/beneficiary.
_BANK_DOC_TITLE_PREFIXES = {
    "transaction confirmation",
    "payment confirmation",
    "transfer confirmation",
    "payment order",
    "credit transfer",
    "wire transfer",
    "payment instruction",
    "funds transfer",
    "bank transfer",
    # EL
    "αιτηση μεταφορας",
    "εντολη πληρωμης",
    "εμβασμα",
    # RU
    "платежное поручение",
    "перевод средств",
    # DE
    "zahlungsauftrag",
    "überweisung",
    # Generic
    "account information",
    "transaction details",
    "customer receipt",
}

# Matches beneficiary / payee labels in bank confirmation documents.
_BENEFICIARY_PATTERN = re.compile(
    r"^(?:Beneficiary(?:\s+name)?|Payee|Recipient"
    r"|Δικαιούχος|Δικαιουχος"
    r"|Получатель"
    r"|Empfänger)\s*:\s*(.+)",
    re.IGNORECASE,
)

# Bank metadata line prefixes — lines starting with these are not vendor names.
_BANK_META_PREFIXES = (
    "iban",
    "account",
    "customer",
    "bank name",
    "bank:",
    "bic",
    "swift",
    "sort code",
    "payer",
    "sender",
    "ordering party",
    "debit account",
    "print date",
    "reference",
    "execution date",
    # DE
    "kontonummer",
    "auftraggeber",
    "absender",
    "konto",
    # EL
    "iban αποστολ",
    "λογαριασμος",
    "αποστολεας",
    # RU
    "плательщик",
    "отправитель",
    "счет плательщика",
    "номер счета",
    "дата",
)

_WARRANTY_SIGNALS = [
    re.compile(r"warranty\b", re.IGNORECASE),
    re.compile(r"guarantee\b", re.IGNORECASE),
    re.compile(r"serial\s*(?:no\.?|number)\b", re.IGNORECASE),
    re.compile(r"warranty\s*(?:end|expir|valid)", re.IGNORECASE),
    re.compile(r"Garantie\b", re.IGNORECASE),  # DE
    re.compile(r"гарантия\b", re.IGNORECASE),  # RU
]

_CONTRACT_SIGNALS = [
    re.compile(r"contract\s*(?:no\.?|number)\b", re.IGNORECASE),
    re.compile(r"(?:effective|commencement)\s*date\b", re.IGNORECASE),
    re.compile(r"parties?\s*(?:to|of)\b", re.IGNORECASE),
    re.compile(r"terms?\s*and\s*conditions?\b", re.IGNORECASE),
    re.compile(r"Vertrag\b", re.IGNORECASE),  # DE
    re.compile(r"договор\b", re.IGNORECASE),  # RU
]


# Amount lines of a card slip ("AMOUNT EUR45.00", "TIP EUR4.50", Greek
# "ΠΟΣΟ/AMT: 859,32 EUR", Sber "Сумма (Руб): 3530.00"): priced, but not item
# lines. A currency tells them from an item or summary line ("Tip 0.50",
# "Amount 45.02" on a fuel receipt): before the number, after it, or in a
# parenthesis after the word.
_SLIP_CUR = r"(?:EUR|€|RUB|руб\.?|₽|TL|TRY|₺)"
_SLIP_WORDS = (
    r"(?:amount|amt|tip|gratuity|ποσο|ποσον|ποσό|φιλοδώρημα|φιλοδωρημα"
    r"|сумма|чаевые|tutar|bah[sş]i[sş])"
)
_SLIP_AMOUNT_HEAD = re.compile(
    r"^\s*(?:(?:total|final|purchase|sale)\s+)?(?:[^\W\d_]+/)?"
    + _SLIP_WORDS
    + r"\s*(\([^)]*\))?\s*:?\s*(.*)$",
    re.IGNORECASE,
)
_SLIP_AMOUNT_REST = re.compile(
    r"(?:(" + _SLIP_CUR + r")\s*)?\d[\d.,\s]*\d(?:\s*(" + _SLIP_CUR + r"))?\s*$",
    re.IGNORECASE,
)
# The same on a US document, where "$" and "USD" tell a slip line from an item.
_SLIP_CUR_US = _SLIP_CUR[:-1] + r"|USD|\$)"
_SLIP_AMOUNT_REST_US = re.compile(
    r"(?:(" + _SLIP_CUR_US + r")\s*)?\d[\d.,\s]*\d(?:\s*(" + _SLIP_CUR_US + r"))?\s*$",
    re.IGNORECASE,
)


def _is_slip_amount_line(line: str, us: bool = False) -> bool:
    """A card slip's amount or tip line (not an item row)."""
    head = _SLIP_AMOUNT_HEAD.match(line)
    if not head:
        return False
    pattern = _SLIP_AMOUNT_REST_US if us else _SLIP_AMOUNT_REST
    rest = pattern.match(head.group(2).strip())
    if not rest:
        return False
    return bool(rest.group(1) or rest.group(2) or head.group(1))


# Slip evidence beyond card brand / AUTH / TERMINAL: approval words, RRN, a
# terminal printed as "Т: 20437252", the Russian MIR card.
_SLIP_CARD_EXTRA = re.compile(r"\b(?:MIR|МИР)\b|Карта\s*:|ΚΑΡΤΑ\b", re.IGNORECASE)
_SLIP_APPROVAL = re.compile(
    r"ОДОБРЕНО|ΕΓΚΡΙΘΗΚΕ|\bAPPROVED\b|\bAPPROUV[EÉ]E?\b|ONAY\s*KODU|\bRRN\b|"
    r"AUTH\s*CODE|\bAUTH\.?\s*#|"
    r"Код\s+авторизации|BANKA\s+REFERANS",
    re.IGNORECASE,
)
_SLIP_TERMINAL_EXTRA = re.compile(
    r"(?<![\w])[TТ]\s*:\s*\d{6,}|Терминал|\bTID\b|\bPOS\s*(?:NO|:)", re.IGNORECASE
)
# A Russian fiscal receipt printed on the same strip as the terminal slip: the
# strip is a receipt, whatever the slip words say. "ИНН" alone is also on a
# slip, so it counts only next to priced rows.
_FISCAL_RECEIPT_MARKER = re.compile(
    r"КАССОВЫЙ\s+ЧЕК|(?<![\w])Ф[НД](?![\w])|(?<![\w])ФПД(?![\w])|(?<![\w])ПРИХОД(?![\w])",
    re.IGNORECASE,
)
_FISCAL_TAX_ID = re.compile(r"(?<![\w])ИНН\b")
# An item row: "2 x 3,50", "1 шт", "Qty", "pcs": a receipt with a card block, not
# a card slip.
_SLIP_ITEM_ROW = re.compile(
    r"\d\s*[xх×*]\s*\d+[.,]\d{2}|\d\s*(?:шт|pcs|порц)\b|\bqty\b|\bкол-во\b",
    re.IGNORECASE,
)


def classify_ocr_text(raw_text: str) -> str:
    """Classify document type from OCR text using heuristic signals.

    Runs after Stage 1 OCR to determine document type without a separate
    vision model call. Uses pattern matching with weighted scoring.

    Returns:
        One of: receipt, invoice, payment_confirmation, statement,
        warranty, contract. Defaults to "receipt" when uncertain.
    """
    if not raw_text or not raw_text.strip():
        return "receipt"

    low = raw_text.lower()

    # Score each type by counting signal matches
    scores: dict[str, float] = {
        "invoice": 0.0,
        "statement": 0.0,
        "payment_confirmation": 0.0,
        "warranty": 0.0,
        "contract": 0.0,
        "receipt": 0.0,
    }

    for pat in _INVOICE_SIGNALS:
        if pat.search(raw_text):
            scores["invoice"] += 1.0

    for pat in _STATEMENT_SIGNALS:
        if pat.search(raw_text):
            scores["statement"] += 1.0

    for pat in _PAYMENT_CONFIRMATION_SIGNALS:
        if pat.search(raw_text):
            scores["payment_confirmation"] += 1.0

    for pat in _WARRANTY_SIGNALS:
        if pat.search(raw_text):
            scores["warranty"] += 1.0

    for pat in _CONTRACT_SIGNALS:
        if pat.search(raw_text):
            scores["contract"] += 1.0

    # Receipt signals: price patterns + total markers + no strong other signal
    lines = raw_text.split("\n")
    # "AMOUNT $66.67" is a slip line wherever the slip was printed (a Quebec
    # terminal prints no address that names the country).
    us = True
    price_lines = sum(
        1
        for line in lines
        if _PRICE_PATTERN.search(line.strip())
        and not _is_total_marker(line)
        and not _is_slip_amount_line(line, us)
    )
    has_total = any(_is_total_marker(line) for line in lines)
    if price_lines >= 2:
        scores["receipt"] += 2.0
    if has_total:
        scores["receipt"] += 1.0

    # Card slip heuristic: card details but no real line items
    has_card = bool(
        _CARD_TYPE_PATTERN.search(raw_text)
        or any(p.search(raw_text) for p in _CARD_LAST4_PATTERNS)
    )
    has_auth = bool(_AUTH_CODE_PATTERN.search(raw_text))
    has_terminal = bool(_TERMINAL_ID_PATTERN.search(raw_text))
    card_signals = sum([has_card, has_auth, has_terminal])
    one_item_with_total = has_total and price_lines == 1
    fiscal_receipt = bool(_FISCAL_RECEIPT_MARKER.search(raw_text)) or (
        price_lines >= 1 and bool(_FISCAL_TAX_ID.search(raw_text))
    )
    if (
        not _SLIP_ITEM_ROW.search(raw_text)
        and not one_item_with_total
        and not fiscal_receipt
    ):
        # Without item rows, approval words, RRN and a printed terminal count
        # too (Russian, Greek and Turkish slips do not say AUTH or TERMINAL).
        # A single priced row next to a TOTAL line is a one-item receipt with
        # a card block (taxi fare, parking, one coffee), not a slip.
        card_signals = sum(
            [
                has_card or bool(_SLIP_CARD_EXTRA.search(raw_text)),
                has_auth or bool(_SLIP_APPROVAL.search(raw_text)),
                has_terminal or bool(_SLIP_TERMINAL_EXTRA.search(raw_text)),
            ]
        )

    if card_signals >= 2 and price_lines <= 1:
        # Card slip with no real items → payment confirmation
        scores["payment_confirmation"] += 3.0
    elif card_signals >= 1 and price_lines >= 2:
        # Card details + line items → receipt (mixed content document)
        scores["receipt"] += 1.0

    # JCC / payment terminal noise boosts payment_confirmation
    jcc_noise = sum(
        1
        for kw in ["jcc payment", "cardholder", "customer copy", "merchant copy"]
        if kw in low
    )
    if jcc_noise >= 2:
        scores["payment_confirmation"] += 1.5

    # Find the highest-scoring type
    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]

    # Require minimum confidence to override receipt default
    if best_score < 1.5 and best_type != "receipt":
        return "receipt"

    return best_type


def parse_ocr_text(
    raw_text: str,
    doc_type: str = "receipt",
    hints: ParserHints | None = None,
) -> ParseResult:
    """Parse raw OCR text into structured data using heuristics.

    Args:
        raw_text: Raw OCR text from Stage 1.
        doc_type: Document type (receipt, invoice, payment_confirmation, etc.)
        hints: Optional parser hints from template learning system.

    Returns:
        ParseResult with structured data, confidence, and gap list.
    """
    if not raw_text or not raw_text.strip():
        return ParseResult(
            data={}, confidence=0.0, field_confidence={"empty_text": 0.0}
        )

    # Handle single-line OCR text (e.g. from YAML cache folding)
    raw_text = _preprocess_single_line(raw_text)

    as_printed: dict[int, str] = {}
    try:
        if doc_type in ("receipt", "invoice", "payment_confirmation"):
            raw_text, as_printed = _group_amounts(raw_text)
        if doc_type == "receipt":
            return _resolve_grouped_receipt(
                raw_text,
                as_printed,
                lambda text: _parse_receipt(text, doc_type, hints=hints),
            )
        elif doc_type == "invoice":
            return _parse_invoice(raw_text, hints=hints)
        elif doc_type == "payment_confirmation":
            return _parse_payment_confirmation(raw_text)
        elif doc_type == "statement":
            return _parse_statement(raw_text)
        else:
            # warranty, contract — minimal parsing
            return _parse_minimal(raw_text, doc_type)
    except Exception as e:
        logger.warning(f"Text parser failed for {doc_type}: {e}", exc_info=True)
        return ParseResult(
            data={},
            confidence=0.0,
            field_confidence={"parser_exception": 0.0},
            needs_llm=True,
        )


# ---------------------------------------------------------------------------
# Receipt / Invoice parser
# ---------------------------------------------------------------------------


_AMOUNT_IN_NAME = re.compile(r"\d[.,]\d{2}(?!\d)")


def _reading_cost(data: dict[str, Any]) -> tuple[float, int]:
    """(gap between items and total, item names that swallowed an amount)."""
    polluted = sum(
        1
        for i in data.get("line_items") or []
        if _AMOUNT_IN_NAME.search(str(i.get("name") or ""))
    )
    return _items_total_gap(data), polluted


def _items_total_gap(data: dict[str, Any]) -> float:
    """How far the line items are from the total (inf when either is missing)."""
    total = data.get("total")
    items = data.get("line_items") or []
    if not total or not items:
        return float("inf")
    try:
        item_sum = sum(float(i.get("total_price") or 0) for i in items)
    except TypeError, ValueError:
        return float("inf")
    return abs(float(total) - item_sum)


# ---------------------------------------------------------------------------
# Printed service charge (KZ/RU restaurant bills)
# ---------------------------------------------------------------------------
#
# "Обслуживание 10% 5313.00", "% Обслуживания 2 740", Надбавка "Обслуживание":
# +1 912,00. OWNER DECISION PENDING (round 8, ru-items:X-3): until it is made,
# the charge is a separate line item (category adjustment, subcategory service,
# like the card-slip Tip) so that the items add up to the total. Everything that
# depends on that choice is in this function and _SERVICE_CHARGE_ITEM; a
# fact-level field would replace both.
_SERVICE_LABEL = re.compile(
    r"о[бс]{1,2}лужив\w*|service\s*charge|serv\.?\s*chg|сервисн\w*\s+сбор",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_DECIMAL_AMOUNT = re.compile(r"(?<![\d.,])\d+[.,]\d{2}(?!\d)")
_TRAILING_INTEGER = re.compile(r"(\d{1,3}(?:[ \u00a0]\d{3})+|\d+)\s*$")


def _service_charge_item(amount: float) -> dict[str, Any]:
    """The line item for a printed service charge (see the block comment above)."""
    return {
        "name": "Обслуживание (service charge)",
        "name_en": "Service charge",
        "quantity": 1,
        "unit_raw": None,
        "unit_quantity": None,
        "unit_price": amount,
        "total_price": amount,
        "tax_rate": None,
        "tax_type": None,
        "discount": None,
        "brand": None,
        "barcode": None,
        "category": "adjustment",
        "subcategory": "service",
    }


def _service_amount(lines: list[str], idx: int, label_end: int) -> float | None:
    """The amount printed with a service-charge label (same line, else the next two)."""
    for offset in range(3):
        if idx + offset >= len(lines):
            break
        text = lines[idx + offset][label_end if offset == 0 else 0 :]
        text = _PERCENT.sub(" ", text)
        found = _DECIMAL_AMOUNT.findall(text)
        if found:
            return _parse_decimal(found[-1])
        if offset == 0:
            tail = _TRAILING_INTEGER.search(text.strip())
            if tail and not _SERVICE_LABEL.search(tail.group(1)):
                return _parse_decimal(re.sub(r"[ \u00a0]", "", tail.group(1)))
    return None


def _record_service_charge(lines: list[str], data: dict[str, Any]) -> bool:
    """Add the printed service charge as a line item when it explains the total.

    The charge is taken only when the items plus the charge equal the total
    (to the cent), or, with no total, when the charge matches the printed
    percentage of the items. An item that already is the charge is tagged, not
    duplicated. Returns True when an item was added or tagged.
    """
    items: list[dict[str, Any]] = data.get("line_items") or []
    if any(i.get("subcategory") == "service" for i in items):
        return False
    try:
        items_sum = sum(float(i.get("total_price") or 0) for i in items)
    except TypeError, ValueError:
        return False
    total = data.get("total")
    for idx, line in enumerate(lines):
        label = _SERVICE_LABEL.search(line)
        if not label:
            continue
        amount = _service_amount(lines, idx, label.end())
        if not amount or amount <= 0:
            continue
        existing = next(
            (
                i
                for i in items
                if _SERVICE_LABEL.search(str(i.get("name") or ""))
                and abs(float(i.get("total_price") or 0) - amount) < 0.01
            ),
            None,
        )
        if existing is not None:
            existing["category"], existing["subcategory"] = "adjustment", "service"
            return True
        pct = _PERCENT.search(line)
        rate = _parse_decimal(pct.group(1)) if pct else None
        if total:
            fits = abs(items_sum + amount - float(total)) <= 0.02
        else:
            fits = rate is not None and abs(amount - items_sum * rate / 100) <= max(
                1.0, 0.01 * amount
            )
        if fits:
            items.append(_service_charge_item(amount))
            data["line_items"] = items
            return True
    return False


# A deduction that is not a discount: a payment, a refund, a rounding
_NOT_A_DISCOUNT = re.compile(
    r"deposit|gift|refund|round|\bpaid\b|payment|prepaid|voucher|\bchange\b",
    re.IGNORECASE,
)
_ORDER_DISCOUNT_ROW = re.compile(
    rf"^(?P<name>[^\W\d_].*?)[\s:]+[-–−]\s?(?P<amount>{_MONEY})$"
)


def _record_order_discount(lines: list[str], data: dict[str, Any]) -> bool:
    """Add the discount printed between subtotal and total as a negative row.

    Only when the items add up to the subtotal and the printed amount is exactly
    what separates it from the total. True when a row was added.
    """
    items: list[dict[str, Any]] = data.get("line_items") or []
    try:
        subtotal, total = float(data["subtotal"]), float(data["total"])
        items_sum = sum(float(i.get("total_price") or 0) for i in items)
    except KeyError, TypeError, ValueError:
        return False
    gap = round(subtotal - total, 2)
    if not items or gap <= 0 or abs(items_sum - subtotal) > 0.02:
        return False
    if data.get("discount"):
        return False  # a labelled discount is already in its own field
    for line in lines:
        row = _ORDER_DISCOUNT_ROW.match(" ".join(line.split()))
        if not row or abs((_parse_decimal(row.group("amount")) or 0) - gap) > 0.005:
            continue
        if _NOT_A_DISCOUNT.search(row.group("name")):
            continue
        # "Take away 20% -20% -3.00": the rate is printed twice
        name = re.sub(r"\s*[-–−]\s*\d{1,3}\s*%$", "", row.group("name")).strip()
        item = dict.fromkeys(items[0])
        item.update(
            name=name,
            name_en="Discount",
            quantity=1,
            unit_price=-gap,
            total_price=-gap,
            category="adjustment",
            subcategory="discount",
        )
        data["line_items"] = [*items, item]
        return True
    return False


def _total_below_largest_item(data: dict[str, Any]) -> bool:
    """True when the total is at most half of the largest priced line."""
    try:
        total = float(data["total"])
        largest = max(
            float(i.get("total_price") or 0) for i in data.get("line_items") or [{}]
        )
    except TypeError, ValueError, KeyError:
        return False
    return total > 0 and largest >= 2 * total


def _try_layout(lines: list[str], layout_type: str) -> list[dict[str, Any]] | None:
    """Try a specific layout parser. Returns items or None if none found."""
    if layout_type == "markdown_table":
        return _extract_markdown_table_items(lines) or None
    elif layout_type in ("columnar", "columnar_4", "columnar_5"):
        return _extract_columnar_table_items(lines) or None
    elif layout_type == "item_first_columnar":
        return _extract_item_first_columnar_items(lines) or None
    elif layout_type == "nqa":
        return _extract_name_qty_amount_items(lines) or None
    return None


def _detect_barcode_position_from_lines(
    lines: list[str],
    items: list[dict[str, Any]],
) -> str | None:
    """Detect whether barcodes appear before or after items in OCR text.

    Scans for standalone barcode lines and checks whether the adjacent
    item name line is above (after_item) or below (before_item).
    Requires at least 2 consistent observations to report a pattern.
    """
    if not items:
        return None

    item_names = {str(it.get("name") or "").strip().lower() for it in items}
    if not item_names:
        return None

    before_count = 0
    after_count = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        bc_m = _STANDALONE_BARCODE_PATTERN.match(stripped)
        if not bc_m or not _is_valid_ean(bc_m.group(1)):
            continue

        # Check line AFTER barcode — if it contains an item name → before_item
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip().lower()
            for name in item_names:
                if name and len(name) > 3 and name in next_line:
                    before_count += 1
                    break

        # Check line BEFORE barcode — if it contains an item name → after_item
        if i > 0:
            prev_line = lines[i - 1].strip().lower()
            for name in item_names:
                if name and len(name) > 3 and name in prev_line:
                    after_count += 1
                    break

    if before_count >= 2 and before_count > after_count:
        return "before_item"
    if after_count >= 2 and after_count > before_count:
        return "after_item"
    return None


def _extract_line_items_with_hints(
    lines: list[str],
    tax_map: dict[str, float],
    hints: ParserHints | None,
    data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract line items, trying hinted layout first.

    Sets data["_layout_type"] to track which parser succeeded.
    """
    # Try hinted layout first
    if hints and hints.layout_type:
        hinted_items = _try_layout(lines, hints.layout_type)
        if hinted_items:
            if data is not None:
                data["_layout_type"] = hints.layout_type
            return hinted_items

    # Auto-detect: try each parser in order, track which succeeded
    md_items = _extract_markdown_table_items(lines)
    if md_items:
        if data is not None:
            data["_layout_type"] = "markdown_table"
        return md_items

    col_meta: dict[str, Any] = {}
    col_items = _extract_columnar_table_items(lines, meta=col_meta)
    if col_items:
        if data is not None:
            data["_layout_type"] = col_meta.get("columnar_variant", "columnar")
        return col_items

    ifc_items = _extract_item_first_columnar_items(lines)
    if ifc_items:
        if data is not None:
            data["_layout_type"] = "item_first_columnar"
        return ifc_items

    nqa_items = _extract_name_qty_amount_items(lines)
    if nqa_items:
        if data is not None:
            data["_layout_type"] = "nqa"
        return nqa_items

    # Standard parser (inline prices)
    if data is not None:
        data["_layout_type"] = "standard"
    bc_hint = hints.barcode_position if hints else None
    std_items = _extract_line_items(lines, tax_map, barcode_hint=bc_hint)

    # Detect barcode position pattern for template learning.
    # Scan OCR lines: when a standalone barcode line immediately precedes
    # a product line, that's "before_item"; when it follows, "after_item".
    if data is not None and not data.get("_barcode_position"):
        bc_pos = _detect_barcode_position_from_lines(lines, std_items)
        if bc_pos:
            data["_barcode_position"] = bc_pos

    return std_items


# "ΑΓΚΙΝΑΡΕΣ 750g   6,98   5,00%": a VAT-rate column after the line amount
# (Greek-Cypriot registers) hides the amount from the item patterns.
_VAT_RATE_COLUMN = re.compile(r"(\d[.,]\d{2})\s+\d{1,2}[.,]\d{2}\s*%\s*$")


# A column header "VAT%" / "ΦΠΑ%" / "НДС%" (the rate in a column after the line
# amount: "2.000 RED BULL 4.20 19.00"), and the rates the receipt prints in its
# VAT summary ("VAT1 19.00%").
_VAT_PCT_HEADER = re.compile(r"(?<![\d%])\b(?:VAT|ΦΠΑ|НДС)\s*%", re.IGNORECASE)
_PRINTED_VAT_RATE = re.compile(
    r"(?:VAT|ΦΠΑ|НДС)\s*\d?\s*[:=]?\s*(\d{1,2}(?:[.,]\d{1,2})?)\s*%", re.IGNORECASE
)
_AMOUNT_THEN_RATE = re.compile(r"^(.*\d[.,]\d{2})\s+(\d{1,2}[.,]\d{2})\s*$")


def _strip_vat_rate_column(lines: list[str]) -> list[str]:
    """Drop a trailing VAT-rate column.

    Two shapes: a rate with a percent sign on at least two lines, or a bare
    rate under a "VAT%" column header (only on rows below the header, and
    only when the value is a rate the receipt prints in its VAT summary:
    "VAT1 19.00%").
    """
    if sum(1 for ln in lines if _VAT_RATE_COLUMN.search(ln)) >= 2:
        return [_VAT_RATE_COLUMN.sub(r"\1", ln).rstrip() for ln in lines]
    header = next((i for i, ln in enumerate(lines) if _VAT_PCT_HEADER.search(ln)), None)
    if header is not None:
        rates = {
            _parse_decimal(m.group(1))
            for ln in lines
            for m in _PRINTED_VAT_RATE.finditer(ln)
        }
        if not rates:
            return lines
        out = list(lines)
        for i in range(header + 1, len(lines)):
            m = _AMOUNT_THEN_RATE.match(lines[i].strip())
            if m and _parse_decimal(m.group(2)) in rates:
                out[i] = m.group(1)
        return out
    return lines


# A summary row, never an item; a quantity or code before the word ("2 Subtotal")
# makes it a product line, so only a name that starts with it counts.
_SUBTOTAL_ROW = re.compile(
    r"\s*(?:sub\s*-?\s*total|μερικ\w*\s+σ[υύ]νολο)\b", re.IGNORECASE
)


def _parse_receipt(
    raw_text: str, doc_type: str, hints: ParserHints | None = None
) -> ParseResult:
    """Full receipt/invoice parsing with line items."""
    lines = raw_text.split("\n")
    data: dict[str, Any] = {"document_type": doc_type}
    fc: dict[str, float] = {}  # per-field confidence
    old_gaps: list[str] = []  # used by _extract_header etc. (mutated)

    # Pass 1: Header — vendor, address, phone, registration
    _extract_header(lines, data, old_gaps, hints=hints)
    _swap_processor_vendor(data)
    # Apply hint vendor as fallback if header extraction missed it
    if not data.get("vendor") and hints and hints.vendor_name:
        data["vendor"] = hints.vendor_name
    fc["vendor"] = 1.0 if data.get("vendor") else 0.0

    # Pass 2: Date / Time
    _extract_date_time(raw_text, data, old_gaps, hints=hints)
    fc["date"] = 1.0 if data.get("date") else 0.0

    # Pass 3: Payment info
    _extract_payment(raw_text, data)
    fc["payment_method"] = 1.0 if data.get("payment_method") else 0.3

    # Pass 4: Currency
    _extract_currency(raw_text, data)
    if not data.get("currency") and hints and hints.currency:
        data["currency"] = hints.currency
    fc["currency"] = 0.8 if data.get("currency") else 0.0

    # Pass 5: Tax summary (before line items, so we can map codes)
    tax_map = _extract_tax_summary(raw_text)

    # Pass 6: Line items (prefer hinted layout, fallback to auto-detect)
    items = _extract_line_items_with_hints(
        _strip_vat_rate_column(lines), tax_map, hints, data
    )
    # A "Subtotal 3.53" summary row that the item pass took for an item
    items = [i for i in items if not _SUBTOTAL_ROW.match(str(i.get("name") or ""))]
    data["line_items"] = items
    item_count = len(items)
    fc["line_items"] = min(1.0, item_count / 3) if item_count > 0 else 0.0

    # Pass 7: Totals (total, subtotal, tax, discount)
    _extract_totals(lines, data, hints=hints)
    fc["total"] = 1.0 if data.get("total") else 0.2

    # Pass 7b: RU/KZ fiscal receipt layouts (items + footer vendor)
    if apply_fiscal_receipt(raw_text, lines, data):
        items = data["line_items"]
        item_count = len(items)
        fc["vendor"] = 1.0 if data.get("vendor") else 0.0
    # Pass 7c: US layouts (tax on top of the subtotal, tax flags, weighed and
    # counted rows, tips and gratuity, hotel folios, fuel)
    if apply_us_receipt(raw_text, lines, data):
        items = data["line_items"]
        item_count = len(items)
        fc["total"] = 1.0 if data.get("total") else 0.2
        fc["date"] = 1.0 if data.get("date") else 0.0
    fc["line_items"] = _line_items_confidence(items, data)

    # Paid partly in cash and partly by card ("CASH $21.00 / CHARGE1 $102.18")
    _record_split_tender(lines, data)

    # Printed service charge ("Обслуживание 10%"): a line item, so that the
    # items add up to the total.
    if _record_service_charge(lines, data):
        item_count = len(data["line_items"])

    # "Take away 20%  -2.90" between the subtotal and the total
    if _record_order_discount(lines, data):
        item_count = len(data["line_items"])

    # A total far below its own largest item is a misread (a thousands group
    # read as part of the name): do not let the footer micro-prompt skip it.
    if data.get("total") and _total_below_largest_item(data):
        fc["total"] = 0.3

    # Infer language from matched patterns
    if not data.get("_detected_language"):
        total_marker = (data.get("_total_marker") or "").lower()
        if any(m in total_marker for m in ("synolo", "σύνολο", "φπα")):
            data["_detected_language"] = "el"
        elif any(m in total_marker for m in ("gesamt", "summe", "mwst")):
            data["_detected_language"] = "de"
        elif any(m in total_marker for m in ("итог", "всего", "ндс")):
            data["_detected_language"] = "ru"
        else:
            data["_detected_language"] = "en"

    # Fields parser can't fill (enrichment only)
    fc["name_en"] = 0.0
    fc["category"] = 0.0
    fc["brand"] = 0.0
    fc["language"] = 0.0

    # Region splitting
    regions = _split_regions(lines)

    # Tag region boundary metadata for template learning
    if regions.header:
        data["_header_lines"] = len(regions.header.strip().splitlines())
    total_lines = len(lines)
    if regions.footer_start and total_lines > 0:
        data["_footer_ratio"] = round(regions.footer_start / total_lines, 2)

    # Compute confidence from core extraction fields (exclude semantic-only)
    core_fields = ("vendor", "date", "currency", "line_items", "total")
    core_signals = [fc[k] for k in core_fields if k in fc]
    confidence = sum(core_signals) / len(core_signals) if core_signals else 0.0
    # LLM needed only for enrichment when all core fields are present
    needs_llm = confidence < 0.9

    return ParseResult(
        data=data,
        confidence=round(confidence, 3),
        field_confidence=fc,
        line_item_count=item_count,
        needs_llm=needs_llm,
        regions=regions,
    )


def _has_legal_suffix(text: str) -> bool:
    """Check if text ends with a legal entity suffix (Ltd, GmbH, etc.)."""
    return bool(_LEGAL_NAME_PATTERN.search(text.strip()))


def _extract_header(
    lines: list[str],
    data: dict[str, Any],
    gaps: list[str],
    *,
    hints: ParserHints | None = None,
) -> None:
    """Extract vendor name, address, phone, VAT, tax ID from header lines.

    Detects both trade name (prominent header) and legal name (entity with
    legal suffix like Ltd, GmbH). Stores:
    - vendor: trade name (user-facing)
    - vendor_legal_name: legal entity name if different from trade name
    - vendor_address, vendor_phone: as before
    - vendor_vat: VAT registration number (primary ID for vendor matching)
    - vendor_tax_id: TIC/TIN tax identification (secondary)

    When ``hints.expected_header_lines`` is set, limits scanning to that
    many lines plus a small margin to prevent false vendor extraction
    from body text.
    """
    max_header_scan = len(lines)
    if hints and hints.expected_header_lines:
        max_header_scan = min(len(lines), hints.expected_header_lines + 3)

    vendor = None
    legal_name = None
    address_parts: list[str] = []
    address_closed = False
    registration_seen = False
    previous_line = ""
    header_lines_seen = 0

    for idx, line in enumerate(lines):
        if idx >= max_header_scan:
            break
        stripped = line.strip()
        if not stripped:
            continue
        before, previous_line = previous_line, stripped
        header_lines_seen += 1

        # Check for phone
        phone_match = _PHONE_PATTERN.search(stripped)
        if phone_match:
            data["vendor_phone"] = phone_match.group(1).strip()
            # "Germasogia Tel. 25221192": the town ends the address block.
            # Only when the address line before ends open (a trailing comma or
            # a postcode), and the text is a new word, not the vendor again.
            locality = _locality_before_phone(stripped[: phone_match.start()])
            if (
                locality
                and vendor
                and address_parts
                and not address_closed
                and len(address_parts) < 2
                and _ADDRESS_ENDS_OPEN.search(address_parts[-1])
                and locality.casefold() not in vendor.casefold()
                and locality.casefold() not in " ".join(address_parts).casefold()
            ):
                address_parts.append(locality)
            continue

        # A phone alone on its line, after the address and before any
        # registration line, is the vendor's ("Limassol" / "96746414").
        bare_phone = _BARE_CY_PHONE.fullmatch(stripped)
        if (
            bare_phone
            and vendor
            and address_parts
            and not address_closed
            and not registration_seen
            and header_lines_seen <= _BARE_PHONE_MAX_LINE
            and "vendor_phone" not in data
            and not _ID_LABEL_LINE.search(before)
        ):
            data["vendor_phone"] = stripped
            continue

        # Check for registration numbers (VAT, TIC, combined)
        matched_reg = False

        # Try combined VAT + TIC first (e.g., "VAT no. X - TIC no. Y")
        combined = _VAT_TIC_COMBINED.search(stripped)
        if combined:
            data["vendor_vat"] = _clean_vat_value(combined.group(1))
            data["vendor_tax_id"] = combined.group(2).strip()
            matched_reg = True

        if not matched_reg:
            # Try VAT-specific patterns
            for pat in _VAT_PATTERNS:
                reg_match = pat.search(stripped)
                if reg_match and _plausible_vat(_clean_vat_value(reg_match.group(1))):
                    value = _clean_vat_value(reg_match.group(1))
                    if _AFM_SPAN.match(reg_match.group(0)) and _CY_TIC_SHAPE.fullmatch(
                        value
                    ):
                        data["vendor_tax_id"] = value
                    else:
                        data["vendor_vat"] = value
                    matched_reg = True
                    break
            if not matched_reg:
                junk = _BARE_CY_VAT_WITH_JUNK.match(stripped)
                if junk:
                    candidate = _clean_vat_value(junk.group(1))
                    if eu_vat_valid(candidate):
                        data["vendor_vat"] = candidate
                        matched_reg = True
            if matched_reg:
                # "V.A.T. No.: 10154482 N T.L.C. No.: 12154482 P": a TIC on the
                # VAT line.
                tic = _TIC_VARIANT.search(stripped)
                if tic and "vendor_tax_id" not in data:
                    data["vendor_tax_id"] = _clean_vat_value(tic.group(1))

        if not matched_reg:
            # Try Tax ID patterns (TIC, TIN, Steuernummer, ИНН)
            tic_variant = _TIC_VARIANT.search(stripped)
            if tic_variant:
                data["vendor_tax_id"] = _clean_vat_value(tic_variant.group(1))
                matched_reg = True
        if not matched_reg:
            he_tic = _HE_TIC_LINE.match(stripped)
            if he_tic:
                data["vendor_tax_id"] = he_tic.group(2)
                matched_reg = True
        if not matched_reg:
            for pat in _EIN_PATTERNS:
                ein = pat.search(stripped)
                if ein:
                    digits = ein.group(1).replace("-", "")
                    data["vendor_tax_id"] = f"{digits[:2]}-{digits[2:]}"
                    matched_reg = True
                    break
        if not matched_reg:
            for pat in _TAX_ID_PATTERNS:
                tax_match = pat.search(stripped)
                if tax_match and any(c.isdigit() for c in tax_match.group(1)):
                    data["vendor_tax_id"] = re.sub(
                        r"\s+", " ", tax_match.group(1).strip()
                    )
                    matched_reg = True
                    break

        if matched_reg:
            registration_seen = True
            continue

        # Not a registration line — could be vendor or address
        banner_inner = _unwrap_star_banner(stripped)
        if banner_inner is not None:
            if not banner_inner:
                continue
            stripped = banner_inner
        if _is_noise_line(stripped):
            continue

        # An email address is neither vendor, address nor website.
        if _EMAIL_LINE.fullmatch(stripped.strip(" ,;.")):
            continue

        # Check if this looks like a price line (item section started)
        if _PRICE_PATTERN.search(stripped):
            break

        # Check if it looks like a date line ("12/02/2026", "Date Feb 12, 2026")
        if re.search(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{4}", stripped) or _DATE_LABEL.match(
            stripped
        ):
            if vendor:
                break
            continue

        if vendor and _ID_LINE.fullmatch(stripped.lower()):
            # A receipt / transaction id is never address text; after an
            # address it ends the header's address block.
            if address_parts:
                address_closed = True
            continue

        if vendor is None:
            # "WELCOME TO" above the shop name, or before it on the line
            stripped = _WELCOME_TO.sub("", stripped)
        if vendor is None and (
            not stripped
            or _is_generic_doc_title(stripped)
            or _is_decoration_line(stripped)
            or _CHECK_META_LINE.match(stripped)
            or _TERMINAL_LOGO.match(stripped)
        ):
            continue  # a heading above the shop name, not the shop

        if vendor is None:
            vendor = stripped
            data["vendor"] = vendor
        elif address_closed:
            continue
        elif legal_name is None and not address_parts and _has_legal_suffix(stripped):
            # Line immediately after vendor with legal suffix → legal name
            legal_name = stripped
            data["vendor_legal_name"] = legal_name
        elif (
            len(address_parts) < 2
            and not _is_address_pollution(stripped)
            and _looks_like_address(stripped)
        ):
            address_parts.append(stripped)

    if address_parts:
        parts = [p.strip().strip(",").strip() for p in address_parts]
        data["vendor_address"] = ", ".join(p for p in parts if p)

    if not vendor:
        gaps.append("vendor")


def _normalize_time(raw_time: str) -> str:
    """Normalize a time string to 24-hour format.

    Accepts "6:35 PM", "6:35PM", "14:30", "2:05:30 am", etc.
    Returns "HH:MM" or "HH:MM:SS" in 24-hour format.
    """
    s = raw_time.strip()
    # "11.59:48" (dot, then colon): the dot is a mistyped colon.
    s = re.sub(r"^(\d{1,2})\.(\d{2}:\d{2})", r"\1:\2", s)
    # Detect AM/PM suffix (also Greek "μ.μ." / "π.μ.")
    ampm_match = re.match(
        r"(\d{1,2}):(\d{2})(?::(\d{2}))?[ \t]*(" + _MERIDIEM + r")", s
    )
    if ampm_match:
        hour = int(ampm_match.group(1))
        minute = ampm_match.group(2)
        second = ampm_match.group(3)
        pm = _meridiem_is_pm(ampm_match.group(4))
        if hour > 12:  # already 24-hour ("19:45 PM")
            pm = None
        if pm and hour != 12:
            hour += 12
        elif pm is False and hour == 12:
            hour = 0
        base = f"{hour:02d}:{minute}"
        return f"{base}:{second}" if second else base
    return re.sub(r"^(\d):", r"0\1:", s)


_CLOCK_VALUE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


def normalize_time_value(raw: Any) -> str | None:
    """Return ``raw`` as a zero-padded 24-hour "HH:MM[:SS]", or None if invalid.

    Accepts the strings parsers and LLMs produce ("9:14:56", "3:21", "6:35 PM").
    An hour above 23, a minute or second above 59, or text that is not a
    clock time gives None (logged) so that an invalid time is never stored
    ("27:04" from "T13:27:04" read after the wrong separator).
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    # "2026-11-13T14:30:00.250Z" or "14:30:00.250": keep the clock
    stamp = re.search(r"\d{4}-\d{2}-\d{2}[T ]\s*(\d{1,2}:\d{2}(?::\d{2})?)", text)
    if stamp:
        text = stamp.group(1)
    text = re.sub(r"(\d{1,2}:\d{2}:\d{2})\.\d+Z?$", r"\1", text)
    # A zone suffix on a bare clock ("14:30Z", "14:30:00+02:00"): the printed
    # clock is kept, the zone is not a receipt field.
    text = re.sub(
        r"^(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:Z|[+-]\d{2}(?::?\d{2})?)$", r"\1", text
    )
    # "14.30" / "14h30": a model's variants of "14:30"
    text = re.sub(r"^(\d{1,2})[.h](\d{2})$", r"\1:\2", text)
    text = _normalize_time(text)
    m = _CLOCK_VALUE.fullmatch(text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        second = int(m.group(3)) if m.group(3) else None
        if hour <= 23 and minute <= 59 and (second is None or second <= 59):
            base = f"{hour:02d}:{minute:02d}"
            return f"{base}:{second:02d}" if second is not None else base
    logger.warning("Dropping invalid time value %r", raw)
    return None


# Labels of dates printed on a product rather than the purchase ("Exp 03-Dec-25").
_PRODUCT_DATE_LABEL = re.compile(
    r"\b(?:exp(?:iry|ires|\.)?|best\s+before|bb|use\s+by|batch|lot)\b",
    re.IGNORECASE,
)

# Labels of a date that lies in the future or ends a period: next vaccination,
# due date, "valid until", renewal, warranty. Never the date of the purchase.
_FUTURE_DATE_LABEL = re.compile(
    r"(?<!\w)(?:next|due|valid\s+(?:until|till|to|thru|through)|validity"
    r"|until|expir\w*|renew\w*|booster|follow[- ]?up|warranty|re-?check"
    r"|επόμεν\w*|λήξ\w*|ισχύει|ισχυει|до|годен|годна|следующ\w*|срок\w*)(?!\w)",
    re.IGNORECASE,
)

# A label that marks the document date ("Date:", "Дата", "ΗΜΕΡ:", "Fecha").
_DOC_DATE_LABEL = re.compile(
    r"(?<!\w)(?:date|дата|ημερομηνία|ημερομηνια|ημερ|ημ|hmep|fecha|datum)\s*[.:]",
    re.IGNORECASE,
)
# How far back from a date its label is looked up (characters on its own line).
_DATE_LABEL_WINDOW = 30


def _numeric_date(first: str, second: str, year: str, mdy: bool) -> date | None:
    """A numeric ``first/second/year`` date: day-first, or month-first for the US.

    A month-first reading that is not a date (``18/12/2026``) falls back to
    day-first, so a misdetected country still reads an unambiguous date.
    """
    if mdy:
        try:
            return date(int(year), int(first), int(second))
        except ValueError:
            pass
    return _parse_date(f"{first}/{second}/{year}")


def _date_from_match(
    fmt_type: str, match: re.Match[str], mdy: bool = False, canada: bool = False
) -> tuple[str, str | None] | None:
    """The ISO date (and the time printed with it) of one date-pattern match.

    ``mdy`` reads ``12/05/2026`` as 5 December (a US document); ``canada`` picks
    the order by ``canadian_date`` (dotted dates stay day-first).
    """
    if canada and fmt_type in ("dmy_time", "dmy", "dmy2_time", "dmy2"):
        if match.string[match.end(1)] == "/":
            read = canadian_date(
                match.group(1), match.group(2), match.group(3), match.string
            )
            if read is None:
                return None
            clock = match.group(4) if fmt_type.endswith("_time") else None
            return read.isoformat(), _normalize_time(clock) if clock else None
    if fmt_type == "dmy_time":
        parsed = _numeric_date(match.group(1), match.group(2), match.group(3), mdy)
        return (parsed.isoformat(), _normalize_time(match.group(4))) if parsed else None
    if fmt_type == "dmy":
        parsed = _numeric_date(match.group(1), match.group(2), match.group(3), mdy)
        return (parsed.isoformat(), None) if parsed else None
    if fmt_type in ("dmy2_time", "dmy2"):
        parsed = _numeric_date(
            match.group(1), match.group(2), f"20{match.group(3)}", mdy
        )
        if not parsed:
            return None
        time = _normalize_time(match.group(4)) if fmt_type == "dmy2_time" else None
        return parsed.isoformat(), time
    if fmt_type == "ymd":
        parsed = _parse_date(f"{match.group(1)}-{match.group(2)}-{match.group(3)}")
        return (parsed.isoformat(), None) if parsed else None
    if fmt_type == "mdy_en":
        month = _MONTH_NAMES.get(match.group(1).lower()[:3])
        if month:
            return f"{match.group(3)}-{month}-{match.group(2).zfill(2)}", None
        return None
    if fmt_type in ("dmy_en", "dmy_en_dash"):
        month = _MONTH_NAMES.get(match.group(2).lower()[:3])
        year = match.group(3)
        if len(year) == 2:
            year = f"20{year}"
        if month:
            parsed = _parse_date(f"{match.group(1)}/{month}/{year}")
            if parsed:
                return parsed.isoformat(), None
    return None


def _date_candidates(
    raw_text: str,
    patterns: list[tuple[str, str]],
    mdy: bool = False,
    canada: bool = False,
) -> list[tuple[tuple[int, int, int], str, str | None, str]]:
    """Every date in the text as (rank, iso date, time, format), best first.

    Dates labelled as an expiry, batch, next visit or due date are dropped
    (kept only when no other date exists). The rest keep the pattern priority
    of the format list; inside one format a "Date:"-labelled date comes before
    an unlabelled one, then the earlier position wins.
    """
    kept: list[tuple[tuple[int, int, int], str, str | None, str]] = []
    labelled_future: list[tuple[tuple[int, int, int], str, str | None, str]] = []
    for order, (pattern_str, fmt_type) in enumerate(patterns):
        for m in re.finditer(pattern_str, raw_text, re.IGNORECASE):
            found = _date_from_match(fmt_type, m, mdy, canada)
            if not found:
                continue
            iso, time = found
            line_start = raw_text.rfind("\n", 0, m.start()) + 1
            window = raw_text[
                max(line_start, m.start() - _DATE_LABEL_WINDOW) : m.start()
            ]
            labelled = bool(_DOC_DATE_LABEL.search(window))
            rank = (order, -int(labelled), m.start())
            entry = (rank, iso, time, fmt_type)
            if fmt_type == "dmy_en_dash" and _PRODUCT_DATE_LABEL.search(
                raw_text[line_start : m.start()]
            ):
                continue  # as before: only this pattern skips product dates
            if _FUTURE_DATE_LABEL.search(window):
                labelled_future.append(entry)
            else:
                kept.append(entry)
    return sorted(kept or labelled_future)


def _first_purchase_time(raw_text: str) -> re.Match[str] | None:
    """The first standalone time that does not belong to a future-dated line.

    "Next appointment: 20/12/2026 10:00" is dropped as a date; its time must
    not be paired with the purchase date from another line.
    """
    for m in _TIME_PATTERN.finditer(raw_text):
        line_start = raw_text.rfind("\n", 0, m.start()) + 1
        prefix = raw_text[line_start : m.start()]
        if _FUTURE_DATE_LABEL.search(prefix[-(_DATE_LABEL_WINDOW + 12) :]):
            continue
        return m
    return None


def _extract_date_time(
    raw_text: str,
    data: dict[str, Any],
    gaps: list[str],
    *,
    hints: ParserHints | None = None,
) -> None:
    """Extract date and time from OCR text."""
    patterns = list(_DATE_PATTERNS)
    if hints and hints.date_format:
        hinted = [(p, f) for p, f in patterns if f == hints.date_format]
        rest = [(p, f) for p, f in patterns if f != hints.date_format]
        patterns = hinted + rest
    us = is_us_text(raw_text)
    canada = not us and is_north_american_text(raw_text)
    candidates = _date_candidates(raw_text, patterns, mdy=us, canada=canada)
    if candidates:
        _, iso, time, fmt_type = candidates[0]
        data["date"] = iso
        if time:
            data["time"] = time
        data["_date_format"] = fmt_type

    if "time" in data:
        valid_time = normalize_time_value(data["time"])
        if valid_time:
            data["time"] = valid_time
        else:
            del data["time"]

    # If no time captured yet, look for standalone time
    if "time" not in data:
        time_match = _first_purchase_time(raw_text)
        if time_match:
            data["time"] = _normalize_time(time_match.group(1))

    _apply_guest_bill_time(raw_text, data)

    if "date" not in data:
        gaps.append("date")


# Restaurant guest bills print when the order was opened ("Открыт 14:16") and
# sometimes when it was closed or printed ("Закрыт 18:42", "Печать 12:04").
# The open time can precede the card slip by hours, so it is not the time of
# the purchase.
_GUEST_BILL_TIME = (
    r"\s*:?\s*(?:\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\s+)?(\d{1,2}:\d{2}(?::\d{2})?)"
)
# "Открыт" as a whole word: "Кассовая смена открыта" (shift opened) is not an order.
_ORDER_OPENED_RE = re.compile(r"(?<!\w)Открыт\b" + _GUEST_BILL_TIME, re.IGNORECASE)
_ORDER_CLOSED_RE = re.compile(
    r"(?<!\w)(?:Закрыт|Печать|Распечатан\w*|Расчет|Расчёт)\b" + _GUEST_BILL_TIME,
    re.IGNORECASE,
)


def _apply_guest_bill_time(raw_text: str, data: dict[str, Any]) -> None:
    """Prefer the close/print time of a guest bill over its order-open time.

    With a Закрыт/Печать time, that is the document time. With only an
    Открыт time, the document time is left empty (or taken from another time
    on the page); the open time goes to ``_order_opened_time``, which is not
    persisted.
    """
    opened = _ORDER_OPENED_RE.search(raw_text)
    if not opened:
        return
    opened_time = _normalize_time(opened.group(1))
    data["_order_opened_time"] = opened_time
    closed = _ORDER_CLOSED_RE.search(raw_text)
    if closed:
        data["time"] = _normalize_time(closed.group(1))
        return
    if data.get("time") != opened_time:
        return
    del data["time"]
    masked = _ORDER_OPENED_RE.sub(" ", raw_text)
    other = _TIME_PATTERN.search(masked)
    if other:
        data["time"] = _normalize_time(other.group(1))


# A tender row: a payment word and its amount ("CASH $21.00", "CHARGE1 $102.18",
# "VISA: 19,82", "Μετρητά 10,00"). Card numbers have no decimals and never match.
_TENDER_AMOUNT = (
    r"[:\s]*(?:[$€£₽]|EUR|CAD|USD)?\s?(\d{1,6}[.,]\d{2})\s*(?:[$€£₽]|EUR|CAD|USD)?\s*$"
)
_CASH_TENDER = re.compile(
    r"^\W*(?:CASH|ESP[EÈ]CES|COMPTANT|ΜΕΤΡΗΤΑ|НАЛИЧН\w*|NAKIT|BARGELD|BAR|EFECTIVO|CONTANTI)\b"
    + _TENDER_AMOUNT,
    re.IGNORECASE,
)
_CARD_TENDER = re.compile(
    r"^\W*(?:VISA|MASTER\s*CARD|MC|AMEX|DEBIT|CREDIT|CARD|CARTE|CHARGE\d*|"
    r"INTERAC|ΚΑΡΤΑ|КАРТ\w*|БЕЗНАЛ\w*|KART|KREDI\w*)(?:\s+CARD)?\b" + _TENDER_AMOUNT,
    re.IGNORECASE,
)
_CHANGE_TENDER = re.compile(
    r"^\W*(?:CHANGE(?:\s+DUE)?|MONNAIE|RENDU|ΡΕΣΤΑ|СДАЧА|PARA\s+[ÜU]ST[ÜU]|WECHSELGELD|R[ÜU]CKGELD)\b"
    + _TENDER_AMOUNT,
    re.IGNORECASE,
)


_GIFT_TENDER = re.compile(
    r"^\W*(?:GIFT\s*(?:CARD|CERT\w*)|(?:GIFT\s+)?VOUCHER|STORE\s+CREDIT|"
    r"CARTE[\s-]CADEAU|ΔΩΡΟΕΠΙΤΑΓΗ|ПОДАРОЧН\w*(?:\s+КАРТ\w*)?)" + _TENDER_AMOUNT,
    re.IGNORECASE,
)
_TENDER_ROWS = (
    ("cash", _CASH_TENDER),
    ("gift card", _GIFT_TENDER),
    ("card", _CARD_TENDER),
    ("change", _CHANGE_TENDER),
)


def _tender_row(line: str) -> tuple[str, float] | None:
    """The payment kind and amount of a tender row ("VISA 40.00"), or None."""
    for kind, pattern in _TENDER_ROWS:
        m = pattern.match(line.strip())
        if m:
            return kind, float(m.group(1).replace(",", "."))
    return None


def _several_tenders(lines: list[str], total: float) -> list[dict[str, Any]] | None:
    """The parts of a bill paid in three or more parts ("CASH 20.00 / VISA
    50.00 / MASTERCARD 30.00"), or None.

    Only rows printed one under the other count, and all of them together (the
    cash less the change) must make the total: one cash part, one or more card
    parts, and gift cards or vouchers.
    """
    block: list[tuple[str, float]] = []
    for line in lines:
        row = _tender_row(line)
        if row:
            block.append(row)
        elif block and line.strip():
            break
    change = sum(a for kind, a in block if kind == "change")
    parts = [
        {
            "method": kind,
            "amount": round(a - change, 2) if kind == "cash" else a,
        }
        for kind, a in block
        if kind != "change" and a > 0
    ]
    kinds = [p["method"] for p in parts]
    if len(parts) < 3 or kinds.count("cash") != 1 or "card" not in kinds:
        return None
    if any(float(str(p["amount"])) <= 0 for p in parts):
        return None
    if abs(sum(float(str(p["amount"])) for p in parts) - total) > 0.02:
        return None
    return parts


def _record_split_tender(lines: list[str], data: dict[str, Any]) -> None:
    """Set ``payments`` when the receipt was paid partly in cash, partly by card.

    The first cash row less the change, plus the first card row, must make the
    printed total, and the card part must be smaller than the total (a card
    payment of the whole total with a cash row of 0.00 is no split). The card
    slip of such a bill prints only the card part; formation pairs it with
    that part (``BundleSummary.split_cards``). A bill paid in three or more
    parts is read by ``_several_tenders``.
    """
    total = data.get("total")
    if total is None:
        return
    # Tender rows follow the total; above it, "BAR $21.00" is an item.
    start = next((i for i, ln in enumerate(lines) if _is_total_marker(ln)), None)
    if start is None:
        return
    several = _several_tenders(lines[start + 1 :], float(total))
    if several:
        data["payments"] = several
        data["payment_method"] = " + ".join(str(p["method"]) for p in several)
        return
    found: dict[str, float] = {}
    for line in lines[start + 1 :]:
        row = _tender_row(line)
        if row:
            found.setdefault(*row)
    cash = round(found.get("cash", 0.0) - found.get("change", 0.0), 2)
    card = found.get("card", 0.0)
    if cash <= 0 or card <= 0 or card >= float(total) - 0.02:
        return
    if abs(cash + card - float(total)) > 0.02:
        return
    data["payments"] = [
        {"method": "cash", "amount": cash},
        {"method": "card", "amount": card},
    ]
    data["payment_method"] = "cash + card"


def _extract_payment(raw_text: str, data: dict[str, Any]) -> None:
    """Extract payment method, card type, last4, auth code."""
    # Card type
    card_match = _CARD_TYPE_PATTERN.search(raw_text)
    if card_match:
        card_type = card_match.group(1).lower()
        if "master" in card_type:
            card_type = "mastercard"
        elif "american" in card_type:
            card_type = "amex"
        data["card_type"] = card_type
        data["payment_method"] = "card"

    # Card last 4
    last4 = _find_card_last4(raw_text)
    if last4:
        data["card_last4"] = last4
        if "payment_method" not in data:
            data["payment_method"] = "card"

    # Auth code
    auth_match = _AUTH_CODE_VALUE.search(raw_text)
    if auth_match:
        data["authorization_code"] = auth_match.group(1)

    # Terminal ID
    terminal_id = _first_id_value(_TERMINAL_ID_PATTERN, raw_text)
    if terminal_id:
        data["terminal_id"] = terminal_id

    # Merchant ID
    merchant_id = _first_id_value(_MERCHANT_ID_PATTERN, raw_text)
    if merchant_id:
        data["merchant_id"] = merchant_id

    # Contactless / cash detection
    if "payment_method" not in data:
        low = raw_text.lower()
        if "contactless" in low:
            data["payment_method"] = "contactless"
        elif re.search(r"\bcash\b", low) and "cashier" not in low:
            data["payment_method"] = "cash"

    # Cash change tracking (only when payment is cash)
    if data.get("payment_method") == "cash":
        change_match = _CHANGE_DUE_PATTERN.search(raw_text)
        if change_match:
            data["change_due"] = _parse_decimal(change_match.group(1))
        tendered_match = _CASH_TENDERED_PATTERN.search(raw_text)
        if tendered_match:
            data["amount_tendered"] = _parse_decimal(tendered_match.group(1))


def _extract_currency(raw_text: str, data: dict[str, Any]) -> None:
    """Extract currency from OCR text."""
    # Check for Cyrillic currency markers first
    if re.search(r"руб(?:лей)?", raw_text, re.IGNORECASE):
        data["currency"] = "RUB"
        return

    # Check for currency symbols
    if "€" in raw_text:
        data["currency"] = "EUR"
        return
    if "£" in raw_text:
        data["currency"] = "GBP"
        return
    if "$" in raw_text and "EUR" not in raw_text:
        data["currency"] = "USD"
        return

    for pat in _CURRENCY_PATTERNS:
        m = pat.search(raw_text)
        if m:
            data["currency"] = m.group(1).upper()
            return


def _extract_tax_summary(raw_text: str) -> dict[str, float]:
    """Parse VAT summary table to build tax_code -> rate mapping.

    E.g. "Taxable 1 VAT @ 19.00%" -> {"T1": 19.0, "1": 19.0}

    When the same code appears multiple times (e.g. "Taxable 2 VAT @ 5.00%"
    and "Taxable 2 VAT @ 0.00%"), keep the highest rate (0% is usually
    exempt items within the same category).
    """
    tax_map: dict[str, float] = {}
    for pat in _TAX_SUMMARY_PATTERNS:
        for match in pat.finditer(raw_text):
            code = match.group(1)
            rate_val = _parse_decimal(match.group(2))
            if rate_val is None:
                continue
            key_t = f"T{code}"
            # Keep the highest rate for each code
            if rate_val > tax_map.get(key_t, -1):
                tax_map[key_t] = rate_val
            if rate_val > tax_map.get(code, -1):
                tax_map[code] = rate_val
    return tax_map


def _extract_markdown_table_items(
    lines: list[str],
) -> list[dict[str, Any]] | None:
    """Extract items from markdown table format (OCR renders some receipts this way).

    Detects tables like:
        | Qty | Description | Price | Disc. | Total |
        | :--- | :--- | :--- | :--- | :--- |
        | 1 | Blue Green Wave Frozen Blueberries 500 | 4.09 | 0.00 | 4.09 |

    Returns list of item dicts, or None if no markdown table found.
    """
    # Find table header
    header_idx = None
    for i, line in enumerate(lines):
        if _MD_TABLE_HEADER.match(line.strip()):
            header_idx = i
            break

    if header_idx is None:
        return None

    # Parse header to determine column mapping
    header_cells = [
        c.strip().lower() for c in lines[header_idx].strip().strip("|").split("|")
    ]

    col_map: dict[str, int] = {}
    for ci, cell in enumerate(header_cells):
        if cell in ("qty", "quantity"):
            col_map["qty"] = ci
        elif cell in ("description", "item", "name"):
            col_map["name"] = ci
        elif cell in ("price", "unit price", "unit_price"):
            col_map["unit_price"] = ci
        elif cell in ("total", "amount"):
            col_map["total"] = ci

    if "name" not in col_map or "total" not in col_map:
        return None

    items: list[dict[str, Any]] = []
    # Skip separator line(s) after header
    start = header_idx + 1
    while start < len(lines) and _MD_TABLE_SEPARATOR.match(lines[start].strip()):
        start += 1

    for i in range(start, len(lines)):
        line = lines[i].strip()
        if not line:
            continue
        # Stop at non-table lines (total section, etc.)
        m = _MD_TABLE_ROW.match(line)
        if not m:
            break

        cells = [c.strip() for c in m.group(1).split("|")]
        if len(cells) < len(header_cells):
            continue

        name = cells[col_map["name"]] if "name" in col_map else ""
        if not name:
            continue

        qty_str = cells[col_map["qty"]] if "qty" in col_map else "1"
        unit_price_str = (
            cells[col_map["unit_price"]] if "unit_price" in col_map else None
        )
        total_str = cells[col_map["total"]] if "total" in col_map else None

        qty = _parse_decimal(qty_str)
        unit_price = _parse_decimal(unit_price_str) if unit_price_str else None
        total_price = _parse_decimal(total_str) if total_str else None

        if total_price is None:
            continue

        item: dict[str, Any] = {
            "name": name,
            "quantity": qty if qty else 1,
            "unit_price": unit_price if unit_price else total_price,
            "total_price": total_price,
        }
        items.append(item)

    return items if items else None


def _extract_columnar_table_items(
    lines: list[str],
    meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Extract items from space-delimited columnar format.

    Detects tables like:
        Qty Description Price Disc. Total
        1 Blue Green Wave Frozen Blueberries 500 4.09 0.00 4.09
        5292006000152
        0.83 Lotoi 5.99 0.00 4.97

    Handles:
    - Standalone barcode lines (EAN-8/EAN-13) between items: attached to the
      preceding item, or carried forward to the next item if no item yet.
    - Multi-line item names: when a non-matching line appears that is not a
      barcode or total marker, it is treated as a continuation of the previous
      item's name (common in narrow receipt layouts).

    Returns list of item dicts, or None if no columnar table found.
    """
    header_idx = None
    for i, line in enumerate(lines):
        if _COLUMNAR_HEADER.match(line.strip()):
            header_idx = i
            break

    if header_idx is None:
        return None

    items: list[dict[str, Any]] = []
    pending_barcode: str | None = None
    col4_count = 0
    col5_count = 0
    # Partial row text for multi-line item names: "1 Blue Green Wave Frozen"
    # (has qty but no trailing price columns — continued on next line)
    pending_text: str | None = None
    for i in range(header_idx + 1, len(lines)):
        line = lines[i].strip()
        if not line:
            continue
        if _is_total_marker(line):
            break

        # Check for standalone barcode line (EAN-8 / EAN-13)
        bc_match = _STANDALONE_BARCODE_PATTERN.match(line)
        if bc_match and _is_valid_ean(bc_match.group(1)):
            bc_digits = bc_match.group(1)
            if items:
                # Attach to the most recently parsed item
                items[-1]["barcode"] = bc_digits
            else:
                # No item yet — carry forward
                pending_barcode = bc_digits
            continue

        # If we have a pending partial, try combining with current line
        if pending_text is not None:
            combined = pending_text + " " + line
            m, is_4col = _match_columnar(combined)
            if m:
                pending_text = None
                # Fall through to item extraction below
            else:
                # Combined didn't match either — discard pending, process
                # current line normally
                pending_text = None
                m, is_4col = _match_columnar(line)
        else:
            m, is_4col = _match_columnar(line)

        if not m:
            # Non-matching, non-barcode line: could be a partial row (has
            # leading qty but no trailing price columns) or a name
            # continuation for the previous item.
            if _is_non_item_line(line):
                continue
            # Check if it looks like a partial row: starts with a number
            # (potential qty) followed by text
            if re.match(r"^\s*\d+(?:[.,]\d+)?\s+\S", line):
                pending_text = line
            elif items:
                items[-1]["name"] = items[-1]["name"] + " " + line
            continue

        qty = _parse_decimal(m.group(1))
        name = m.group(2).strip()
        unit_price = _parse_decimal(m.group(3))
        if is_4col:
            total_price = _parse_decimal(m.group(4))
            col4_count += 1
        else:
            # group(4) is discount, skip
            total_price = _parse_decimal(m.group(5))
            col5_count += 1

        if not name or total_price is None:
            continue

        item: dict[str, Any] = {
            "name": name,
            "quantity": qty if qty else 1,
            "unit_price": unit_price if unit_price else total_price,
            "total_price": total_price,
        }
        if pending_barcode:
            item["barcode"] = pending_barcode
            pending_barcode = None
        items.append(item)

    if items and meta is not None:
        meta["columnar_variant"] = (
            "columnar_4" if col4_count >= col5_count else "columnar_5"
        )
    return items if items else None


def _extract_item_first_columnar_items(
    lines: list[str],
) -> list[dict[str, Any]] | None:
    """Extract items from item-first two-line columnar format.

    Handles receipts like (retailedge.io, pharmacy POS):
        Item Qty Price Disc Sub Total
        Tranexamic Acid 500Mg 20 Mull Tablets
        3886 1 9.45 0.00 9.45
        Fagron Derma Pack Trt 100Ml 100Ml Liquid
        90747 1 39.00 0.00 39.00

    Item name on line N, barcode+qty+price+disc+subtotal on line N+1.
    Returns list of item dicts, or None if no matching header found.
    """
    header_idx = None
    for i, line in enumerate(lines):
        if _ITEM_FIRST_COLUMNAR_HEADER.match(line.strip()):
            header_idx = i
            break

    if header_idx is None:
        return None

    items: list[dict[str, Any]] = []
    pending_name: str | None = None
    for i in range(header_idx + 1, len(lines)):
        line = lines[i].strip()
        if not line:
            continue
        if _is_total_marker(line):
            break

        # Try matching as a data row (barcode qty price disc subtotal)
        m = _ITEM_FIRST_DATA_ROW.match(line)
        if m:
            qty = _parse_decimal(m.group(2))
            unit_price = _parse_decimal(m.group(3))
            total_price = _parse_decimal(m.group(5))
            name = pending_name or f"Item {m.group(1)}"

            if total_price is not None:
                item: dict[str, Any] = {
                    "name": name,
                    "quantity": qty if qty else 1,
                    "unit_price": unit_price if unit_price else total_price,
                    "total_price": total_price,
                }
                items.append(item)
            pending_name = None
        else:
            # Text-only line = item name for the next data row
            pending_name = line

    return items if items else None


# A row that prints its own arithmetic after the name. The item's other name
# lines follow it. Price first ("SCARF 20.00 1 19% 20.00", the count may be lost
# by the OCR), count first ("Cola 2.000 1.50 0 3.00", "CUTLET 1.000 5.30 5.30 C"),
# or price and total only ("Latte 3.50 3.50").
_CHECKED_ROWS = (
    re.compile(
        rf"^(?P<name>.*?[^\W\d_].*?)\s+(?P<up>{_MONEY})(?:\s+(?P<qty>\d{{1,3}}))?"
        rf"\s+(?P<rate>\d{{1,2}})\s*%\s+(?P<total>{_MONEY})$"
    ),
    re.compile(
        rf"^(?P<name>.*?[^\W\d_].*?)\s+(?P<qty>\d{{1,3}}[.,]\d{{3}})\s+(?P<up>{_MONEY})"
        rf"(?:\s+0(?:[.,]00?)?)?\s*(?P<total>{_MONEY})(?:\s+(?P<code>[^\W\d_]))?$"
    ),
    re.compile(
        rf"^(?P<name>.*?[^\W\d_].*?)\s+(?P<qty>\d{{1,3}})(?:\s*[@xх×])?"
        rf"\s+(?P<up>{_MONEY})\s+(?P<total>{_MONEY})$"
    ),
    re.compile(
        rf"^(?P<name>.*?[^\W\d_].*?)(?:\s+[-–—])?\s+(?P<up>{_MONEY})\s+(?P<total>{_MONEY})$"
    ),
)
# An invoice row with the VAT in the price: "1 23. Mixing Bowl 120.00 19.16 19.00%"
# (price, VAT amount, then the rate or the line amount). The number and article
# number before the name are the table's own.
_VAT_AMOUNT_ROW = re.compile(
    rf"^(?:\d{{1,3}}\s+\d{{1,4}}\.\s+)?(?P<name>.*?[^\W\d_].*?)\s+(?P<up>{_MONEY})"
    rf"\s+(?P<vat>{_MONEY})\s+(?:(?P<rate>\d{{1,2}}(?:[.,]\d{{1,2}})?)\s*%|(?P<total>{_MONEY}))$"
)
# Not the name of a checked row: the detail row of the name above it ("1 serv x
# 14.50 14.50", "1 порц х"), and a fuel row, whose columns are price per litre
# and litres.
_NOT_A_CHECKED_NAME = re.compile(
    r"^\d+\s*[^\W\d_]{0,5}\.?\s*[@xх×]?$|\bpump\b|\bunl(?:eaded)?\s*\d\d|\bdiesel\b",
    re.IGNORECASE,
)
# A count under the rows ("Συν. Προϊόντων 1", "Items: 2"), not a name line
_COUNT_LINE = re.compile(r"^\S{2,4}\.\s.*\d$|:\s*\d+$")
_ZERO_LINE = re.compile(r"^0[.,]00$")
# A menu section printed between the rows, not the rest of a name
_SECTION_HEADING = re.compile(
    r"^(?:starters?|appeti[sz]ers?|salads?|soups?|mains?|main courses?|sides?"
    r"|desserts?|(?:hot |cold |soft )?drinks|beverages|food|bar|kitchen)\s*:?$",
    re.IGNORECASE,
)


_PRICED_LINE = re.compile(rf"[^\W\d_]{{2}}.*\s(?P<sign>[-–−]?)\s?(?P<amount>{_MONEY})$")
_ZERO_RATE = re.compile(r"(?<![\d.,])0(?:[.,]0+)?\s*%")
# Tax codes are printed in Latin or in look-alike Cyrillic / Greek letters.
_TAX_CODE_LATIN = str.maketrans("АВСЕΑΒΕ", "ABCEABE")


# The VAT rates of the countries whose receipts are read here.
_VAT_RATES = {3, 5, 6, 7, 8, 9, 10, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27}


def _vat_amount_row(line: str) -> tuple[str, float, float] | None:
    """``(name, amount, VAT rate)`` of a row whose VAT amount is the VAT included
    in its price at the printed rate, or at a whole rate, or None."""
    m = _VAT_AMOUNT_ROW.match(line)
    if not m:
        return None
    up, vat = _parse_decimal(m.group("up")), _parse_decimal(m.group("vat"))
    if not up or not vat or vat >= up:
        return None
    if m.group("rate"):
        rate = _parse_decimal(m.group("rate")) or 0.0
    else:
        if _parse_decimal(m.group("total")) != up:
            return None
        rate = float(round(100 * vat / (up - vat)))
        # Nearly any small number is some whole rate of a small price, and
        # "3.50 1.00 3.50" is a count of one.
        if rate not in _VAT_RATES or vat == 1:
            return None
    if not rate or abs(up * rate / (100 + rate) - vat) > 0.011:
        return None
    return m.group("name").strip(), up, rate


def _checked_row(
    line: str, tax_map: dict[str, float] | None = None
) -> dict[str, Any] | None:
    """The item of a row whose count times price is its total, or whose VAT
    amount is the VAT in its price, or None."""
    by_vat = _vat_amount_row(line)
    if by_vat:
        name, amount, vat_rate = by_vat
        return {
            "name": name,
            "name_en": None,
            "quantity": 1,
            "unit_raw": None,
            "unit_quantity": None,
            "unit_price": amount,
            "total_price": amount,
            "tax_rate": vat_rate,
            "tax_type": None,
            "discount": None,
            "brand": None,
            "barcode": None,
            "category": None,
        }
    for pattern in _CHECKED_ROWS:
        m = pattern.match(line)
        if not m:
            continue
        found = m.groupdict()
        qty = _parse_decimal(found["qty"]) if found.get("qty") else 1.0
        up, total = _parse_decimal(found["up"]), _parse_decimal(found["total"])
        if not qty or not up or total is None or abs(qty * up - total) > 0.011:
            continue
        if _NOT_A_CHECKED_NAME.search(found["name"].strip()):
            return None
        weighed = not _is_integer_qty(qty)
        rate = float(found["rate"]) if found.get("rate") else None
        if found.get("code"):
            code = found["code"].upper().translate(_TAX_CODE_LATIN)
            rate = (tax_map or {}).get(code)
        return {
            "name": found["name"].strip(),
            "name_en": None,
            "quantity": 1 if weighed else round(qty),
            "unit_raw": "kg" if weighed else None,
            "unit_quantity": qty if weighed else None,
            "unit_price": up,
            "total_price": total,
            "tax_rate": rate,
            "tax_type": None,
            "discount": None,
            "brand": None,
            "barcode": None,
            "category": None,
        }
    return None


# A bare lower-case word is no sign: "iced latte" and "eBook" are whole names.
_MID_NAME = re.compile(
    r"[(&+]|(?:with|and|in|of|w/|mit|und|avec|et|au|aux|с|со|и|в|με|και|σε|ile|ve)\s"
)


def _starts_mid_name(name: str) -> bool:
    """The text starts like the rest of a wrapped name ("with rice", "(large)")"""
    return _MID_NAME.match(name) is not None


def _is_name_head(line: str) -> bool:
    """An unpriced line that can be the first half of the name below it."""
    return (
        len(re.findall(r"[^\W\d_]", line)) >= 3
        and not _starts_mid_name(line)
        and not re.search(r"\d|[:@]", line)
        and not _is_decoration_line(line)
        and not _SECTION_HEADING.match(line)
        and not _is_non_item_line(line)
        and not _is_total_marker(line)
    )


def _extract_checked_rows(
    lines: list[str],
    tax_map: dict[str, float] | None = None,
    barcode_hint: str | None = None,
) -> list[dict[str, Any]] | None:
    """Items of a receipt whose rows print name, count, price and total.

    The column header is often unreadable, so the arithmetic decides: every row
    must multiply out, no other priced line may stand between the rows, and the
    rows must add up to an amount printed on a line after them. Lines without a
    price that follow a row continue its name, except the line above a row that
    starts with a joining word or a bracket ("Grilled chicken" / "with rice 2 5.00 10.00"):
    that one is the head of the row's own name. None when anything does not fit.
    """
    start = next(
        (i for i, raw in enumerate(lines) if _checked_row(" ".join(raw.split()))), None
    )
    if start is None:
        return None
    above = next((ln.strip() for ln in reversed(lines[:start]) if ln.strip()), "")
    first = _STANDALONE_BARCODE_PATTERN.match(above)
    pending = first.group(1) if first and _is_valid_ean(first.group(1)) else None
    barcode_first = pending is not None or barcode_hint == "before_item"
    items: list[dict[str, Any]] = []
    loose = False  # ``above`` is an unpriced line not yet given to a name
    end = len(lines)
    for i in range(start, len(lines)):
        line = " ".join(lines[i].split())
        if not line or _ZERO_LINE.match(line):
            continue
        # A total row can multiply out too ("Total 25.20 25.20").
        if _is_total_marker(line) or _is_non_item_line(line):
            end = i
            break
        barcode = _STANDALONE_BARCODE_PATTERN.match(line)
        if barcode and _is_valid_ean(barcode.group(1)):
            if barcode_first:
                pending = barcode.group(1)
            else:
                items[-1]["barcode"] = items[-1]["barcode"] or barcode.group(1)
            continue
        item = _checked_row(line, tax_map)
        if item is not None:
            item["barcode"], pending = pending, None
            if _starts_mid_name(item["name"]) and _is_name_head(above):
                item["name"] = f"{above} {item['name']}"
            elif items and loose:
                items[-1]["name"] = f"{items[-1]['name']} {above}"
            above, loose = "", False
            items.append(item)
        elif re.search(rf"[^\W\d_]{{3}}.*\d[.,]\d{{2,3}}\s+{_MONEY}", line):
            return None  # a row that does not multiply out (a discount, a misread)
        elif re.search(_MONEY, line) or _COUNT_LINE.search(line):
            end = i
            break
        elif not _is_decoration_line(line) and not _SECTION_HEADING.match(line):
            if loose:
                items[-1]["name"] = f"{items[-1]['name']} {above}"
            above, loose = line, True
    if loose:
        items[-1]["name"] = f"{items[-1]['name']} {above}"
    paid = round(sum(float(i["total_price"]) for i in items), 2)
    if paid <= 0:
        return None
    after = lines[end:]
    # A priced line above the rows, or between them and the total, is an item (a
    # bag, an offer) this layout does not cover. A row repeating the total ends them.
    for at, raw in enumerate([*lines[:start], *after]):
        line = " ".join(raw.split())
        if at >= start and _is_total_marker(line) and re.search(_MONEY, line):
            break
        priced = _PRICED_LINE.search(line)
        if not priced:
            continue
        amount = _parse_decimal(priced.group("amount")) or 0
        if amount and priced.group("sign"):
            return None
        if at >= start and abs(amount - paid) < 0.005:
            break
        if amount and not _is_non_item_line(line):
            return None
    if not any(_ZERO_RATE.search(ln) for ln in after):
        for item in items:  # "0%" on the rows only is a discount column
            item["tax_rate"] = item["tax_rate"] or None
    totals = [ln for ln in after if _is_total_marker(ln) and re.search(_MONEY, ln)]
    # "TOTAL 19% 7.00" is the total of a VAT class
    totals = [ln for ln in totals if "%" not in ln] or totals
    for raw in totals or after:
        for text in re.findall(rf"(?<![\d.,]){_MONEY}(?!\d)", raw):
            if abs((_parse_decimal(text) or 0) - paid) < 0.005:
                _strip_leading_quantities(items)
                _strip_product_notes(items)
                return items
    return None


def _extract_name_qty_amount_items(
    lines: list[str],
) -> list[dict[str, Any]] | None:
    """Extract items from Name-Qty-Amount columnar format.

    Handles receipts like:
        Name Qty Amount
        Zakvaska Bread 4.00
        Salmon cold smoked 0.339 27.12
        Mustard 1pcs 2 3.00
        Sour cream 4.50

    Column order is Name (with embedded optional qty) then Amount.
    Qty may be absent (single item), a decimal weight (0.339 kg),
    an integer count (2), or prefixed with a unit spec like "1pcs".

    Returns list of item dicts, or None if no matching header found.
    """
    header_idx = None
    for i, line in enumerate(lines):
        if _NAME_QTY_AMOUNT_HEADER.match(line.strip()):
            header_idx = i
            break

    if header_idx is None:
        return None

    items: list[dict[str, Any]] = []
    for i in range(header_idx + 1, len(lines)):
        line = lines[i].strip()
        if not line:
            continue
        if _is_total_marker(line):
            break

        # Must end with a price (dd.dd)
        row_m = _NQA_ROW.match(line)
        if not row_m:
            continue

        name_part = row_m.group(1).strip()
        total_price = _parse_decimal(row_m.group(2))
        if total_price is None or not name_part:
            continue

        # Attempt to peel off a trailing qty from the name part.
        # Priority 1: unit+qty pattern — "Mustard 1pcs 2" → qty=2
        unit_qty_m = _NQA_UNIT_QTY.match(name_part)
        if unit_qty_m:
            name = unit_qty_m.group(1).strip()
            qty_val = _parse_decimal(unit_qty_m.group(2))
            if name and qty_val is not None and len(name) >= 2:
                item: dict[str, Any] = {
                    "name": name,
                    "name_en": None,
                    "quantity": round(qty_val) if _is_integer_qty(qty_val) else qty_val,
                    "unit_raw": None,
                    "unit_quantity": None,
                    "unit_price": total_price / qty_val if qty_val else total_price,
                    "total_price": total_price,
                    "tax_rate": None,
                    "tax_type": None,
                    "discount": None,
                    "brand": None,
                    "barcode": None,
                    "category": None,
                }
                items.append(item)
                continue

        # Priority 2: trailing bare number in name part — weighed or integer qty
        trailing_m = _NQA_TRAILING_QTY.match(name_part)
        if trailing_m:
            candidate_name = trailing_m.group(1).strip()
            qty_val = _parse_decimal(trailing_m.group(2))
            # Only treat as qty when the candidate name has >= 2 chars and
            # the trailing number is plausibly a quantity:
            #   - decimal fraction (weighed item, e.g. 0.339)
            #   - integer <= 99 (count)
            if (
                candidate_name
                and len(candidate_name) >= 2
                and qty_val is not None
                and (
                    not _is_integer_qty(qty_val)  # decimal weight
                    or (qty_val <= 99)  # integer count
                )
            ):
                is_weight = not _is_integer_qty(qty_val)
                item = {
                    "name": candidate_name,
                    "name_en": None,
                    # Weighed item: quantity=1, unit_quantity=weight
                    "quantity": 1 if is_weight else round(qty_val),
                    "unit_raw": "kg" if is_weight else None,
                    "unit_quantity": qty_val if is_weight else None,
                    "unit_price": (
                        total_price / qty_val
                        if (not is_weight and qty_val)
                        else total_price
                    ),
                    "total_price": total_price,
                    "tax_rate": None,
                    "tax_type": None,
                    "discount": None,
                    "brand": None,
                    "barcode": None,
                    "category": None,
                }
                items.append(item)
                continue

        # No qty found — plain name + amount
        item = {
            "name": name_part,
            "name_en": None,
            "quantity": 1,
            "unit_raw": None,
            "unit_quantity": None,
            "unit_price": total_price,
            "total_price": total_price,
            "tax_rate": None,
            "tax_type": None,
            "discount": None,
            "brand": None,
            "barcode": None,
            "category": None,
        }
        items.append(item)

    return items if items else None


def _extract_line_items(
    lines: list[str],
    tax_map: dict[str, float],
    barcode_hint: str | None = None,
) -> list[dict[str, Any]]:
    """Extract line items from receipt text.

    Handles:
    - Markdown tables: | Qty | Description | Price | Disc. | Total |
    - Columnar tables: Qty Description Price Disc. Total
    - Name-Qty-Amount tables: Name Qty Amount (MIRADAR UNION style)
    - Standard: NAME  12.99 T1
    - Weighed: NAME  PRICE T1 / Qty W @ UP each (next line)
    - Multi-qty: NAME / Qty N @ UP each TOTAL T1 (same or next line)

    Args:
        barcode_hint: "before_item" or "after_item" to control barcode
            attachment direction.  When "before_item", standalone barcodes
            are always held as pending for the next item.
    """
    # Try markdown table format first
    md_items = _extract_markdown_table_items(lines)
    if md_items:
        return md_items

    # Try columnar table format
    col_items = _extract_columnar_table_items(lines)
    if col_items:
        return col_items

    # Rows of name, count, price and total, checked against the printed total
    checked_items = _extract_checked_rows(lines, tax_map, barcode_hint)
    if checked_items:
        return checked_items

    # Try Name-Qty-Amount table format
    nqa_items = _extract_name_qty_amount_items(lines)
    if nqa_items:
        return nqa_items

    items: list[dict[str, Any]] = []
    i = 0
    # Barcode seen before the first item; applied to the next item created.
    pending_barcode: str | None = None
    # Track barcode-to-item position for template learning
    _bc_before_count = 0  # barcodes consumed via pending (before_item)
    _bc_after_count = 0  # barcodes attached to previous item (after_item)

    # Find the item section: skip header lines until first price line
    # and stop at total markers
    item_start = _find_item_start(lines)

    while i < len(lines):
        if i < item_start:
            i += 1
            continue

        line = lines[i].strip()

        # Skip empty lines
        if not line:
            i += 1
            continue

        # Per-item discount line: reduce the item above instead of adding a
        # "+0.70" item (the minus sign was otherwise lost). Checked before the
        # non-item skip: "Price change -0,48" contains the payment word "change".
        disc_match = _ITEM_DISCOUNT_LINE_PATTERN.match(line)
        if disc_match and items and len(disc_match.group("label").split()) <= 3:
            amount = _parse_decimal(disc_match.group("amount"))
            last = items[-1]
            if amount is not None and last.get("total_price") is not None:
                last["total_price"] = round(last["total_price"] - amount, 2)
                last["discount_amount"] = round(
                    (last.get("discount_amount") or 0) + amount, 2
                )
            i += 1
            continue

        # A Greek total line ends the items even when the non-item check
        # below would match it first (it would then be skipped, and the
        # footer appended to the last item's name).
        if _is_greek_total_line(line):
            break

        # Skip lines that are clearly not items (must come BEFORE total
        # marker check — column headers like "Name Quantity Price Subtotal"
        # contain the word "subtotal" and would falsely break the loop)
        if _is_non_item_line(line):
            i += 1
            continue

        # Stop at total markers (but not item-level subtotals like
        # "Subtotal 3.00 eur" which are per-item in some receipt formats)
        if _is_total_marker(line) and not _ITEM_SUBTOTAL_PATTERN.match(line):
            break

        # Standalone EAN-8 / EAN-13 barcode line (bare digit string, check-digit
        # validated).  Direction depends on barcode_hint:
        #   "before_item" — barcode precedes its item (Alphamega-style)
        #   "after_item" / default — attach to the most recently parsed item
        standalone_bc = _STANDALONE_BARCODE_PATTERN.match(line)
        if standalone_bc and _is_valid_ean(standalone_bc.group(1)):
            bc_digits = standalone_bc.group(1)
            if barcode_hint == "before_item":
                # Always hold for next item (barcode-precedes-item pattern)
                pending_barcode = bc_digits
                _bc_before_count += 1
            elif items:
                if not items[-1].get("barcode"):
                    items[-1]["barcode"] = bc_digits
                    _bc_after_count += 1
            else:
                pending_barcode = bc_digits
                _bc_before_count += 1
            i += 1
            continue

        # Quantity detail line ("2 x 3,85"): count and unit price of the item
        # above. Its printed line total stays authoritative.
        count_match = _COUNT_X_PRICE_PATTERN.match(line)
        if count_match and items:
            last = items[-1]
            last["quantity"] = int(count_match.group(1))
            last["unit_price"] = _parse_decimal(count_match.group(2))
            if last.get("total_price") is None and last["unit_price"] is not None:
                last["total_price"] = round(last["quantity"] * last["unit_price"], 2)
            i += 1
            continue

        # Try multi-qty pattern first (Qty N @ P each TOTAL [TX])
        multi_match = _MULTI_QTY_PATTERN.search(line)
        if multi_match:
            # This is a quantity detail line for the previous item
            qty = _parse_decimal(multi_match.group(1))
            unit_price = _parse_decimal(multi_match.group(2))
            total_price = _parse_decimal(multi_match.group(3))
            tax_code = multi_match.group(4)

            if items:
                last = items[-1]
                if qty is not None:
                    last["quantity"] = qty
                if unit_price is not None:
                    last["unit_price"] = unit_price
                if total_price is not None:
                    last["total_price"] = total_price
                if tax_code and tax_code in tax_map:
                    last["tax_rate"] = tax_map[tax_code]
            i += 1
            continue

        # Try weighed/multi-qty pattern (Qty W @ P each, no trailing total)
        line = _OCR_ZERO_WEIGHT_PATTERN.sub("0", line)
        weighed_match = _WEIGHED_PATTERN.search(line)
        if not weighed_match:
            weighed_match = _WEIGHED_NO_QTY_PATTERN.search(line)
        if weighed_match:
            qty_val = _parse_decimal(weighed_match.group(1))
            unit_price = _parse_decimal(weighed_match.group(2))

            if items and qty_val is not None:
                last = items[-1]
                if _is_integer_qty(qty_val):
                    # Multi-quantity (e.g. Qty 3.000 @ 1.99 each)
                    last["quantity"] = round(qty_val)
                    if unit_price is not None:
                        last["unit_price"] = unit_price
                else:
                    # Weighed item (e.g. Qty 1.341 @ 2.99 each)
                    last["quantity"] = 1
                    last["unit_quantity"] = qty_val
                    last["unit_raw"] = "kg"
                    if unit_price is not None:
                        last["unit_price"] = unit_price
            i += 1
            continue

        # Check if this is a name-only line followed by Qty + total or
        # a standalone price (narrow receipts wrap name/price across lines)
        price_match = _PRICE_PATTERN.search(line)

        if not price_match and i + 1 < len(lines) and not _is_non_item_line(line):
            # Find next non-empty line (skip blank lines between item name
            # and price/subtotal — common in spaced-out receipt formats)
            next_j = i + 1
            while next_j < len(lines) and not lines[next_j].strip():
                next_j += 1
            next_line = lines[next_j].strip() if next_j < len(lines) else ""
            multi_next = _MULTI_QTY_PATTERN.search(next_line)
            if multi_next and line:
                qty = _parse_decimal(multi_next.group(1))
                up = _parse_decimal(multi_next.group(2))
                tp = _parse_decimal(multi_next.group(3))
                tc = multi_next.group(4)
                # Check previous line for barcode prefix
                noi_barcode = None
                if i > 0:
                    prev_line = lines[i - 1].strip()
                    prev_bc = _BARCODE_PREFIX_PATTERN.match(prev_line)
                    if prev_bc:
                        noi_barcode = prev_bc.group(1)
                name_only_item: dict[str, Any] = {
                    "name": line,
                    "name_en": None,
                    "quantity": round(qty) if qty and _is_integer_qty(qty) else 1,
                    "unit_raw": None,
                    "unit_quantity": qty if qty and not _is_integer_qty(qty) else None,
                    "unit_price": up,
                    "total_price": tp,
                    "tax_rate": tax_map.get(tc) if tc else None,
                    "tax_type": None,
                    "discount": None,
                    "brand": None,
                    "barcode": noi_barcode or pending_barcode,
                    "category": None,
                }
                pending_barcode = None
                items.append(name_only_item)
                i = next_j + 1  # Skip name + blanks + price line
                continue

            # Item-level subtotal on next line: "Subtotal 3.00 eur"
            # (LITTLE SINS format — each item followed by its own subtotal)
            item_sub = _ITEM_SUBTOTAL_PATTERN.match(next_line)
            if item_sub and line:
                sub_total = _parse_decimal(item_sub.group(1))
                subtotal_item: dict[str, Any] = {
                    "name": line,
                    "name_en": None,
                    "quantity": 1,
                    "unit_raw": None,
                    "unit_quantity": None,
                    "unit_price": sub_total,
                    "total_price": sub_total,
                    "tax_rate": None,
                    "tax_type": None,
                    "discount": None,
                    "brand": None,
                    "barcode": pending_barcode,
                    "category": None,
                }
                pending_barcode = None
                items.append(subtotal_item)
                i = next_j + 1  # Skip name + blanks + subtotal line
                continue

            # Standalone price on next line (narrow receipt line-wrap)
            standalone_price = _PRICE_PATTERN.search(next_line)
            if (
                standalone_price
                and line
                and not _is_total_marker(next_line)
                and not _is_non_item_line(next_line)
                # Parenthetical-only lines are product annotations, not item
                # names — let them fall through to the continuation logic.
                and not (line.startswith("(") and line.endswith(")"))
            ):
                # Barcode-prefix: if current line is "Barcode: XXXX",
                # use next line's name (before price) instead.
                # Also handle 3-line pattern where barcode is on lines[i-1]:
                #   Barcode: XXXX
                #   PRODUCT NAME       <- current line (no price)
                #   qty price          <- next line (standalone price)
                bc_pfx = _BARCODE_PREFIX_PATTERN.match(line)
                if bc_pfx:
                    sp_name = next_line[: standalone_price.start()].strip()
                    sp_barcode = bc_pfx.group(1)
                else:
                    sp_name = line
                    sp_barcode = None
                    # Look one line back for barcode prefix
                    if i > 0:
                        prev_line = lines[i - 1].strip()
                        prev_bc = _BARCODE_PREFIX_PATTERN.match(prev_line)
                        if prev_bc:
                            sp_barcode = prev_bc.group(1)
                sp_str = standalone_price.group(1)
                sp_tax = standalone_price.group(2)
                sp_total = _parse_decimal(sp_str)
                standalone_item: dict[str, Any] = {
                    "name": sp_name or line,
                    "name_en": None,
                    "quantity": 1,
                    "unit_raw": None,
                    "unit_quantity": None,
                    "unit_price": sp_total,
                    "total_price": sp_total,
                    "tax_rate": tax_map.get(sp_tax) if sp_tax else None,
                    "tax_type": None,
                    "discount": None,
                    "brand": None,
                    "barcode": sp_barcode or pending_barcode,
                    "category": None,
                }
                pending_barcode = None
                items.append(standalone_item)
                i = next_j + 1  # Skip name + blanks + price line
                continue

            # 3-line name: name1 / name2 / price
            # When both current and next line have no price but the line
            # after next IS a price, treat name1 + name2 as the full name.
            # Skip when current line is a barcode prefix — that's handled
            # separately by the continuation/barcode-prefix logic.
            if (
                line
                and not _is_non_item_line(line)
                and not _BARCODE_PREFIX_PATTERN.match(line)
                and i + 2 < len(lines)
            ):
                part2 = lines[i + 1].strip()
                part3 = lines[i + 2].strip()
                part3_price = _PRICE_PATTERN.search(part3)
                if (
                    part2
                    and not _PRICE_PATTERN.search(part2)
                    and not _MULTI_QTY_PATTERN.search(part2)
                    and not _is_non_item_line(part2)
                    and not _is_total_marker(part2)
                    and part3_price
                    and not _is_total_marker(part3)
                    and not _is_non_item_line(part3)
                ):
                    tl_name = line + " " + part2
                    tl_str = part3_price.group(1)
                    tl_tax = part3_price.group(2)
                    tl_total = _parse_decimal(tl_str)
                    three_line_item: dict[str, Any] = {
                        "name": tl_name,
                        "name_en": None,
                        "quantity": 1,
                        "unit_raw": None,
                        "unit_quantity": None,
                        "unit_price": tl_total,
                        "total_price": tl_total,
                        "tax_rate": tax_map.get(tl_tax) if tl_tax else None,
                        "tax_type": None,
                        "discount": None,
                        "brand": None,
                        "barcode": pending_barcode,
                        "category": None,
                    }
                    pending_barcode = None
                    items.append(three_line_item)
                    i += 3  # Skip all three lines
                    continue

        # Try standard price line: NAME  PRICE [TX]
        if price_match:
            price_str = price_match.group(1)
            tax_code = price_match.group(2)
            name = line[: price_match.start()].strip()

            if not name:
                i += 1
                continue

            # Barcode-prefix: check if previous line was "Barcode: XXXX"
            # (Alphamega and similar POS formats print barcode on a
            # separate line before the product name + price).
            prev_barcode = None
            if i > 0:
                prev_line = lines[i - 1].strip()
                bc_match = _BARCODE_PREFIX_PATTERN.match(prev_line)
                if bc_match:
                    prev_barcode = bc_match.group(1)

            total_price = _parse_decimal(price_str)
            item: dict[str, Any] = {
                "name": name,
                "name_en": None,
                "quantity": 1,
                "unit_raw": None,
                "unit_quantity": None,
                "unit_price": total_price,
                "total_price": total_price,
                "tax_rate": None,
                "tax_type": None,
                "discount": None,
                "brand": None,
                "barcode": prev_barcode or pending_barcode,
                "category": None,
            }
            pending_barcode = None

            if tax_code and tax_code in tax_map:
                item["tax_rate"] = tax_map[tax_code]

            # Check if next line has Qty info
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                weighed_next = _WEIGHED_PATTERN.search(next_line) or (
                    _WEIGHED_NO_QTY_PATTERN.search(next_line)
                )
                multi_next = _MULTI_QTY_PATTERN.search(next_line)
                if multi_next:
                    qty = _parse_decimal(multi_next.group(1))
                    up = _parse_decimal(multi_next.group(2))
                    tp = _parse_decimal(multi_next.group(3))
                    tc = multi_next.group(4)
                    if qty is not None:
                        item["quantity"] = qty
                    if up is not None:
                        item["unit_price"] = up
                    if tp is not None:
                        item["total_price"] = tp
                    if tc and tc in tax_map:
                        item["tax_rate"] = tax_map[tc]
                    i += 1  # Skip the qty line
                elif weighed_next:
                    qty_val = _parse_decimal(weighed_next.group(1))
                    up = _parse_decimal(weighed_next.group(2))
                    if qty_val is not None:
                        if _is_integer_qty(qty_val):
                            # Multi-quantity
                            item["quantity"] = round(qty_val)
                        else:
                            # Weighed item
                            item["quantity"] = 1
                            item["unit_quantity"] = qty_val
                            item["unit_raw"] = "kg"
                    if up is not None:
                        item["unit_price"] = up
                    i += 1  # Skip the qty line

            items.append(item)
            i += 1
            continue

        # Continuation line: no price, no qty pattern, not a total marker.
        # Append to previous item's name (narrow receipts wrap descriptions).
        # Skip barcode-only lines — they prefix the next item, not continue
        # the previous one.
        if (
            items
            and line
            and not _is_total_marker(line)
            and not _BARCODE_PREFIX_PATTERN.match(line)
        ):
            items[-1]["name"] = items[-1]["name"] + " " + line

        i += 1

    _strip_leading_quantities(items)
    _extract_inline_weights(items)
    _strip_product_notes(items)
    return items


# Pattern: "1 Double Espresso" or "4 Red Bull" — digit(s) + space + uppercase letter
_LEADING_QTY_RE = re.compile(r"^(\d{1,2})\s+([A-ZΑ-ΩА-Я].*)$")


def _strip_leading_quantities(items: list[dict[str, Any]]) -> None:
    """Strip leading quantity prefix from item names like '1 Double Espresso'.

    Only activates when quantity == 1 (default) and name starts with
    a small integer followed by a space and an uppercase letter.
    Skips names that look like product codes ("1 kg", "100ml").
    """
    for item in items:
        name = str(item.get("name") or "")
        qty = item.get("quantity")
        if qty not in (1, "1", None):
            continue  # quantity already set from other source

        m = _LEADING_QTY_RE.match(name)
        if not m:
            continue

        candidate_qty = int(m.group(1))
        rest = m.group(2)

        # Skip if rest starts with a unit (e.g., "1 kg rice")
        if re.match(r"(?:kg|g|ml|l|pcs|pc|x)\b", rest, re.IGNORECASE):
            continue

        item["name"] = rest
        if candidate_qty > 1:
            item["quantity"] = candidate_qty
            # Adjust unit_price if total_price is set
            tp = item.get("total_price")
            if tp is not None:
                try:
                    item["unit_price"] = round(float(tp) / candidate_qty, 2)
                except TypeError, ZeroDivisionError:
                    pass


def _strip_product_notes(items: list[dict[str, Any]]) -> None:
    """Extract parenthetical product annotations from the end of item names.

    Continuation lines like "(takeaway)" or "(250g, Ethiopia)" get fused into
    item names by the main loop.  This post-processing pass detects those
    trailing parentheticals and promotes them to a separate ``product_note``
    field, keeping item names clean for matching and display.

    Only end-of-string parentheticals are stripped.  An embedded parenthetical
    in the middle of the name — e.g. "Coffee (Fair Trade) Beans" — is left
    untouched because it is part of the product brand or variant designation.
    """
    for item in items:
        name = item.get("name", "")
        if not name:
            continue
        m = _PRODUCT_NOTE_PATTERN.search(name)
        if m:
            item["name"] = name[: m.start()].strip()
            item["product_note"] = m.group(1)


# Inline weight in item name: "PEPPERS 1.535 kg" or "Blueberries 500g" or "Salmon 200 g"
_INLINE_WEIGHT_RE = re.compile(
    r"^(.+?)\s+(\d+(?:[.,]\d+)?)\s*(kg|g|gr|ml|l|lt|cl)\b(.*)$",
    re.IGNORECASE,
)


def _extract_inline_weights(items: list[dict[str, Any]]) -> None:
    """Extract weight/package size embedded in item names.

    Handles:
    - "PEPPERS 1.535 kg" → name="PEPPERS", unit_quantity=1.535, unit_raw=kg
    - "Blueberries 500g" → name="Blueberries", unit_quantity=500, unit_raw=g
    - "Salmon 200 g" → name="Salmon", unit_quantity=200, unit_raw=g

    Only activates when unit_quantity/unit_raw are not set AND quantity is 1
    (default). Items with explicit qty from Qty lines are left to the atom
    parser's _extract_unit_from_name() which handles the full context.
    """
    for item in items:
        if item.get("unit_quantity") or item.get("unit_raw"):
            continue  # already has weight info
        # Only for default-quantity items; multi-qty items get downstream handling
        qty = item.get("quantity")
        if qty not in (1, "1", None):
            continue

        name = str(item.get("name") or "")
        m = _INLINE_WEIGHT_RE.match(name)
        if not m:
            continue

        clean_name = m.group(1).strip()
        qty_str = m.group(2).replace(",", ".")
        unit = m.group(3)
        trailing = m.group(4).strip()

        # If trailing text looks like a price or unit_price, skip
        if trailing and re.match(r"[\d.,@/]", trailing):
            continue

        # Ensure name isn't empty after stripping
        if not clean_name:
            continue

        try:
            weight_val = float(qty_str)
        except ValueError:
            continue

        item["name"] = clean_name
        item["unit_quantity"] = weight_val
        item["unit_raw"] = unit.lower()


def _find_item_start(lines: list[str]) -> int:
    """Find the index where line items begin."""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        # First line with a price-like pattern. A price-only line belongs to
        # the item name on the line above (two-line layout), so start there.
        if _PRICE_PATTERN.search(stripped) and not _is_total_marker(stripped):
            if _BARE_PRICE_LINE_PATTERN.match(stripped):
                prev = _previous_nonempty(lines, i)
                if prev is not None and _is_item_name_line(lines[prev]):
                    return prev
            return i
        # Barcode prefix line also marks item section start
        if _BARCODE_PREFIX_PATTERN.match(stripped):
            return i
        # Standalone EAN also marks item section start
        sb = _STANDALONE_BARCODE_PATTERN.match(stripped)
        if sb and _is_valid_ean(sb.group(1)):
            return i
    return 0


def _previous_nonempty(lines: list[str], i: int) -> int | None:
    """Index of the closest non-empty line before ``i``."""
    for j in range(i - 1, -1, -1):
        if lines[j].strip():
            return j
    return None


def _is_item_name_line(line: str) -> bool:
    """A line that can be an item name: some letters, no price, no header data."""
    stripped = line.strip()
    if sum(ch.isalpha() for ch in stripped) < 4:
        return False
    return not (
        _PRICE_PATTERN.search(stripped)
        or _is_total_marker(stripped)
        or _is_non_item_line(stripped)
        or _HEADER_LINE_PATTERN.search(stripped)
    )


def _find_footer_start(lines: list[str], body_start: int) -> int:
    """Find the index where the footer/totals section begins.

    Scans from body_start forward looking for the first total marker line.
    Returns len(lines) if no footer boundary found.
    """
    for i in range(body_start, len(lines)):
        if _is_total_marker(lines[i]):
            return i
    return len(lines)


def _split_regions(lines: list[str]) -> TextRegions:
    """Materialize header/body/footer as named text regions.

    Handles mixed-content documents where header and footer may belong
    to different document types (e.g., payment confirmation header with
    receipt line items in body).
    """
    body_start = _find_item_start(lines)
    footer_start = _find_footer_start(lines, body_start)

    # When _find_item_start returns 0, there's no clear body boundary.
    # Treat the entire text as header (no body/footer distinction).
    if body_start == 0 and not any(
        _PRICE_PATTERN.search(ln.strip())
        for ln in lines[:1]
        if ln.strip() and not _is_total_marker(ln.strip())
    ):
        return TextRegions(
            header="\n".join(lines),
            body="",
            footer="",
            header_end=len(lines),
            footer_start=len(lines),
        )

    header_text = "\n".join(lines[:body_start])
    body_text = "\n".join(lines[body_start:footer_start])
    footer_text = "\n".join(lines[footer_start:])

    return TextRegions(
        header=header_text,
        body=body_text,
        footer=footer_text,
        header_end=body_start,
        footer_start=footer_start,
    )


def _is_total_marker(line: str) -> bool:
    """Check if a line is a total/subtotal marker."""
    low = line.strip().lower()
    for marker in _TOTAL_MARKERS:
        if marker in low:
            return True
    return _is_greek_total_line(line)


def _is_greek_total_line(line: str) -> bool:
    """A line starting with ΣΥΝΟΛΟ as OCR prints it (see _GREEK_TOTAL_OCR_PATTERN)."""
    low = line.strip().lower().translate(_LATIN_TO_GREEK)
    greek = "".join(
        ch for ch in unicodedata.normalize("NFD", low) if not unicodedata.combining(ch)
    )
    return bool(_GREEK_TOTAL_OCR_PATTERN.match(greek))


# Russian/Kazakh fiscal-receipt lines that are never items. Anchored at the
# line start (or whole-word) so a product such as "Соус без НДС-маркировки"
# is not caught by a bare substring. OCR often reads НДС as "НАС"/"НДС".
_RU_FISCAL_NON_ITEM_RE = re.compile(
    r"^(?:"
    r"(?:сумма\s+)?(?:без\s+)?н[даa]с\b"  # НДС 20%, БЕЗ НДС, OCR "НАС"
    r"|н[даa]с\s+не\s+облагается"
    r"|не\s+облагается"
    r"|без\s+налог"
    r"|итог|всего\b|к\s+оплате"
    r"|безнал|наличными|электронными|получено|сдача"
    r"|кассир|смена\b|чек\s*№|приход\b|возврат\s+прихода"
    r"|инн\b|кпп\b|огрн|рн\s+ккт|зн\s+ккт|ккт\b|ккм\b|рнм\b|знм\b"
    r"|фн\b|фд\b|фп\b|фпд\b|сно\b|снo\b"
    r"|место\s+расчетов|место\s+расчётов|адрес\s+расчетов"
    r"|сайт\s+фнс|nalog|отсканируйте|qr[\s-]*код"
    r"|признак\s+(?:способа|предмета)|полный\s+расчет|полный\s+расчёт"
    r"|код\s+ответа|код\s+авторизации|rrn\b|терминал|мерчант|одобрено"
    r"|оплата\s+(?:картой|по\s+карте)|спасибо"
    r"|стол\s*[:№]|заказ\s*[:№]|гостей\b|официант"
    # per-item payment attributes, bank-slip and loyalty lines, and OCR
    # forms of НДС / Кассовый чек ("СУИМА БЕЗ НАС", "Касссовый чек")
    r"|пластиков\w*\s+карт|оплата\s+кредита|плате[жz%]\s*(?:[=≡]|\d|$)"
    r"|кас+овый\s+чек|начислено\s+баллов|списано\s+баллов"
    r"|сбер\s*чаевые|отзывы\s+и\s+чаевые|чаевые\s+(?:не\s+включ|для\s+официант)"
    r"|комисси[яи]\s+за\s+операци|сумма\s*\(руб"
    r"|су[иm]ма\s+без\s+н[даa]с"
    r")"
)


def _line_items_confidence(items: list[dict[str, Any]], data: dict[str, Any]) -> float:
    """Confidence in the parsed items: how many, and do they fit the total.

    ``min(1, n/3)`` alone rewards over-splitting (27 spurious items score
    1.0). Items that add up to more than the printed total, beyond a printed
    discount, are probably duplicated or footer lines: 0.5, so the LLM sees
    the items instead of only enriching them. Items that add up to less are
    scored as before (a service charge, a tip or tax-exclusive prices explain
    a short sum).
    """
    n = len(items)
    if n == 0:
        return 0.0
    conf = min(1.0, n / 3)
    try:
        total = float(data.get("total") or data.get("amount") or 0)
        priced = [
            float(i["total_price"]) for i in items if i.get("total_price") is not None
        ]
        discount = abs(float(data.get("discount") or 0))
    except TypeError, ValueError:
        return conf
    if not total or not priced:
        return conf
    excess = sum(priced) - total
    if excess > max(0.02, 0.01 * abs(total)) and (
        not discount or abs(excess - discount) > max(0.02, 0.01 * abs(total))
    ):
        return min(conf, 0.5)
    return conf


# Card and cash words as whole words: "chips" (tortilla chips, a chocolate chip
# cookie) and "cashews" are products. "chip" is a payment line only as the
# slip's entry mode ("Entry: CHIP", "CHIP READ", a line that starts with it).
_PAYMENT_WORD_RE = re.compile(
    r"\bvisa\b|\bcash\b|^chip\b|\bchip\s+(?:read|card|pin|&)|"
    r"\bentry\s*(?:mode)?\s*:?\s*chip\b"
)


def _is_non_item_line(line: str) -> bool:
    """Check if a line is clearly not a line item."""
    low = line.strip().lower()

    # Payment / card info lines
    if _PAYMENT_WORD_RE.search(low):
        return True
    if any(
        kw in low
        for kw in [
            "mastercard",
            "auth no",
            "terminal",
            "cardholder",
            "approved",
            "contactless",
            "change due",
            "cashier",
            "tendered",
            "amount eur",
            "amount usd",
            "amount gbp",
            "amount rub",
            "visa card",
            "change ",
            # DE
            "ec-karte",
            "kartennummer",
            "wechselgeld",
            "pfand",
            # RU
            "банковская карта",
            "карта:",
            "сдача",
        ]
    ):
        return True

    # Lines that are just dashes or equals
    if re.match(r"^[-=*_]{3,}$", line.strip()):
        return True

    # VAT summary lines (EN + DE + RU)
    if re.match(r"taxable\s+\d", low):
        return True
    if re.match(r"mwst\.?\s+[a-e]", low):
        return True
    if re.match(r"ндс\s+\d", low):
        return True
    # RU: "в т.ч. НДС" = "including VAT" — not a line item
    if "в т.ч." in low:
        return True
    # RU/KZ fiscal-receipt boilerplate (54-FZ footer, VAT notes, payment and
    # card-slip lines) that OCR/LLM promote to items.
    if _RU_FISCAL_NON_ITEM_RE.search(low):
        return True
    # Garbled VAT summary headers from OCR (e.g., "VAT RatVAT Amount Amount")
    if re.match(r"vat\s*rat", low):
        return True
    # VAT summary table rows: "A 19% 12.34 77.34" or "VAT% Net VAT"
    if re.match(r"vat\s*%", low):
        return True
    # "VAT1 19.00% 0.02" or "VAT 5% 1.23" — numbered VAT breakdown lines
    if re.match(r"vat\d?\s+\d+[.,]?\d*\s*%", low):
        return True
    # Numeric VAT summary rows without "VAT" keyword:
    # "9.00% 0.66 8.00" or "19% 1.23" (rate% amount [total])
    if re.match(r"\d+(?:\.\d+)?\s*%\s+\d+[.,]\d{2}", low):
        return True
    # "Incl. VAT" / "Including VAT" / "Excl. VAT" summary lines
    if re.match(r"(?:incl|excl|including|excluding)\.?\s+vat", low):
        return True

    # Column headers (EN + DE + RU + EL)
    if low in (
        "item price",
        "item  price",
        "items price",
        "artikel preis",
        "наименование цена",
    ):
        return True

    # Page separators from multi-page OCR text
    if re.match(r"^---\s*page\s+\d+\s*---$", low):
        return True

    # Receipt ticket/transaction metadata
    if re.match(r"ticket\s*:", low):
        return True

    # Document metadata fields (invoice/receipt headers)
    if any(
        kw in low
        for kw in [
            "doc. date",
            "doc. number",
            "doc date",
            "doc number",
            "acc. no",
            "acc no",
            "store /",
            "driver/",
            "vehicle/",
            "route /",
        ]
    ):
        return True

    # Standalone column headers from garbled multi-page table layouts.
    # Only match short lines (< 40 chars) to avoid filtering real items.
    if len(low) < 40:
        _column_headers = (
            "description",
            "quantity",
            "amount",
            "price",
            "unit price",
            "item code",
            "vat code",
            "tax code",
            "comments",
            # DE
            "beschreibung",
            "menge",
            "betrag",
            "preis",
            "einzelpreis",
            # EL (common OCR variants)
            "περιγραφη",
            "ποσοτητα",
            "τιμη",
            "κωδικοσ",
            "σχολια",
        )
        if low in _column_headers:
            return True

    # Multi-word column header combos: "QTY DESCRIPTION PRICE AMOUNT VAT"
    _header_words = {
        "qty",
        "quantity",
        "description",
        "price",
        "amount",
        "unit price",
        "unit",
        "vat",
        "tax",
        "total",
        "subtotal",
        "item",
        "name",
        "code",
        "no",
        "rate",
        "disc.",
        "disc",
        "discount",
    }
    words = low.split()
    if len(words) >= 2 and all(w in _header_words for w in words):
        return True

    # Greek VAT: handle OCR mixing Greek Α (U+0391) / Latin A (U+0041) characters
    # Matches φπα, φπa, фπα etc. with either script variant for each character
    if re.search(r"[\u03c6f][\u03c0p][a\u03b1]", low):
        return True

    # Section headers that appear mid-document (not totals but not items)
    if any(
        kw in low
        for kw in [
            "vat analysis",
            "tax summary",
            "steuerübersicht",
            "ндс итого",
        ]
    ):
        return True

    # Greek total/payment markers that OCR renders in look-alike Latin glyphs
    # (ΚΑΡΤΑ -> "KAPTA", ΣΥΝΟΛΟ -> "ΣΥΝΟΛO"/"SYNOLO", ΜΕΤΡΗΤΑ -> cash).
    _greek_latin_markers = (
        "kapta",  # ΚΑΡΤΑ (card)
        "καρτα",
        "συνολ",  # ΣΥΝΟΛΟ (total) — substring also matches Latin-O OCR variant
        "synol",
        "υποσυνολ",  # subtotal
        "μετρητα",  # cash
        "μετρητoι",
    )
    if any(m in low for m in _greek_latin_markers):
        return True

    # VAT-analysis rows led by a single rate-class letter (Latin A-E or Greek
    # Α-Ε) then a percentage: "B 5 % 1,06 20,91", "Α 19% 0,08 0,41".
    if re.match(r"^[a-eα-ε]\s+\d+[.,]?\d*\s*%", low):
        return True

    # A merged OCR footer captured as one giant "item": very long with many
    # money tokens. Real item names are short; this guards the blob case.
    if len(line.strip()) > 150 and len(re.findall(r"\d+[.,]\d{2}", line)) >= 4:
        return True

    # Restaurant / receipt header metadata mis-parsed as items (table & check
    # numbers, phone/fax lines). Anchored so "HOTEL:" can't match "tel:".
    if re.match(r"^(tel|fax|tel/fax|phone|t[eé]l)[\s./:]", low):
        return True
    if any(
        kw in low
        for kw in (
            "check #",
            "check#",
            "table #",
            "table#",
            "server:",
            "guests:",
            "covers:",
            "order #",
        )
    ):
        return True

    return False


# Standalone quantity-multiplier lines ("2 x", "3 x 4.79", "2 x 4.79'") that
# OCR splits off from the item they belong to. They carry no item of their own.
_MULTIPLIER_ONLY_RE = re.compile(r"^\d+\s*[x×х*]\s*[\d.,]*'?$", re.IGNORECASE)


def _is_pollution_item(name: str) -> bool:
    """True if a parsed line item's name is actually non-item noise."""
    if not name or not name.strip():
        return True
    low = name.strip().lower()
    if _MULTIPLIER_ONLY_RE.match(low):
        return True
    return _is_non_item_line(name)


def filter_pollution_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop non-item lines (totals, VAT-analysis rows, payment/footer, bare
    'N x' multipliers) that leak into line_items and inflate cross-validation.

    Pipeline-agnostic final guard: applied after structuring so it also catches
    pollution reintroduced by the LLM (micro_prompts) path, not just the parser.
    Malformed (non-dict) entries are dropped rather than raising.
    """
    return [
        it
        for it in items
        if isinstance(it, dict) and not _is_pollution_item(str(it.get("name") or ""))
    ]


# RU "ИТОГ" grand total (not ПОДЫТОГ / "ИТОГ БЕЗ СКИДОК", handled as subtotal).
_RU_ITOG_RE = re.compile(
    r"(?:^|(?<=[\s:]))итог(?:\s+с\s+уч[её]том\s+скидок)?\s*(?:[:=]|$|\s+\d)"
)


def _extract_totals(
    lines: list[str], data: dict[str, Any], *, hints: ParserHints | None = None
) -> None:
    """Extract total, subtotal, tax, discount amounts."""
    # Try hinted total marker first
    if hints and hints.total_marker and not data.get("total"):
        hint_low = hints.total_marker.lower()
        for line in lines:
            if hint_low in line.strip().lower():
                amount = _extract_amount_from_line(line.strip())
                if amount is not None:
                    data["total"] = amount
                    data["_total_marker"] = hints.total_marker
                    break

    for idx, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()

        # Look for "Total Before Disc" or "Subtotal" (multilingual)
        if any(
            kw in low
            for kw in [
                "total before disc",
                "subtotal",
                "sub total",
                "zwischensumme",
                "μερικο συνολο",
                "промежуточный итог",
                "подытог",
                "итог без скид",
                "итого без скид",
                "общая стоимость",
            ]
        ):
            amount = _extract_amount_from_line(stripped)
            if amount is not None:
                data["subtotal"] = amount
            continue

        # Discount
        for marker in _DISCOUNT_MARKERS:
            if marker in low:
                amount = _extract_amount_from_line(stripped)
                if amount is not None:
                    data["discount"] = amount
                break

        # Tax / VAT amount (skip summary lines)
        if not re.match(r"taxable\s+\d", low) and not re.match(r"mwst\.?\s+[a-e]", low):
            for pat in _TAX_MARKERS:
                tax_m = pat.search(stripped)
                if tax_m:
                    # "Net 6.48 Tax 0.32 Gross 6.80": the amount after the
                    # tax label, else the line's last amount.
                    amount = (
                        _labelled_tax_amount(stripped, pat)
                        if _LABELLED_AMOUNTS.search(stripped)
                        else None
                    )
                    if amount is None:
                        amount = _extract_amount_from_line(stripped)
                    if amount is not None:
                        data["tax"] = amount
                    break

        # Grand total — EN + DE + EL + RU
        if (
            (re.match(r"^total\b", low) and "before" not in low and "vat" not in low)
            or re.match(r"^gesamt\b", low)
            or re.match(r"^gesamtbetrag\b", low)
        ):
            amount = _amount_on_line_or_next(lines, idx)
            if amount is not None:
                data["total"] = amount
                data["_total_marker"] = stripped.split()[0]
        elif re.match(r"^(?:всего к оплате|всего|итого)\b", low):
            # "ИТОГО К ОПЛАТЕ:" with the amount alone on the next line
            amount = _amount_on_line_or_next(lines, idx)
            if amount is not None:
                data["total"] = amount
                data["_total_marker"] = stripped.split()[0]
        elif _RU_ITOG_RE.search(low):
            # RU fiscal: "ИТОГ =342.00", "ОКРУГЛЕНИЕ: 0.00 ИТОГ: 4288.01",
            # "Итог с учетом скидок:" with the amount on the next line.
            m_itog = _RU_ITOG_RE.search(low)
            assert m_itog is not None
            amount = _extract_amount_from_line(stripped[m_itog.start() :])
            if amount is None and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if re.fullmatch(r"=?\s*\d[\d ]*[.,]\d{2}", nxt):
                    amount = _extract_amount_from_line(nxt)
            if amount is not None:
                data["total"] = amount
                data["_total_marker"] = "итог"
        elif re.match(r"^(?:συνολο|συνοδο|γενικο συνολο)\b", low):
            amount = _extract_amount_from_line(stripped)
            if amount is not None:
                data["total"] = amount
                data["_total_marker"] = stripped.split()[0]

    # Fallback: JCC payment slip "AMOUNT EUR52,31" when no total found
    if not data.get("total"):
        for line in lines:
            m = re.match(r"^AMOUNT\s+EUR\s*(\d+[.,]\d{2})", line.strip(), re.IGNORECASE)
            if m:
                data["total"] = _parse_decimal(m.group(1))
                break

    # Fallback: RU/KZ payment line "БЕЗНАЛИЧНЫМИ =18141.00" (amount may be on
    # the next line) when no ИТОГ line was read.
    if not data.get("total"):
        paid: list[float] = []
        for idx, line in enumerate(lines):
            low = line.strip().lower()
            if not re.match(r"^(?:безналичн\w*|наличными|оплата\s+картой)\b", low):
                continue
            amount = _extract_amount_from_line(line.strip())
            if amount is None and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if re.fullmatch(r"=?\s*\d[\d ]*[.,]\d{2}", nxt):
                    amount = _extract_amount_from_line(nxt)
            if amount:
                paid.append(amount)
        if paid:
            data["total"] = round(sum(paid), 2)
            data["_total_marker"] = "payment"

    _repair_tax_summary_order(lines, data)

    # Extract declared item count: "Number of Items 25", "Number of Items: 13"
    # Also: "Total 2 48.45 0.00 48.45" (retailedge POS)
    for line in lines:
        stripped = line.strip()
        m = re.match(
            r"^(?:number\s+of\s+items|no\.?\s+of\s+items|"
            r"anzahl\s+artikel|αριθμ[οό]ς\s+ειδ[ωώ]ν|"
            r"количество\s+товаров)\s*:?\s*(\d+)\s*$",
            stripped,
            re.IGNORECASE,
        )
        if m:
            data["declared_item_count"] = int(m.group(1))
            break


_SUMMARY_VAT_LINE = re.compile(
    r"(?:VAT|ΦΠΑ|НДС)\s*\d?\s*[:=]?\s*(\d{1,2}(?:[.,]\d{1,2})?)\s*%(.*)$",
    re.IGNORECASE,
)
_SUMMARY_DISCOUNT = re.compile(
    r"discount|rounding|round(?:ed)?\b|στρογγυλ|έκπτωση|εκπτωση|скидк|округл",
    re.IGNORECASE,
)
_PAID_LINE = re.compile(
    r"^\s*(?:paid|cash|card|visa|master\s*card|payment|tendered|credit)\b",
    re.IGNORECASE,
)
_DECIMALS = re.compile(r"(?<![\d.,])-?\d+[.,]\d{2}(?!\d)")


def _repair_tax_summary_order(lines: list[str], data: dict[str, Any]) -> None:
    """Put subtotal, VAT and total back in order when the amount column shifted.

    Apple Vision can read the right-hand amount column one row off, giving
    "Subtotal 4.20 19.00 / VAT1 19.00% 3.53 / Total 0.67". The three values
    are then reassigned, but only when the layout is unambiguous (one VAT
    rate, no discount or rounding line, the printed amounts do not already
    satisfy net + VAT = gross) and exactly one assignment satisfies both
    net + VAT = gross and VAT = rate x net (to 0.02), and the total is not
    what the payment line says ("Paid Cash 4.20") or is below the subtotal.
    """
    if data.get("discount") or any(_SUMMARY_DISCOUNT.search(ln) for ln in lines):
        return
    sub_i = vat_i = tot_i = None
    rates: set[float] = set()
    for idx, ln in enumerate(lines):
        low = ln.strip().lower()
        m = _SUMMARY_VAT_LINE.search(ln)
        if m:
            rate = _parse_decimal(m.group(1))
            if rate is not None:
                rates.add(rate)
            vat_i = idx if vat_i is None else vat_i
        elif re.match(r"(?:sub\s*-?\s*total)\b", low) and sub_i is None:
            sub_i = idx
        elif (
            re.match(r"total\b", low) and "before" not in low and tot_i is None
        ) and _DECIMALS.search(ln):
            tot_i = idx
    if sub_i is None or vat_i is None or tot_i is None or len(rates) != 1:
        return
    rate = next(iter(rates))
    vat_m = _SUMMARY_VAT_LINE.search(lines[vat_i])
    assert vat_m is not None
    vat_amounts = [_parse_decimal(a) for a in _DECIMALS.findall(vat_m.group(2))]
    sub_amounts = [_parse_decimal(a) for a in _DECIMALS.findall(lines[sub_i])]
    tot_amounts = [_parse_decimal(a) for a in _DECIMALS.findall(lines[tot_i])]
    # A trailing "VAT%" column value after the subtotal ("4.20 19.00")
    if len(sub_amounts) >= 2 and sub_amounts[-1] == rate:
        sub_amounts = sub_amounts[:-1]
    if len(vat_amounts) != 1 or len(sub_amounts) < 1 or len(tot_amounts) < 1:
        return
    read = (sub_amounts[-1], vat_amounts[0], tot_amounts[-1])
    if any(v is None for v in read):
        return
    a, b, c = read  # as printed: net, vat, gross
    assert a is not None and b is not None and c is not None

    def fits(net: float, vat: float, gross: float) -> bool:
        return abs(net + vat - gross) <= 0.02 and abs(vat - rate * net / 100) <= 0.02

    paid = [
        _parse_decimal(x)
        for ln in lines
        if _PAID_LINE.match(ln)
        for x in _DECIMALS.findall(ln)
    ]
    if abs(a + b - c) <= 0.02:  # the printed order already adds up
        if data.get("subtotal") == rate:  # the VAT% column was read as subtotal
            data["subtotal"] = a
        return
    if not (c < a or (paid and not any(p == c for p in paid))):
        return
    fixes = {
        perm
        for perm in {
            (a, b, c),
            (a, c, b),
            (b, a, c),
            (b, c, a),
            (c, a, b),
            (c, b, a),
        }
        if fits(*perm)
    }
    if len(fixes) != 1:
        return
    net, vat, gross = next(iter(fixes))
    data["subtotal"], data["tax"], data["total"] = net, vat, gross


# "Net 6.48 Tax 0.32 Gross 6.80": each amount follows its own label. In a
# column table ("VAT 9.00% 60.09 5.41") the tax is the last amount instead.
_LABELLED_AMOUNTS = re.compile(
    r"\b(?:net|gross)\b\s*[:=]?\s*(?:EUR|€)?\s*-?\d+[.,]\d{2}", re.IGNORECASE
)


_NOT_THE_TAX = re.compile(
    r"\b(?:of|after|before|incl\.?|excl\.?|including|excluding|w/o)\s*$",
    re.IGNORECASE,
)
_RATE_TOKEN = re.compile(r"\s*\d{1,2}(?:[.,]\d{1,2})?\s*%")
_AMOUNT_TOKEN = re.compile(
    r"\s*[:=]?\s*(?:EUR|€)?\s*(-?\d+[.,]\d{2})(?![\d%])", re.IGNORECASE
)


def _labelled_tax_amount(line: str, marker: re.Pattern[str]) -> float | None:
    """The tax amount after a tax label on a label-value line, or None.

    Skips a label inside another one ("Net of Tax 6.48") and a rate after
    the label ("Tax 5% 0.32", "Tax 5.00 0.32": a first amount of 30 or less
    followed by a second one is a rate). Two other amounts in a row are
    ambiguous: None, and the caller keeps its fallback.
    """
    for m in marker.finditer(line):
        if m.start() and line[m.start() - 1].isalpha():
            continue
        if m.end() < len(line) and line[m.end()].isalpha():
            continue  # "Taxable"
        if _NOT_THE_TAX.search(line[: m.start()]):
            continue
        pos = m.end()
        rate = _RATE_TOKEN.match(line, pos)
        if rate:
            pos = rate.end()
        amounts: list[float] = []
        while len(amounts) < 3:
            a = _AMOUNT_TOKEN.match(line, pos)
            if not a:
                break
            value = _parse_decimal(a.group(1))
            if value is None:
                break
            amounts.append(value)
            pos = a.end()
        if len(amounts) == 1:
            return amounts[0]
        if len(amounts) == 2 and not rate and abs(amounts[0]) <= 30:
            return amounts[1]
        return None
    return None


_AMOUNT_ONLY_LINE = re.compile(
    r"=?\s*-?\d+[.,]\d{2}\s*(?:руб\.?|₽|₸|тг\.?|RUB|KZT|EUR|€|TL|TRY|₺)?",
    re.IGNORECASE,
)


def _amount_on_line_or_next(lines: list[str], idx: int) -> float | None:
    """The amount on a label line, else the amount alone on the line after it."""
    amount = _extract_amount_from_line(lines[idx].strip())
    if amount is None and idx + 1 < len(lines):
        nxt = lines[idx + 1].strip()
        # Two amount-only lines in a row are a column of amounts that belong
        # to a column of labels (labels first, amounts after): the first one
        # is not this label's.
        column = idx + 2 < len(lines) and bool(
            _AMOUNT_ONLY_LINE.fullmatch(lines[idx + 2].strip())
        )
        if _AMOUNT_ONLY_LINE.fullmatch(nxt) and not column:
            amount = _extract_amount_from_line(nxt)
    return amount


def _extract_amount_from_line(line: str) -> float | None:
    """Extract the last decimal number from a line."""
    # Find all decimal numbers in the line
    amounts = re.findall(r"-?\d+[.,]\d{2}", line)
    if amounts:
        return _parse_decimal(amounts[-1])
    return None


# ---------------------------------------------------------------------------
# Invoice parser
# ---------------------------------------------------------------------------


def _parse_invoice(raw_text: str, hints: ParserHints | None = None) -> ParseResult:
    """Full invoice parsing with invoice-specific fields.

    Maps to INVOICE_PROMPT_V2 schema: issuer (not vendor), issue_date,
    due_date, invoice_number, customer, amount (not total), payment_terms.
    """
    lines = raw_text.split("\n")
    data: dict[str, Any] = {"document_type": "invoice"}
    fc: dict[str, float] = {}
    old_gaps: list[str] = []

    # Pass 1: Header — issuer + customer block
    _extract_invoice_header(lines, data, old_gaps, hints=hints)
    # Apply hint vendor as issuer fallback if header extraction missed it
    if not data.get("issuer") and hints and hints.vendor_name:
        data["issuer"] = hints.vendor_name
    fc["issuer"] = 1.0 if data.get("issuer") else 0.0

    # Pass 2: Date → issue_date
    _extract_date_time(raw_text, data, old_gaps, hints=hints)
    if "date" in data:
        data["issue_date"] = data.pop("date")
    data.pop("time", None)  # Not relevant for invoices
    fc["issue_date"] = 1.0 if data.get("issue_date") else 0.0

    # Pass 3: Invoice number
    _extract_invoice_number(raw_text, data, old_gaps)
    fc["invoice_number"] = 1.0 if data.get("invoice_number") else 0.0

    # Pass 4: Due date
    _extract_due_date(raw_text, data)
    fc["due_date"] = 0.8 if data.get("due_date") else 0.0

    # Pass 5: Payment terms
    _extract_payment_terms(raw_text, data)

    # Pass 6: PO number
    _extract_po_number(raw_text, data)

    # Pass 7: Currency
    _extract_currency(raw_text, data)
    if not data.get("currency") and hints and hints.currency:
        data["currency"] = hints.currency
    fc["currency"] = 0.8 if data.get("currency") else 0.0

    # Pass 8: Tax summary
    tax_map = _extract_tax_summary(raw_text)

    # Pass 9: Line items (reuse receipt extractor)
    items = _extract_line_items(lines, tax_map)
    data["line_items"] = items
    item_count = len(items)
    fc["line_items"] = min(1.0, item_count / 3) if item_count > 0 else 0.0

    # Pass 10: Totals → rename to invoice schema
    _extract_totals(lines, data, hints=hints)
    if apply_us_receipt(raw_text, lines, data):
        items = data["line_items"]
        item_count = len(items)
    if "total" in data:
        data["amount"] = data.pop("total")
    fc["amount"] = 1.0 if data.get("amount") else 0.2
    fc["line_items"] = _line_items_confidence(items, data)

    # Fields parser can't fill
    fc["name_en"] = 0.0
    fc["category"] = 0.0
    fc["language"] = 0.0

    # Region splitting
    regions = _split_regions(lines)

    # Tag region boundary metadata for template learning
    if regions.header:
        data["_header_lines"] = len(regions.header.strip().splitlines())
    total_lines = len(lines)
    if regions.footer_start and total_lines > 0:
        data["_footer_ratio"] = round(regions.footer_start / total_lines, 2)

    # Compute confidence from core fields
    core_fields = (
        "issuer",
        "issue_date",
        "invoice_number",
        "currency",
        "line_items",
        "amount",
    )
    core_signals = [fc[k] for k in core_fields if k in fc]
    confidence = sum(core_signals) / len(core_signals) if core_signals else 0.0

    return ParseResult(
        data=data,
        confidence=round(confidence, 3),
        field_confidence=fc,
        line_item_count=item_count,
        needs_llm=True,
        regions=regions,
    )


def _extract_invoice_header(
    lines: list[str],
    data: dict[str, Any],
    gaps: list[str],
    *,
    hints: ParserHints | None = None,
) -> None:
    """Extract issuer and customer blocks from invoice header.

    Reuses _extract_header for the issuer block, then renames
    vendor→issuer keys to match INVOICE_PROMPT_V2 schema.
    Scans for BILL TO / CUSTOMER block separately.
    """
    _extract_header(lines, data, gaps, hints=hints)

    # Rename vendor → issuer keys
    if "vendor" in data:
        data["issuer"] = data.pop("vendor")
    if "vendor_address" in data:
        data["issuer_address"] = data.pop("vendor_address")
    if "vendor_phone" in data:
        data["issuer_phone"] = data.pop("vendor_phone")
    if "vendor_vat" in data:
        data["issuer_vat"] = data.pop("vendor_vat")
    if "vendor_tax_id" in data:
        data["issuer_tax_id"] = data.pop("vendor_tax_id")
    if "vendor" in gaps:
        gaps.remove("vendor")
        gaps.append("issuer")

    # Scan for BILL TO / CUSTOMER block
    in_customer_block = False
    customer_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _CUSTOMER_LABEL_PATTERN.match(stripped):
            in_customer_block = True
            after_label = _CUSTOMER_LABEL_PATTERN.sub("", stripped).strip()
            if after_label:
                customer_lines.append(after_label)
            continue
        if in_customer_block:
            if not stripped or _is_noise_line(stripped):
                break
            if re.search(r"\d{1,2}[/.]\d{1,2}[/.]\d{4}", stripped):
                break
            customer_lines.append(stripped)
            if len(customer_lines) >= 3:
                break

    if customer_lines:
        data["customer"] = customer_lines[0]
        if len(customer_lines) > 1:
            data["billing_address"] = ", ".join(customer_lines[1:])


def _extract_invoice_number(
    raw_text: str, data: dict[str, Any], gaps: list[str]
) -> None:
    """Extract invoice number/ID from OCR text."""
    for pat in _INVOICE_NUMBER_PATTERNS:
        m = pat.search(raw_text)
        if m:
            data["invoice_number"] = m.group(1).strip()
            return
    gaps.append("invoice_number")


def _extract_due_date(raw_text: str, data: dict[str, Any]) -> None:
    """Extract due date from invoice text."""
    for pat in _DUE_DATE_PATTERNS:
        m = pat.search(raw_text)
        if m:
            date_str = m.group(1)
            numeric = re.fullmatch(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})", date_str)
            if numeric:
                parsed = _numeric_date(
                    numeric.group(1),
                    numeric.group(2),
                    numeric.group(3),
                    is_us_text(raw_text),
                )
            else:
                parsed = _parse_date(date_str)
            if parsed:
                data["due_date"] = parsed.isoformat()
            return


def _extract_payment_terms(raw_text: str, data: dict[str, Any]) -> None:
    """Extract payment terms (Net 30, Due on receipt, etc.)."""
    for pat in _PAYMENT_TERMS_PATTERNS:
        m = pat.search(raw_text)
        if m:
            terms = m.group(1).strip().rstrip(".,")
            data["payment_terms"] = terms
            return


def _extract_po_number(raw_text: str, data: dict[str, Any]) -> None:
    """Extract PO/Purchase Order number."""
    for pat in _PO_NUMBER_PATTERNS:
        m = pat.search(raw_text)
        if m:
            data["po_number"] = m.group(1).strip()
            return


# ---------------------------------------------------------------------------
# Payment confirmation parser
# ---------------------------------------------------------------------------


_SLIP_TOTAL_LABEL = re.compile(
    r"^\s*(?:[^\W\d_]+/)?(?:total(?:\s+amount)?|σύνολο|συνολο|итого)\b", re.IGNORECASE
)
_SLIP_AMOUNT_LABEL = re.compile(
    r"^\s*(?:(?:purchase|sale)\s*:?\s*(?=(?:€|\$|£|EUR|USD|GBP)\s*\d)|"
    r"(?:(?:purchase|sale|final)\s+)?(?:[^\W\d_]+/)?"
    r"(?:amount|amt|ποσο|ποσον|ποσό|сумма|tutar|i[sş]lem\s+tutar[ıi])\b)",
    re.IGNORECASE,
)
_SLIP_TIP_LABEL = re.compile(
    r"^\s*(?:[^\W\d_]+/)?(?:tip|gratuity|φιλοδώρημα|φιλοδωρημα|чаевые|bah[sş]i[sş])\b",
    re.IGNORECASE,
)


def _slip_total(lines: list[str]) -> float | None:
    """The amount paid on a card slip: the total line, else amount plus tip.

    Labels follow the slip's language ("ΣΥΝΟΛΟ/TOTAL", "ΠΟΣΟ/AMT", "Сумма
    (Руб)", "TUTAR"); the amount may be alone on the next line.
    """
    for idx, line in enumerate(lines):
        low = line.strip().lower()
        if "total amount" in low or (
            (low.startswith("total") or _SLIP_TOTAL_LABEL.match(low))
            and "tip" not in low
        ):
            amount = _amount_on_line_or_next(lines, idx)
            if amount is not None:
                return amount
    amount = tip = None
    for idx, line in enumerate(lines):
        if amount is None and _SLIP_AMOUNT_LABEL.match(line):
            amount = _amount_on_line_or_next(lines, idx)
        elif tip is None and _SLIP_TIP_LABEL.match(line):
            tip = _amount_on_line_or_next(lines, idx)
    if amount is not None:
        return round(amount + tip, 2) if tip else amount
    # Fallback: bare "amount" anywhere in the line
    for line in lines:
        low = line.strip().lower()
        if "amount" in low and "tip" not in low:
            found = _extract_amount_from_line(line.strip())
            if found is not None:
                return found
    return None


_CARD_BLOCK_ADDRESS = re.compile(
    r"\*{3,}\s*\d{4}|\bAUTH\b|\bVISA\b|\bMASTERCARD\b|\bAMEX\b|\bAPPROVAL\b",
    re.IGNORECASE,
)


def _parse_payment_confirmation(raw_text: str) -> ParseResult:
    """Parse payment confirmation / card slip."""
    lines = raw_text.split("\n")
    data: dict[str, Any] = {"document_type": "payment_confirmation", "line_items": []}
    fc: dict[str, float] = {}
    old_gaps: list[str] = []

    # Vendor — skip JCC header noise
    _extract_header(lines, data, old_gaps)
    # A slip with no printed address: the card block is not one.
    if _CARD_BLOCK_ADDRESS.search(str(data.get("vendor_address") or "")):
        data.pop("vendor_address", None)

    # Bank transaction confirmations: vendor from payee/beneficiary field.
    # _extract_header() may pick a document title (e.g. "PAYMENT ORDER",
    # "ΑΙΤΗΣΗ ΜΕΤΑΦΟΡΑΣ ΚΕΦΑΛΑΙΩΝ") or a bank-metadata line as the vendor —
    # discard those and look for the actual payee.
    vendor = data.get("vendor", "")
    vendor_lower = vendor.lower().strip()
    _vendor_is_bank_metadata = (
        any(vendor_lower.startswith(p) for p in _BANK_META_PREFIXES)
        or bool(re.match(r"^[A-Z]{2}\d{2}", vendor))  # bare IBAN number
        or bool(re.match(r"^[A-Za-zА-Яа-яΑ-Ωα-ω][A-Za-zА-Яа-яΑ-Ωα-ω\s]+:\s+\S", vendor))
    )
    if (
        not vendor
        or _vendor_is_bank_metadata
        or any(vendor_lower.startswith(p) for p in _BANK_DOC_TITLE_PREFIXES)
    ):
        # 1. Try "Description:" label (legacy / EN banking)
        for line in lines:
            m = re.match(r"Description\s*:\s*(.+)", line.strip(), re.IGNORECASE)
            if m:
                data["vendor"] = m.group(1).strip()
                break
        else:
            # 2. Try Beneficiary / Payee / Δικαιούχος / Получатель / Empfänger
            for line in lines:
                m = _BENEFICIARY_PATTERN.match(line.strip())
                if m:
                    data["vendor"] = m.group(1).strip()
                    break

    # Payment processor swap: if vendor is a known processor but
    # vendor_legal_name contains the actual merchant, swap them.
    _swap_processor_vendor(data)

    fc["vendor"] = 1.0 if data.get("vendor") else 0.0

    # Date/Time
    _extract_date_time(raw_text, data, old_gaps)
    fc["date"] = 1.0 if data.get("date") else 0.0

    # Payment details
    _extract_payment(raw_text, data)
    fc["payment_method"] = (
        1.0 if (data.get("card_last4") or data.get("payment_method")) else 0.3
    )

    # Currency
    _extract_currency(raw_text, data)
    fc["currency"] = 0.8 if data.get("currency") else 0.0

    # Amount — prefer a total line over the bare amount; with no total line a
    # printed tip is added to the amount (handles tips)
    total = _slip_total(lines)
    if total is not None:
        data["total"] = total

    fc["total"] = 1.0 if data.get("total") else 0.0
    fc["language"] = 0.0

    # Region splitting
    regions = _split_regions(lines)

    # Compute confidence from core fields
    core_fields = ("vendor", "date", "payment_method", "total")
    core_signals = [fc[k] for k in core_fields if k in fc]
    confidence = sum(core_signals) / len(core_signals) if core_signals else 0.0

    return ParseResult(
        data=data,
        confidence=round(confidence, 3),
        field_confidence=fc,
        line_item_count=0,
        needs_llm=True,
        regions=regions,
    )


# ---------------------------------------------------------------------------
# Statement parser
# ---------------------------------------------------------------------------

# Statement-specific patterns
_ACCOUNT_NO_PATTERNS = [
    re.compile(r"ACCOUNT\s*(?:NO\.?|NUMBER)\s*:?\s*([\d\-/*]+)", re.IGNORECASE),
    re.compile(r"(?:Р/?СЧЕТ|СЧЕТ)\s*(?:№|NO\.?)?\s*:?\s*([\d\-/*]+)", re.IGNORECASE),
    re.compile(r"KONTO(?:NR\.?)?\s*:?\s*([\d\-/*]+)", re.IGNORECASE),
]
_IBAN_PATTERN = re.compile(
    r"\b([A-Z]{2}\d{2}\s*(?:\d{4}\s*){4,8}\d{0,4})\b", re.IGNORECASE
)
_BIC_PATTERN = re.compile(r"\bBIC\s*:?\s*([A-Z]{6}[A-Z0-9]{2,5})\b", re.IGNORECASE)
_PERIOD_PATTERN = re.compile(
    r"(?:PERIOD|ΠΕΡΙΟΔΟΣ|ZEITRAUM|ПЕРИОД)\s*:?\s*"
    r"(\d{1,2}[/.]\d{1,2}[/.]\d{4})\s*[-–]\s*(\d{1,2}[/.]\d{1,2}[/.]\d{4})",
    re.IGNORECASE,
)
# Statement transaction line: DATE DESCRIPTION DEBIT CREDIT [VALUE_DATE]
_STMT_TXN_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{4})\s+"  # date
    r"(.+?)\s+"  # description
    r"(-?[\d.,]+)\s*$",  # amount (last number on line)
)


def _parse_date_dmy(date_str: str) -> str | None:
    """Parse DD/MM/YYYY or DD.MM.YYYY to YYYY-MM-DD."""
    m = re.match(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})", date_str)
    if m:
        return f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}"
    return None


# Statement title lines to skip when looking for institution name
_STATEMENT_TITLE_NOISE = {
    "account activity",
    "account statement",
    "statement of account",
    "bank statement",
    "card statement",
    "credit card statement",
    "transaction history",
    "kontoauszug",
    "κίνηση λογαριασμού",
    "выписка по счету",
    "выписка",
}


def _parse_statement(raw_text: str) -> ParseResult:
    """Parse bank/card statement into structured data.

    Extracts: institution, account details, IBAN/BIC, period,
    individual transactions (date, description, debit, credit).
    """
    lines = raw_text.split("\n")
    data: dict[str, Any] = {"document_type": "statement"}
    fc: dict[str, float] = {}
    old_gaps: list[str] = []

    # Institution (first non-noise, non-title line)
    for line in lines:
        stripped = line.strip()
        if not stripped or _is_noise_line(stripped):
            continue
        low = stripped.lower()
        if low in _STATEMENT_TITLE_NOISE:
            continue
        # Skip lines that are just metadata (ACCOUNT NO, DATE, PAGE, etc.)
        if re.match(r"^(ACCOUNT|DATE|PAGE|CURRENCY|IBAN|BIC|PERIOD)\s", stripped):
            continue
        data["vendor"] = stripped
        break

    fc["institution"] = 1.0 if data.get("vendor") else 0.0

    # Account number
    for pat in _ACCOUNT_NO_PATTERNS:
        m = pat.search(raw_text)
        if m:
            data["account_number"] = m.group(1).strip()
            break

    # IBAN
    iban_match = _IBAN_PATTERN.search(raw_text)
    if iban_match:
        data["iban"] = iban_match.group(1).strip().replace(" ", "")

    # BIC
    bic_match = _BIC_PATTERN.search(raw_text)
    if bic_match:
        data["bic"] = bic_match.group(1)

    # Account type
    low_text = raw_text.lower()
    for acct_type in [
        "savings account",
        "current account",
        "checking account",
        "credit card",
        "sparkonto",
        "girokonto",
        "текущий счет",
        "сберегательный счет",
    ]:
        if acct_type in low_text:
            data["account_type"] = acct_type.title()
            break

    # Currency
    _extract_currency(raw_text, data)
    fc["currency"] = 0.8 if data.get("currency") else 0.0

    # Date (statement date)
    _extract_date_time(raw_text, data, old_gaps)
    if data.get("date"):
        data["document_date"] = data.pop("date")
    fc["document_date"] = 1.0 if data.get("document_date") else 0.0
    data.pop("time", None)

    # Period
    period_match = _PERIOD_PATTERN.search(raw_text)
    if period_match:
        start = _parse_date_dmy(period_match.group(1))
        end = _parse_date_dmy(period_match.group(2))
        if start and end:
            data["period_start"] = start
            data["period_end"] = end
    else:
        # Try to find period from date range pattern without label
        date_range = re.search(
            r"(\d{1,2}/\d{1,2}/\d{4})\s*[-–]\s*(\d{1,2}/\d{1,2}/\d{4})",
            raw_text,
        )
        if date_range:
            start = _parse_date_dmy(date_range.group(1))
            end = _parse_date_dmy(date_range.group(2))
            if start and end:
                data["period_start"] = start
                data["period_end"] = end

    # Transactions — parse table rows
    # Buffer for description prefix lines (text before the date+amount line)
    _AMOUNT_IN_LINE = re.compile(r"-?[\d.]+[,]\d{2}")
    _STMT_HEADER_LINE = re.compile(
        r"^(ACCOUNT|DATE|PAGE|CURRENCY|IBAN|BIC|PERIOD|BALANCE|TOTALS?)\s",
        re.IGNORECASE,
    )
    transactions: list[dict[str, Any]] = []
    desc_prefix_lines: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Try to match a transaction line starting with a date
        date_match = re.match(r"^(\d{1,2}/\d{1,2}/\d{4})\s+(.+)", line)
        if date_match:
            txn_date_str = date_match.group(1)
            rest = date_match.group(2)
            txn_date = _parse_date_dmy(txn_date_str)

            # Prepend buffered description prefix
            if desc_prefix_lines:
                prefix = " ".join(desc_prefix_lines)
                rest = prefix + " " + rest
                desc_prefix_lines = []

            # Collect continuation lines (next lines without dates).
            # Collect continuation lines (amounts split from description).
            # Tolerate up to 1 blank line, but after a blank only continue
            # if the next line contains amounts (not description-only text
            # which is likely a prefix for the next transaction).
            full_rest = rest
            blank_count = 0
            while i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if not next_line:
                    blank_count += 1
                    if blank_count > 1:
                        break
                    i += 1
                    continue
                if re.match(r"^\d{1,2}/\d{1,2}/\d{4}", next_line):
                    break
                if _is_total_marker(next_line):
                    break
                # After a blank, only continue if line contains amounts
                if blank_count > 0 and not _AMOUNT_IN_LINE.search(next_line):
                    break
                blank_count = 0
                full_rest += " " + next_line
                i += 1

            # Extract amounts from the combined line
            # Look for debit/credit amounts (European format with comma)
            amounts = re.findall(r"-?[\d.]+[,]\d{2}", full_rest)
            if amounts:
                # Description is text before the first amount
                desc_end = full_rest.find(amounts[0])
                description = full_rest[:desc_end].strip()

                # Parse amounts
                debit = None
                credit = None
                value_date = None

                # Check for value date at end
                vd_match = re.search(r"(\d{1,2}/\d{1,2}/\d{4})\s*$", full_rest)
                if vd_match:
                    value_date = _parse_date_dmy(vd_match.group(1))

                for amt_str in amounts:
                    val = _parse_decimal(amt_str)
                    if val is not None:
                        if val < 0:
                            debit = val
                        elif val > 0:
                            credit = val
                        else:
                            # 0.00 — could be either
                            if credit is None:
                                credit = val

                txn: dict[str, Any] = {"date": txn_date, "description": description}
                if debit is not None:
                    txn["debit"] = debit
                if credit is not None:
                    txn["credit"] = credit
                if value_date:
                    txn["value_date"] = value_date

                transactions.append(txn)

        else:
            # Non-date line: buffer as potential description prefix
            if not line:
                desc_prefix_lines = []  # Reset on blank line
            elif (
                _is_total_marker(line)
                or _is_noise_line(line)
                or _STMT_HEADER_LINE.match(line)
                or _AMOUNT_IN_LINE.search(line)
                or len(line) > 80
            ):
                desc_prefix_lines = []
            else:
                desc_prefix_lines.append(line)

        i += 1

    if transactions:
        data["transactions"] = transactions
    fc["transactions"] = min(1.0, len(transactions) / 3) if transactions else 0.0

    # Totals line
    totals_match = re.search(
        r"TOTALS?\s*:?\s*(-?[\d.,]+)\s+(-?[\d.,]+)", raw_text, re.IGNORECASE
    )
    if totals_match:
        debit_total = _parse_decimal(totals_match.group(1))
        credit_total = _parse_decimal(totals_match.group(2))
        if debit_total is not None:
            data["total_debit"] = abs(debit_total)
        if credit_total is not None:
            data["total_credit"] = credit_total

    fc["language"] = 0.0

    # Compute confidence from core fields
    core_fields = ("institution", "currency", "document_date", "transactions")
    core_signals = [fc[k] for k in core_fields if k in fc]
    confidence = sum(core_signals) / len(core_signals) if core_signals else 0.0

    return ParseResult(
        data=data,
        confidence=round(confidence, 3),
        field_confidence=fc,
        line_item_count=len(transactions),
        needs_llm=True,
    )


# ---------------------------------------------------------------------------
# Minimal parser (warranty, contract)
# ---------------------------------------------------------------------------


def _parse_minimal(raw_text: str, doc_type: str) -> ParseResult:
    """Minimal parsing for complex document types."""
    data: dict[str, Any] = {"document_type": doc_type}
    fc: dict[str, float] = {"full_extraction": 0.0}
    old_gaps: list[str] = []

    # Try to get vendor and date at minimum
    lines = raw_text.split("\n")
    _extract_header(lines, data, old_gaps)
    _extract_date_time(raw_text, data, old_gaps)

    fc["vendor"] = 0.2 if data.get("vendor") else 0.0
    fc["date"] = 0.2 if data.get("date") else 0.0

    confidence = 0.15  # Low base — these types need full LLM
    if data.get("vendor"):
        confidence += 0.05
    if data.get("date"):
        confidence += 0.05

    return ParseResult(
        data=data,
        confidence=round(confidence, 3),
        field_confidence=fc,
        line_item_count=0,
        needs_llm=True,
    )
