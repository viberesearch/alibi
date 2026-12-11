"""Choose between two OCR readings of one image (Apple Vision vs glm-ocr).

Both engines fail in different ways. glm-ocr reads Greek and keeps receipt
lines intact, but drops or merges right-column prices and sometimes appends a
hallucinated loop. Apple Vision reads every printed segment (prices included)
but cannot read Greek, Lithuanian or Kazakh letters, and its line structure is
rebuilt from boxes. Neither is better on every document, so each reading is
assessed with the heuristic text parser the pipeline runs next (~2 ms) and a
few text signals, and the better one becomes the main text. The other reading
is kept as a cross-check on the extracted total.

Everything here is pure text logic: no model calls, no pyobjc.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

logger = logging.getLogger(__name__)

# Money amounts: 12.50 / 1 234,50 / 1,234.50 / 1.234,50 / 1'234.50 / -3.00
_MONEY_RE = re.compile(
    r"(?<![\d.,'’])-?\d{1,3}(?:[ \u00a0.,'’]?\d{3})*[.,]\d{2}(?![\d.,])"
)
_GROUP_SEP_RE = re.compile(r"[ \u00a0.,'’](?=\d{3})")

# Whole amounts with optional thousands spacing: 30 140 / 1190
_INT_AMOUNT_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0]?\d{3})*(?!\d)(?![.,]\d)")

# Score weights (see assess_reading). A coarse grid over total 0.5-3,
# reconciled 1-5, date 0.5-1, distinct money lines 0-0.5 and margin 0-2 on the
# 2026-11 batch replay (174 documents) moved the objective by under 4%; the
# total weight mattered most (the total is the field everything downstream
# reconciles against); extra credit for raw money lines did not help and was
# dropped.
WEIGHTS: dict[str, float] = {
    "item": 1.0,
    "total": 3.0,
    "reconciled": 3.0,
    "date": 0.5,
}

# Shorter readings are bad (same floor as ocr.MIN_OCR_CHARS).
MIN_TEXT_CHARS = 30

# Vision must beat glm-ocr by this margin to become the main text; glm-ocr
# keeps receipt lines intact, which the downstream LLM structuring prefers.
VISION_MARGIN = 0.0

# A document whose glm-ocr reading is at least this share Greek letters is a
# Greek document; Vision cannot read Greek, so its reading is not eligible.
GREEK_SHARE = 0.15

# Repetition runs shorter than this are left alone (a receipt may print an
# item block twice).
_MIN_EXCESS_RUN = 4

# A run of repeated lines this long is a loop even when it repeats one line.
_LONG_RUN = 30

# The pipeline flags extractions below this confidence for review
# (pipeline._write_cache); the cross-check boost never lifts one across it.
REVIEW_CONFIDENCE = 0.5

# Non-ASCII Latin letters each Vision language reads. A glm-ocr reading with
# at least _UNCOVERED_MIN letters outside the configured languages' sets
# (Lithuanian ė, į, ų, ū with ru/en, ...) that Vision's reading lacks makes
# Vision ineligible: its item names would lose those letters.
_LANGUAGE_LETTERS: dict[str, str] = {
    "de": "äöüß",
    "fr": "àâæçéèêëîïôœùûüÿ",
    "it": "àèéìíîòóùú",
    "es": "áéíñóúü",
    "pt": "áâãàçéêíóôõú",
    "tr": "çğıöşüâîû",
    "pl": "ąćęłńóśźż",
    "cs": "áčďéěíňóřšťúůýž",
    "nl": "éëïóöü",
    "sv": "åäö",
    "da": "æøå",
    "no": "æøå",
    "nb": "æøå",
    "nn": "æøå",
    "fi": "äöå",
    "ro": "ăâîșțşţ",
}
_UNCOVERED_MIN = 3

# Share of letter tokens that mix Latin and Cyrillic letters ("HДС", "ANOΔ"
# read as "AПOД"); above this the Vision reading is look-alike garbage.
MIXED_TOKEN_SHARE = 0.15


@dataclass
class ReadingAssessment:
    """Quality signals for one OCR reading."""

    text: str
    items: int = 0  # parser line items carrying a price
    total: float | None = None
    reconciled: bool = False  # priced items sum to the total
    has_date: bool = False
    money_lines: int = 0  # DISTINCT lines carrying an amount
    distinct_ratio: float = 1.0  # distinct / non-empty lines
    loop: bool = False  # repetition loop (glm-ocr hallucination)
    greek_share: float = 0.0
    mixed_share: float = 0.0
    score: float = 0.0


@dataclass
class Selection:
    """Outcome of :func:`select_reading`."""

    text: str
    engine: str  # "apple-vision" or the glm-ocr model name
    other_text: str = ""  # the reading not chosen (cross-check source)
    both_bad: bool = False
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)


def _letters_by_script(text: str) -> tuple[int, int, int, int]:
    """(letters, latin, cyrillic, greek) letter counts."""
    latin = cyr = greek = letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        o = ord(ch)
        if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
            greek += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        elif o < 0x0250:
            latin += 1
    return letters, latin, cyr, greek


def greek_share(text: str) -> float:
    letters, _, _, greek = _letters_by_script(text)
    return greek / letters if letters else 0.0


def mixed_script_share(text: str) -> float:
    """Share of letter tokens (3+ letters) that mix Latin and Cyrillic."""
    tokens = [t for t in re.findall(r"[^\W\d_]{3,}", text)]
    if not tokens:
        return 0.0
    mixed = 0
    for t in tokens:
        _, latin, cyr, _ = _letters_by_script(t)
        if latin and cyr:
            mixed += 1
    return mixed / len(tokens)


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lower())


def distinct_ratio(text: str) -> float:
    lines = [_line_key(ln) for ln in text.splitlines() if ln.strip()]
    return len(set(lines)) / len(lines) if lines else 1.0


def is_loop(text: str) -> bool:
    """Repetition loop: many lines, under half of them distinct."""
    lines = [_line_key(ln) for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 30 and len(set(lines)) / len(lines) < 0.5


def amounts_in(text: str, integers: bool = False) -> set[float]:
    """Money amounts in a text, as absolute floats.

    Decimal amounts always ("12.50", "1 234,50"); with ``integers`` also whole
    amounts with optional thousands spacing ("30 140"), as KZ and RU
    receipts print them.
    """
    out: set[float] = set()
    patterns = [_MONEY_RE, _INT_AMOUNT_RE] if integers else [_MONEY_RE]
    for pattern in patterns:
        for m in pattern.finditer(text or ""):
            raw = m.group(0)
            if pattern is _MONEY_RE:  # the last separator is the decimal one
                raw = _GROUP_SEP_RE.sub("", raw[:-3]) + "." + raw[-2:]
            raw = raw.replace(" ", "").replace("\u00a0", "").replace(",", ".")
            try:
                out.add(round(abs(float(raw)), 2))
            except ValueError:
                continue
    return out


def _f(value: Any) -> float | None:
    try:
        return float(value)
    except TypeError, ValueError:
        return None


def assess_reading(text: str, doc_type: str = "receipt") -> ReadingAssessment:
    """Parse a reading with the heuristic parser and score it.

    Score = priced items + 3 for a total + 3 when the priced items sum to it
    + 0.5 for a date; a repetition loop (under half the lines distinct)
    halves it and counts each repeated (name, price) item once. Script signals (Greek share, mixed Latin/Cyrillic tokens) are
    recorded for :func:`select_reading`, which decides eligibility.
    """
    a = ReadingAssessment(text=text or "")
    if not a.text.strip():
        return a
    from alibi.extraction.text_parser import parse_ocr_text

    try:
        data = parse_ocr_text(a.text, doc_type=doc_type or "receipt").data
    except Exception as e:  # parser bugs must not break OCR
        logger.debug("assess_reading: parser failed: %s", e)
        data = {}
    a.loop = is_loop(a.text)
    rows = [
        (i.get("name") or i.get("description") or "", _f(i.get("total_price")))
        for i in data.get("line_items") or []
    ]
    if a.loop:
        # A loop repeats the same rows: count each (name, price) once, so the
        # repetitions cannot outscore a clean reading of the receipt.
        rows = list(dict.fromkeys(rows))
    priced = [p for _, p in rows if p is not None]
    a.items = len(priced)
    a.total = _f(data.get("total"))
    if a.total and priced:
        a.reconciled = abs(sum(priced) - a.total) <= max(0.011, 0.005 * a.total)
    a.has_date = bool(data.get("date"))
    a.money_lines = len(
        {_line_key(ln) for ln in a.text.splitlines() if _MONEY_RE.search(ln)}
    )
    a.distinct_ratio = distinct_ratio(a.text)
    a.greek_share = greek_share(a.text)
    a.mixed_share = mixed_script_share(a.text)
    w = WEIGHTS
    score = (
        w["item"] * a.items
        + (w["total"] if a.total else 0.0)
        + (w["reconciled"] if a.reconciled else 0.0)
        + (w["date"] if a.has_date else 0.0)
    )
    if a.loop:
        score *= 0.5
    a.score = score
    return a


def is_bad(a: ReadingAssessment, require_content: bool = False) -> bool:
    """A reading that missed the text: empty, too short, or a repetition loop.

    Parse quality is not part of it for glm-ocr: a legible card slip or
    statement the parser cannot structure would not improve with a slower
    OCR model, and today's routing does not send it there either. With
    ``require_content`` (the Vision reading) a reading that parses to no
    item, no total and no date also counts as bad -- a sideways photo
    without EXIF orientation reads as long garbage.
    """
    if len(a.text.strip()) < MIN_TEXT_CHARS or a.loop:
        return True
    return require_content and not (a.items or a.total or a.has_date)


def uncovered_letters(text: str, languages: Sequence[str]) -> set[str]:
    """Non-ASCII Latin letters in ``text`` that no configured language reads.

    Only letters occurring at least ``_UNCOVERED_MIN`` times count.
    """
    covered: set[str] = set()
    for lang in languages:
        covered.update(_LANGUAGE_LETTERS.get(lang.split("-")[0].lower(), ""))
    counts: dict[str, int] = {}
    for ch in text.lower():
        o = ord(ch)
        if ch.isalpha() and 0x00C0 <= o < 0x0250 and ch not in covered:
            counts[ch] = counts.get(ch, 0) + 1
    return {ch for ch, n in counts.items() if n >= _UNCOVERED_MIN}


def trim_hallucinated_tail(glm_text: str, vision_text: str) -> str:
    """Cut glm-ocr repetition loops using the Vision reading as witness.

    glm-ocr sometimes keeps generating after the receipt ends, cycling through
    lines it already wrote (or invented). The k-th occurrence of a line is
    *excess* when k >= 2 and fewer than k Vision rows contain it (as a
    substring, or all of its numbers). A run of consecutive excess lines is
    removed only when it is clearly a loop: a block of two or more lines
    repeated at least twice in the run, or a run of ``_LONG_RUN`` lines. The
    first occurrence of every line is kept, and a receipt that prints an item
    several times keeps it, because Vision sees the repeats too.
    """
    if not glm_text or not vision_text:
        return glm_text
    lines = glm_text.splitlines()
    if len(lines) < 2 * _MIN_EXCESS_RUN:
        return glm_text
    rows = [(_squash(ln), _numbers(ln)) for ln in vision_text.splitlines()]
    rows = [r for r in rows if r[0]]
    witness_cache: dict[str, int] = {}

    def witnesses(line: str) -> int:
        key = _squash(line)
        if key not in witness_cache:
            nums = _numbers(line)
            witness_cache[key] = sum(
                1
                for vk, vnums in rows
                if key == vk
                or (len(key) >= 3 and key in vk)
                or (nums and _is_numeric_line(line) and _contains(vnums, nums))
            )
        return witness_cache[key]

    seen: dict[str, int] = {}
    excess = [False] * len(lines)
    for i, line in enumerate(lines):
        key = _squash(line)
        if not key:
            continue
        seen[key] = seen.get(key, 0) + 1
        k = seen[key]
        if k >= 2 and k > witnesses(line):
            excess[i] = True

    drop = [False] * len(lines)
    i = 0
    while i < len(lines):
        if not excess[i]:
            i += 1
            continue
        j, last = i, i
        run_keys: list[str] = []
        while j < len(lines) and (excess[j] or not lines[j].strip()):
            if excess[j]:
                run_keys.append(_squash(lines[j]))
                last = j
            j += 1
        run, distinct = len(run_keys), len(set(run_keys))
        looping = (distinct >= 2 and run >= 2 * distinct) or run >= _LONG_RUN
        if run >= _MIN_EXCESS_RUN and looping:
            for m in range(i, last + 1):
                drop[m] = True
        i = j
    # The loop is usually cut off mid-line by the output cap: a last line that
    # begins a line of the removed loop ("CARDH") goes with it.
    tail = len(lines) - 1
    while tail >= 0 and not lines[tail].strip():
        tail -= 1
    if tail > 0 and not drop[tail] and drop[tail - 1]:
        key = _squash(lines[tail])
        looped = {_squash(ln) for ln, d in zip(lines, drop) if d}
        if key and any(k.startswith(key) for k in looped):
            drop[tail] = True
    removed = sum(drop)
    if not removed:
        return glm_text
    logger.info("Trimmed %d repeated glm-ocr line(s) not backed by Vision", removed)
    return "\n".join(ln for ln, d in zip(lines, drop) if not d).rstrip()


def _numbers(line: str) -> list[str]:
    return [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", line)]


def _is_numeric_line(line: str) -> bool:
    """A line of numbers (a price column), at most a couple of letters."""
    return sum(ch.isalpha() for ch in line) <= 2


def _contains(have: list[str], need: list[str]) -> bool:
    pool = list(have)
    for n in need:
        if n not in pool:
            return False
        pool.remove(n)
    return True


def _squash(line: str) -> str:
    return re.sub(r"[^\w]+", "", line.lower())


def select_reading(
    glm_text: str,
    vision_text: str,
    glm_engine: str = "glm-ocr",
    doc_type: str = "receipt",
    margin: float = VISION_MARGIN,
    vision_languages: Sequence[str] | None = None,
) -> Selection:
    """Pick the main OCR text for a document from the two readings.

    Vision is not eligible on a Greek document (glm-ocr reads >= GREEK_SHARE
    Greek letters), when its own reading is look-alike garbage
    (>= MIXED_TOKEN_SHARE of tokens mix Latin and Cyrillic), or when glm-ocr
    reads letters of a language Vision is not configured for and Vision's
    reading lacks them. Only an eligible Vision reading is used to trim
    glm-ocr loops (:func:`trim_hallucinated_tail`). Otherwise the higher
    score wins, ties to glm-ocr. ``both_bad`` asks the caller for the
    fallback model.
    """
    from alibi.extraction.apple_vision import DEFAULT_LANGUAGES, ENGINE_NAME

    glm_text = glm_text or ""
    vision_text = vision_text or ""
    langs = list(vision_languages or DEFAULT_LANGUAGES)
    reasons: list[str] = []
    vision_ok = bool(vision_text.strip())
    g_greek = greek_share(glm_text)
    uncovered = uncovered_letters(glm_text, langs) - set(vision_text.lower())
    if g_greek >= GREEK_SHARE:
        vision_ok = False
        reasons.append(f"greek {g_greek:.2f}: vision cannot read Greek")
    elif mixed_script_share(vision_text) >= MIXED_TOKEN_SHARE:
        vision_ok = False
        reasons.append("vision mixed-script tokens")
    elif uncovered:
        vision_ok = False
        reasons.append(
            f"letters outside vision languages: {''.join(sorted(uncovered))}"
        )

    if vision_ok:
        glm_text = trim_hallucinated_tail(glm_text, vision_text)
    g = assess_reading(glm_text, doc_type)
    v = assess_reading(vision_text, doc_type)
    both_bad = is_bad(g) and (not vision_ok or is_bad(v, require_content=True))
    use_vision = vision_ok and v.score > g.score + margin
    reasons.append(f"score glm={g.score:.2f} vision={v.score:.2f}")
    scores = {"glm": round(g.score, 2), "vision": round(v.score, 2)}
    if use_vision:
        return Selection(
            text=v.text,
            engine=ENGINE_NAME,
            other_text=glm_text,
            both_bad=both_bad,
            reasons=reasons,
            scores=scores,
        )
    return Selection(
        text=glm_text,
        engine=glm_engine,
        other_text=v.text if vision_ok else "",
        both_bad=both_bad,
        reasons=reasons,
        scores=scores,
    )


# Lines that print the document total, in the batch's languages.
_TOTAL_LINE_RE = re.compile(
    r"итог|всего|к оплате|сумма|total|summe|gesamt|toplam|razem|suma|"
    r"σύνολο|συνολο|kokku|iš viso|is viso|amount|betrag",
    re.IGNORECASE,
)


# A VAT or subtotal row: its amounts are parts of the total, never the total
# (a shifted amount column reads "Total 0.67", the VAT amount, and the other
# reading's "VAT1 19.00% 0.67" must not confirm it).
_TAX_SUMMARY_LINE_RE = re.compile(
    r"\b(?:vat\d*|tax|sub\s*-?\s*total|net)\b|ндс|φπα|μερικ", re.IGNORECASE
)


# A "total" word that is not a subtotal or net total.
_GROSS_TOTAL_WORD_RE = re.compile(
    r"(?<!sub)(?<!sub-)(?<!sub )(?<!net )"
    r"(?:total|итого|итог|всего|σύνολο|συνολο|toplam|gesamt|summe)\b",
    re.IGNORECASE,
)


def _decimal_total_on_line(line: str, t: float) -> bool:
    """``t`` as a decimal amount on a line, other than a VAT or subtotal part.

    A VAT row never confirms a total, but a total line that mentions VAT
    ("TOTAL INCL. VAT 25.00", "Total (VAT incl.) 25.00") does: the amount
    right after its "total" word counts.
    """
    if t not in amounts_in(line):
        return False
    if not _TAX_SUMMARY_LINE_RE.search(line):
        return True
    word = _GROSS_TOTAL_WORD_RE.search(line)
    first = _MONEY_RE.search(line, word.end()) if word else None
    return bool(first and t in amounts_in(first.group(0)))


def contains_total(text: str, total: float) -> bool:
    """True when ``total`` appears in ``text`` as an amount.

    A decimal form ("1170.00", "1 170,00") anywhere counts. A whole number
    without decimals ("30 140") counts only on a total-like line, so a time
    ("15:05") or a date ("12/03/2026") never matches.
    """
    t = round(abs(total), 2)
    if any(_decimal_total_on_line(ln, t) for ln in text.splitlines()):
        return True
    if not float(t).is_integer():
        return False
    return any(
        t in amounts_in(_strip_dates_times(ln), integers=True)
        for ln in text.splitlines()
        if _TOTAL_LINE_RE.search(ln)
    )


def _strip_dates_times(line: str) -> str:
    """Blank out dates, times and percentages (\"НДС 22%\")."""
    line = re.sub(r"\d{1,4}[./:-]\d{1,2}(?:[./:-]\d{1,4})*", " ", line)
    return re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", line)


def cross_check_total(
    total: Any,
    other_text: str,
    doc_type: str = "receipt",
    kept_text: str | None = None,
) -> str | None:
    """Compare the extracted total with the other OCR reading.

    Returns "agree" when the other reading contains the total as an amount
    (:func:`contains_total`), "disagree" when the other reading parses to a
    different total and does not contain this one, None when there is
    nothing to compare. With ``kept_text``, an agreeing pair where the other
    reading carries at least ``PARTIAL_MIN_GAPS`` header fields (date, tax id,
    total line) the kept one lacks is "partial": the kept reading is cut off,
    so agreeing on one amount proves little.
    """
    t = _f(total)
    if t is None or not t or not (other_text or "").strip():
        return None
    if contains_total(other_text, t):
        if kept_text and len(coverage_gaps(kept_text, other_text)) >= PARTIAL_MIN_GAPS:
            return "partial"
        return "agree"
    other = assess_reading(other_text, doc_type)
    if other.total is not None and abs(other.total - t) > 0.011:
        return "disagree"
    return None


# A tax-id label followed by digits (VAT / TIN / ΑΦΜ / ИНН / БИН), or a bare
# VAT-shaped token (two-letter country prefix, 8-12 digits, optional letter).
_TAX_ID_RE = re.compile(
    r"(?:vat|tax\s*id|tin|αφμ|φπα|инн|бин|иин)\b[^\n\d]{0,12}[A-Za-z]{0,3}\s?\d{6,}"
    r"|\b[A-Z]{2}\d{8,12}[A-Z]?\b|\b\d{8}[A-Z]\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}\b"
)
# Minimum header fields one reading must lack before it is 'partial'.
PARTIAL_MIN_GAPS = 2


def header_fields(text: str) -> set[str]:
    """Header and footer facts a reading carries: date, tax id, total line."""
    found: set[str] = set()
    if _DATE_RE.search(text or ""):
        found.add("date")
    if _TAX_ID_RE.search(text or ""):
        found.add("tax_id")
    if any(
        _TOTAL_LINE_RE.search(ln) and _MONEY_RE.search(ln)
        for ln in (text or "").splitlines()
    ):
        found.add("total_line")
    return found


def coverage_gaps(kept: str, other: str) -> set[str]:
    """Header fields the other reading has and the kept reading lacks.

    A reading cut off at the top or bottom (a crop that lost the vendor block
    and the total box) still contains the total amount on a payment line, so
    the total cross-check alone calls it 'agree'.
    """
    return header_fields(other) - header_fields(kept)
