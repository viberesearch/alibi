"""Apple Vision text recognition (macOS host OCR engine).

Runs ``VNRecognizeTextRequest`` -- the recognizer behind iPhone Live Text --
through the pyobjc Vision bindings. On Apple silicon it reads a receipt photo
in ~0.2 s (the first call in a process loads the model, ~30 s), with no Ollama
model involved.

Vision returns one observation per text segment, with a bounding box, not
receipt lines. A price printed in the right column is a separate observation
from its item name, so the text is rebuilt into rows from the boxes
(:func:`rebuild_rows`). Photos of receipts are rarely level: a tilt of a few
degrees moves the right column by more than a line height, so rows are grouped
after removing the page slope estimated from the boxes themselves.

Supported recognition languages (macOS 15+) include en, fr, it, de, es, pt, ru,
uk, tr, pl, cs, nl, sv, da, no, fi, ro, zh, ja, ko, th, vi, ar. Greek,
Lithuanian and Kazakh are not supported: Greek text comes out as Latin or
Cyrillic look-alike letters, which the selection policy in
:mod:`alibi.extraction.ocr_select` detects.

The module imports cleanly anywhere; the pyobjc layer is loaded lazily and
:func:`is_available` reports whether it can run (darwin + ``pyobjc-framework-
Vision``, installed with ``uv sync --extra macos``).
"""

from __future__ import annotations

import logging
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

ENGINE_NAME = "apple-vision"

DEFAULT_LANGUAGES = ("ru-RU", "en-US", "de-DE", "tr-TR", "pl-PL")

# Page-slope search range (dy/dx in normalized image units) and step. Hand
# photos of receipts in the 2026-11 batch were tilted by up to ~6 degrees. The
# range stops at 0.10: of the 6 prod photos that chose a slope of 0.09 or more,
# 5 read worse than at slope 0 (the right column shifted by one row).
_MAX_SLOPE = 0.10
_SLOPE_STEP = 0.005

# A chosen slope at least this steep is checked against the slope-0 reading
# (see :func:`best_rows_text`); a level or nearly level page needs no check.
_CHECK_SLOPE = 0.05

# Two observations belong to one row when their de-skewed centres are closer
# than this fraction of the median observation height.
_ROW_TOLERANCE = 0.5


@dataclass(frozen=True)
class Observation:
    """One recognized text segment.

    The box is normalized to the (EXIF-oriented) image, origin top-left, so
    ``y`` grows downwards: ``x``/``y`` is the top-left corner.
    """

    text: str
    confidence: float
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


def is_available() -> bool:
    """True on macOS when the pyobjc Vision bindings can be imported."""
    if sys.platform != "darwin":
        return False
    try:
        import Vision  # noqa: F401
        from Foundation import NSURL  # noqa: F401
    except Exception:
        return False
    return True


def _exif_orientation(image_path: Path) -> int:
    """EXIF orientation tag (1-8; same values as CGImagePropertyOrientation)."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            value = int(img.getexif().get(0x0112, 1))
    except Exception:
        return 1
    return value if 1 <= value <= 8 else 1


def recognize(
    image_path: Path,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
) -> list[Observation]:
    """Run Vision text recognition on an image file.

    Accurate recognition level, language correction off (it "corrects" prices
    and codes into words), EXIF orientation honoured. Raises RuntimeError when
    Vision is unavailable or the request fails.
    """
    if not is_available():
        raise RuntimeError("Apple Vision is not available on this host")

    import objc
    import Vision
    from Foundation import NSURL

    orientation = _exif_orientation(image_path)
    with objc.autorelease_pool():
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)
        request.setRecognitionLanguages_(list(languages))
        url = NSURL.fileURLWithPath_(str(image_path))
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_orientation_options_(
            url, orientation, None
        )
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision request failed: {error}")
        observations: list[Observation] = []
        for obs in request.results() or []:
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            cand = candidates[0]
            box = obs.boundingBox()
            observations.append(
                Observation(
                    text=str(cand.string()),
                    confidence=float(cand.confidence()),
                    x=float(box.origin.x),
                    y=1.0 - float(box.origin.y) - float(box.size.height),
                    w=float(box.size.width),
                    h=float(box.size.height),
                )
            )
    return observations


def estimate_slope(observations: Sequence[Observation]) -> float:
    """Estimate the page baseline slope (dy per unit dx) from the boxes.

    For each candidate slope the box centres are de-skewed (``cy - s * cx``)
    and sorted; the score counts neighbouring pairs that sit on the same line
    (de-skewed centres within a quarter of the median height) without
    overlapping horizontally -- i.e. segments of one row, such as an item name
    and its price. On a level page s = 0 wins; on a tilted page the true slope
    brings the right-column prices next to their names. Ties go to the slope
    closest to zero.
    """
    obs = [o for o in observations if o.h > 0]
    if len(obs) < 4:
        return 0.0
    med_h = statistics.median(o.h for o in obs)
    tol = 0.25 * med_h
    steps = int(round(_MAX_SLOPE / _SLOPE_STEP))
    best_slope, best_score = 0.0, -1
    for i in sorted(range(-steps, steps + 1), key=abs):
        slope = i * _SLOPE_STEP
        ranked = sorted(obs, key=lambda o: o.cy - slope * o.cx)
        score = 0
        for k, a in enumerate(ranked):
            ya = a.cy - slope * a.cx
            for b in ranked[k + 1 : k + 6]:
                if (b.cy - slope * b.cx) - ya > tol:
                    break
                if a.x + a.w <= b.x or b.x + b.w <= a.x:
                    score += 1
        if score > best_score:
            best_slope, best_score = slope, score
    return best_slope


def rebuild_rows(
    observations: Sequence[Observation], slope: float | None = None
) -> list[list[Observation]]:
    """Group observations into receipt rows, left to right within a row.

    Rows are built greedily over the de-skewed vertical centres: an
    observation joins the current row when it is within half a median height
    of the row's mean centre and does not overlap a member horizontally
    (overlap means a second printed line, not a second column).
    """
    obs = [o for o in observations if o.text.strip()]
    if not obs:
        return []
    if slope is None:
        slope = estimate_slope(obs)
    med_h = statistics.median(o.h for o in obs) or 0.01
    tol = _ROW_TOLERANCE * med_h

    def key(o: Observation) -> float:
        return o.cy - slope * o.cx

    rows: list[list[Observation]] = []
    centres: list[float] = []
    for o in sorted(obs, key=key):
        k = key(o)
        if rows and abs(k - centres[-1]) < tol:
            row = rows[-1]
            if all(o.x + o.w <= m.x or m.x + m.w <= o.x for m in row):
                row.append(o)
                centres[-1] = sum(key(m) for m in row) / len(row)
                continue
        rows.append([o])
        centres.append(k)
    return [sorted(r, key=lambda o: o.x) for r in rows]


# "1. 89" / "12 ,50" / "3 . 40": a decimal split by OCR spacing. Only joined
# when the fraction is exactly two digits and no digit, separator, hyphen or
# letter is attached on either side, so dates ("03. 11.26"), number ranges in
# addresses ("1, 10-13") and unit suffixes ("3, 18н") are left alone.
_SPACED_DECIMAL_RE = re.compile(
    r"(?<![\d.,])(\d{1,6}) ?([.,]) ?(\d{2})(?![\d.,:/%-])(?![A-Za-zА-Яа-яЁё])"
)


def normalize_spaced_decimals(line: str) -> str:
    """Join decimals that OCR split with a space ("1. 89" -> "1.89")."""

    def join(m: re.Match[str]) -> str:
        if " " not in m.group(0):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(3)}"

    return _SPACED_DECIMAL_RE.sub(join, line)


# Accented Latin letters glued to the digits that end a segment ("= 159.9ął",
# "54.99ł", "2 390,0îÛîŘ"). Vision produces them where the last digits of a
# right-column amount are faint or sit on a paper curl; no receipt prints a
# letter of this block straight after an amount. The digit they replace is
# lost: the parser recovers a truncated line total from price x quantity.
# Letters only: the block also holds the multiplication and division signs
# (U+00D7, U+00F7), which a qty x price row needs.
_TRAILING_GLYPHS_RE = re.compile(r"(?<=\d)[\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]+$")


def strip_trailing_glyphs(segment: str) -> str:
    """Drop accented Latin letters glued to the final digits of a segment."""
    return _TRAILING_GLYPHS_RE.sub("", segment)


def rows_to_text(
    observations: Sequence[Observation], slope: float | None = None
) -> str:
    """Receipt text from observations: one line per rebuilt row.

    ``slope`` is the page slope for the row rebuild; None estimates it.
    """
    lines = []
    for row in rebuild_rows(observations, slope=slope):
        line = " ".join(strip_trailing_glyphs(o.text.strip()) for o in row)
        lines.append(normalize_spaced_decimals(line))
    return "\n".join(lines)


_AMOUNT_ONLY_RE = re.compile(r"^[^\w\s]?\s*-?\d[\d.,\s]*\d?\s*(?:EUR|€|\$|RUB|₽)?$")


def _orphan_amounts(text: str) -> int:
    """Lines holding only an amount: a label split from its amount by a bad row rebuild."""
    return sum(1 for ln in text.splitlines() if _AMOUNT_ONLY_RE.match(ln.strip()))


def best_rows_text(observations: Sequence[Observation]) -> str:
    """Receipt text at the estimated page slope, or at slope 0 when that reads better.

    The slope estimate counts neighbour pairs on one de-skewed line. On a short,
    right-aligned label/amount layout a wrong slope that moves the whole amount
    column one row down scores about as well as the true slope 0 ("Subtotal
    4.20 / VAT 3.53 / Total 0.67"). For a steep estimate the flat reading is
    built from the same observations (no new Vision call) and the heuristic
    parser's assessment (items, total, items = total, date) decides; ties go to
    slope 0, because a wrongly tilted page loses rows and a level page cannot; but
    on a score tie the reading with fewer amount-only lines wins (a correct
    tilt keeps a label and its amount on one line, a flat reading of a tilted
    page splits them), and only then slope 0.
    """
    obs = [o for o in observations if o.text.strip()]
    slope = estimate_slope(obs) if obs else 0.0
    text = rows_to_text(obs, slope=slope)
    if abs(slope) < _CHECK_SLOPE:
        return text
    flat = rows_to_text(obs, slope=0.0)
    if flat == text:
        return text
    from alibi.extraction.ocr_select import assess_reading

    flat_score = assess_reading(flat).score
    text_score = assess_reading(text).score
    if flat_score > text_score or (
        flat_score == text_score and _orphan_amounts(flat) <= _orphan_amounts(text)
    ):
        logger.info("Vision: slope %.3f read no better than slope 0, using 0", slope)
        return flat
    return text


def configured_languages(value: Any) -> list[str]:
    """Parse a comma-separated language list ("ru-RU,en-US")."""
    if not isinstance(value, str):
        return list(DEFAULT_LANGUAGES)
    langs = [p.strip() for p in value.split(",") if p.strip()]
    return langs or list(DEFAULT_LANGUAGES)


# Non-Latin countries whose script Vision reads with the default languages
# (Cyrillic, ru/uk). Other non-Latin countries (Greek, Georgian, ...) keep the
# existing glm-ocr / fallback-model routing without a Vision pass.
VISION_READABLE_NON_LATIN = frozenset({"RU", "UA", "BY"})


def read_text(
    image_path: Path,
    config: Any = None,
    country: str | None = None,
    non_latin_countries: frozenset[str] | set[str] = frozenset(),
) -> str | None:
    """Vision reading of an image as row text, or None when not usable.

    None when the engine is disabled in config, unavailable on this host, the
    document's country uses a script Vision does not read, or the request
    fails -- callers then keep the glm-ocr path unchanged.
    """
    if config is None:
        from alibi.config import get_config

        config = get_config()
    # `is not True`: a MagicMock config in tests must not switch Vision on.
    if getattr(config, "apple_vision_enabled", False) is not True:
        return None
    cc = (country or "").upper()
    if cc in non_latin_countries and cc not in VISION_READABLE_NON_LATIN:
        return None
    if not is_available():
        return None
    try:
        langs = configured_languages(getattr(config, "apple_vision_languages", None))
        observations = recognize(image_path, langs)
    except Exception as e:
        logger.warning("Apple Vision failed for %s: %s", image_path.name, e)
        return None
    return best_rows_text(observations)
