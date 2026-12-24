"""Stage 1: OCR extraction using a lightweight vision model (glm-ocr).

Converts document images to raw text via a fast OCR model. No structured
extraction happens here — just faithful text transcription.

Four-tier retry strategy for robust text extraction:
1. Normal OCR with primary model
2. Enhanced preprocessing (contrast + sharpen)
2.5. Rotation detection (180°, 90° CW, 90° CCW) for rotated scans
3. Fallback model (ALIBI_OLLAMA_OCR_FALLBACK_MODEL, e.g. qwen4:35b-a3b) for non-Latin scripts

For extreme aspect ratio images (>3:1), slices into overlapping bands,
OCRs each band, and concatenates the text.
"""

import base64
import difflib
import tempfile
import io
import logging
import math
import re
from pathlib import Path
from typing import Any, cast

import httpx

from alibi.config import get_config
from alibi.extraction.prompts import OCR_PROMPT
from alibi.extraction.vision import (
    EXTREME_ASPECT_RATIO,
    VisionExtractionError,
    _create_image_bands,
    _needs_slicing,
)
from alibi.utils.retry import with_retry

logger = logging.getLogger(__name__)

# Retry on transient Ollama errors
_RETRY_EXCEPTIONS = (httpx.TimeoutException, httpx.ConnectError)

# Minimum chars of OCR output before we consider it a success.
MIN_OCR_CHARS = 30

# A repeating pass is at least this many lines (an item bought twice is not one).
_MIN_PERIOD_LINES = 4

# Countries where the primary script is non-Latin.
# When folder context indicates these, use fallback model directly.
NON_LATIN_COUNTRIES: set[str] = {
    "GR",  # Greece (Greek)
    "RU",  # Russia (Cyrillic)
    "UA",  # Ukraine (Cyrillic)
    "BG",  # Bulgaria (Cyrillic)
    "RS",  # Serbia (Cyrillic)
    "MK",  # North Macedonia (Cyrillic)
    "BY",  # Belarus (Cyrillic)
    "GE",  # Georgia (Georgian)
    "AM",  # Armenia (Armenian)
    "CN",  # China (CJK)
    "JP",  # Japan (CJK)
    "KR",  # South Korea (Hangul)
    "TH",  # Thailand (Thai)
    "IL",  # Israel (Hebrew)
    "SA",  # Saudi Arabia (Arabic)
    "AE",  # UAE (Arabic)
    "EG",  # Egypt (Arabic)
}

# Default max image dimension for OCR. 1008 is the sweet spot:
# 2.7x faster than 1344 with equal or better parser confidence.
OCR_MAX_DIM = 1008

# Rotation candidates for auto-rotation detection (PIL CCW degrees).
# 180° first (upside-down most common), then 90° CW, then 90° CCW.
_ROTATION_CANDIDATES = [180, 270, 90]

# Max OCR output length (chars) before truncation. Prevents hallucination bloat.
_MAX_OCR_LEN = 10_000

# Minimum repetitions to consider a phrase as hallucinated.
_HALLUCINATION_REPEAT_THRESHOLD = 5

# Money-bearing line pattern. A correctly oriented receipt has many DISTINCT
# priced lines; a sideways scan garbles the price column and glm-ocr
# hallucination loops produce few distinct ones. Used to score orientation.
_MONEY_LINE_RE = re.compile(r"-?\d[\d.,]*[.,]\d{2}(?!\d)")


def _exif_transpose(img: "Any") -> "Any":
    """Apply EXIF orientation so camera-rotated photos are upright before OCR.

    Phones store rotation in EXIF rather than re-encoding the pixels; honouring
    it here corrects the most common real-world mis-orientation for free (no
    extra OCR pass). Returns the input unchanged if it carries no orientation.
    """
    from PIL import ImageOps

    try:
        return ImageOps.exif_transpose(img)
    except Exception:
        return img


# _paper_box: runs of paper-bright rows/columns this far apart (share of the
# axis) are one run (a dithered header band or a table-header box splits the
# paper); text outside the core run is kept up to this far beyond it.
_BOX_BRIDGE = 0.06
# Row/column share that counts as paper (core) and as paper edge with text.
_BOX_CORE = 0.3
_BOX_EDGE = 0.18


def _otsu(values: list[int]) -> int:
    """Otsu threshold of 8-bit grey values (the split with the widest class gap)."""
    hist = [0] * 256
    for v in values:
        hist[v] += 1
    total = len(values)
    sum_all = sum(i * h for i, h in enumerate(hist))
    best, w0, sum0, thr = -1.0, 0, 0, 128
    for t in range(256):
        w0 += hist[t]
        if not w0:
            continue
        w1 = total - w0
        if not w1:
            break
        sum0 += t * hist[t]
        m0, m1 = sum0 / w0, (sum_all - sum0) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best:
            best, thr = var, t
    return thr


def _paper_box(img: "Any") -> tuple[int, int, int, int] | None:
    """Bounding box of the bright paper region of a receipt photo.

    Thresholds a downscaled grayscale copy (Otsu, so a shadowed part of the
    paper still counts as paper) and takes the longest run of bright columns,
    then of bright rows inside it, plus a 2% margin. Runs separated by a gap
    under ``_BOX_BRIDGE`` of the axis are one run (a grey band printed on the
    receipt must not split it), and the run grows over adjacent rows or
    columns that still hold text, so printed text is never left outside the
    crop. Returns None when the paper already fills most of the frame (nothing
    to gain) or no bright region is found. Cropping the table / hand around a
    receipt lets the model spend its pixels on the text.
    """
    small = img.convert("L").resize((max(1, img.width // 8), max(1, img.height // 8)))
    sw, sh = small.size
    px = list(small.tobytes())
    thr = max(100, min(_otsu(px), 180))
    bright = [1 if v > thr else 0 for v in px]

    def span(fracs: list[float]) -> tuple[int, int] | None:
        n = len(fracs)
        bridge = max(1, int(_BOX_BRIDGE * n))
        runs: list[list[int]] = []
        for i, f in enumerate(fracs):
            if f > _BOX_CORE:
                if runs and i - runs[-1][1] <= bridge:
                    runs[-1][1] = i + 1
                else:
                    runs.append([i, i + 1])
        if not runs:
            return None
        start, end = max(runs, key=lambda r: r[1] - r[0])
        # Text beyond the core run: grow over rows/columns with some paper.
        misses = 0
        i = start - 1
        while i >= 0 and misses <= bridge // 2:
            misses = 0 if fracs[i] > _BOX_EDGE else misses + 1
            if misses == 0:
                start = i
            i -= 1
        misses = 0
        i = end
        while i < n and misses <= bridge // 2:
            misses = 0 if fracs[i] > _BOX_EDGE else misses + 1
            if misses == 0:
                end = i + 1
            i += 1
        return start, end

    cols = [sum(bright[y * sw + x] for y in range(sh)) / sh for x in range(sw)]
    xs = span(cols)
    if xs is None:
        return None
    x0, x1 = xs
    rows = [sum(bright[y * sw + x0 : y * sw + x1]) / (x1 - x0) for y in range(sh)]
    ys = span(rows)
    if ys is None:
        return None
    y0, y1 = ys
    if (x1 - x0) * (y1 - y0) > 0.9 * sw * sh:
        return None
    pad = 0.02
    return (
        max(0, int((x0 / sw - pad) * img.width)),
        max(0, int((y0 / sh - pad) * img.height)),
        min(img.width, int((x1 / sw + pad) * img.width)),
        min(img.height, int((y1 / sh + pad) * img.height)),
    )


def _prepare_image_for_ocr(
    image_path: Path, max_dim: int = OCR_MAX_DIM, crop: bool = False
) -> bytes:
    """Resize image for OCR. No dimension jitter needed (glm-ocr has no GGML bug).

    With ``crop`` the photo is first cut to the paper region (``_paper_box``).
    Returns JPEG bytes. Falls back to raw file bytes if PIL fails.
    """
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 200_000_000

    try:
        with Image.open(image_path) as raw_img:
            result: Image.Image = _exif_transpose(raw_img)
            if crop:
                box = _paper_box(result)
                if box is not None:
                    result = result.crop(box)
            w, h = result.width, result.height
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                w = int(w * scale)
                h = int(h * scale)

            result = result.resize((w, h), Image.LANCZOS)  # type: ignore[attr-defined]

            if result.mode in ("RGBA", "P"):
                result = result.convert("RGB")

            buf = io.BytesIO()
            result.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
    except Exception as e:
        logger.debug(f"PIL could not process {image_path.name}: {e}, using raw bytes")
        return image_path.read_bytes()


def _prepare_image_enhanced(image_path: Path, max_dim: int = OCR_MAX_DIM) -> bytes:
    """Prepare image with enhanced preprocessing for OCR retry.

    Applies contrast boost and sharpening to improve OCR on faded/blurry docs.
    """
    from PIL import Image, ImageEnhance, ImageFilter

    Image.MAX_IMAGE_PIXELS = 200_000_000

    try:
        with Image.open(image_path) as raw_img:
            result: Image.Image = _exif_transpose(raw_img)
            w, h = result.width, result.height
            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                w = int(w * scale)
                h = int(h * scale)

            result = result.resize((w, h), Image.LANCZOS)  # type: ignore[attr-defined]

            if result.mode in ("RGBA", "P"):
                result = result.convert("RGB")

            # Enhance contrast (+20%) and sharpen
            result = ImageEnhance.Contrast(result).enhance(1.2)
            result = result.filter(ImageFilter.SHARPEN)

            buf = io.BytesIO()
            result.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
    except Exception as e:
        logger.debug(f"Enhanced prep failed for {image_path.name}: {e}")
        return _prepare_image_for_ocr(image_path, max_dim)


def _prepare_rotated_image(
    image_path: Path, degrees: int, max_dim: int = OCR_MAX_DIM
) -> bytes:
    """Prepare a rotated copy of an image for OCR.

    Uses PIL transpose for exact 90-degree rotations (faster than rotate).
    Image is resized and converted to JPEG bytes in memory — the original
    file on disk is never modified.

    Args:
        image_path: Path to the source image.
        degrees: Rotation in degrees (90, 180, 270 — PIL CCW convention).
        max_dim: Maximum dimension after rotation.

    Returns:
        JPEG bytes of the rotated, resized image.
    """
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 200_000_000

    _TRANSPOSE_MAP = {
        90: Image.Transpose.ROTATE_90,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }

    with Image.open(image_path) as raw_img:
        # EXIF-correct first so the explicit sweep rotation is applied on top of
        # the upright base (sweep degrees are relative to EXIF-corrected upright).
        result: Image.Image = _exif_transpose(raw_img)
        transpose_method = _TRANSPOSE_MAP.get(degrees)
        if transpose_method is not None:
            result = result.transpose(transpose_method)
        else:
            result = result.rotate(degrees, expand=True)

        w, h = result.width, result.height
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            w = int(w * scale)
            h = int(h * scale)

        result = result.resize((w, h), Image.LANCZOS)  # type: ignore[attr-defined]

        if result.mode in ("RGBA", "P"):
            result = result.convert("RGB")

        buf = io.BytesIO()
        result.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def _coherence_and_noise(text: str) -> tuple[float, float]:
    """Return (script_coherence, symbol_noise_ratio) for an OCR result.

    coherence = fraction of letters belonging to the single dominant script —
    a garbled / mis-oriented scan mixes scripts, dropping this. noise =
    fraction of non-space characters that are neither alphanumeric nor common
    receipt punctuation, which a sideways scan inflates with stray marks.
    """
    from collections import Counter

    from alibi.normalizers.language import _get_unicode_script

    scripts: Counter[str] = Counter()
    non_space = 0
    noise = 0
    for ch in text:
        if ch.isspace():
            continue
        non_space += 1
        if ch.isalpha():
            scripts[_get_unicode_script(ch)] += 1
        elif not (ch.isdigit() or ch in ".,€$£%-/:()x*X·"):
            noise += 1

    letters = sum(scripts.values())
    coherence = (scripts.most_common(1)[0][1] / letters) if letters else 1.0
    noise_ratio = (noise / non_space) if non_space else 0.0
    return coherence, noise_ratio


def _distinct_money_lines(text: str) -> int:
    """Count DISTINCT money-bearing lines.

    Using distinct lines neutralizes glm-ocr hallucination loops, which repeat
    one priced line thousands of times and would otherwise inflate a raw count.
    """
    return len({ln.strip() for ln in text.splitlines() if _MONEY_LINE_RE.search(ln)})


def _ocr_quality_score(text: str) -> float:
    """Heuristic OCR-quality score, used to pick the best orientation.

    Built from the count of DISTINCT priced lines (the dominant signal: more
    legible items == better orientation, robust to hallucination loops) plus a
    script-coherence tiebreaker. Hallucination cleaning is applied first.
    """
    if not text or len(text) < MIN_OCR_CHARS:
        return 0.0
    cleaned = _clean_ocr_hallucinations(text)
    coherence, _ = _coherence_and_noise(cleaned)
    return _distinct_money_lines(cleaned) + coherence


def _orientation_suspect(text: str) -> bool:
    """True when an OCR result looks mis-oriented and warrants a rotation sweep.

    Fires on short reads and on script-incoherent / symbol-noisy reads — the
    signature of a sideways or upside-down scan. A clean upright receipt (one
    dominant script, little symbol noise) is NOT flagged, so the expensive
    4-way sweep is skipped for the common case. Coherent-but-incomplete reads
    are left for the downstream coverage/confidence cloud escalation instead.
    """
    if not text or len(text) < MIN_OCR_CHARS:
        return True
    coherence, noise = _coherence_and_noise(text)
    return coherence < 0.6 or noise > 0.2


def _try_rotations(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    min_chars: int = MIN_OCR_CHARS,
    base_text: str = "",
) -> tuple[str | None, int | None]:
    """Run a scored 4-way 90-degree orientation sweep.

    OCRs the 90° / 180° / 270° rotations and scores each (plus the supplied
    upright ``base_text``) with ``_ocr_quality_score``. Returns the
    best-scoring rotation as ``(text, degrees)`` when it beats the upright
    baseline, else ``(None, None)``. Scoring by distinct priced lines means a
    glm-ocr hallucination loop (which inflates raw length / line counts) never
    wins over a genuinely legible orientation.

    Args:
        image_path: Path to the image file.
        model: OCR model name.
        ollama_url: Ollama API URL.
        timeout: Per-request timeout in seconds.
        min_chars: Retained for signature compatibility (unused).
        base_text: The upright (0°) OCR result to beat.

    Returns:
        (text, degrees) if a rotation scored higher than the baseline,
        (None, None) otherwise. Degrees is the correction in PIL CCW convention.
    """
    best_text = base_text
    best_score = _ocr_quality_score(base_text)
    best_deg: int | None = None

    for degrees in (90, 180, 270):
        try:
            rotated_bytes = _prepare_rotated_image(image_path, degrees)
            text = _ocr_band_bytes(rotated_bytes, model, ollama_url, timeout)
        except (VisionExtractionError, Exception) as e:
            logger.debug(f"Rotation {degrees}° OCR failed: {e}")
            continue

        score = _ocr_quality_score(text)
        if score > best_score:
            best_text, best_score, best_deg = text, score, degrees

    if best_deg is not None:
        return best_text, best_deg
    return None, None


@with_retry(max_attempts=3, base_delay=2.0, exceptions=_RETRY_EXCEPTIONS)
def _call_ollama_ocr(
    ollama_url: str,
    model: str,
    prompt: str,
    image_b64: str,
    timeout: float,
) -> dict[str, Any]:
    """Call Ollama API with a single image for OCR."""
    config = get_config()
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "images": [image_b64],
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_ctx": config.ollama_num_ctx,
                        "num_predict": config.ollama_ocr_num_predict,
                    },
                },
            )
            response.raise_for_status()
        return cast(dict[str, Any], response.json())
    except httpx.HTTPStatusError as e:
        raise VisionExtractionError(f"OCR HTTP error: {e.response.status_code}") from e
    except httpx.RequestError as e:
        if isinstance(e, (httpx.TimeoutException, httpx.ConnectError)):
            raise  # Re-raise for retry
        raise VisionExtractionError(f"OCR request failed: {e}") from e


def ocr_image(
    image_path: Path,
    model: str | None = None,
    ollama_url: str | None = None,
    timeout: float = 60.0,
) -> str:
    """Run OCR on a single image and return raw text.

    For extreme aspect ratio images, slices into bands and concatenates.

    Args:
        image_path: Path to the image file.
        model: OCR model name (defaults to config.ollama_ocr_model).
        ollama_url: Ollama API URL (defaults to config).
        timeout: Per-request timeout in seconds.

    Returns:
        Raw OCR text.

    Raises:
        VisionExtractionError: If OCR fails.
    """
    if not image_path.exists():
        raise VisionExtractionError(f"Image file not found: {image_path}")

    config = get_config()
    model = model or config.ollama_ocr_model
    ollama_url = ollama_url or config.ollama_url

    # Check for extreme aspect ratio — slice if needed
    try:
        from PIL import Image as _PILImage

        with _PILImage.open(image_path) as _img:
            if _needs_slicing(_img.width, _img.height):
                logger.info(
                    f"Extreme aspect ratio ({_img.width}x{_img.height}) "
                    f"for {image_path.name}, using sliced OCR"
                )
                return _ocr_sliced(image_path, model, ollama_url, timeout)
    except VisionExtractionError:
        raise
    except Exception:
        pass  # PIL failed, try direct OCR

    return _ocr_single(image_path, model, ollama_url, timeout)


class OcrPartialError(VisionExtractionError):
    """Only part of the image was read; ``text`` holds what was read.

    ``overlapped`` says the text joins tiles through an overlap merge.
    """

    def __init__(self, message: str, text: str = "", overlapped: bool = False) -> None:
        super().__init__(message)
        self.text = text
        self.overlapped = overlapped


class OcrTruncatedError(OcrPartialError):
    """The model stopped at the output cap, so ``text`` is only a partial read."""


def _check_truncated(result: dict[str, Any], text: str) -> None:
    """Raise OcrTruncatedError when the response stopped at ``num_predict``.

    qwen3-vl always reasons before it answers and the reasoning also counts
    against ``num_predict``; on a long receipt the cap is spent before the
    answer is complete (or started), and the partial text looks like a
    legitimate short receipt.
    """
    if result.get("done_reason") == "length":
        raise OcrTruncatedError(
            "OCR output hit the token cap (partial read)", text=text
        )


def _ocr_single(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    enhanced: bool = False,
    max_dim: int = OCR_MAX_DIM,
    crop: bool = False,
    strict: bool = False,
) -> str:
    """OCR a single image (no slicing).

    With ``strict`` a response cut off at the output cap raises
    OcrTruncatedError (carrying the partial text) instead of being returned.
    """
    if enhanced:
        image_bytes = _prepare_image_enhanced(image_path)
    else:
        image_bytes = _prepare_image_for_ocr(image_path, max_dim=max_dim, crop=crop)

    image_b64 = base64.b64encode(image_bytes).decode()

    try:
        result = _call_ollama_ocr(ollama_url, model, OCR_PROMPT, image_b64, timeout)
    except (httpx.TimeoutException, httpx.ConnectError) as e:
        raise VisionExtractionError(
            f"OCR failed after retries for {image_path.name}: {e}"
        ) from e

    if "error" in result:
        raise VisionExtractionError(f"OCR error: {result['error']}")

    text: str = result.get("response", "").strip()
    logger.debug(f"OCR {image_path.name}: {len(text)} chars")
    if strict:
        _check_truncated(result, text)
    return text


def _ocr_band_bytes(
    band_bytes: bytes,
    model: str,
    ollama_url: str,
    timeout: float,
    strict: bool = False,
) -> str:
    """OCR a single band (already JPEG bytes). ``strict`` as in _ocr_single."""
    image_b64 = base64.b64encode(band_bytes).decode()

    try:
        result = _call_ollama_ocr(ollama_url, model, OCR_PROMPT, image_b64, timeout)
    except (httpx.TimeoutException, httpx.ConnectError) as e:
        raise VisionExtractionError(f"OCR band failed after retries: {e}") from e

    if "error" in result:
        raise VisionExtractionError(f"OCR band error: {result['error']}")

    text: str = result.get("response", "").strip()
    if strict:
        _check_truncated(result, text)
    return text


def _ocr_sliced(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
) -> str:
    """OCR an extreme aspect ratio image by slicing into bands.

    Creates overlapping bands, OCRs each, concatenates text with separators.
    """
    bands = _create_image_bands(image_path)
    logger.info(f"Sliced {image_path.name} into {len(bands)} bands for OCR")

    texts: list[str] = []
    for i, band_bytes in enumerate(bands):
        try:
            text = _ocr_band_bytes(band_bytes, model, ollama_url, timeout)
            if text:
                texts.append(text)
            logger.debug(f"OCR band {i}: {len(text)} chars")
        except VisionExtractionError as e:
            logger.warning(f"OCR band {i} failed: {e}")

    if not texts:
        raise VisionExtractionError(
            f"All {len(bands)} OCR bands failed for {image_path}"
        )

    return "\n".join(texts)


def _is_non_latin(text: str, threshold: float = 0.3) -> bool:
    """Check if text contains a significant proportion of non-Latin characters.

    Args:
        text: OCR output text.
        threshold: Minimum ratio of non-Latin letters to trigger True.

    Returns:
        True if non-Latin script characters exceed threshold.
    """
    if not text:
        return False

    from alibi.normalizers.language import _get_unicode_script

    letter_count = 0
    non_latin_count = 0

    for char in text:
        if char.isspace() or char.isdigit() or not char.isalpha():
            continue
        letter_count += 1
        script = _get_unicode_script(char)
        if script != "LATIN":
            non_latin_count += 1

    if letter_count == 0:
        return False

    return (non_latin_count / letter_count) >= threshold


def _clean_ocr_hallucinations(text: str) -> str:
    """Remove repeated lines/phrases that indicate OCR hallucination.

    Some vision models (notably glm-ocr) occasionally emit thousands of
    repeated words or phrases on complex documents. This function detects
    and collapses such repetitions to keep the OCR text usable.
    """
    lines = text.split("\n")
    if len(lines) <= 20:
        return text

    # Count consecutive duplicate lines
    cleaned: list[str] = []
    prev = None
    dup_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped == prev and stripped:
            dup_count += 1
            if dup_count < _HALLUCINATION_REPEAT_THRESHOLD:
                cleaned.append(line)
            elif dup_count == _HALLUCINATION_REPEAT_THRESHOLD:
                logger.warning(
                    "OCR hallucination detected: line %r repeated %d+ times, truncating",
                    stripped[:50],
                    _HALLUCINATION_REPEAT_THRESHOLD,
                )
        else:
            prev = stripped
            dup_count = 0
            cleaned.append(line)

    result = "\n".join(cleaned)

    # Hard truncation safety net
    if len(result) > _MAX_OCR_LEN:
        logger.warning(
            "OCR output too long (%d chars), truncating to %d",
            len(result),
            _MAX_OCR_LEN,
        )
        result = result[:_MAX_OCR_LEN]

    return result


# Tokens compared between overlapping tiles: numbers and words.
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+")
# Latin letters that read like Cyrillic ones (НДС is read as HДC or HAC).
_CONFUSABLES = str.maketrans("abcehkmoptxy", "авсенкмортху")
# Share of the matched span (in either tile) that must be matched tokens.
_MERGE_MIN_DENSITY = 0.6


def _tokens(lines: list[str]) -> tuple[list[str], list[int]]:
    """Tokens of ``lines`` (ignoring line breaks) and the line of each token.

    A separator row (``--------``, ``****``) has no words or numbers; it is
    one token made of its characters, so rows of dashes match each other.
    """
    tokens: list[str] = []
    line_of: list[int] = []
    for n, line in enumerate(lines):
        found = _TOKEN_RE.findall(line.lower().translate(_CONFUSABLES))
        if not found:
            found = ["".join(sorted(set(line.replace(" ", ""))))]
        for tok in found:
            tokens.append(tok.replace(",", "."))
            line_of.append(n)
    return tokens, line_of


def _overlap_cut(
    prev: list[str], lines: list[str], expected: float | None
) -> tuple[int, int] | None:
    """Where to join ``prev`` and the next tile's ``lines``.

    Returns ``(keep_prev, skip_next)``: keep the first ``keep_prev`` lines of
    ``prev`` and drop the first ``skip_next`` lines of ``lines``; None when no
    overlap is found (the texts are then simply joined).

    Each tail of ``prev`` that starts at a line is a candidate overlap. It is
    compared with the head of ``lines`` as token streams (two tiles may break
    the same printed text into lines differently; numbers must match exactly)
    and must be anchored at both edges: the match starts at the first line of
    the candidate and of ``lines`` and reaches the end of ``prev``, each edge
    allowed one cut or garbled line. Candidates rank by fewest skipped edge
    lines, then match density, then closeness to ``expected`` lines (the
    geometric overlap), which decides how many items of an identical run are
    overlap. The join is placed at a line break both tiles share, nearest the
    middle of the overlap: each tile's reading is used where it is farther
    from its own edge, so a line one tile missed near the other's edge is kept.
    """
    from difflib import SequenceMatcher

    a_tok, a_line = _tokens(prev)
    b_tok, b_line = _tokens(lines)
    if not a_tok or not b_tok:
        return None
    b_first = b_line.count(0)
    max_lines = len(prev)
    if expected is not None:
        max_lines = min(max_lines, math.ceil(2 * expected) + 2)
    best: tuple[tuple[float, ...], int, list[tuple[int, int]]] | None = None
    for start in range(len(prev) - 1, len(prev) - 1 - max_lines, -1):
        first_tok = next((i for i, n in enumerate(a_line) if n >= start), None)
        if first_tok is None:
            continue
        ov = a_tok[first_tok:]
        win = b_tok[: 2 * len(ov) + b_first]
        pairs = [
            (first_tok + blk.a + k, blk.b + k)
            for blk in SequenceMatcher(
                None, ov, win, autojunk=False
            ).get_matching_blocks()
            for k in range(blk.size)
        ]
        if len(pairs) < 2 or not any("." in a_tok[i] for i, _ in pairs):
            continue  # words or bare numbers alone may match by chance
        (i0, j0), (i1, j1) = pairs[0], pairs[-1]
        skip_a, skip_b = a_line[i0] - start, b_line[j0]
        if skip_a > 1 or skip_b > 1 or a_line[i1] < len(prev) - 2:
            continue
        density = min(len(pairs) / (i1 - i0 + 1), len(pairs) / (j1 - j0 + 1))
        if density < _MERGE_MIN_DENSITY:
            continue
        n_lines = len(prev) - start
        distance = abs(n_lines - expected) if expected is not None else -n_lines
        key = (skip_a + skip_b, -round(density, 2), distance)
        if best is None or key < best[0]:
            best = (key, start, pairs)
    if best is None:
        return None
    _, start, pairs = best

    def line_end(tok_line: list[int], i: int) -> bool:
        return i + 1 == len(tok_line) or tok_line[i + 1] != tok_line[i]

    shared = [(i, j) for i, j in pairs if line_end(a_line, i) and line_end(b_line, j)]
    middle = start + (len(prev) - start) // 2
    i, j = (
        min(shared, key=lambda p: abs(a_line[p[0]] - middle)) if shared else pairs[-1]
    )
    return a_line[i] + 1, b_line[j] + 1


def _merge_overlapping_texts(texts: list[str], overlap: float | None = None) -> str:
    """Join the OCR text of consecutive overlapping tiles without duplicates.

    The bottom lines of one tile were printed again at the top of the next;
    ``_overlap_cut`` finds where to join them. ``overlap`` is the share of a
    tile's height it shares with the next; times the line count of the upper
    tile it gives the expected number of repeated lines. Used only where a
    tall receipt could not be cut at a blank row (see ``_plan_tiles``).
    """
    merged: list[str] = []
    prev_count = 0
    for text in texts:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        if not merged:
            merged, prev_count = lines, len(lines)
            continue
        expected = None if overlap is None else overlap * prev_count
        cut = _overlap_cut(merged, lines, expected)
        if cut:
            keep_prev, skip_next = cut
            merged = merged[:keep_prev] + lines[skip_next:]
        else:
            merged.extend(lines)
        prev_count = len(lines)
    return "\n".join(merged)


# Tall receipts are cut into tiles at blank rows between text lines. A pixel
# is ink when it is darker than the local paper level by at least
# _INK_MIN_DIFF gray levels and _INK_CONTRAST of that level, so faded print,
# glare and shadow still count. A row is blank when it holds at most
# _GAP_NOISE_SHARE of the width (at least 2) ink pixels more than the
# cleanest rows (2nd percentile; the fringe of a tilted line); a usable gap is at
# least _GAP_MIN_ROWS rows tall and at most _GAP_MAX_WIDTH times the median
# gap (a wider "gap" may hide a line too faint to see).
_INK_MIN_DIFF = 30
_INK_CONTRAST = 0.15
_GAP_NOISE_SHARE = 0.004
_GAP_MIN_ROWS = 3
_GAP_MAX_WIDTH = 4
# Cuts are searched within this share of the tile height around each target.
_GAP_WINDOW = 0.15
# A tile that still hits the output cap is split in two this many times.
_MAX_TILE_SPLITS = 2
# Without a blank row near its middle, a tile is split into halves that keep
# this share of its height each (they overlap by 20% of the tile).
_SPLIT_SHARE = 0.6


def _row_ink(img: "Any") -> list[float]:
    """Ink pixels in each row of ``img``, for finding blank rows between lines.

    The paper level is the 90th percentile of blocks of about 1/20 of the
    width, interpolated, so shadows and glare shift it locally. Pixels on
    paper count as ink when clearly darker than it. Pixels off the paper (a
    dark table, a filled logo or reverse-print bar) count too, minus a slowly
    varying baseline per row: a tilted paper edge darkens every row a little
    and must not hide the gaps. Columns that are ink or off the paper in most
    rows (a straight border, a crease) are left out.
    """
    import numpy as np
    from PIL import Image

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    height, width = gray.shape
    block = max(8, width // 20)
    rows_b, cols_b = -(-height // block), -(-width // block)
    padded = np.pad(
        gray, ((0, rows_b * block - height), (0, cols_b * block - width)), mode="edge"
    )
    blocks = padded.reshape(rows_b, block, cols_b, block).transpose(0, 2, 1, 3)
    paper_blocks = np.percentile(blocks.reshape(rows_b, cols_b, -1), 90, axis=2)
    paper = np.asarray(
        Image.fromarray(paper_blocks.astype(np.float32), mode="F").resize(
            (width, height), Image.BILINEAR  # type: ignore[attr-defined]
        )
    )
    on_paper = paper >= 0.6 * float(np.percentile(paper, 90))
    diff = paper - gray
    text = on_paper & (diff >= np.maximum(_INK_MIN_DIFF, _INK_CONTRAST * paper))
    off = ~on_paper
    keep = (text.mean(axis=0) < 0.5) & (off.mean(axis=0) < 0.5)
    text_rows = text[:, keep].sum(axis=1).astype(np.float64)
    off_rows = off[:, keep].sum(axis=1).astype(np.float64)
    reach = max(3, height // 20)
    padded_off = np.pad(off_rows, reach, mode="edge")
    baseline = np.lib.stride_tricks.sliding_window_view(padded_off, 2 * reach + 1).min(
        axis=1
    )
    return [float(v) for v in text_rows + off_rows - baseline]


def _blank_bands(ink: list[float], width: int) -> list[tuple[int, int]]:
    """Runs of blank rows ``(top, bottom)`` that can separate two text lines.

    A run must be at least ``_GAP_MIN_ROWS`` tall and at most
    ``_GAP_MAX_WIDTH`` times the median run between two lines (the margins at
    the image edges do not count towards the median).
    """
    if not ink:
        return []
    floor = sorted(ink)[len(ink) // 50] + max(2.0, _GAP_NOISE_SHARE * width)
    runs: list[tuple[int, int]] = []
    top: int | None = None
    for y, count in enumerate(ink + [float("inf")]):
        if count <= floor:
            if top is None:
                top = y
        elif top is not None:
            if y - top >= _GAP_MIN_ROWS:
                runs.append((top, y))
            top = None
    inner = sorted(b - t for t, b in runs if t > 0 and b < len(ink))
    if not inner:
        return runs
    limit = _GAP_MAX_WIDTH * inner[len(inner) // 2]
    return [(t, b) for t, b in runs if b - t <= limit]


def _gap_near(
    bands: list[tuple[int, int]], ink: list[float], target: int, window: int
) -> int | None:
    """Cleanest row of the widest blank band within ``window`` rows of ``target``.

    A band rather than a single blank row tolerates a slightly tilted or
    curled receipt, whose lines leave only a few clean rows between them. Ties
    go to the band nearest ``target``; within the band the row with the least
    ink is taken (nearest the band's middle among equals). None when no band
    is in the window.
    """
    best: tuple[tuple[int, float], int, int] | None = None
    for top, bottom in bands:
        lo, hi = max(top, target - window), min(bottom, target + window)
        if hi - lo < _GAP_MIN_ROWS:
            continue
        key = (hi - lo, -abs((lo + hi) / 2 - target))
        if best is None or key > best[0]:
            best = (key, lo, hi)
    if best is None:
        return None
    _, lo, hi = best
    middle = (lo + hi - 1) / 2
    return min(range(lo, hi), key=lambda y: (ink[y], abs(y - middle)))


def _plan_tiles(
    img: "Any", aspect: float, overlap: float
) -> tuple[list[tuple[int, int]], list[bool]]:
    """Row ranges ``(top, bottom)`` that cut a tall image into tiles.

    The image is divided into the fewest equal tiles no taller than
    ``aspect`` times its width; each boundary moves to the widest blank band
    within ``_GAP_WINDOW`` of the tile height, so no text line is cut and the
    tile texts can simply be concatenated. Where no band is found (dense or
    skewed print) the two tiles overlap by ``overlap`` of the tile height and
    their texts are merged. The second list says, per boundary, whether it
    overlaps.
    """
    width, height = img.size
    max_h = max(1, int(width * aspect))
    if height <= max_h:
        return [(0, height)], []
    count = math.ceil(height / max_h)
    tile_h = height / count
    ink = _row_ink(img)
    bands = _blank_bands(ink, width)
    half_overlap = round(tile_h * overlap / 2)
    tops, bottoms, overlaps = [0], [], []
    for k in range(1, count):
        target = round(k * tile_h)
        cut = _gap_near(bands, ink, target, round(_GAP_WINDOW * tile_h))
        if cut is None:
            bottoms.append(min(height, target + half_overlap))
            tops.append(max(0, target - half_overlap))
        else:
            bottoms.append(cut)
            tops.append(cut)
        overlaps.append(cut is None)
    bottoms.append(height)
    return list(zip(tops, bottoms)), overlaps


def _jpeg_bytes_for_tile(tile: "Any", max_dim: int) -> bytes:
    """Resize a tile to at most ``max_dim`` px on its long side and encode it."""
    from PIL import Image

    scale = max_dim / max(tile.size)
    if scale < 1:
        tile = tile.resize(
            (int(tile.width * scale), int(tile.height * scale)),
            Image.LANCZOS,  # type: ignore[attr-defined]
        )
    buf = io.BytesIO()
    tile.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _read_tile(
    tile: "Any",
    model: str,
    ollama_url: str,
    timeout: float,
    max_dim: int,
    splits_left: int = _MAX_TILE_SPLITS,
) -> tuple[str, bool]:
    """Read one tile; split it in two when the model cannot read it whole.

    The cap is spent when a tile holds more text than fits twice (reasoning and
    answer) in ``num_predict`` tokens; that is deterministic, so the tile is
    split instead of being retried. Any other failure is retried once; when the
    retry fails too (qwen3-vl aborts some images with HTTP 500 at temperature
    0, the same way each time) the tile is split as well. Returns the text and
    whether an overlap merge was needed. Raises OcrPartialError when only part
    of the tile was read; if the halves fail, the capped read of the whole
    tile is what is kept.
    """
    tile_bytes = _jpeg_bytes_for_tile(tile, max_dim)
    can_split = splits_left > 0 and tile.height >= 2 * tile.width // 3
    try:
        try:
            text = _ocr_band_bytes(tile_bytes, model, ollama_url, timeout, strict=True)
        except OcrTruncatedError:
            raise
        except VisionExtractionError as e:
            logger.warning(f"OCR tile failed ({e}), retrying once")
            try:
                text = _ocr_band_bytes(
                    tile_bytes, model, ollama_url, timeout, strict=True
                )
            except OcrTruncatedError:
                raise
            except VisionExtractionError as again:
                if not can_split:
                    raise
                logger.info(f"OCR tile failed twice ({again}), splitting {tile.size}")
                return _read_halves(
                    tile, model, ollama_url, timeout, max_dim, splits_left
                )
    except OcrTruncatedError as capped:
        if not can_split:
            raise
        logger.info(f"OCR tile hit the output cap, splitting {tile.size}")
        try:
            return _read_halves(tile, model, ollama_url, timeout, max_dim, splits_left)
        except OcrPartialError as e:
            if len(e.text) >= len(capped.text):
                raise
            raise OcrPartialError(str(e), capped.text, e.overlapped) from e
        except VisionExtractionError as e:
            if not capped.text.strip():
                raise
            raise OcrPartialError(f"Tile halves failed: {e}", capped.text) from e
    return _clean_ocr_hallucinations(text), False


def _read_halves(
    tile: "Any",
    model: str,
    ollama_url: str,
    timeout: float,
    max_dim: int,
    splits_left: int,
) -> tuple[str, bool]:
    """Read a tile in two parts, cut at a blank row near its middle if any.

    Without a blank row the parts are overlapping halves whose texts are
    merged.
    """
    height = tile.height
    ink = _row_ink(tile)
    bands = _blank_bands(ink, tile.width)
    cut = _gap_near(bands, ink, height // 2, round(_GAP_WINDOW * height))
    if cut is not None:
        boxes, overlaps, overlap = [(0, cut), (cut, height)], [False], 0.0
    else:
        half = int(height * _SPLIT_SHARE)
        boxes, overlaps = [(0, half), (height - half, height)], [True]
        overlap = (2 * half - height) / half
    parts = [tile.crop((0, top, tile.width, bottom)) for top, bottom in boxes]
    return _read_tiles(
        parts,
        overlaps,
        overlap,
        model,
        ollama_url,
        timeout,
        max_dim,
        splits_left - 1,
    )


def _read_tiles(
    tiles: list["Any"],
    overlaps: list[bool],
    overlap: float,
    model: str,
    ollama_url: str,
    timeout: float,
    max_dim: int,
    splits_left: int,
) -> tuple[str, bool]:
    """Read consecutive tiles and join their text.

    ``overlaps[k]`` says whether tiles k and k + 1 overlap (share ``overlap``
    of their height): their texts are merged with ``_merge_overlapping_texts``.
    Tiles cut at a blank row are concatenated. A tile that cannot be read
    leaves a gap. Returns the text and whether an overlap merge was used. When
    any tile was read only in part (or not at all) OcrPartialError carries the
    text of the rest; when no tile could be read VisionExtractionError is
    raised.
    """
    texts: list[str | None] = []
    partial = merged_overlap = False
    for i, tile in enumerate(tiles):
        try:
            text, nested = _read_tile(
                tile, model, ollama_url, timeout, max_dim, splits_left
            )
            texts.append(text)
            merged_overlap |= nested
        except OcrPartialError as e:
            logger.warning(f"OCR tile {i} read only in part: {e}")
            texts.append(_clean_ocr_hallucinations(e.text) or None)
            partial = True
            merged_overlap |= e.overlapped
        except VisionExtractionError as e:
            logger.warning(f"OCR tile {i} failed: {e}")
            texts.append(None)
            partial = True
    pieces: list[str] = []
    group: list[str] = []
    for k, piece in enumerate(texts):
        if group and (piece is None or not overlaps[k - 1]):
            pieces.append(_merge_overlapping_texts(group, overlap))
            group = []
        if piece is not None:
            if group:
                merged_overlap = True
            group.append(piece)
    if group:
        pieces.append(_merge_overlapping_texts(group, overlap))
    merged = "\n".join(p for p in pieces if p)
    if not merged.strip():
        raise VisionExtractionError(f"None of {len(tiles)} OCR tiles could be read")
    if partial:
        raise OcrPartialError(
            "Some OCR tiles could not be read", merged, merged_overlap
        )
    return merged, merged_overlap


def _ocr_tiled(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    crop: bool,
    max_dim: int,
    truncated: bool = False,
) -> tuple[str, bool]:
    """Read a tall receipt in tiles and join the pieces.

    A long receipt in one request spends the output cap on the model's
    reasoning and comes back partial. Tiles are cut from the full-resolution
    paper crop at blank rows (``_plan_tiles``), each resized to ``max_dim``
    (see ``_read_tile`` for failures). ``truncated`` says a one-pass read of
    the image already hit the output cap; an image that fits in one tile is
    then split in two straight away instead of being read whole again.
    Returns the text and whether some boundary had no blank row and was
    merged from overlapping tiles. Raises OcrPartialError (with the text of
    the tiles that were read) when a tile could not be read in full, and
    VisionExtractionError when none could.
    """
    config = get_config()
    aspect = max(float(config.ocr_tile_aspect), 0.5)
    overlap = min(max(float(config.ocr_tile_overlap), 0.0), 0.5)
    from PIL import Image

    with Image.open(image_path) as raw_img:
        img = _exif_transpose(raw_img)
        box = _paper_box(img) if crop else None
        if box:
            img = img.crop(box)
        img = img.convert("RGB")
    boxes, overlaps = _plan_tiles(img, aspect, overlap)
    if truncated and len(boxes) == 1:
        logger.info(f"Reading {image_path.name} in two parts with {model}")
        return _read_halves(img, model, ollama_url, timeout, max_dim, _MAX_TILE_SPLITS)
    logger.info(
        f"Reading {image_path.name} in {len(boxes)} tiles with {model}: "
        f"{len(overlaps) - sum(overlaps)} cut at blank rows, "
        f"{sum(overlaps)} overlapping (no blank row found)"
    )
    tiles = [img.crop((0, top, img.width, bottom)) for top, bottom in boxes]
    return _read_tiles(
        tiles,
        overlaps,
        overlap,
        model,
        ollama_url,
        timeout,
        max_dim,
        _MAX_TILE_SPLITS,
    )


def _tiled_route(route: str, overlapped: bool) -> str:
    """Tiled route name; ``_overlap`` when a boundary had no blank row."""
    return f"{route}_overlap" if overlapped else route


def _set_provenance(prov: dict[str, Any] | None, model: str, route: str) -> None:
    """Record which model and image route produced the kept OCR text."""
    if prov is not None:
        prov["model"] = model
        prov["route"] = route


def _is_degenerate(text: str) -> bool:
    """True when OCR output is mostly a repetition loop.

    glm-ocr on dense Cyrillic receipts cycles through the same few lines
    (measured: 2-10% distinct lines out of 270-2100) in a pattern that
    ``_clean_ocr_hallucinations`` (consecutive duplicates only) does not
    collapse. A legible read is >85% distinct lines.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 40 and len(set(lines)) / len(lines) < 0.5


def _trim_repetition_loop(text: str) -> str:
    """Cut a degenerate reading where its repetition loop starts.

    The cut is the earliest point after which every line already occurred
    before it: the text up to there is the reading plus one pass of the loop,
    the rest is the loop repeating. A last line that is a cut-off copy of an
    earlier line (the output cap stops mid-line) goes with the loop. Readings
    that ``_is_degenerate`` does not flag are returned unchanged, so legible
    receipts that repeat a few lines (the same item bought twice) keep them.
    """
    if not _is_degenerate(text):
        return text
    raw = text.split("\n")
    idx = [i for i, ln in enumerate(raw) if ln.strip()]
    keys = [raw[i].strip() for i in idx]
    first: dict[str, int] = {}
    for k, key in enumerate(keys):
        first.setdefault(key, k)
    last = keys[-1]
    if first[last] == len(keys) - 1 and any(key.startswith(last) for key in keys[:-1]):
        keys = keys[:-1]
    # latest[c]: the latest first occurrence among the lines from c on.
    latest = [0] * (len(keys) + 1)
    latest[len(keys)] = -1
    for k in range(len(keys) - 1, -1, -1):
        latest[k] = max(first[keys[k]], latest[k + 1])
    cut = next((c for c in range(1, len(keys)) if latest[c] < c), None)
    if cut is None:
        return text
    # A loop repeats one block in order. Lines that only recur in any order
    # (a bulk receipt of three products, its footer cut off) are purchases.
    tail = keys[cut:]
    if not _is_filler(tail) and _periodic_suffix_len(tail) < 0.8 * len(tail):
        return text
    logger.info("OCR repetition loop trimmed: kept %d of %d lines", cut, len(idx))
    return "\n".join(raw[: idx[cut - 1] + 1])


def _is_filler(lines: list[str]) -> bool:
    """A long run of ruled lines and up to three phrases, none with a digit.

    glm-ocr ends some receipts with "---" / "The image contains text:" hundreds of
    times, the rules in runs of uneven length, so the block is not periodic.
    Purchases always print a number.
    """
    if len(lines) < 20 or any(ch.isdigit() for ln in lines for ch in ln):
        return False
    return len({ln for ln in lines if any(ch.isalpha() for ch in ln)}) <= 3


def _cut_to_first_period(text: str) -> str:
    """Keep one pass of a reading that repeats itself, cut where the loop starts.

    glm-ocr on a dense receipt reads it 4-10 times; the passes differ by OCR
    typos, so ``_trim_repetition_loop`` (exact lines) keeps two of them. The
    first pass is the reading: the loop starts at the next line that is (up to
    typos) the first line again. Only a flagged loop is cut (``_is_degenerate``),
    and only when what follows the cut is made of lines the first pass already
    has, so a long receipt that happens to repeat its first line is untouched.
    """
    if not _is_degenerate(text):
        return text
    raw = text.split("\n")
    idx = [i for i, ln in enumerate(raw) if ln.strip()]
    keys = [re.sub(r"[^\w]+", "", raw[i].lower()) for i in idx]
    head = next((k for k, key in enumerate(keys) if len(key) >= 4), None)
    if head is None:
        return text

    def alike(a: str, b: str, floor: float) -> bool:
        return difflib.SequenceMatcher(None, a, b).ratio() >= floor

    def starts_a_pass(k: int) -> bool:
        # Line k is the first line again, and the lines after it are the lines
        # after the first one (a vendor name printed in the footer too is not).
        if len(keys[k]) < 4 or not alike(keys[head], keys[k], 0.85):
            return False
        pairs = list(zip(keys[head + 1 : head + 3], keys[k + 1 : k + 3]))
        return bool(pairs) and all(alike(a, b, 0.75) for a, b in pairs)

    cut = next(
        (k for k in range(head + _MIN_PERIOD_LINES, len(keys)) if starts_a_pass(k)),
        None,
    )
    if cut is None:
        return text
    period = keys[:cut]
    seen = set(period)
    tail = keys[cut:]
    known = sum(
        1
        for key in tail
        if key in seen
        or any(
            difflib.SequenceMatcher(None, key, p).ratio() >= 0.8
            for p in period
            if abs(len(p) - len(key)) <= max(3, len(key) // 4)
        )
    )
    if known < 0.7 * len(tail):
        return text
    logger.info("OCR loop cut to the first pass: kept %d of %d lines", cut, len(idx))
    return "\n".join(raw[: idx[cut - 1] + 1])


def _dedupe_loop(text: str) -> str:
    """One pass of a looped reading: first-period cut, else the loop trim."""
    cut = _cut_to_first_period(text)
    if cut != text:
        return cut if len(cut) >= MIN_OCR_CHARS else text
    trimmed = _trim_repetition_loop(text)
    return trimmed if len(trimmed) >= MIN_OCR_CHARS else text


def _periodic_suffix_len(
    seq: list[str], max_period: int = 40, min_repeats: int = 4
) -> int:
    """Length of the longest suffix of ``seq`` that repeats one block of 2 to
    ``max_period`` lines in order at least ``min_repeats`` times, else 0."""
    n, best = len(seq), 0
    for p in range(2, min(max_period, n // min_repeats) + 1):
        k = n - 1
        while k - p >= 0 and seq[k] == seq[k - p]:
            k -= 1
        length = min(n, n - 1 - k + p)
        if length >= min_repeats * p:
            best = max(best, length)
    return best


def _ocr_fallback(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    prov: dict[str, Any] | None = None,
) -> str:
    """OCR with the fallback model: paper crop, higher resolution, longer timeout.

    A tall receipt (long side at least ``ocr_tile_min_aspect`` times the short
    side), or a taller-than-wide one whose one-pass read stops at the output
    cap, is read in tiles cut at blank rows and concatenated (overlapping and
    merged only at a boundary without a blank row); see ``_ocr_tiled``.

    ``prov``, when given, receives ``model`` and ``route`` describing how the
    returned text was read: ``fallback_crop`` (paper crop, one call),
    ``fallback_crop_tiled``, ``fallback_crop_sliced`` (wide crop, bands) or
    ``fallback_full`` / ``fallback_full_tiled`` / ``fallback_full_sliced`` when
    no paper region was found or the crop read failed. Suffix ``_truncated``
    marks a one-pass read kept although it stopped at the output cap, and
    ``_partial`` a tiled read kept although some tile could not be read.
    """
    from PIL import Image

    config = get_config()
    fb_timeout = max(timeout, float(config.ocr_fallback_timeout))
    max_dim = int(config.ocr_fallback_max_dim)
    crop_applied = False
    tall = False
    long_receipt = False
    try:
        with Image.open(image_path) as raw_img:
            img = _exif_transpose(raw_img)
            box = _paper_box(img)
            crop_applied = box is not None
            w, h = (box[2] - box[0], box[3] - box[1]) if box else img.size
            tall = h > w
            long_receipt = tall and h / w >= float(config.ocr_tile_min_aspect)
            if not long_receipt and _needs_slicing(w, h):
                with tempfile.TemporaryDirectory() as td:
                    cropped = Path(td) / f"{image_path.stem}.jpg"
                    (img.crop(box) if box else img).convert("RGB").save(
                        cropped, format="JPEG", quality=95
                    )
                    text = _ocr_sliced(cropped, model, ollama_url, fb_timeout)
                _set_provenance(
                    prov,
                    model,
                    "fallback_crop_sliced" if crop_applied else "fallback_full_sliced",
                )
                return text
    except VisionExtractionError:
        raise
    except Exception:
        long_receipt = False  # PIL failed; the single pass below handles raw bytes

    tiled_route = "fallback_crop_tiled" if crop_applied else "fallback_full_tiled"
    one_pass_route = "fallback_crop" if crop_applied else "fallback_full"
    # Text of the tiles that were read when some tile could not be.
    partial = ""
    partial_route = f"{tiled_route}_partial"
    if long_receipt:
        try:
            text, overlapped = _ocr_tiled(
                image_path, model, ollama_url, fb_timeout, crop_applied, max_dim
            )
            _set_provenance(prov, model, _tiled_route(tiled_route, overlapped))
            return text
        except OcrPartialError as e:
            logger.warning(f"Tiled fallback OCR is partial ({e}), reading in one pass")
            partial = e.text
            partial_route = _tiled_route(tiled_route, e.overlapped) + "_partial"
        except VisionExtractionError as e:
            logger.warning(f"Tiled fallback OCR failed ({e}), reading in one pass")
    try:
        text = _ocr_single(
            image_path,
            model,
            ollama_url,
            fb_timeout,
            max_dim=max_dim,
            crop=True,
            strict=True,
        )
        route = one_pass_route
    except OcrTruncatedError as e:
        # The model ran out of output tokens: it read only part of the receipt.
        logger.warning(f"Fallback OCR for {image_path.name} is partial: {e}")
        text, route = e.text, f"{one_pass_route}_truncated"
        if tall and not long_receipt:
            try:
                tiled, overlapped = _ocr_tiled(
                    image_path,
                    model,
                    ollama_url,
                    fb_timeout,
                    crop_applied,
                    max_dim,
                    truncated=True,
                )
                _set_provenance(prov, model, _tiled_route(tiled_route, overlapped))
                return tiled
            except OcrPartialError as e2:
                logger.warning(f"Tiled fallback OCR is partial ({e2})")
                partial = e2.text
                partial_route = _tiled_route(tiled_route, e2.overlapped) + "_partial"
            except VisionExtractionError as e2:
                logger.warning(f"Tiled fallback OCR failed ({e2}), keeping partial")
    except VisionExtractionError as e:
        # Some crops make the model abort (HTTP 500) where the whole photo
        # reads fine; one uncropped attempt before giving up.
        logger.warning(f"Fallback OCR on crop failed ({e}), retrying uncropped")
        try:
            text = _ocr_single(
                image_path,
                model,
                ollama_url,
                fb_timeout,
                max_dim=max_dim,
                crop=False,
                strict=True,
            )
            route = "fallback_full"
        except OcrTruncatedError as e2:
            text, route = e2.text, "fallback_full_truncated"
        except VisionExtractionError:
            if not partial:
                raise
            text, route = "", ""
    if partial and len(partial) > len(text):
        # Some tiles failed, but they still read more than the one-pass read.
        _set_provenance(prov, model, partial_route)
        return partial
    _set_provenance(prov, model, route)
    return text


def ocr_image_with_retry(
    image_path: Path,
    model: str | None = None,
    ollama_url: str | None = None,
    timeout: float = 60.0,
    country: str | None = None,
    provenance: dict[str, Any] | None = None,
    use_apple_vision: bool = True,
) -> tuple[str, bool]:
    """Run OCR with enhanced retry, rotation detection, and model fallback.

    With Apple Vision enabled and available (macOS), Vision reads the image
    first and the result is chosen per document (``_ocr_with_apple_vision``);
    ``provenance`` (when given) receives the kept engine as ``model`` and the
    other reading as ``other_text`` for the total cross-check. Callers that
    cannot record provenance (PDF pages, the doctr comparison) pass
    ``use_apple_vision=False``.

    Four-tier retry strategy:
    1. Normal OCR with primary model (glm-ocr)
    2. Enhanced preprocessing (contrast + sharpen) with primary model
    2.5. Rotation detection — try 180°, 90° CW, 90° CCW
    3. Fallback model (e.g., qwen4:35b-a3b) if configured and still insufficient

    When ``country`` is a non-Latin country code and a fallback model is
    configured, the fallback model is used directly (skipping the primary
    model that performs poorly on non-Latin scripts).

    Args:
        image_path: Path to image.
        model: OCR model (defaults to config).
        ollama_url: Ollama URL (defaults to config).
        timeout: Per-request timeout.
        country: 2-letter ISO country code from folder context.
        provenance: Optional dict the caller passes in; it receives ``model``
            (the engine or model that produced the returned text) and
            ``route`` (how the image was read, e.g. ``primary``,
            ``primary_enhanced``, ``apple_vision``, ``fallback_crop_tiled``),
            plus ``other_text`` (the other reading) when Apple Vision ran.

    Returns:
        Tuple of (ocr_text, was_enhanced). was_enhanced is True if the
        enhanced preprocessing or fallback model was used.

    Raises:
        VisionExtractionError: If all attempts fail.
    """
    config = get_config()
    model = model or config.ollama_ocr_model
    ollama_url = ollama_url or config.ollama_url
    fallback_model = config.ollama_ocr_fallback_model

    from alibi.extraction import apple_vision

    vision_text = (
        apple_vision.read_text(
            image_path, config, country, non_latin_countries=NON_LATIN_COUNTRIES
        )
        if use_apple_vision
        else None
    )
    if vision_text is not None:
        return _ocr_with_apple_vision(
            image_path,
            model,
            ollama_url,
            timeout,
            fallback_model,
            vision_text,
            provenance,
        )

    # Proactive model selection: non-Latin countries skip primary OCR model
    if country and country.upper() in NON_LATIN_COUNTRIES and fallback_model:
        logger.info(
            f"Non-Latin country {country}: using {fallback_model} directly "
            f"for {image_path.name}"
        )
        model = fallback_model

    text, was_enhanced = _ocr_with_retry_inner(
        image_path, model, ollama_url, timeout, fallback_model, provenance
    )
    return _clean_ocr_hallucinations(text), was_enhanced


def _ocr_with_apple_vision(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    fallback_model: str | None,
    vision_text: str,
    provenance: dict[str, Any] | None,
) -> tuple[str, bool]:
    """glm-ocr next to an Apple Vision reading; keep the better one.

    glm-ocr runs as usual but without the fallback model; the selection policy
    (``ocr_select.select_reading``) picks the main text, and the fallback
    model runs only when both readings are bad (empty or loops).
    """
    from alibi.extraction import apple_vision
    from alibi.extraction.apple_vision import configured_languages
    from alibi.extraction.ocr_select import select_reading

    config = get_config()
    glm_prov: dict[str, Any] = {}
    try:
        glm_text, was_enhanced = _ocr_with_retry_inner(
            image_path, model, ollama_url, timeout, None, glm_prov
        )
    except VisionExtractionError as e:
        logger.info(f"glm-ocr failed for {image_path.name} ({e}); Vision only")
        glm_text, was_enhanced = "", False
    margin = config.apple_vision_margin
    # glm-ocr reads a dense receipt several times over. The loop is cut here
    # (glm-ocr ran without the fallback model, so its own retry never did):
    # a loop must not outscore a clean Vision reading, and a Greek or
    # mixed-script document has no eligible Vision witness to trim it with.
    sel = select_reading(
        _dedupe_loop(_clean_ocr_hallucinations(glm_text)),
        vision_text,
        glm_engine=model,
        margin=margin if isinstance(margin, (int, float)) else 0.0,
        vision_languages=configured_languages(config.apple_vision_languages),
    )
    text, engine, other = sel.text, sel.engine, sel.other_text
    route = (
        "apple_vision"
        if engine == apple_vision.ENGINE_NAME
        else glm_prov.get("route", "primary")
    )
    if sel.both_bad and fallback_model:
        logger.info(
            f"Both OCR readings bad for {image_path.name}, "
            f"trying fallback model {fallback_model}"
        )
        fb_prov: dict[str, Any] = {}
        try:
            # Tall receipts are read in tiles here (see _ocr_fallback).
            fb_text = _clean_ocr_hallucinations(
                _ocr_fallback(image_path, fallback_model, ollama_url, timeout, fb_prov)
            )
        except VisionExtractionError as e:
            logger.warning(f"Fallback OCR model failed: {e}")
        else:
            if _fallback_is_better(fb_text, sel.text):
                # The best of the two bad readings is the cross-check witness.
                text, engine, other = fb_text, fallback_model, sel.text
                was_enhanced, route = True, fb_prov.get("route", "fallback")
            else:
                logger.info(
                    f"Fallback reading for {image_path.name} is less complete "
                    f"than the {engine} reading; keeping {engine}"
                )
                other = fb_text
    logger.info(f"OCR {image_path.name}: kept {engine} ({'; '.join(sel.reasons)})")
    if provenance is not None:
        provenance.update(model=engine, route=route, other_text=other)
    return text, was_enhanced


def _fallback_is_better(fb_text: str, kept_text: str) -> bool:
    """True when the fallback reading replaces the best of two bad readings.

    A fallback read of a cropped or partly unreadable photo can come back
    without the vendor block, date, tax id or total line, which the other
    reading still has. It replaces that reading only when it scores at least
    as high (``ocr_select.assess_reading``) and carries at least as many of
    the header fields (``ocr_select.header_fields``). One exception: a
    fallback whose items add up to the printed total replaces a kept reading
    whose items do not, even when its crop lost the date or tax id line. The
    cross-check then flags the pair as "partial" (the kept reading lacks
    header fields the other has), so the document goes to review instead of
    silently keeping the reading that dropped most of the basket.
    """
    from alibi.extraction.ocr_select import assess_reading, header_fields

    if not kept_text.strip():
        return True
    fb, kept = assess_reading(fb_text), assess_reading(kept_text)
    if fb.score < kept.score:
        return False
    if len(header_fields(fb_text)) >= len(header_fields(kept_text)):
        return True
    return fb.reconciled and not kept.reconciled and fb.items > kept.items


def _ocr_with_retry_inner(
    image_path: Path,
    model: str,
    ollama_url: str,
    timeout: float,
    fallback_model: str | None,
    prov: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Inner retry logic for ocr_image_with_retry.

    ``prov`` receives the model and route of the text that is returned.
    """
    # Stage label for routes read by the model the caller chose; the proactive
    # non-Latin route hands the fallback model in as ``model``.
    label = "fallback" if fallback_model and model == fallback_model else "primary"
    _set_provenance(prov, model, label)
    # Check for slicing first (enhanced retry doesn't apply to sliced images).
    # The fallback model reads extreme images through _ocr_fallback instead:
    # its bands are not checked for the output cap, tiles are.
    try:
        from PIL import Image as _PILImage

        with _PILImage.open(image_path) as _img:
            extreme = _needs_slicing(_img.width, _img.height)
        if extreme and label == "primary":
            text = _ocr_sliced(image_path, model, ollama_url, timeout)
            _set_provenance(prov, model, f"{label}_sliced")
            if len(text) < MIN_OCR_CHARS and fallback_model:
                logger.info(
                    f"Sliced OCR too short ({len(text)} chars), "
                    f"retrying with fallback model {fallback_model}"
                )
                sliced_prov: dict[str, Any] = {}
                try:
                    fb_text = _ocr_fallback(
                        image_path, fallback_model, ollama_url, timeout, sliced_prov
                    )
                except VisionExtractionError as e:
                    logger.warning(f"Fallback OCR model failed: {e}")
                    return text, False
                if len(fb_text) > len(text):
                    if prov is not None:
                        prov.update(sliced_prov)
                    return fb_text, True
            return text, False
    except VisionExtractionError:
        raise
    except Exception:
        pass

    config = get_config()

    # Tier 1: Normal OCR. When the caller already chose the fallback model
    # (proactive non-Latin routing) it runs with the fallback image profile.
    if fallback_model and model == fallback_model:
        best_text = _ocr_fallback(image_path, model, ollama_url, timeout, prov)
        if len(best_text) >= MIN_OCR_CHARS:
            return best_text, False
    else:
        try:
            best_text = _ocr_single(
                image_path, model, ollama_url, timeout, enhanced=False
            )
        except VisionExtractionError as e:
            # glm-ocr aborts with HTTP 500 ("token repeat limit reached") on
            # dense Cyrillic receipts; that is a read failure, not an outage.
            if not fallback_model:
                raise
            logger.info(
                f"Primary OCR failed for {image_path.name} ({e}), "
                f"trying fallback model {fallback_model}"
            )
            return (
                _ocr_fallback(image_path, fallback_model, ollama_url, timeout, prov),
                True,
            )
        if fallback_model and _is_degenerate(best_text):
            logger.info(
                f"Primary OCR for {image_path.name} is a repetition loop, "
                f"trying fallback model {fallback_model}"
            )
            fb_prov: dict[str, Any] = {}
            try:
                fb_text = _ocr_fallback(
                    image_path, fallback_model, ollama_url, timeout, fb_prov
                )
            except VisionExtractionError as e:
                logger.warning(f"Fallback OCR model failed: {e}")
            else:
                cleaned = _clean_ocr_hallucinations(best_text)
                if _ocr_quality_score(fb_text) >= 0.75 * _ocr_quality_score(cleaned):
                    if prov is not None:
                        prov.update(fb_prov)
                    return fb_text, True
            # The primary reading is kept: drop its loop so the parser and the
            # coverage check see the receipt once, not 30 times. A loop that
            # trims to almost nothing stays as it was, so the tiers below do
            # not read the image with the fallback model a second time.
            best_text = _dedupe_loop(best_text)
    was_enhanced = False

    # Tier 2: Enhanced preprocessing (only when tier 1 was too short)
    if len(best_text) < MIN_OCR_CHARS:
        logger.info(
            f"OCR output too short ({len(best_text)} chars) for {image_path.name}, "
            f"retrying with enhanced preprocessing"
        )
        enhanced_text = _ocr_single(
            image_path, model, ollama_url, timeout, enhanced=True
        )
        if len(enhanced_text) >= len(best_text):
            best_text, was_enhanced = enhanced_text, True
            _set_provenance(prov, model, f"{label}_enhanced")

    # Orientation sweep: a sideways / upside-down scan OCRs to garbled-but-long
    # text, so a length gate alone never catches it (the historical bug — the
    # rotation step only ran when output was < MIN_OCR_CHARS). Fire the scored
    # 4-way sweep when the read is short OR looks mis-oriented (script-
    # incoherent / symbol-noisy), and keep the orientation that reads the most
    # DISTINCT priced lines so hallucination loops never win.
    # A repetition loop is judged once: its "```" / "---" lines are symbol
    # noise, and each rotation of an upright slip would loop to the cap again.
    once = _dedupe_loop(_clean_ocr_hallucinations(best_text))
    if config.ocr_orientation_sweep and (
        len(best_text) < MIN_OCR_CHARS or _orientation_suspect(once)
    ):
        rot_text, rot_deg = _try_rotations(
            image_path, model, ollama_url, timeout, base_text=best_text
        )
        if rot_text is not None and rot_deg:
            logger.info(
                f"Orientation correction ({rot_deg}°) improved OCR for "
                f"{image_path.name}: {len(best_text)} → {len(rot_text)} chars"
            )
            best_text, was_enhanced = rot_text, True
            _set_provenance(prov, model, f"{label}_rotated_{rot_deg}")

    if len(best_text) >= MIN_OCR_CHARS:
        return best_text, was_enhanced

    # Tier 3: Fallback model (e.g., qwen4:35b-a3b for non-Latin scripts)
    if fallback_model:
        logger.info(
            f"OCR still insufficient ({len(best_text)} chars) for "
            f"{image_path.name}, trying fallback model {fallback_model}"
        )
        fb_prov = {}
        try:
            fb_text = _ocr_fallback(
                image_path, fallback_model, ollama_url, timeout, fb_prov
            )
            if len(fb_text) > len(best_text):
                if prov is not None:
                    prov.update(fb_prov)
                if _is_non_latin(fb_text):
                    logger.info(
                        f"Fallback model detected non-Latin script "
                        f"({len(fb_text)} chars) for {image_path.name}"
                    )
                return fb_text, True
        except VisionExtractionError as e:
            logger.warning(f"Fallback OCR model failed: {e}")

    return best_text, was_enhanced
