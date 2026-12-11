"""Fiscal QR codes printed on receipts: decode, parse, reconcile.

Several tax authorities require a machine-readable QR code on every receipt
that encodes the authoritative total and timestamp. Reading it gives ground
truth that OCR of faded thermal paper cannot:

* Russia (54-FZ, FNS check):
  ``t=20260115T0930&s=1234.50&fn=9999000011112222&i=4321&fp=1111222233&n=1``
  (``n``: 1 sale, 2 sale refund, 3 expense, 4 expense refund)
* Kazakhstan (fiscal data operator link):
  ``http://consumer.oofd.kz?i=1000000001&f=010100000001&s=987.00&t=20260220T141500``
* Austria (RKSV):
  ``_R1-AT1_<cashbox>_<receipt>_<YYYY-MM-DDTHH:MM:SS>_<b20>_<b10>_<b13>_<b0>_<bsp>_...``
  where the five per-rate gross amounts add up to the total.

Payment-link QR codes (Kaspi, Halyk, ...) are not fiscal and are ignored.

Decoding uses OpenCV's WeChat QR detector (much better on phone photos of
thermal paper) with zxing-cpp as a fallback. Both are optional (``uv sync
--extra qr``); without them :func:`find_fiscal_qr` returns None.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

_RU_OPERATIONS = {
    "1": "sale",
    "2": "sale_refund",
    "3": "expense",
    "4": "expense_refund",
}
_RKSV_RE = re.compile(
    r"^_R1-AT\d+_(?P<cashbox>[^_]+)_(?P<receipt>[^_]+)_"
    r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})_"
    r"(?P<b1>-?[\d.,]+)_(?P<b2>-?[\d.,]+)_(?P<b3>-?[\d.,]+)_"
    r"(?P<b4>-?[\d.,]+)_(?P<b5>-?[\d.,]+)_"
)
# Tolerance when comparing an extracted total with the QR total.
_TOTAL_TOLERANCE = Decimal("0.01")


@dataclass(frozen=True)
class FiscalQR:
    """Parsed content of a fiscal QR code."""

    country: str
    total: Decimal
    timestamp: datetime | None
    raw: str
    ids: dict[str, str] = field(default_factory=dict)
    operation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form stored in the extraction / .alibi.yaml."""
        out: dict[str, Any] = {
            "country": self.country,
            "total": float(self.total),
            "date": self.timestamp.date().isoformat() if self.timestamp else None,
            "time": self.timestamp.strftime("%H:%M") if self.timestamp else None,
            "ids": dict(self.ids),
            "raw": self.raw,
        }
        if self.operation:
            out["operation"] = self.operation
        return out


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value.strip().replace(",", "."))
    except InvalidOperation, AttributeError:
        return None


def _parse_compact_ts(value: str) -> datetime | None:
    """Parse ``YYYYMMDDTHHMM`` or ``YYYYMMDDTHHMMSS``."""
    # strptime accepts single-digit fields, so "T0930" would match %H%M%S as
    # 09:03:00 -- pick the format by length instead of trying both.
    v = value.strip()
    fmt = {15: "%Y%m%dT%H%M%S", 13: "%Y%m%dT%H%M"}.get(len(v))
    if fmt is None:
        return None
    try:
        return datetime.strptime(v, fmt)
    except ValueError:
        return None


def _first(params: dict[str, list[str]], key: str) -> str | None:
    vals = params.get(key)
    return vals[0] if vals else None


def parse_fiscal_qr(text: str) -> FiscalQR | None:
    """Parse a decoded QR string; None when it is not a known fiscal format."""
    if not text:
        return None
    raw = text.strip()

    m = _RKSV_RE.match(raw)
    if m:
        amounts = [_decimal(m.group(f"b{i}")) for i in range(1, 6)]
        if any(a is None for a in amounts):
            return None
        total = sum((a for a in amounts if a is not None), Decimal("0"))
        try:
            ts: datetime | None = datetime.strptime(m.group("ts"), "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            ts = None
        return FiscalQR(
            country="AT",
            total=total,
            timestamp=ts,
            raw=raw,
            ids={"cashbox": m.group("cashbox"), "receipt": m.group("receipt")},
        )

    if "?" in raw or raw.lower().startswith("http"):
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        params = parse_qs(parts.query)
        s, t = _first(params, "s"), _first(params, "t")
        if host.endswith(".kz") and s and t:
            total_kz = _decimal(s)
            if total_kz is None:
                return None
            ids = {k: v for k in ("i", "f") if (v := _first(params, k))}
            return FiscalQR(
                country="KZ",
                total=total_kz,
                timestamp=_parse_compact_ts(t),
                raw=raw,
                ids=ids,
            )
        return None

    # Russian FNS format: bare query string with t, s, fn (fp/i/n usually too).
    params = parse_qs(raw)
    s, t, fn = _first(params, "s"), _first(params, "t"), _first(params, "fn")
    if s and t and fn:
        total_ru = _decimal(s)
        if total_ru is None:
            return None
        ids = {k: v for k in ("fn", "i", "fp") if (v := _first(params, k))}
        return FiscalQR(
            country="RU",
            total=total_ru,
            timestamp=_parse_compact_ts(t),
            raw=raw,
            ids=ids,
            operation=_RU_OPERATIONS.get(_first(params, "n") or ""),
        )
    return None


def decode_qr_texts(image_path: Path) -> list[str]:
    """Decode every QR code in an image. Empty list when no decoder is installed."""
    texts: list[str] = []
    try:
        import cv2  # type: ignore[import-not-found]

        img = cv2.imread(str(image_path))
        if img is not None and hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            detector = cv2.wechat_qrcode_WeChatQRCode()
            # Full resolution finds most codes; downscaling recovers a few
            # large/blurred ones (measured on RU/KZ thermal receipts: the
            # 0.5/0.35 passes add ~15% more hits; thresholding adds ~nothing).
            for scale in (1.0, 0.5, 0.35):
                view = (
                    img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale)
                )
                found, _ = detector.detectAndDecode(view)
                if found:
                    texts.extend(str(t) for t in found if t)
                    break
    except ImportError:
        pass
    except Exception:  # decoder failure must never break extraction
        logger.debug("WeChat QR decode failed for %s", image_path, exc_info=True)

    if texts:
        return texts
    try:
        import zxingcpp  # type: ignore[import-not-found]
        from PIL import Image, ImageOps

        with Image.open(image_path) as im:
            gray = ImageOps.exif_transpose(im).convert("L")
            for candidate in (gray, gray.point(lambda p: 255 if p > 128 else 0)):
                results = zxingcpp.read_barcodes(candidate)
                texts.extend(r.text for r in results if r.text)
                if texts:
                    break
    except ImportError:
        pass
    except Exception:
        logger.debug("zxing QR decode failed for %s", image_path, exc_info=True)
    return texts


def find_fiscal_qr(image_path: Path) -> FiscalQR | None:
    """Return the first fiscal QR found in the image, or None."""
    for text in decode_qr_texts(image_path):
        parsed = parse_fiscal_qr(text)
        if parsed is not None:
            return parsed
    return None


def reconcile_fiscal_qr(extracted: dict[str, Any]) -> None:
    """Make the extraction agree with a stored ``fiscal_qr`` (idempotent).

    The QR total and timestamp are authoritative. When the extracted values
    differ, they are replaced and the previous values are kept under
    ``fiscal_qr.applied`` for audit. Called on every pass (fresh and cached
    YAML), so it must not re-flag a document it already corrected.
    """
    qr = extracted.get("fiscal_qr")
    if not isinstance(qr, dict):
        return
    applied: dict[str, Any] = dict(qr.get("applied") or {})

    qr_total = _decimal(str(qr.get("total"))) if qr.get("total") is not None else None
    if qr_total is not None:
        current = extracted.get("total")
        cur_dec = _decimal(str(current)) if current is not None else None
        if cur_dec is None or abs(cur_dec - qr_total) > _TOTAL_TOLERANCE:
            applied.setdefault("total_was", current)
            extracted["total"] = float(qr_total)
            logger.info("Fiscal QR total %s replaces extracted %s", qr_total, current)

    qr_date = qr.get("date")
    if qr_date and extracted.get("date") != qr_date:
        applied.setdefault("date_was", extracted.get("date"))
        extracted["date"] = qr_date
    qr_time = qr.get("time")
    if qr_time and not extracted.get("time"):
        extracted["time"] = qr_time

    if applied:
        qr["applied"] = applied
