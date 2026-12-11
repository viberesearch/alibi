"""Tests for reading tall receipts in tiles (OCR fallback model)."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from alibi.extraction.ocr import (
    OcrPartialError,
    OcrTruncatedError,
    _merge_overlapping_texts,
    _ocr_fallback,
    _ocr_tiled,
    _plan_tiles,
    _read_tile,
    ocr_image_with_retry,
)
from alibi.extraction.vision import VisionExtractionError


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    from PIL import Image

    path = tmp_path / "test.jpg"
    Image.new("RGB", (200, 300), color="white").save(path, "JPEG")
    return path


@pytest.fixture
def tall_image(tmp_path: Path) -> Path:
    from PIL import Image

    path = tmp_path / "tall.jpg"
    Image.new("RGB", (100, 800), color="white").save(path, "JPEG")
    return path


# Synthetic receipts: each printed line is a black bar whose width encodes
# the line's index, so a fake OCR can "read" a tile exactly.
BAR_H = 12


def _bar_width(index: int) -> int:
    return 20 + 4 * index


def _draw_receipt(path: Path, ys: list[int], size: tuple, tilt: float = 0.0) -> None:
    from PIL import Image, ImageDraw

    img = Image.new("L", size, 255)
    draw = ImageDraw.Draw(img)
    for i, y in enumerate(ys):
        draw.rectangle((40, y, 40 + _bar_width(i) - 1, y + BAR_H - 1), fill=0)
    if tilt:
        img = img.rotate(tilt, resample=Image.NEAREST, fillcolor=255)
    img.convert("RGB").save(path, "PNG")


def _png(tile, max_dim) -> bytes:  # stands in for _jpeg_bytes_for_tile
    buf = io.BytesIO()
    tile.save(buf, format="PNG")
    return buf.getvalue()


def _fake_ocr(names: list[str]):
    """Read the bars in a tile; a bar cut by the tile edge is unreadable."""
    from PIL import Image

    def read(tile_bytes, *args, **kwargs) -> str:
        img = Image.open(io.BytesIO(tile_bytes)).convert("L")
        px = img.load()
        rows = [
            sum(1 for x in range(img.width) if px[x, y] < 128)
            for y in range(img.height)
        ]
        out, y = [], 0
        while y < img.height:
            if not rows[y]:
                y += 1
                continue
            top = y
            while y < img.height and rows[y]:
                y += 1
            if top > 0 and y < img.height:
                width = sum(rows[top:y]) / BAR_H
                out.append(names[round((width - 20) / 4)])
        return "\n".join(out)

    return read


def _cfg(overlap: float = 0.2, aspect: float = 1.6) -> MagicMock:
    cfg = MagicMock()
    cfg.ollama_ocr_model = "glm-ocr"
    cfg.ollama_url = "http://test:11434"
    cfg.ollama_ocr_fallback_model = "qwen3-vl:30b"
    cfg.ocr_fallback_timeout = 300.0
    cfg.ocr_fallback_max_dim = 1600
    cfg.ocr_tile_min_aspect = 2.0
    cfg.ocr_tile_aspect = aspect
    cfg.ocr_tile_overlap = overlap
    return cfg


WATER = "Вода 0.5л 1.00"
# 49 lines, 24 px apart; identical lines around both cuts (rows 400 and 800).
NAMES = [
    WATER if 12 <= i <= 20 or 29 <= i <= 37 else f"Товар{i} {i}.{i:02d}"
    for i in range(49)
]
YS = [6 + 24 * i for i in range(49)]


@patch("alibi.extraction.ocr._paper_box", return_value=None)
@patch("alibi.extraction.ocr._jpeg_bytes_for_tile", side_effect=_png)
@patch("alibi.extraction.ocr._ocr_band_bytes")
@patch("alibi.extraction.ocr.get_config")
class TestGapTiles:
    """Tiles are cut at blank rows and their texts concatenated."""

    def _read(self, mock_config, mock_band, path, names, cfg=None):
        mock_config.return_value = cfg or _cfg()
        mock_band.side_effect = _fake_ocr(names)
        prov: dict = {}
        text = _ocr_fallback(path, "qwen3-vl:30b", "http://t", 60.0, prov)
        return text.splitlines(), prov["route"]

    def test_cuts_fall_between_lines(
        self, mock_config, mock_band, mock_png, mock_box, tmp_path: Path
    ) -> None:
        from PIL import Image

        path = tmp_path / "r.png"
        _draw_receipt(path, YS, (300, 1200))
        boxes, overlaps = _plan_tiles(Image.open(path), 1.6, 0.2)
        assert len(boxes) == 3 and overlaps == [False, False]
        for (_, bottom), (top, _) in zip(boxes, boxes[1:]):
            assert bottom == top
            assert not any(y <= top < y + BAR_H for y in YS)

    def test_repeated_lines_at_cut_read_exactly_once(
        self, mock_config, mock_band, mock_png, mock_box, tmp_path: Path
    ) -> None:
        path = tmp_path / "r.png"
        _draw_receipt(path, YS, (300, 1200))
        lines, route = self._read(mock_config, mock_band, path, NAMES)
        assert lines == NAMES
        assert route == "fallback_full_tiled"
        assert mock_band.call_count == 3

    def test_tilted_receipt_cut_in_narrow_gaps(
        self, mock_config, mock_band, mock_png, mock_box, tmp_path: Path
    ) -> None:
        path = tmp_path / "r.png"
        _draw_receipt(path, YS, (300, 1200), tilt=1.5)
        lines, route = self._read(mock_config, mock_band, path, NAMES)
        assert lines == NAMES
        assert route == "fallback_full_tiled"

    def test_dense_receipt_without_gaps_falls_back_to_overlap(
        self, mock_config, mock_band, mock_png, mock_box, tmp_path: Path
    ) -> None:
        # Bars 2 px apart: no blank band, so the tiles overlap and are merged.
        names = [f"Товар{i} {i}.{i:02d}" for i in range(50)]
        path = tmp_path / "r.png"
        _draw_receipt(path, [2 + 14 * i for i in range(50)], (300, 704))
        lines, route = self._read(mock_config, mock_band, path, names)
        assert lines == names
        assert route == "fallback_full_tiled_overlap"

    def test_tile_at_output_cap_is_split_at_a_gap(
        self, mock_config, mock_band, mock_png, mock_box, tmp_path: Path
    ) -> None:
        names = [WATER] * 19
        path = tmp_path / "r.png"
        _draw_receipt(path, YS[:19], (300, 470))
        mock_config.return_value = _cfg()
        fake = _fake_ocr(names)
        capped = [OcrTruncatedError("cap", text=WATER)]

        def read(*args, **kwargs) -> str:
            if capped:  # the whole tile hits the output cap once
                raise capped.pop()
            return fake(*args, **kwargs)

        mock_band.side_effect = read
        text, overlapped = _ocr_tiled(
            path, "qwen3-vl:30b", "http://t", 60.0, False, 1600
        )
        assert text.splitlines() == names
        assert overlapped is False
        assert mock_band.call_count == 3


def _text_receipt(lines: list[tuple[str, str, int]], top: int = 60, paper: int = 245):
    """Render ``(text, align, gray)`` lines like a receipt photo crop.

    Returns the image and a label array (line index + 1 per text pixel) used
    to check that no cut passes through a line.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=34)
    width, step = 1000, 50
    height = 2 * top + len(lines) * step
    img = Image.new("L", (width, height), paper)
    lab = Image.new("I", (width, height), 0)
    draw, draw_lab = ImageDraw.Draw(img), ImageDraw.Draw(lab)
    for i, (text, align, gray) in enumerate(lines):
        x = 60 if align == "l" else width - 60 - draw.textlength(text, font=font)
        draw.text((x, top + i * step), text, font=font, fill=gray)
        draw_lab.text((x, top + i * step), text, font=font, fill=i + 1)
    return img, np.array(lab)


def _items(n: int, seed: int) -> list[tuple[str, str, int]]:
    import random

    r = random.Random(seed)
    return [
        (
            f"ITEM {r.randint(100, 999)} PRODUCT NAME    {r.randint(1, 99)}.{i:02d}",
            "l",
            0,
        )
        for i in range(n)
    ]


def _lines_cut(img, lab) -> list[int]:
    """Labels of lines that have pixels on both sides of a cut."""
    import numpy as np

    boxes, overlaps = _plan_tiles(img.convert("RGB"), 1.6, 0.2)
    cut_lines: list[int] = []
    for k, overlapped in enumerate(overlaps):
        if overlapped:
            continue
        row = boxes[k][1]
        above = set(np.unique(lab[max(0, row - 150) : row]))
        below = set(np.unique(lab[row : row + 150]))
        cut_lines += sorted((above & below) - {0})
    return cut_lines


def _alternate(extra: tuple[str, str, int]):
    def lines(seed: int) -> list[tuple[str, str, int]]:
        out: list[tuple[str, str, int]] = []
        for i, line in enumerate(_items(70, seed)):
            out.append(line)
            if i % 2 == 0:
                out.append(extra)
        return out

    return lines


def _fade_bottom(img, lab):
    import numpy as np
    from PIL import Image

    a = np.array(img).astype(float)
    start = int(a.shape[0] * 0.6)
    a[start:] = np.where(a[start:] < 200, np.maximum(a[start:], 170), a[start:])
    return Image.fromarray(a.astype("uint8")), lab


def _glare(img, lab):
    import numpy as np
    from PIL import Image

    a = np.array(img).astype(float)
    g0, g1 = int(a.shape[0] * 0.30), int(a.shape[0] * 0.48)
    a[g0:g1] = 255 - (255 - a[g0:g1]) * 0.3
    return Image.fromarray(a.clip(0, 255).astype("uint8")), lab


def _tilt(img, lab):
    from PIL import Image

    return (
        img.rotate(2.5, resample=Image.BICUBIC, fillcolor=245),
        __import__("numpy").array(
            Image.fromarray(lab).rotate(2.5, resample=Image.NEAREST, fillcolor=0)
        ),
    )


def _shadow(img, lab):
    import numpy as np
    from PIL import Image

    a = np.array(img).astype(float)
    a = a * (0.45 + 0.55 * np.linspace(0, 1, a.shape[1]))[None, :]
    return Image.fromarray(a.clip(0, 255).astype("uint8")), lab


def _dark_border(img, lab):
    import numpy as np
    from PIL import Image

    pad = 80
    out = Image.new("L", (img.width + 2 * pad, img.height + 2 * pad), 40)
    out.paste(img, (pad, pad))
    return out, np.pad(lab, pad)


def _barcode(img, lab):
    import random

    from PIL import ImageDraw

    draw, r, x = ImageDraw.Draw(img), random.Random(3), 100
    while x < img.width - 100:
        w = r.choice((3, 6, 9))
        draw.rectangle((x, img.height - 400, x + w, img.height - 250), fill=0)
        x += w + r.choice((3, 6))
    return img, lab


class TestCutsAvoidText:
    """Tile boundaries never pass through a printed line, however faint."""

    @pytest.mark.parametrize(
        "name,lines,post",
        [
            ("lines holding only '1'", _alternate(("1", "l", 0)), None),
            ("faded gray lines", _alternate(("FADED ITEM NAME 12.99", "l", 180)), None),
            ("bottom 40% faded", lambda s: _items(110, s), _fade_bottom),
            ("glare stripe", lambda s: _items(90, s), _glare),
            ("tilt 2.5 degrees", lambda s: _items(70, s), _tilt),
            ("wrapped prices", _alternate(("4.99", "r", 0)), None),
            ("shadow gradient", lambda s: _items(70, s), _shadow),
            ("dark border", lambda s: _items(70, s), _dark_border),
            ("barcode", lambda s: _items(90, s), _barcode),
        ],
    )
    @pytest.mark.parametrize("top", [40, 94])
    def test_no_cut_through_a_line(self, name, lines, post, top) -> None:
        img, lab = _text_receipt(lines(1), top=top)
        if post:
            img, lab = post(img, lab)
        assert _lines_cut(img, lab) == [], name


def _replies(first: list, then: Exception):
    """Mock side effect: the ``first`` results in order, then always ``then``."""
    queue = list(first)

    def reply(*args, **kwargs):
        item = queue.pop(0) if queue else then
        if isinstance(item, Exception):
            raise item
        return item

    return reply


class TestTileReading:
    """Failures, splits and routes of the tiled read."""

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    def test_tile_whose_halves_fail_keeps_its_capped_text(self, mock_band) -> None:
        from PIL import Image

        mock_band.side_effect = _replies(
            [OcrTruncatedError("cap", text="Milk 1.20")],
            then=VisionExtractionError("OCR HTTP error: 500"),
        )
        tile = Image.new("RGB", (300, 480), "white")
        with pytest.raises(OcrPartialError) as exc:
            _read_tile(tile, "qwen3-vl:30b", "http://t", 60.0, 1600)
        assert exc.value.text == "Milk 1.20"

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    def test_tile_that_fails_twice_is_split(self, mock_band) -> None:
        from PIL import Image

        mock_band.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            VisionExtractionError("OCR HTTP error: 500"),
            "Milk 1.20\nBread 2.10",
            "Eggs 4.40",
        ]
        tile = Image.new("RGB", (300, 480), "white")
        text, _ = _read_tile(tile, "qwen3-vl:30b", "http://t", 60.0, 1600)
        assert text.splitlines() == ["Milk 1.20", "Bread 2.10", "Eggs 4.40"]

    @pytest.mark.parametrize("overlap,aspect", [(1.0, 1.6), (-0.5, 1.6), (0.2, 0.0)])
    @patch("alibi.extraction.ocr._ocr_band_bytes", return_value="Milk 1.20")
    @patch("alibi.extraction.ocr.get_config")
    def test_tile_settings_out_of_range_are_bounded(
        self, mock_config, mock_band, overlap, aspect, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = _cfg(overlap=overlap, aspect=aspect)
        path = tmp_path / "long.png"
        Image.new("RGB", (300, 1200), (90, 90, 90)).save(path, "PNG")
        text, _ = _ocr_tiled(path, "qwen3-vl:30b", "http://t", 60.0, False, 1600)
        assert "Milk 1.20" in text

    @staticmethod
    def _cfg() -> MagicMock:
        return _cfg()

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_tall_receipt_read_in_tiles(
        self, mock_config, mock_band, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "long.jpg"
        Image.new("RGB", (300, 1200), "white").save(img_path, "JPEG")
        mock_band.side_effect = [
            "Milk 1.20\nBread 2.10\nCheese 3.30",
            "Eggs 4.40\nTea 5.50",
            "Jam 6.60\nTOTAL 23.10",
        ]
        prov: dict = {}
        text = _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov)
        assert mock_band.call_count == 3
        assert text.splitlines() == [
            "Milk 1.20",
            "Bread 2.10",
            "Cheese 3.30",
            "Eggs 4.40",
            "Tea 5.50",
            "Jam 6.60",
            "TOTAL 23.10",
        ]
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full_tiled"}

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_failed_tile_is_retried_once(
        self, mock_config, mock_band, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "long.jpg"
        Image.new("RGB", (300, 800), "white").save(img_path, "JPEG")
        mock_band.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            "Milk 1.20\nBread 2.10",
            "Eggs 4.40",
        ]
        text = _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0)
        assert text.splitlines() == ["Milk 1.20", "Bread 2.10", "Eggs 4.40"]

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_tile_at_output_cap_is_split_in_halves(
        self, mock_config, mock_band, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "dense.jpg"
        # 300x480 is exactly one tile (480 = 1.6 * 300).
        Image.new("RGB", (300, 480), "white").save(img_path, "JPEG")
        mock_band.side_effect = [
            OcrTruncatedError("cap", text="Milk"),
            "Milk 1.20\nBread 2.10\nCheese 3.30",
            "Eggs 4.40",
        ]
        text, _ = _ocr_tiled(img_path, "qwen3-vl:30b", "http://t", 60.0, False, 1600)
        assert mock_band.call_count == 3
        assert text.splitlines() == [
            "Milk 1.20",
            "Bread 2.10",
            "Cheese 3.30",
            "Eggs 4.40",
        ]

    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_tile_failure_falls_back_to_single_read(
        self, mock_config, mock_band, mock_single, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "long.jpg"
        Image.new("RGB", (300, 800), "white").save(img_path, "JPEG")
        mock_band.side_effect = VisionExtractionError("boom")
        mock_single.return_value = "Milk 1.20"
        prov: dict = {}
        assert _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov) == (
            "Milk 1.20"
        )
        assert prov["route"] == "fallback_full"

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr.get_config")
    def test_truncated_single_read_is_retried_in_tiles(
        self, mock_config, mock_single, mock_band, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "dense.jpg"
        # Aspect 1.9 is below the tiling threshold, so only a truncated
        # single read leads to tiles.
        Image.new("RGB", (400, 760), "white").save(img_path, "JPEG")
        mock_single.side_effect = OcrTruncatedError("cap", text="Milk 1.20")
        mock_band.side_effect = ["Milk 1.20\nBread 2.10", "Eggs 4.40"]
        prov: dict = {}
        text = _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov)
        assert text.splitlines() == ["Milk 1.20", "Bread 2.10", "Eggs 4.40"]
        assert prov["route"] == "fallback_full_tiled"

    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr.get_config")
    def test_truncated_read_kept_when_not_tall(
        self, mock_config, mock_single, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "wide.jpg"
        Image.new("RGB", (600, 400), "white").save(img_path, "JPEG")
        mock_single.side_effect = OcrTruncatedError("cap", text="partial text")
        prov: dict = {}
        assert _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov) == (
            "partial text"
        )
        assert prov["route"] == "fallback_full_truncated"

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr.get_config")
    def test_truncated_read_of_one_tile_crop_is_split_at_once(
        self, mock_config, mock_single, mock_band, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "squat.jpg"
        # Aspect 1.25 fits in one tile: reading that tile would repeat the
        # truncated one-pass read, so the halves are read instead.
        Image.new("RGB", (400, 500), "white").save(img_path, "JPEG")
        mock_single.side_effect = OcrTruncatedError("cap", text="Milk 1.20")
        mock_band.side_effect = ["Milk 1.20\nBread 2.10", "Eggs 4.40"]
        prov: dict = {}
        text = _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov)
        assert mock_band.call_count == 2
        assert text.splitlines() == ["Milk 1.20", "Bread 2.10", "Eggs 4.40"]
        assert prov["route"] == "fallback_full_tiled"

    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_good_tiles_kept_when_one_tile_fails(
        self, mock_config, mock_band, mock_single, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "long.jpg"
        Image.new("RGB", (300, 1200), "white").save(img_path, "JPEG")
        # The middle tile fails, and so do its halves (only full-height
        # tiles, about 400 px, of the outer ones are read).
        full = iter(["Milk 1.20\nBread 2.10\nCheese 3.30", None, None])

        def read(tile_bytes, *args, **kwargs) -> str:
            from PIL import Image as _Image

            if _Image.open(io.BytesIO(tile_bytes)).height > 300:
                text = next(full, "Tea 5.50\nJam 6.60\nTOTAL 23.10")
                if text:
                    return text
            raise VisionExtractionError("OCR HTTP error: 500")

        mock_band.side_effect = read
        mock_single.side_effect = OcrTruncatedError("cap", text="Milk 1.20")
        prov: dict = {}
        text = _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov)
        assert text.splitlines() == [
            "Milk 1.20",
            "Bread 2.10",
            "Cheese 3.30",
            "Tea 5.50",
            "Jam 6.60",
            "TOTAL 23.10",
        ]
        assert prov["route"] == "fallback_full_tiled_partial"

    @patch("alibi.extraction.ocr._ocr_single")
    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_one_pass_read_kept_when_longer_than_partial_tiles(
        self, mock_config, mock_band, mock_single, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        img_path = tmp_path / "long.jpg"
        Image.new("RGB", (300, 1200), "white").save(img_path, "JPEG")
        mock_band.side_effect = _replies(
            ["Milk 1.20"], then=VisionExtractionError("boom")
        )
        whole = "Milk 1.20\nBread 2.10\nCheese 3.30\nTOTAL 6.60"
        mock_single.return_value = whole
        prov: dict = {}
        assert _ocr_fallback(img_path, "qwen3-vl:30b", "http://t", 60.0, prov) == (
            whole
        )
        assert prov["route"] == "fallback_full"

    @patch("alibi.extraction.ocr._ocr_sliced")
    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_extreme_aspect_receipt_read_in_tiles_by_fallback_model(
        self, mock_config, mock_band, mock_sliced, tall_image: Path
    ) -> None:
        # Aspect 8: the band route skips bands that hit the output cap.
        mock_config.return_value = self._cfg()
        mock_band.return_value = "Магазин\nХлеб 45.00\nМолоко 89.90\nИТОГ 134.90"
        prov: dict = {}
        ocr_image_with_retry(tall_image, country="RU", provenance=prov)
        mock_sliced.assert_not_called()
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full_tiled"}

    @patch("alibi.extraction.ocr._ocr_sliced")
    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr.get_config")
    def test_short_sliced_primary_read_escalates_to_tiles(
        self, mock_config, mock_band, mock_sliced, tall_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_sliced.return_value = "x"
        mock_band.return_value = "Магазин\nХлеб 45.00\nИТОГ 45.00"
        prov: dict = {}
        text, was_enhanced = ocr_image_with_retry(tall_image, provenance=prov)
        assert "Хлеб 45.00" in text and was_enhanced is True
        mock_sliced.assert_called_once()
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full_tiled"}

    @patch("alibi.extraction.ocr._call_ollama_ocr")
    def test_strict_read_raises_on_output_cap(
        self, mock_call, sample_image: Path
    ) -> None:
        from alibi.extraction.ocr import _ocr_single

        mock_call.return_value = {"response": "part", "done_reason": "length"}
        with pytest.raises(OcrTruncatedError) as exc:
            _ocr_single(sample_image, "m", "http://t", 10.0, strict=True)
        assert exc.value.text == "part"
        assert _ocr_single(sample_image, "m", "http://t", 10.0) == "part"


def _merge(top: list[str], bottom: list[str], overlap: float) -> list[str]:
    return _merge_overlapping_texts(["\n".join(top), "\n".join(bottom)], overlap).split(
        "\n"
    )


class TestOverlapMerge:
    """The merge used only at boundaries without a blank row."""

    PRE = [
        "Хлеб 1 x 102.92 102.92",
        "Сыр 1 x 55.10 55.10",
        "Рис 1 x 77.40 77.40",
        "Чай 1 x 61.20 61.20",
        "Вода 1 x 30.00 30.00",
    ]

    def test_drops_repeated_overlap_lines(self) -> None:
        top = ["Milk 1.20", "Bread 2.10", "Cheese 3.30"]
        bottom = ["Bread 2.10", "Cheese 3.30", "Eggs 4.40"]
        assert _merge(top, bottom, 0.5) == top + ["Eggs 4.40"]

    def test_keeps_text_without_overlap(self) -> None:
        assert _merge(["Milk 1.20", "Bread 2.10"], ["Eggs 4.40"], 0.2) == [
            "Milk 1.20",
            "Bread 2.10",
            "Eggs 4.40",
        ]

    @pytest.mark.parametrize("overlap", [0.125, 0.2])
    def test_repeated_item_near_boundary(self, overlap) -> None:
        top = self.PRE + [
            "Пельмени 1 x 9.26 9.26",
            "Масло 1 x 207.68 207.68",
            "Пельмени 1 x 9.26 9.26",
        ]
        bottom = ["Пельмени 1 x 9.26 9.26", "Сок 1 x 214.56 214.56"]
        assert _merge(top, bottom, overlap) == top + ["Сок 1 x 214.56 214.56"]

    @pytest.mark.parametrize("overlap", [0.125, 0.2])
    def test_same_price_on_neighbouring_items(self, overlap) -> None:
        top = self.PRE + ["Молоко 1 x 89.90 89.90"]
        bottom = ["Молоко 1 x 89.90 89.90", "Кефир 1 x 89.90 89.90", "Сок 54.10"]
        assert _merge(top, bottom, overlap) == top + bottom[1:]

    @pytest.mark.parametrize(
        "a_end,b_start", [(32, 26), (30, 24), (32, 28), (31, 27), (33, 27), (34, 28)]
    )
    def test_identical_run_across_boundary(self, a_end, b_start) -> None:
        body = [f"Товар{i} {i}.{i:02d}" for i in range(1, 25)]
        full = body + ["Вода 0.5л 1.00"] * 8 + ["Сок 2.20", "Чай 3.30"]
        full += [f"Строка{i} {i}.11" for i in range(20)]
        top, bottom = full[:a_end], full[b_start:]
        assert _merge(top, bottom, (a_end - b_start) / a_end) == full

    def test_line_only_one_tile_read_is_kept(self) -> None:
        lines = [f"Товар{i} {i}.{i}5" for i in range(1, 21)]
        top = [x for x in lines[:16] if not x.startswith("Товар14 ")]
        assert _merge(top, lines[10:], 0.25) == lines
        bottom = [x for x in lines[10:] if not x.startswith("Товар12 ")]
        assert _merge(lines[:16], bottom, 0.25) == lines

    def test_cut_and_garbled_edge_lines(self) -> None:
        lines = [f"Товар{i} {i}.{i}5" for i in range(1, 21)]
        assert _merge(lines[:15] + ["Товар16 16.1"], lines[10:], 0.25) == lines
        assert _merge(lines[:16], ["oвap11 1.1"] + lines[11:], 0.25) == lines

    def test_numbers_must_match(self) -> None:
        top = ["Молоко 89.90", "Хлеб 45.00"]
        assert len(_merge(top, ["Хлеб 46.00", "Сыр 120.00"], 0.5)) == 4
        # A misread word inside a longer overlap is tolerated.
        top = ["Молоко 89.90", "Хлеб 45.00", "Сыр 120.00"]
        bottom = ["Хдеб 45.00", "Сыр 120.00", "Чай 30.00"]
        assert _merge(top, bottom, 0.6) == top + ["Чай 30.00"]

    def test_item_split_over_different_line_counts(self) -> None:
        top = [
            "Хлеб",
            "НДС 10%",
            "124.99",
            "124.99 2шт. 249.98",
            "9975 Молоко 3,2% 950г",
            "НДС 10%",
            "99.99",
            "99.99 1шт. 99.99",
        ]
        bottom = [
            "НАС 10% 124.99 2шт. 249.98",
            "9975 Нолоко 3.2% 950г",
            "HAL 10% 99.99 99.99 1шт. 99.99",
            "Сыр 120.00",
        ]
        # Joined at the middle of the overlap: the second item as the lower
        # tile read it.
        assert _merge(top, bottom, 0.8) == top[:5] + bottom[2:]

    def test_seeded_random_receipts_merge_exactly(self) -> None:
        import random

        names = ["Молоко", "Кефир", "Хлеб", "Сыр", "Вода", "Сок", "Чай", "Рис"]
        wrong = 0
        for seed in range(300):
            r = random.Random(seed)
            prices = [f"{r.randint(1, 300)}.{r.randint(0, 99):02d}" for _ in range(8)]
            full = []
            for _ in range(r.randint(30, 80)):
                p = r.choice(prices)
                full.append(f"{r.choice(names)} 1 x {p} {p}")
            per = len(full) // r.randint(2, 4)
            ov = max(1, round(per * 0.2))
            tiles, start = [], 0
            while True:
                end = min(len(full), start + per + ov)
                tiles.append("\n".join(full[start:end]))
                if end == len(full):
                    break
                start = end - ov
            out = _merge_overlapping_texts(tiles, ov / (per + ov)).split("\n")
            wrong += out != full
        assert wrong == 0
