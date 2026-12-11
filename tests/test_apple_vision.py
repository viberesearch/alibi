"""Tests for the Apple Vision OCR engine and the OCR reading selection.

The pyobjc layer is mocked; all receipts are synthetic. One darwin-only test
renders an image and runs the real Vision framework (skipped elsewhere).
"""

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from alibi.extraction import apple_vision as av
from alibi.extraction import ocr_select as sel
from alibi.extraction.apple_vision import Observation

GLM_NO_PRICES = """TEST MARKET LTD
12 Sample Street
Date: 05/03/2026 10:15
Bread
Milk
Apples
TOTAL 7.40
CARD 7.40"""

VISION_WITH_PRICES = """TEST MARKET LTD
12 Sample Street
Date: 05/03/2026 10:15
Bread 1.20
Milk 2.50
Apples 3.70
TOTAL 7.40
CARD 7.40"""

GREEK_GLM = """ΥΠΕΡΑΓΟΡΑ ΔΟΚΙΜΗ
Ημερομηνία 05/03/2026
ΨΩΜΙ
ΓΑΛΑ
ΣΥΝΟΛΟ 7.40"""


def _config(**overrides: Any) -> MagicMock:
    cfg = MagicMock()
    cfg.apple_vision_enabled = True
    cfg.apple_vision_languages = "ru-RU,en-US"
    cfg.apple_vision_margin = 0.0
    cfg.apple_vision_agree_boost = 0.1
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _tilted_receipt(slope: float, n: int = 8) -> list[Observation]:
    """Item names on the left, prices on the right, page tilted by ``slope``."""
    obs = []
    for i in range(n):
        base = 0.1 + 0.03 * i
        obs.append(Observation(f"Item {i}", 1.0, 0.1, base + slope * 0.25, 0.3, 0.015))
        obs.append(
            Observation(f"{i + 1}.50", 1.0, 0.7, base + slope * 0.75, 0.1, 0.015)
        )
    return obs


# --- row rebuild ------------------------------------------------------------


class TestRowRebuild:
    def test_level_page_pairs_name_and_price(self) -> None:
        text = av.rows_to_text(_tilted_receipt(0.0))
        assert text.splitlines()[0] == "Item 0 1.50"
        assert len(text.splitlines()) == 8

    def test_tilted_page_keeps_prices_on_their_rows(self) -> None:
        obs = _tilted_receipt(0.05)
        assert av.estimate_slope(obs) == pytest.approx(0.05, abs=0.006)
        lines = av.rows_to_text(obs).splitlines()
        assert lines == [f"Item {i} {i + 1}.50" for i in range(8)]

    def test_overlapping_segments_start_a_new_row(self) -> None:
        obs = [
            Observation("first line", 1.0, 0.1, 0.100, 0.5, 0.02),
            Observation("second line", 1.0, 0.1, 0.105, 0.5, 0.02),
        ]
        assert len(av.rebuild_rows(obs, slope=0.0)) == 2

    def test_empty_input(self) -> None:
        assert av.rows_to_text([]) == ""


class TestSpacedDecimals:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Milk 1. 89", "Milk 1.89"),
            ("TOTAL 12 ,50 B", "TOTAL 12,50 B"),
            ("Bread 1. 20 1. 20", "Bread 1.20 1.20"),
            ("Date 03. 11.26", "Date 03. 11.26"),
            ("Room 1, 10-13, 18-31", "Room 1, 10-13, 18-31"),
            ("Bldg 3, 18н", "Bldg 3, 18н"),
            ("Price 4.05 B", "Price 4.05 B"),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert av.normalize_spaced_decimals(raw) == expected


class TestTrailingGlyphs:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("= 159.9ął", "= 159.9"),
            ("54.99ł", "54.99"),
            ("2 390,0îÛîŘ", "2 390,0"),
            ("Żurek 12.50", "Żurek 12.50"),  # letters before digits stay
            ("Käse 200g", "Käse 200g"),  # ASCII unit stays
            ("Ayran 1lş", "Ayran 1lş"),  # not glued to a digit
            ("1.000×", "1.000×"),  # multiplication sign is not a glyph
        ],
    )
    def test_strip(self, raw: str, expected: str) -> None:
        assert av.strip_trailing_glyphs(raw) == expected

    def test_rows_strip_each_segment(self) -> None:
        obs = [
            Observation("МОЛОКО 89.99 * 1", 1.0, 0.1, 0.1, 0.4, 0.02),
            Observation("= 89.9ął", 0.5, 0.6, 0.1, 0.1, 0.02),
        ]
        assert av.rows_to_text(obs) == "МОЛОКО 89.99 * 1 = 89.9"


# --- engine availability and the mocked pyobjc layer -------------------------


class TestReadText:
    def test_disabled_in_config(self, tmp_path: Path) -> None:
        with patch.object(av, "recognize") as rec:
            assert (
                av.read_text(tmp_path / "x.jpg", _config(apple_vision_enabled=False))
                is None
            )
        rec.assert_not_called()

    def test_magicmock_flag_is_not_enabled(self, tmp_path: Path) -> None:
        cfg = MagicMock()  # apple_vision_enabled is a truthy MagicMock
        with patch.object(av, "recognize") as rec:
            assert av.read_text(tmp_path / "x.jpg", cfg) is None
        rec.assert_not_called()

    def test_unavailable_host(self, tmp_path: Path) -> None:
        with patch.object(av.sys, "platform", "linux"):
            assert av.is_available() is False
            assert av.read_text(tmp_path / "x.jpg", _config()) is None

    def test_unreadable_script_country_skips_vision(self, tmp_path: Path) -> None:
        with (
            patch.object(av, "is_available", return_value=True),
            patch.object(av, "recognize") as rec,
        ):
            out = av.read_text(
                tmp_path / "x.jpg", _config(), "gr", non_latin_countries={"GR", "RU"}
            )
        assert out is None
        rec.assert_not_called()

    def test_cyrillic_country_uses_vision(self, tmp_path: Path) -> None:
        obs = [Observation("ИТОГ 10.00", 1.0, 0.1, 0.1, 0.5, 0.02)]
        with (
            patch.object(av, "is_available", return_value=True),
            patch.object(av, "recognize", return_value=obs) as rec,
        ):
            out = av.read_text(
                tmp_path / "x.jpg", _config(), "RU", non_latin_countries={"GR", "RU"}
            )
        assert out == "ИТОГ 10.00"
        assert rec.call_args.args[1] == ["ru-RU", "en-US"]

    def test_vision_error_returns_none(self, tmp_path: Path) -> None:
        with (
            patch.object(av, "is_available", return_value=True),
            patch.object(av, "recognize", side_effect=RuntimeError("boom")),
        ):
            assert av.read_text(tmp_path / "x.jpg", _config()) is None

    def test_recognize_with_mocked_pyobjc(self, tmp_path: Path) -> None:
        """Boxes are flipped to a top-left origin; EXIF orientation is passed."""
        from PIL import Image

        img = tmp_path / "r.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (40, 80), "white").save(img, exif=exif)

        def rect(x: float, y: float, w: float, h: float) -> Any:
            return types.SimpleNamespace(
                origin=types.SimpleNamespace(x=x, y=y),
                size=types.SimpleNamespace(width=w, height=h),
            )

        cand = MagicMock()
        cand.string.return_value = "TOTAL 5.00"
        cand.confidence.return_value = 0.5
        observation = MagicMock()
        observation.topCandidates_.return_value = [cand]
        observation.boundingBox.return_value = rect(0.1, 0.7, 0.4, 0.05)
        request = MagicMock()
        request.results.return_value = [observation]
        handler = MagicMock()
        handler.performRequests_error_.return_value = (True, None)

        vision = types.ModuleType("Vision")
        vision.VNRecognizeTextRequest = MagicMock()  # type: ignore[attr-defined]
        vision.VNRecognizeTextRequest.alloc.return_value.init.return_value = request  # type: ignore[attr-defined]
        vision.VNRequestTextRecognitionLevelAccurate = 0  # type: ignore[attr-defined]
        vision.VNImageRequestHandler = MagicMock()  # type: ignore[attr-defined]
        init = vision.VNImageRequestHandler.alloc.return_value.initWithURL_orientation_options_  # type: ignore[attr-defined]
        init.return_value = handler
        foundation = types.ModuleType("Foundation")
        foundation.NSURL = MagicMock()  # type: ignore[attr-defined]
        objc = types.ModuleType("objc")
        objc.autorelease_pool = MagicMock()  # type: ignore[attr-defined]

        modules = {"Vision": vision, "Foundation": foundation, "objc": objc}
        with (
            patch.dict(sys.modules, modules),
            patch.object(av, "is_available", return_value=True),
        ):
            obs = av.recognize(img, ["en-US"])

        request.setUsesLanguageCorrection_.assert_called_once_with(False)
        request.setRecognitionLanguages_.assert_called_once_with(["en-US"])
        assert init.call_args.args[1] == 6
        assert len(obs) == 1
        assert obs[0].text == "TOTAL 5.00"
        assert obs[0].y == pytest.approx(0.25)


# --- selection policy -----------------------------------------------------------


class TestSelection:
    def test_vision_wins_when_glm_misses_prices(self) -> None:
        s = sel.select_reading(GLM_NO_PRICES, VISION_WITH_PRICES)
        assert s.engine == av.ENGINE_NAME
        assert s.text == VISION_WITH_PRICES
        assert s.other_text == GLM_NO_PRICES
        assert not s.both_bad

    def test_tie_keeps_glm(self) -> None:
        s = sel.select_reading(VISION_WITH_PRICES, VISION_WITH_PRICES)
        assert s.engine == "glm-ocr"

    def test_margin_keeps_glm(self) -> None:
        s = sel.select_reading(GLM_NO_PRICES, VISION_WITH_PRICES, margin=10.0)
        assert s.engine == "glm-ocr"

    def test_greek_document_keeps_glm(self) -> None:
        s = sel.select_reading(GREEK_GLM, VISION_WITH_PRICES)
        assert s.engine == "glm-ocr"
        assert s.other_text == ""
        assert "greek" in s.reasons[0]

    def test_mixed_script_vision_is_not_eligible(self) -> None:
        garbage = "ANOДEIΞH ПAPAΛABHΣ\nYПEPAГOPA 7.40\nCYNOЛO 7.40\nTAMEIO 1.20"
        s = sel.select_reading(GLM_NO_PRICES, garbage)
        assert s.engine == "glm-ocr"
        assert sel.mixed_script_share(garbage) >= sel.MIXED_TOKEN_SHARE

    def test_both_bad(self) -> None:
        loop = "\n".join(["SAMPLE LINE A", "SAMPLE LINE B"] * 30)
        s = sel.select_reading("", loop)
        assert s.both_bad

    def test_vision_rescues_empty_glm(self) -> None:
        s = sel.select_reading("", VISION_WITH_PRICES)
        assert s.engine == av.ENGINE_NAME
        assert not s.both_bad


class TestLoopTrimming:
    def test_repeated_tail_cut_to_one_copy(self) -> None:
        cycle = ["AUTH NO.: 000111", "CARDHOLDER COPY", "AMOUNT EUR 9.99", "THANK YOU"]
        glm = "\n".join(["SHOP", "Coffee 9.99"] + cycle * 6 + ["THAN"])
        vision = "\n".join(["SHOP", "Coffee 9.99"] + cycle)
        trimmed = sel.trim_hallucinated_tail(glm, vision)
        assert trimmed.splitlines() == ["SHOP", "Coffee 9.99"] + cycle

    def test_item_repeated_on_the_receipt_is_kept(self) -> None:
        block = ["Water 0.5L", "1 x 0.80 = 0.80"]
        lines = ["SHOP"] + block * 2 + ["Bread", "1 x 1.20 = 1.20", "TOTAL 2.80"]
        glm = "\n".join(lines)
        assert sel.trim_hallucinated_tail(glm, glm) == glm

    def test_no_vision_text_no_trim(self) -> None:
        glm = "\n".join(["A LINE", "B LINE"] * 10)
        assert sel.trim_hallucinated_tail(glm, "") == glm


class TestCrossCheck:
    def test_agree(self) -> None:
        assert sel.cross_check_total(7.4, VISION_WITH_PRICES) == "agree"

    def test_agree_whole_amount_with_thousands_space(self) -> None:
        assert sel.cross_check_total(30140, "ИТОГО: 30 140") == "agree"

    @pytest.mark.parametrize(
        "printed", ["1,178.50", "1.178,50", "1 178,50", "1'178.50", "1178.50"]
    )
    def test_agree_with_thousands_separators(self, printed: str) -> None:
        assert sel.cross_check_total(1178.5, f"Bread 8.50\nTOTAL {printed}") == "agree"

    def test_grouped_amount_is_not_its_tail(self) -> None:
        assert 178.5 not in sel.amounts_in("TOTAL 1'178.50")

    def test_disagree(self) -> None:
        other = VISION_WITH_PRICES.replace("7.40", "8.40")
        assert sel.cross_check_total(7.4, other) == "disagree"

    def test_nothing_to_compare(self) -> None:
        assert sel.cross_check_total(None, VISION_WITH_PRICES) is None
        assert sel.cross_check_total(7.4, "") is None

    def test_apply_boosts_confidence_on_agreement(self) -> None:
        from alibi.extraction import vision

        extracted: dict[str, Any] = {"total": 7.4, "_two_stage_confidence": 0.6}
        prov = {"model": "apple-vision", "other_text": VISION_WITH_PRICES}
        with patch("alibi.extraction.vision.get_config", return_value=_config()):
            vision._apply_ocr_cross_check(extracted, prov, "receipt")
        assert extracted["_ocr_model"] == "apple-vision"
        assert extracted["_ocr_cross_check"] == "agree"
        assert extracted["_two_stage_confidence"] == pytest.approx(0.7)
        assert "_cv_needs_review" not in extracted

    def test_apply_flags_review_on_disagreement(self) -> None:
        from alibi.extraction import vision

        extracted: dict[str, Any] = {"total": 7.4, "_two_stage_confidence": 0.9}
        other = VISION_WITH_PRICES.replace("7.40", "8.40")
        prov = {"model": "glm-ocr", "other_text": other}
        with patch("alibi.extraction.vision.get_config", return_value=_config()):
            vision._apply_ocr_cross_check(extracted, prov, "receipt")
        assert extracted["_ocr_cross_check"] == "disagree"
        assert extracted["_cv_needs_review"] is True
        assert extracted["_two_stage_confidence"] == 0.9


# --- OCR stage routing ------------------------------------------------------------


class TestOcrStageRouting:
    def _cfg(self, fallback: str | None = "qwen3-vl:30b") -> MagicMock:
        cfg = _config()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://localhost:11434"
        cfg.ollama_ocr_fallback_model = fallback
        return cfg

    def test_vision_kept_and_fallback_not_called(self, tmp_path: Path) -> None:
        from alibi.extraction import ocr

        prov: dict[str, Any] = {}
        with (
            patch("alibi.extraction.ocr.get_config", return_value=self._cfg()),
            patch.object(av, "read_text", return_value=VISION_WITH_PRICES),
            patch.object(
                ocr, "_ocr_with_retry_inner", return_value=(GLM_NO_PRICES, False)
            ) as inner,
            patch.object(ocr, "_ocr_fallback") as fb,
        ):
            text, _ = ocr.ocr_image_with_retry(tmp_path / "r.jpg", provenance=prov)
        assert text == VISION_WITH_PRICES
        assert prov == {
            "model": "apple-vision",
            "route": "apple_vision",
            "other_text": GLM_NO_PRICES,
        }
        assert inner.call_args.args[4] is None  # glm-ocr runs without fallback
        fb.assert_not_called()

    def test_fallback_when_both_readings_bad(self, tmp_path: Path) -> None:
        from alibi.extraction import ocr

        def tiled_read(*args: Any) -> str:
            args[4]["model"], args[4]["route"] = args[1], "fallback_crop_tiled"
            return VISION_WITH_PRICES

        prov: dict[str, Any] = {}
        with (
            patch("alibi.extraction.ocr.get_config", return_value=self._cfg()),
            patch.object(av, "read_text", return_value="short"),
            patch.object(
                ocr,
                "_ocr_with_retry_inner",
                side_effect=ocr.VisionExtractionError("500"),
            ),
            patch.object(ocr, "_ocr_fallback", side_effect=tiled_read) as fb,
        ):
            text, enhanced = ocr.ocr_image_with_retry(
                tmp_path / "r.jpg", provenance=prov
            )
        fb.assert_called_once()
        assert text == VISION_WITH_PRICES
        assert enhanced is True
        assert prov["model"] == "qwen3-vl:30b"
        # The fallback's own route (tiles for a tall receipt) is kept.
        assert prov["route"] == "fallback_crop_tiled"

    def test_vision_unavailable_keeps_existing_path(self, tmp_path: Path) -> None:
        from alibi.extraction import ocr

        prov: dict[str, Any] = {}
        with (
            patch("alibi.extraction.ocr.get_config", return_value=self._cfg(None)),
            patch.object(av, "read_text", return_value=None),
            patch.object(
                ocr, "_ocr_with_retry_inner", return_value=(GLM_NO_PRICES, False)
            ) as inner,
        ):
            text, _ = ocr.ocr_image_with_retry(tmp_path / "r.jpg", provenance=prov)
        assert text == GLM_NO_PRICES
        assert prov == {}
        inner.assert_called_once()


def test_yaml_records_ocr_engine_and_cross_check(tmp_path: Path) -> None:
    import yaml

    from alibi.extraction.yaml_cache import write_yaml_cache

    src = tmp_path / "receipt.jpg"
    src.write_bytes(b"x")
    path = write_yaml_cache(
        src,
        {"vendor": "TEST MARKET", "total": 7.4},
        document_type="receipt",
        ocr_model="apple-vision",
        ocr_cross_check="disagree",
        needs_review=True,
    )
    assert path is not None
    meta = yaml.safe_load(path.read_text())["_meta"]
    assert meta["ocr_model"] == "apple-vision"
    assert meta["ocr_cross_check"] == "disagree"
    assert meta["version"] == 5


# --- real Vision (darwin only) ---------------------------------------------------


@pytest.mark.skipif(not av.is_available(), reason="Apple Vision not available")
def test_real_vision_reads_rendered_receipt(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    draw.text((40, 60), "SAMPLE SHOP", fill="black", font=font)
    draw.text((40, 180), "Bread", fill="black", font=font)
    draw.text((640, 180), "1.20", fill="black", font=font)
    draw.text((40, 300), "TOTAL", fill="black", font=font)
    draw.text((640, 300), "1.20", fill="black", font=font)
    path = tmp_path / "synthetic.png"
    img.save(path)

    text = av.rows_to_text(av.recognize(path, ["en-US"]))
    lines = text.splitlines()
    assert any("Bread" in ln and "1.20" in ln for ln in lines), text
    assert any("TOTAL" in ln and "1.20" in ln for ln in lines), text


# --- review round 1 ----------------------------------------------------------------


class TestReviewFixes:
    def test_greek_receipt_items_not_trimmed(self) -> None:
        """Vision is not a witness on a Greek receipt: repeated items stay."""
        lines = ["ΥΠΕΡΑΓΟΡΑ ΔΟΚΙΜΗ", "Ημερομηνία 05/03/2026"]
        lines += ["ΓΑΛΑ 1Λ 1.20"] * 5 + ["ΣΥΝΟΛΟ 6.00"]
        glm = "\n".join(lines)
        vision = "YПEPAГOPA ΔOKIMH\nГAΛA 1Λ 1.20\nCYNOΛO 6.00"
        s = sel.select_reading(glm, vision)
        assert s.engine == "glm-ocr"
        assert s.text.count("1.20") == 5

    def test_whole_total_does_not_agree_with_time_or_date(self) -> None:
        assert sel.cross_check_total(5.0, "PAID\n15:05\nTHANK YOU") is None
        assert sel.cross_check_total(12.0, "Date 12/03/2026\nTHANK YOU") is None
        assert sel.cross_check_total(12.0, "TOTAL 12\nDate 12/03/2026") == "agree"

    def test_boost_never_lifts_out_of_review(self) -> None:
        from alibi.extraction import vision

        extracted: dict[str, Any] = {"total": 7.4, "_two_stage_confidence": 0.45}
        prov = {"model": "apple-vision", "other_text": VISION_WITH_PRICES}
        with patch("alibi.extraction.vision.get_config", return_value=_config()):
            vision._apply_ocr_cross_check(extracted, prov, "receipt")
        assert extracted["_ocr_cross_check"] == "agree"
        assert extracted["_two_stage_confidence"] == 0.45

    def test_glm_failed_and_vision_mediocre_goes_to_fallback(self) -> None:
        sideways = "\n".join(["lI ..; ,' iI ll", "nn uu oo ll ii", "TI 1I ll II Il"])
        s = sel.select_reading("", sideways)
        assert s.both_bad

    def test_price_column_witnessed_inside_vision_rows_is_kept(self) -> None:
        glm = "\n".join(
            ["SHOP", "WATER 0.5L", "WATER 0.5L", "WATER 0.5L", "WATER 0.5L"]
            + ["WATER 0.5L"]
            + ["0.60"] * 5
            + ["TOTAL 3.00"]
        )
        vision = "\n".join(["SHOP"] + ["WATER 0.5L 0.60"] * 5 + ["TOTAL 3.00"])
        assert sel.trim_hallucinated_tail(glm, vision) == glm

    def test_single_line_repeat_is_not_a_loop(self) -> None:
        glm = "\n".join(["SHOP", "Bread 1.20"] + ["0.60"] * 5 + ["TOTAL 4.20"])
        vision = "SHOP\nBread 1.20\nTOTAL 4.20"
        assert sel.trim_hallucinated_tail(glm, vision) == glm

    def test_uncovered_letters_make_vision_ineligible(self) -> None:
        glm = "UAB PREKYBA\nŪkiškas pienas 1.20\nŽuvų filė 3.40\nĮvairūs 1.00\nsūris ėė 2.00\nSUMA 7.60"
        vision = "UAB PREKYBA\nUkiskas pienas 1.20\nZuvu file 3.40\nIvairus 1.00\nsuris ee 2.00\nSUMA 7.60"
        s = sel.select_reading(glm, vision, vision_languages=["ru-RU", "en-US"])
        assert s.engine == "glm-ocr"
        assert "letters outside" in s.reasons[0]
        assert sel.uncovered_letters(glm, ["pl-PL"]) >= {"ū", "ė"}

    def test_multi_image_records_page_engines(self, tmp_path: Path) -> None:
        from alibi.extraction import vision

        pages = [tmp_path / "p1.jpg", tmp_path / "p2.jpg"]
        for p in pages:
            p.write_bytes(b"x")
        engines = iter(["apple-vision", "glm-ocr"])

        def fake_ocr(path: Path, **kwargs: Any) -> tuple[str, bool]:
            kwargs["provenance"]["model"] = next(engines)
            return VISION_WITH_PRICES, False

        cfg = _config(skip_llm_threshold=0.0, ocr_timeout=10.0)
        with (
            patch("alibi.extraction.vision.get_config", return_value=cfg),
            patch("alibi.extraction.ocr.ocr_image_with_retry", side_effect=fake_ocr),
        ):
            out = vision.extract_from_images(pages, doc_type="receipt")
        assert out["_ocr_model"] == "apple-vision+glm-ocr"

    def test_doctr_path_skips_vision(self) -> None:
        # PDF pages run Vision (tests/test_pdf_extraction.py); the doctr
        # comparison keeps glm-ocr alone.
        import inspect

        from alibi.extraction import doctr_ocr

        assert "use_apple_vision=False" in inspect.getsource(doctr_ocr)

    def test_use_apple_vision_false_does_not_call_vision(self, tmp_path: Path) -> None:
        from alibi.extraction import ocr

        cfg = _config()
        cfg.ollama_ocr_model, cfg.ollama_url = "glm-ocr", "http://localhost:11434"
        cfg.ollama_ocr_fallback_model = None
        with (
            patch("alibi.extraction.ocr.get_config", return_value=cfg),
            patch.object(av, "read_text") as rt,
            patch.object(
                ocr, "_ocr_with_retry_inner", return_value=(GLM_NO_PRICES, False)
            ),
        ):
            ocr.ocr_image_with_retry(tmp_path / "r.jpg", use_apple_vision=False)
        rt.assert_not_called()


GREEK_RECEIPT_PASS = [
    "ΥΠΕΡΑΓΟΡΑ ΔΟΚΙΜΗ ΛΤΔ",
    "ΑΦΜ 10419731U",
    "Ημερομηνία 05/03/2026 10:15",
    "ΨΩΜΙ 1.20",
    "ΓΑΛΑ 2.50",
    "ΜΗΛΑ 3.70",
    "ΣΥΝΟΛΟ 7.40",
    "ΜΕΤΡΗΤΑ 7.40",
]


class TestLoopOnTheVisionPath:
    def _cfg(self) -> MagicMock:
        cfg = _config()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://localhost:11434"
        cfg.ollama_ocr_fallback_model = "qwen3-vl:30b"
        return cfg

    def test_greek_loop_is_cut_without_the_fallback_model(self, tmp_path: Path) -> None:
        from alibi.extraction import ocr

        loop = "\n".join(GREEK_RECEIPT_PASS * 8)
        prov: dict[str, Any] = {}
        with (
            patch("alibi.extraction.ocr.get_config", return_value=self._cfg()),
            patch.object(av, "read_text", return_value=VISION_WITH_PRICES),
            patch.object(ocr, "_ocr_with_retry_inner", return_value=(loop, False)),
            patch.object(ocr, "_ocr_fallback") as fb,
        ):
            text, _ = ocr.ocr_image_with_retry(tmp_path / "r.jpg", provenance=prov)
        fb.assert_not_called()
        assert text == "\n".join(GREEK_RECEIPT_PASS)
        assert prov["model"] == "glm-ocr" and prov["route"] == "primary"

    def test_a_loop_no_longer_outscores_a_clean_vision_reading(self) -> None:
        # Typos keep the passes apart for the exact-line loop trim; with the
        # loop counted once per (name, price), Vision wins on the receipt it
        # reads cleanly.
        rows = ["Bread 1.20", "Milk 2.50", "Apples 3.70"]
        passes = [
            "\n".join(
                ["TEST MARKET LTD", "Date: 05/03/2026 10:15"]
                + [r.replace("e", "e" * (1 + n % 2), 1) for r in rows]
                + [f"TOTAL 7.40 {n}"]
            )
            for n in range(20)
        ]
        looped = "\n".join(passes)
        assert sel.assess_reading(looped).items <= 12
        s = sel.select_reading(looped, VISION_WITH_PRICES)
        assert s.engine == "apple-vision"

    def test_headerless_fallback_does_not_replace_the_better_reading(
        self, tmp_path: Path
    ) -> None:
        from alibi.extraction import ocr

        both_bad = sel.Selection(
            text=VISION_WITH_PRICES,
            engine="glm-ocr",
            other_text="",
            both_bad=True,
            reasons=[],
            scores={},
        )
        prov: dict[str, Any] = {}
        with (
            patch("alibi.extraction.ocr.get_config", return_value=self._cfg()),
            patch.object(av, "read_text", return_value="x"),
            patch.object(ocr, "_ocr_with_retry_inner", return_value=("y", False)),
            patch.object(sel, "select_reading", return_value=both_bad),
            patch.object(ocr, "_ocr_fallback", return_value="Bread 1.20\nPAYMENT 7.40"),
        ):
            text, _ = ocr.ocr_image_with_retry(tmp_path / "r.jpg", provenance=prov)
        assert text == VISION_WITH_PRICES
        assert prov["model"] == "glm-ocr"
        assert prov["other_text"] == "Bread 1.20\nPAYMENT 7.40"


class TestPartialCrossCheck:
    _FULL = (
        "K.S. PETS GARDEN LIMITED\nVAT 10419731U\nDate 10/12/2026 12:01\n"
        "Dog food 50.65\nTOTAL 56.00\nPAYMENT 56.00"
    )
    _CUT = "Dog food 50.65\nSIX PAYMENT 56.00"

    def test_cut_off_reading_is_partial(self) -> None:
        assert sel.cross_check_total(56.0, self._FULL, kept_text=self._CUT) == "partial"

    def test_same_coverage_still_agrees(self) -> None:
        assert sel.cross_check_total(56.0, self._FULL, kept_text=self._FULL) == "agree"

    def test_one_missing_field_is_not_partial(self) -> None:
        kept = self._FULL.replace("VAT 10419731U\n", "")
        assert sel.cross_check_total(56.0, self._FULL, kept_text=kept) == "agree"

    def test_partial_flags_review_and_gives_no_boost(self) -> None:
        extracted: dict[str, Any] = {
            "total": 56.0,
            "raw_text": self._CUT,
            "_two_stage_confidence": 0.8,
        }
        from alibi.extraction import vision

        with patch("alibi.extraction.vision.get_config", return_value=_config()):
            vision.apply_total_cross_check(extracted, self._FULL, "receipt")
        assert extracted["_ocr_cross_check"] == "partial"
        assert extracted["_cv_needs_review"] is True
        assert extracted["_two_stage_confidence"] == 0.8


# --- steep slope check (round 8, R7.1) ---------------------------------------


def _label_amount_receipt() -> list[Observation]:
    """A level receipt: labels on the left, amounts in a right column."""
    rows = [
        ("TEST SHOP LTD", None),
        ("Date 13/11/2026 11:59", None),
        ("RED BULL", "4.20"),
        ("Subtotal", "3.53"),
        ("VAT1 19.00%", "0.67"),
        ("Total EUR", "4.20"),
        ("Paid Cash EUR", "4.20"),
    ]
    obs = []
    for i, (label, amount) in enumerate(rows):
        y = 0.1 + 0.03 * i
        obs.append(Observation(label, 1.0, 0.1, y, 0.3, 0.015))
        if amount:
            obs.append(Observation(amount, 1.0, 0.7, y, 0.1, 0.015))
    return obs


class TestSteepSlopeCheck:
    def test_wrong_steep_slope_loses_to_slope_zero(self) -> None:
        obs = _label_amount_receipt()
        with patch.object(av, "estimate_slope", return_value=-0.115):
            skewed = av.rows_to_text(obs, slope=-0.115)
            text = av.best_rows_text(obs)
        assert "Subtotal 3.53" not in skewed  # the amount column moved a row
        assert "Subtotal 3.53" in text and "Total EUR 4.20" in text

    def test_true_tilt_keeps_its_slope(self) -> None:
        obs = _tilted_receipt(0.06, n=20)
        text = av.best_rows_text(obs)
        assert text.splitlines() == [f"Item {i} {i + 1}.50" for i in range(20)]

    def test_level_page_unchanged(self) -> None:
        obs = _label_amount_receipt()
        assert av.best_rows_text(obs) == av.rows_to_text(obs)

    def test_max_slope_is_capped(self) -> None:
        assert av._MAX_SLOPE <= 0.10


class TestCrossCheckIgnoresTaxLines:
    def test_vat_amount_does_not_confirm_a_total(self) -> None:
        other = "Subtotal 3.53\nVAT1 19.00% 0.67\nTotal EUR4.20\nPaid Cash EUR4.20"
        assert sel.cross_check_total(0.67, other) != "agree"
        assert sel.cross_check_total(4.2, other) == "agree"

    def test_total_on_a_plain_line_still_agrees(self) -> None:
        assert sel.cross_check_total(7.4, "Milk 2.50\nCARD 7.40") == "agree"


class TestSlopeTieBreak:
    def _label_amount_rows(self, slope: float) -> list[Observation]:
        rows = [
            ("CAFE", None),
            ("Coffee", "3.50"),
            ("Cake", "4.00"),
            ("Subtotal", "7.50"),
            ("VAT 19%", "1.20"),
            ("TOTAL", "8.70"),
        ]
        obs = []
        for r, (label, amount) in enumerate(rows):
            base = 0.1 + r * 0.05
            obs.append(Observation(label, 1.0, 0.1, base + slope * 0.1, 0.2, 0.02))
            if amount:
                obs.append(Observation(amount, 1.0, 0.7, base + slope * 0.7, 0.1, 0.02))
        return obs

    def test_correct_tilt_wins_a_score_tie_over_split_flat_rows(self) -> None:
        obs = self._label_amount_rows(0.06)
        assert av.estimate_slope(obs) == pytest.approx(0.06, abs=0.005)
        lines = av.best_rows_text(obs).splitlines()
        assert "Subtotal 7.50" in lines and "VAT 19% 1.20" in lines


class TestTotalLineWithVat:
    @pytest.mark.parametrize(
        "line",
        ["TOTAL INCL. VAT 25.00", "Total (VAT incl.) 25.00", "TOTAL 25.00 VAT 3.99"],
    )
    def test_total_line_mentioning_vat_confirms_the_total(self, line) -> None:
        assert sel.contains_total(line, 25.0)
        assert sel.cross_check_total(25.0, line) == "agree"

    @pytest.mark.parametrize("line", ["VAT 19% 3.99", "Subtotal 25.00"])
    def test_vat_and_subtotal_rows_still_do_not(self, line) -> None:
        total = 3.99 if line.startswith("VAT") else 25.0
        assert not sel.contains_total(line, total)
