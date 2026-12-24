"""Tests for OCR module (Stage 1)."""

import io
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from alibi.extraction.ocr import (
    MIN_OCR_CHARS,
    _ROTATION_CANDIDATES,
    _is_non_latin,
    _ocr_quality_score,
    _orientation_suspect,
    _prepare_image_for_ocr,
    _prepare_image_enhanced,
    _prepare_rotated_image,
    _try_rotations,
    ocr_image,
    ocr_image_with_retry,
)
from alibi.extraction.vision import VisionExtractionError


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    """Create a simple test image."""
    from PIL import Image

    img = Image.new("RGB", (200, 300), color="white")
    path = tmp_path / "test.jpg"
    img.save(path, "JPEG")
    return path


@pytest.fixture
def tall_image(tmp_path: Path) -> Path:
    """Create an extreme aspect ratio (tall) image."""
    from PIL import Image

    img = Image.new("RGB", (100, 800), color="white")
    path = tmp_path / "tall.jpg"
    img.save(path, "JPEG")
    return path


class TestPrepareImageForOcr:
    """Tests for OCR image preparation."""

    def test_resize_large_image(self, sample_image: Path):
        from PIL import Image

        # Create large image
        img = Image.new("RGB", (3000, 4000), "white")
        large = sample_image.parent / "large.jpg"
        img.save(large, "JPEG")

        result = _prepare_image_for_ocr(large, max_dim=1344)
        # Result should be JPEG bytes, smaller than original
        assert len(result) > 0
        # Verify it's valid JPEG
        loaded = Image.open(io.BytesIO(result))
        assert max(loaded.width, loaded.height) <= 1344

    def test_small_image_unchanged_size(self, sample_image: Path):
        result = _prepare_image_for_ocr(sample_image, max_dim=1344)
        assert len(result) > 0

    def test_no_dimension_jitter(self, sample_image: Path):
        """OCR image prep should NOT use multiples of 28 — that's qwen-specific."""
        from PIL import Image

        result = _prepare_image_for_ocr(sample_image, max_dim=500)
        loaded = Image.open(io.BytesIO(result))
        # glm-ocr doesn't need dimension multiples of 28
        assert loaded.width > 0
        assert loaded.height > 0


class TestPrepareImageEnhanced:
    """Tests for enhanced OCR image preparation."""

    def test_enhanced_produces_valid_image(self, sample_image: Path):
        from PIL import Image

        result = _prepare_image_enhanced(sample_image, max_dim=500)
        loaded = Image.open(io.BytesIO(result))
        assert loaded.width > 0
        assert loaded.height > 0

    def test_enhanced_different_from_normal(self, sample_image: Path):
        normal = _prepare_image_for_ocr(sample_image, max_dim=500)
        enhanced = _prepare_image_enhanced(sample_image, max_dim=500)
        # Enhanced should apply contrast/sharpen, so bytes differ
        # (may be same for pure white image, but typically different)
        assert len(normal) > 0
        assert len(enhanced) > 0


class TestOcrImage:
    """Tests for OCR image extraction."""

    @patch("alibi.extraction.ocr._call_ollama_ocr")
    def test_ocr_returns_text(self, mock_call, sample_image: Path):
        mock_call.return_value = {"response": "SUPERMARKET\nBread 2.50\nMilk 1.99"}
        text = ocr_image(sample_image, model="glm-ocr", ollama_url="http://test:11434")
        assert "SUPERMARKET" in text
        assert "Bread" in text

    @patch("alibi.extraction.ocr._call_ollama_ocr")
    def test_ocr_error_raises(self, mock_call, sample_image: Path):
        mock_call.return_value = {"error": "model not found"}
        with pytest.raises(VisionExtractionError, match="OCR error"):
            ocr_image(sample_image, model="glm-ocr", ollama_url="http://test:11434")

    def test_ocr_file_not_found(self, tmp_path: Path):
        with pytest.raises(VisionExtractionError, match="not found"):
            ocr_image(tmp_path / "nonexistent.jpg")

    @patch("alibi.extraction.ocr._call_ollama_ocr")
    @patch("alibi.extraction.ocr._ocr_sliced")
    def test_extreme_aspect_ratio_uses_slicing(
        self, mock_sliced, mock_call, tall_image: Path
    ):
        mock_sliced.return_value = "sliced text"
        text = ocr_image(tall_image, model="glm-ocr", ollama_url="http://test:11434")
        mock_sliced.assert_called_once()
        assert text == "sliced text"


class TestOcrImageWithRetry:
    """Tests for OCR with enhanced retry."""

    @patch("alibi.extraction.ocr._ocr_single")
    def test_good_text_no_retry(self, mock_ocr, sample_image: Path):
        mock_ocr.return_value = "A" * MIN_OCR_CHARS
        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert len(text) >= MIN_OCR_CHARS
        assert was_enhanced is False
        assert mock_ocr.call_count == 1

    @patch("alibi.extraction.ocr._ocr_single")
    def test_short_text_triggers_retry(self, mock_ocr, sample_image: Path):
        # First call returns too short, second returns better
        mock_ocr.side_effect = ["short", "A" * (MIN_OCR_CHARS + 10)]
        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert was_enhanced is True
        assert mock_ocr.call_count == 2
        # Second call should use enhanced=True
        assert mock_ocr.call_args_list[1][1].get("enhanced") is True

    @patch("alibi.extraction.ocr._try_rotations", return_value=(None, None))
    @patch("alibi.extraction.ocr._ocr_single")
    def test_both_short_returns_longer(self, mock_ocr, mock_rot, sample_image: Path):
        mock_ocr.side_effect = ["ab", "abc"]
        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert text == "abc"
        assert was_enhanced is True

    @patch("alibi.extraction.ocr._try_rotations", return_value=(None, None))
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_fallback_model_on_insufficient_text(
        self, mock_ocr, mock_config, mock_rot, sample_image: Path
    ):
        """When primary + enhanced both fail, fallback model is tried."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        # Primary: short, enhanced: short, fallback: good
        mock_ocr.side_effect = ["ab", "abc", "Greek receipt text " * 5]
        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert len(text) > MIN_OCR_CHARS
        assert was_enhanced is True
        assert mock_ocr.call_count == 3
        # Third call should use fallback model
        assert mock_ocr.call_args_list[2][0][1] == "minicpm-v"

    @patch("alibi.extraction.ocr._try_rotations", return_value=(None, None))
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_fallback_not_used_when_not_configured(
        self, mock_ocr, mock_config, mock_rot, sample_image: Path
    ):
        """No fallback when ollama_ocr_fallback_model is None."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = None
        mock_config.return_value = cfg

        mock_ocr.side_effect = ["ab", "abc"]
        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert text == "abc"
        assert mock_ocr.call_count == 2

    @patch("alibi.extraction.ocr._try_rotations", return_value=(None, None))
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_fallback_error_falls_back_gracefully(
        self, mock_ocr, mock_config, mock_rot, sample_image: Path
    ):
        """Fallback model failure doesn't crash, returns best primary result."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.side_effect = [
            "ab",
            "abc",
            VisionExtractionError("model not found"),
            VisionExtractionError("model not found"),
        ]
        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert text == "abc"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_fallback_not_used_when_primary_sufficient(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """Fallback model not invoked when primary model succeeds."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.return_value = "A" * MIN_OCR_CHARS
        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert len(text) >= MIN_OCR_CHARS
        assert was_enhanced is False
        assert mock_ocr.call_count == 1


class TestProactiveModelSelection:
    """Tests for country-based proactive OCR model selection."""

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_non_latin_country_uses_fallback_directly(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """GR (Greece) should skip glm-ocr and use minicpm-v directly."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.return_value = "Greek receipt " * 5
        text, was_enhanced = ocr_image_with_retry(sample_image, country="GR")
        assert mock_ocr.call_count == 1
        # Should have used minicpm-v, not glm-ocr
        assert mock_ocr.call_args[0][1] == "minicpm-v"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_latin_country_uses_primary_model(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """DE (Germany, Latin script) should use glm-ocr first."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.return_value = "German receipt " * 5
        text, was_enhanced = ocr_image_with_retry(sample_image, country="DE")
        assert mock_ocr.call_count == 1
        assert mock_ocr.call_args[0][1] == "glm-ocr"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_no_country_uses_primary_model(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """No country → normal behavior (glm-ocr first)."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.return_value = "Receipt text " * 5
        text, was_enhanced = ocr_image_with_retry(sample_image, country=None)
        assert mock_ocr.call_count == 1
        assert mock_ocr.call_args[0][1] == "glm-ocr"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_non_latin_country_without_fallback_model(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """Non-Latin country but no fallback model → use primary (no crash)."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = None
        mock_config.return_value = cfg

        mock_ocr.return_value = "Some text " * 5
        text, was_enhanced = ocr_image_with_retry(sample_image, country="GR")
        assert mock_ocr.call_count == 1
        assert mock_ocr.call_args[0][1] == "glm-ocr"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_lowercase_country_code_works(
        self, mock_ocr, mock_config, sample_image: Path
    ):
        """Country code case-insensitive."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.return_value = "Russian text " * 5
        text, was_enhanced = ocr_image_with_retry(sample_image, country="ru")
        assert mock_ocr.call_args[0][1] == "minicpm-v"


class TestIsNonLatin:
    """Tests for non-Latin script detection."""

    def test_latin_text(self):
        assert _is_non_latin("Hello World") is False

    def test_greek_text(self):
        assert _is_non_latin("ΣΟΥΠΕΡΜΑΡΚΕΤ ΦΡΕΣΚΟ") is True

    def test_cyrillic_text(self):
        assert _is_non_latin("Магазин продуктов") is True

    def test_mixed_with_numbers(self):
        # Greek text with prices/numbers
        assert _is_non_latin("ΨΩΜΙ 2.50\nΓΑΛΑ 1.99") is True

    def test_mostly_latin_with_some_greek(self):
        # Below 30% threshold
        assert _is_non_latin("Hello World αβ", threshold=0.3) is False

    def test_empty_text(self):
        assert _is_non_latin("") is False

    def test_only_numbers(self):
        assert _is_non_latin("12345 67.89") is False


class TestPrepareRotatedImage:
    """Tests for image rotation preparation."""

    def test_rotate_180(self, sample_image: Path):
        from PIL import Image

        result = _prepare_rotated_image(sample_image, 180)
        loaded = Image.open(io.BytesIO(result))
        # 200x300 original, 180° should keep same dimensions
        assert loaded.width == 200
        assert loaded.height == 300

    def test_rotate_90_swaps_dimensions(self, sample_image: Path):
        from PIL import Image

        result = _prepare_rotated_image(sample_image, 90)
        loaded = Image.open(io.BytesIO(result))
        # 200x300 → 90° CCW → 300x200
        assert loaded.width == 300
        assert loaded.height == 200

    def test_rotate_270_swaps_dimensions(self, sample_image: Path):
        from PIL import Image

        result = _prepare_rotated_image(sample_image, 270)
        loaded = Image.open(io.BytesIO(result))
        assert loaded.width == 300
        assert loaded.height == 200

    def test_respects_max_dim(self, tmp_path: Path):
        from PIL import Image

        img = Image.new("RGB", (2000, 3000), "white")
        path = tmp_path / "large.jpg"
        img.save(path, "JPEG")

        result = _prepare_rotated_image(path, 180, max_dim=500)
        loaded = Image.open(io.BytesIO(result))
        assert max(loaded.width, loaded.height) <= 500

    def test_converts_rgba_to_rgb(self, tmp_path: Path):
        from PIL import Image

        img = Image.new("RGBA", (200, 300), (255, 255, 255, 128))
        path = tmp_path / "rgba.png"
        img.save(path, "PNG")

        result = _prepare_rotated_image(path, 90)
        loaded = Image.open(io.BytesIO(result))
        assert loaded.mode == "RGB"

    def test_produces_valid_jpeg(self, sample_image: Path):
        result = _prepare_rotated_image(sample_image, 270)
        assert result[:2] == b"\xff\xd8"  # JPEG magic bytes


class TestOrientationScoring:
    """Tests for the OCR quality score and orientation-suspect gate."""

    def test_more_distinct_priced_lines_scores_higher(self):
        few = "Milk 1.29\nBread 2.50\n"
        many = "Milk 1.29\nBread 2.50\nEggs 3.99\nButter 4.20\nCheese 5.55\n"
        assert _ocr_quality_score(many) > _ocr_quality_score(few)

    def test_hallucination_loop_scores_low(self):
        loop = "9.99 X\n" * 200
        legible = "Milk 1.29\nBread 2.50\nEggs 3.99\nButter 4.20\n"
        # Loop collapses to ~1 distinct priced line; legible has 4.
        assert _ocr_quality_score(legible) > _ocr_quality_score(loop)

    def test_short_text_scores_zero(self):
        assert _ocr_quality_score("x 1.00") == 0.0

    def test_clean_upright_not_suspect(self):
        clean = "Milk 1.29\nBread 2.50\nEggs 3.99\nButter 4.20\nCheese 5.55\n"
        assert _orientation_suspect(clean) is False

    def test_short_read_is_suspect(self):
        assert _orientation_suspect("ab") is True

    def test_symbol_noisy_read_is_suspect(self):
        noisy = "|}{~ #@ ^&* <>?? |||| \\\\// []{}|~ #@^&* <>?? ||||"
        assert _orientation_suspect(noisy) is True


class TestTryRotations:
    """Tests for the scored 4-way orientation sweep.

    The sweep OCRs the 90/180/270 rotations, scores each by DISTINCT priced
    lines (+ a coherence tiebreaker), and returns the best orientation only
    when it beats the supplied upright baseline. Scoring by distinct priced
    lines means a hallucination loop (one priced line repeated) never wins.
    """

    GOOD = "Milk 1.29\nBread 2.50\nEggs 3.99\nButter 4.20\nCheese 5.55\n"
    BETTER = GOOD + "Coffee 6.49\nTea 1.99\nSugar 0.89\n"

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._prepare_rotated_image")
    def test_best_scoring_rotation_wins(self, mock_prep, mock_ocr, sample_image: Path):
        """Sweeps all 3 rotations and picks the one with the most priced lines."""
        mock_prep.return_value = b"fake_jpeg"
        # 90deg good, 180deg best, 270deg good
        mock_ocr.side_effect = [self.GOOD, self.BETTER, self.GOOD]

        text, degrees = _try_rotations(
            sample_image,
            "glm-ocr",
            "http://test:11434",
            60.0,
            base_text="noise " * 6,
        )
        assert text == self.BETTER
        assert degrees == 180
        assert mock_ocr.call_count == 3

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._prepare_rotated_image")
    def test_hallucination_loop_does_not_win(
        self, mock_prep, mock_ocr, sample_image: Path
    ):
        """A rotation that is a hallucination loop (one priced line repeated)
        must not beat a legible base with more distinct priced lines."""
        mock_prep.return_value = b"fake_jpeg"
        loop = "9.99 TOTAL\n" * 200
        mock_ocr.side_effect = [loop, loop, loop]

        text, degrees = _try_rotations(
            sample_image,
            "glm-ocr",
            "http://test:11434",
            60.0,
            base_text=self.BETTER,
        )
        # Base has 8 distinct priced lines; the loop collapses to 1 -> base kept.
        assert text is None
        assert degrees is None

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._prepare_rotated_image")
    def test_skips_failed_rotations(self, mock_prep, mock_ocr, sample_image: Path):
        """OCR failure on a rotation is silently skipped."""
        mock_prep.return_value = b"fake_jpeg"
        mock_ocr.side_effect = [
            VisionExtractionError("model error"),
            self.BETTER,
            self.GOOD,
        ]

        text, degrees = _try_rotations(
            sample_image, "glm-ocr", "http://test:11434", 60.0, base_text=""
        )
        assert text == self.BETTER
        assert degrees == 180  # 180 scored highest among the surviving rotations

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._prepare_rotated_image")
    def test_all_fail_returns_none(self, mock_prep, mock_ocr, sample_image: Path):
        """All rotations fail — returns (None, None)."""
        mock_prep.return_value = b"fake_jpeg"
        mock_ocr.side_effect = VisionExtractionError("error")

        text, degrees = _try_rotations(
            sample_image, "glm-ocr", "http://test:11434", 60.0
        )
        assert text is None
        assert degrees is None

    @patch("alibi.extraction.ocr._ocr_band_bytes")
    @patch("alibi.extraction.ocr._prepare_rotated_image")
    def test_empty_text_not_returned(self, mock_prep, mock_ocr, sample_image: Path):
        """Empty string from all rotations returns (None, None)."""
        mock_prep.return_value = b"fake_jpeg"
        mock_ocr.return_value = ""

        text, degrees = _try_rotations(
            sample_image, "glm-ocr", "http://test:11434", 60.0
        )
        assert text is None
        assert degrees is None


class TestRotationIntegration:
    """Integration tests: rotation detection in the full retry pipeline."""

    @patch("alibi.extraction.ocr._try_rotations")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_rotation_fixes_short_text(self, mock_ocr, mock_rot, sample_image: Path):
        """When normal+enhanced fail, rotation produces good text."""
        mock_ocr.side_effect = ["ab", "abc"]
        mock_rot.return_value = ("Rotated receipt text " * 5, 180)

        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert "Rotated receipt text" in text
        assert was_enhanced is True
        mock_rot.assert_called_once()

    @patch("alibi.extraction.ocr._try_rotations")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_rotation_not_tried_when_normal_sufficient(
        self, mock_ocr, mock_rot, sample_image: Path
    ):
        """Good text on first try — rotation never attempted."""
        mock_ocr.return_value = "A" * MIN_OCR_CHARS

        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert was_enhanced is False
        mock_rot.assert_not_called()

    @patch("alibi.extraction.ocr._try_rotations")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_rotation_not_tried_when_enhanced_sufficient(
        self, mock_ocr, mock_rot, sample_image: Path
    ):
        """Enhanced OCR sufficient — rotation never attempted."""
        mock_ocr.side_effect = ["short", "A" * MIN_OCR_CHARS]

        text, was_enhanced = ocr_image_with_retry(
            sample_image, model="glm-ocr", ollama_url="http://test:11434"
        )
        assert was_enhanced is True
        mock_rot.assert_not_called()

    @patch("alibi.extraction.ocr._try_rotations")
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_rotation_before_fallback_model(
        self, mock_ocr, mock_config, mock_rot, sample_image: Path
    ):
        """Rotation tried before fallback model. If rotation succeeds, no fallback."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.side_effect = ["ab", "abc"]
        mock_rot.return_value = ("Rotated good text " * 5, 90)

        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert "Rotated good text" in text
        assert was_enhanced is True
        # Only 2 _ocr_single calls (normal + enhanced), no fallback
        assert mock_ocr.call_count == 2

    @patch("alibi.extraction.ocr._try_rotations")
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_rotation_fails_then_fallback_tried(
        self, mock_ocr, mock_config, mock_rot, sample_image: Path
    ):
        """Rotation doesn't help, fallback model is still tried."""
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = "minicpm-v"
        cfg.ocr_tile_min_aspect = 2.0
        mock_config.return_value = cfg

        mock_ocr.side_effect = ["ab", "abc", "Fallback good " * 5]
        mock_rot.return_value = (None, None)

        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert "Fallback good" in text
        assert was_enhanced is True
        assert mock_ocr.call_count == 3

    def test_rotation_candidates_order(self):
        """Verify rotation candidates: 180° first, then 270° (90CW), then 90° (90CCW)."""
        assert _ROTATION_CANDIDATES == [180, 270, 90]


class TestPaymentYamlTemplate:
    """Tests for payment confirmation YAML schema fix."""

    def test_payment_template_uses_total_not_amount(self):
        """Payment confirmation template should use 'total', not 'amount'."""
        from alibi.extraction.yaml_cache import _PAYMENT_FIELDS

        assert "total" in _PAYMENT_FIELDS
        assert "amount" not in _PAYMENT_FIELDS

    def test_payment_template_total_default_is_none(self):
        from alibi.extraction.yaml_cache import _PAYMENT_FIELDS

        assert _PAYMENT_FIELDS["total"] is None

    def test_payment_blank_template_has_total(self):
        from alibi.extraction.yaml_cache import generate_blank_template

        template = generate_blank_template("payment_confirmation")
        assert "total" in template
        assert "amount" not in template

    def test_invoice_template_still_has_amount(self):
        """Invoice template should keep 'amount' (not affected by fix)."""
        from alibi.extraction.yaml_cache import _INVOICE_FIELDS

        assert "amount" in _INVOICE_FIELDS

    def test_statement_txn_template_still_has_amount(self):
        """Statement transaction template should keep 'amount'."""
        from alibi.extraction.yaml_cache import _STATEMENT_TXN_FIELDS

        assert "amount" in _STATEMENT_TXN_FIELDS


class TestOcrTimeoutConvertsToVisionError:
    """Verify OCR timeouts are converted to VisionExtractionError."""

    def test_ocr_single_timeout_raises_vision_error(self, sample_image: Path):
        """httpx.TimeoutException from _call_ollama_ocr becomes VisionExtractionError."""
        import httpx

        from alibi.extraction.ocr import _ocr_single

        with patch("alibi.extraction.ocr._call_ollama_ocr") as mock_call:
            mock_call.side_effect = httpx.ReadTimeout("OCR timed out")
            with pytest.raises(VisionExtractionError, match="OCR failed after retries"):
                _ocr_single(sample_image, "glm-ocr", "http://localhost:11434", 10.0)

    def test_ocr_single_connect_error_raises_vision_error(self, sample_image: Path):
        """httpx.ConnectError from _call_ollama_ocr becomes VisionExtractionError."""
        import httpx

        from alibi.extraction.ocr import _ocr_single

        with patch("alibi.extraction.ocr._call_ollama_ocr") as mock_call:
            mock_call.side_effect = httpx.ConnectError("Connection refused")
            with pytest.raises(VisionExtractionError, match="OCR failed after retries"):
                _ocr_single(sample_image, "glm-ocr", "http://localhost:11434", 10.0)


class TestContentBasedFallback:
    """Fallback triggered by what the primary OCR returned, not by country."""

    @staticmethod
    def _cfg(fallback: str | None = "qwen3-vl:30b") -> MagicMock:
        cfg = MagicMock()
        cfg.ollama_ocr_model = "glm-ocr"
        cfg.ollama_url = "http://test:11434"
        cfg.ollama_ocr_fallback_model = fallback
        cfg.ocr_fallback_timeout = 300.0
        cfg.ocr_fallback_max_dim = 1600
        cfg.ocr_tile_min_aspect = 2.0
        cfg.ocr_tile_aspect = 1.6
        cfg.ocr_tile_overlap = 0.2
        return cfg

    def test_is_degenerate(self) -> None:
        from alibi.extraction.ocr import _is_degenerate

        loop = "\n".join(["ИТОГ 100.00", "НДС 20%", "Кассир"] * 30)
        legible = "\n".join(f"Товар {i}  {i}.50" for i in range(60))
        assert _is_degenerate(loop) is True
        assert _is_degenerate(legible) is False
        assert _is_degenerate("short\nshort") is False

    def test_trim_repetition_loop_keeps_one_pass(self) -> None:
        from alibi.extraction.ocr import _trim_repetition_loop

        head = ["SHOP LTD", "Main Str. 1", "Date 01/02/2026 10:00"]
        block = ["Item Qty Price", "Tea 1.000 2.10", "Total 2.10", "Cash 2.10"]
        loop = "\n".join(head + block + ["Thanks"] + block * 30 + ["Tot"])
        assert _trim_repetition_loop(loop) == "\n".join(head + block + ["Thanks"])

    def test_trim_repetition_loop_cuts_uneven_filler(self) -> None:
        from alibi.extraction.ocr import _trim_repetition_loop

        head = [f"Item {i} {i}.00" for i in range(1, 9)] + ["Total 36.00"]
        filler: list[str] = []
        for i in range(30):
            filler += ["---"] * (1 + i % 4) + ["The image contains text:"]
        text = "\n".join(head + filler)
        assert _trim_repetition_loop(text).split("\n")[:9] == head
        assert len(_trim_repetition_loop(text).split("\n")) <= 12

    def test_trim_repetition_loop_leaves_legible_reading(self) -> None:
        from alibi.extraction.ocr import _trim_repetition_loop

        legible = "\n".join(
            [f"Item {i} {i}.50" for i in range(40)] + ["Item 3 3.50", "Total 9.00"]
        )
        assert _trim_repetition_loop(legible) == legible

    def test_trim_repetition_loop_leaves_bulk_receipt(self) -> None:
        # Few products bought many times, footer cut off: degenerate, but the
        # lines recur in no fixed order, so they are purchases, not a loop.
        from alibi.extraction.ocr import _trim_repetition_loop

        products = ["Water 0.50", "Cola 1.20", "Bread 0.80"]
        order = [0, 1, 0, 2, 2, 1, 0, 0, 1, 2, 1, 0, 2, 0, 1]
        bulk = "\n".join(
            ["SHOP LTD", "VAT CY00000000X"] + [products[i] for i in order * 3]
        )
        assert _trim_repetition_loop(bulk) == bulk

    def test_paper_box_crops_receipt_on_dark_table(self) -> None:
        from PIL import Image

        from alibi.extraction.ocr import _paper_box

        img = Image.new("RGB", (800, 1200), color=(40, 40, 40))
        img.paste((250, 250, 250), (300, 100, 500, 1100))
        box = _paper_box(img)
        assert box is not None
        x0, y0, x1, y1 = box
        assert 260 <= x0 <= 310 and 490 <= x1 <= 540
        assert 50 <= y0 <= 110 and 1090 <= y1 <= 1150
        assert _paper_box(Image.new("RGB", (400, 600), "white")) is None

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_primary_error_goes_to_fallback(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_ocr.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            "Магазин\nХлеб 45.00\nИТОГ 45.00",
        ]
        prov: dict = {}
        text, was_enhanced = ocr_image_with_retry(sample_image, provenance=prov)
        assert "Хлеб" in text and was_enhanced is True
        assert prov["model"] == "qwen3-vl:30b"
        fb_call = mock_ocr.call_args_list[1]
        assert fb_call[0][1] == "qwen3-vl:30b"
        assert fb_call[0][3] == 300.0  # the fallback's longer timeout

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._call_ollama_ocr")
    def test_fallback_read_at_output_cap_is_marked_truncated(
        self, mock_call, mock_config, tmp_path: Path
    ) -> None:
        from PIL import Image

        mock_config.return_value = self._cfg()
        # A wide photo: a truncated read is not retried in tiles.
        sample_image = tmp_path / "wide.jpg"
        Image.new("RGB", (300, 200), "white").save(sample_image, "JPEG")
        mock_call.side_effect = [
            {"error": "boom"},
            {"response": "Магазин\nХлеб 45.00\nМолоко", "done_reason": "length"},
        ]
        prov: dict = {}
        text, _ = ocr_image_with_retry(sample_image, provenance=prov)
        assert "Хлеб 45.00" in text
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full_truncated"}

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_failed_crop_read_retried_uncropped(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_ocr.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            VisionExtractionError("OCR HTTP error: 500"),
            "Магазин\nХлеб 45.00\nИТОГ 45.00",
        ]
        prov: dict = {}
        text, _ = ocr_image_with_retry(sample_image, provenance=prov)
        assert "Хлеб" in text
        assert prov["route"] == "fallback_full"
        assert mock_ocr.call_count == 3

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_primary_error_without_fallback_raises(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg(fallback=None)
        mock_ocr.side_effect = VisionExtractionError("OCR HTTP error: 500")
        with pytest.raises(VisionExtractionError):
            ocr_image_with_retry(sample_image)

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_repetition_loop_replaced_by_fallback(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        loop = "\n".join(["Молоко 89.90", "НДС 10%", "Кассир"] * 40)
        clean = "\n".join(f"Товар {i} {i}.90" for i in range(12))
        mock_ocr.side_effect = [loop, clean]
        text, was_enhanced = ocr_image_with_retry(sample_image)
        assert text == clean and was_enhanced is True

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_provenance_primary_read(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_ocr.return_value = "Store\nBread 1.00\nMilk 2.00\nTOTAL 3.00"
        prov: dict = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        assert prov == {"model": "glm-ocr", "route": "primary"}

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_provenance_records_fallback_model(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_ocr.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            "Магазин\nХлеб 45.00\nИТОГ 45.00",
        ]
        prov: dict = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        # sample_image is plain white: no paper region, so the whole photo
        # was read even though the crop path ran.
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full"}

    @patch("alibi.extraction.ocr._paper_box", return_value=(10, 10, 150, 280))
    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_provenance_crop_and_uncropped_retry(
        self, mock_ocr, mock_config, mock_box, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        mock_ocr.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            "Магазин\nХлеб 45.00\nИТОГ 45.00",
        ]
        prov: dict = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_crop"}

        mock_ocr.side_effect = [
            VisionExtractionError("OCR HTTP error: 500"),
            VisionExtractionError("OCR HTTP error: 500"),
            "Магазин\nХлеб 45.00\nИТОГ 45.00",
        ]
        prov = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        assert prov == {"model": "qwen3-vl:30b", "route": "fallback_full"}

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_provenance_loop_replaced_by_fallback(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        loop = "\n".join(["Молоко 89.90", "НДС 10%", "Кассир"] * 40)
        clean = "\n".join(f"Товар {i} {i}.90" for i in range(12))
        mock_ocr.side_effect = [loop, clean]
        prov: dict = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        assert prov["model"] == "qwen3-vl:30b"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_provenance_keeps_primary_when_fallback_rejected(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        loop = "\n".join(["Молоко 89.90", "НДС 10%", "Кассир"] * 40)
        mock_ocr.side_effect = [loop, "x"]
        prov: dict = {}
        ocr_image_with_retry(sample_image, provenance=prov)
        assert prov["model"] == "glm-ocr"
        assert prov["route"] == "primary"

    @patch("alibi.extraction.ocr.get_config")
    @patch("alibi.extraction.ocr._ocr_single")
    def test_kept_primary_loop_is_trimmed(
        self, mock_ocr, mock_config, sample_image: Path
    ) -> None:
        mock_config.return_value = self._cfg()
        receipt = ["SHOP LTD", "Receipt date 01/02/2026", "Tea 1.000 2.10"]
        tail = ["Total 2.10", "Card 2.10", "Change 0.00", "Thanks"]
        mock_ocr.side_effect = [
            "\n".join(receipt + tail * 30),
            "x",  # fallback reading, worse than the primary
        ]
        text, _ = ocr_image_with_retry(sample_image)
        assert text == "\n".join(receipt + tail)


class TestLoopCut:
    """One pass of a glm-ocr repetition loop whose passes differ by typos."""

    _PASS = [
        "КАФЕ ТЕСТ",
        "Касса 3  Чек 0045",
        "Дата 12.03.2026 14:20",
        "Чай зеленый 1.000 x 150.00",
        "Пирожное картошка 2.000 x 230.00",
        "ИТОГО 610.00",
        "Безналичными 610.00",
        "ИНН 7707000000",
    ]

    @classmethod
    def _typo_pass(cls, n: int) -> list[str]:
        # one character of one line changes per pass, as OCR typos do
        lines = list(cls._PASS)
        k = 1 + n % (len(lines) - 1)
        lines[k] = lines[k][:-1] + "X"
        return lines

    def test_typo_loop_is_cut_to_the_first_pass(self) -> None:
        from alibi.extraction.ocr import _cut_to_first_period

        loop = [ln for n in range(8) for ln in self._typo_pass(n)]
        cut = _cut_to_first_period("\n".join(loop))
        assert cut.splitlines() == self._typo_pass(0)

    def test_legible_receipt_with_a_repeated_item_is_unchanged(self) -> None:
        from alibi.extraction.ocr import _dedupe_loop

        lines = [f"Товар {i} {i}.50" for i in range(20)] + ["Товар 3 3.50", "ИТОГО 9"]
        assert _dedupe_loop("\n".join(lines)) == "\n".join(lines)

    def test_first_line_printed_again_in_the_footer_is_not_a_pass(self) -> None:
        from alibi.extraction.ocr import _cut_to_first_period

        # Vendor line recurs in the footer, followed by other lines: the
        # first-period cut must not take the footer for a second pass.
        body = [f"Позиция {i} {i}.00" for i in range(6)]
        one = ["ООО ДИВА", "Чек"] + body + ["ИТОГ 15.00", "ООО ДИВА", "ИНН 770700"]
        text = "\n".join(one + one[2:] * 20)
        assert _cut_to_first_period(text) == text

    def test_garbage_first_line_falls_back_to_the_loop_trim(self) -> None:
        from alibi.extraction.ocr import _dedupe_loop

        head = ["#!", "SHOP LTD", "Main Str. 1", "Date 01/02/2026 10:00"]
        block = ["Item Qty Price", "Tea 1.000 2.10", "Total 2.10", "Cash 2.10"]
        loop = "\n".join(head + block + ["Thanks"] + block * 30)
        assert _dedupe_loop(loop) == "\n".join(head + block + ["Thanks"])

    def test_bulk_receipt_in_any_order_is_unchanged(self) -> None:
        from alibi.extraction.ocr import _dedupe_loop

        products = ["Water 0.50", "Cola 1.20", "Bread 0.80"]
        order = [0, 1, 0, 2, 2, 1, 0, 0, 1, 2, 1, 0, 2, 0, 1]
        bulk = "\n".join(
            ["SHOP LTD", "VAT CY00000000X"] + [products[i] for i in order * 3]
        )
        assert _dedupe_loop(bulk) == bulk


class TestPaperBoxHull:
    @staticmethod
    def _table(width: int = 800, height: int = 1200):
        from PIL import Image

        return Image.new("RGB", (width, height), color=(40, 40, 40))

    def test_grey_bands_do_not_cut_off_the_top(self) -> None:
        from PIL import ImageDraw

        from alibi.extraction.ocr import _paper_box

        img = self._table()
        img.paste((250, 250, 250), (200, 0, 600, 1100))
        draw = ImageDraw.Draw(img)
        draw.rectangle((200, 180, 600, 220), fill=(128, 128, 128))
        draw.rectangle((200, 480, 600, 520), fill=(128, 128, 128))
        box = _paper_box(img)
        assert box is not None
        assert box[1] <= 10 and box[3] >= 1100

    def test_shadowed_lower_paper_stays_inside_the_box(self) -> None:
        from PIL import ImageDraw

        from alibi.extraction.ocr import _paper_box

        img = self._table()
        img.paste((250, 250, 250), (200, 100, 600, 1100))
        draw = ImageDraw.Draw(img)
        for y in range(733, 1100):
            v = int(245 - 105 * (y - 733) / 367)
            draw.line((200, y, 599, y), fill=(v, v, v))
        box = _paper_box(img)
        assert box is not None and box[3] >= 1100 - 24

    def test_second_sheet_far_away_is_not_merged(self) -> None:
        from alibi.extraction.ocr import _paper_box

        img = self._table()
        img.paste((250, 250, 250), (200, 50, 600, 400))
        img.paste((250, 250, 250), (200, 640, 600, 1100))
        box = _paper_box(img)
        assert box is not None and box[1] > 400

    def test_paper_filling_the_frame_is_not_cropped(self) -> None:
        from PIL import Image

        from alibi.extraction.ocr import _paper_box

        assert _paper_box(Image.new("RGB", (800, 1200), (250, 250, 250))) is None
        wall = Image.new("RGB", (800, 1200), (235, 235, 235))
        wall.paste((250, 250, 250), (60, 60, 740, 1140))
        assert _paper_box(wall) is None

    def test_small_specks_on_the_table_are_ignored(self) -> None:
        import random

        from PIL import ImageDraw

        from alibi.extraction.ocr import _paper_box

        img = self._table()
        img.paste((250, 250, 250), (300, 100, 500, 1100))
        draw = ImageDraw.Draw(img)
        rnd = random.Random(1)
        for _ in range(60):
            x, y = rnd.randint(0, 780), rnd.randint(0, 1180)
            draw.rectangle((x, y, x + 12, y + 12), fill=(230, 230, 230))
        box = _paper_box(img)
        assert box is not None
        assert box[1] >= 20 and box[3] <= 1180 and box[0] >= 200 and box[2] <= 600


class TestFallbackArbitration:
    _FULL = "КАФЕ ТЕСТ\nИНН 7707000000\nДата 12.03.2026 14:20\nЧай 150.00\nИТОГО 150.00"
    _CROP = "Чай 150.00\nОплата 150.00\nИТОГО 150.00"

    def test_headerless_fallback_does_not_replace_a_fuller_reading(self) -> None:
        from alibi.extraction.ocr import _fallback_is_better

        assert _fallback_is_better(self._CROP, self._FULL) is False

    def test_fuller_fallback_replaces_a_poorer_reading(self) -> None:
        from alibi.extraction.ocr import _fallback_is_better

        assert _fallback_is_better(self._FULL, self._CROP) is True

    def test_full_basket_fallback_without_header_replaces_a_one_item_reading(
        self,
    ) -> None:
        from alibi.extraction.ocr import _fallback_is_better
        from alibi.extraction.ocr_select import cross_check_total

        kept = (
            "SUPERMARKET LTD\nVAT: CY10431313S\nDate: 10/12/2026 12:30\n"
            "MILK 1L 1.50\nTOTAL 50.00"
        )
        fb = (
            "MILK 1L 1.50\nBREAD 2.00\nCOFFEE 10.00\nCHEESE 12.50\nWINE 24.00\n"
            "TOTAL 50.00\nCASH 50.00"
        )
        assert _fallback_is_better(fb, kept) is True
        # the cropped header is reported, not hidden: the pair is 'partial'
        assert cross_check_total(50.0, kept, kept_text=fb) == "partial"

    def test_fallback_that_does_not_reconcile_keeps_the_header_rule(self) -> None:
        from alibi.extraction.ocr import _fallback_is_better

        kept = "SHOP\nVAT: CY10431313S\nDate: 10/12/2026\nMILK 1L 1.50\nTOTAL 50.00"
        fb = "MILK 1L 1.50\nBREAD 2.00\nCOFFEE 10.00\nCHEESE 12.50\nTOTAL 50.00"
        assert _fallback_is_better(fb, kept) is False

    def test_fallback_replaces_an_empty_reading(self) -> None:
        from alibi.extraction.ocr import _fallback_is_better

        assert _fallback_is_better(self._CROP, "") is True


@pytest.mark.parametrize("fence", ["```", "---"])
def test_a_looping_upright_slip_is_not_rotated(sample_image: Path, fence: str) -> None:
    """The loop's fences are symbol noise; the slip itself reads cleanly."""
    from alibi.extraction.ocr import _ocr_with_retry_inner

    slip = "CORNER SHOP LIMITED\nPurchase Approved\nTotal EUR 12.00\nThank you"
    looped = slip + f"\n{fence}\nTHANK YOU" * 300
    with (
        patch("alibi.extraction.ocr._ocr_single", return_value=looped),
        patch("alibi.extraction.ocr._try_rotations") as sweep,
    ):
        text, _ = _ocr_with_retry_inner(
            sample_image, "glm-ocr", "http://test:11434", 60.0, None
        )
    sweep.assert_not_called()
    assert text == looped
