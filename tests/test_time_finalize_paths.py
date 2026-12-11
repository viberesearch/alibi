"""The printed AM/PM marker and the hour/minute rule reach every extraction path.

Round 8 (R7.3): only the single-image path used to call apply_printed_meridiem.
Mock-based, synthetic text.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from alibi.extraction.pdf import extract_from_pdf
from alibi.extraction.vision import extract_from_image, extract_from_images

PM_TEXT = "SUPERMARKET TEST\nDATE 14/11/2026\nTIME:: 01:34 μ.μ.\nTOTAL 6,36\n"


@pytest.fixture
def pages(tmp_path: Path) -> list[Path]:
    from PIL import Image

    out = []
    for i in range(2):
        path = tmp_path / f"page{i}.jpg"
        Image.new("RGB", (200, 300), color="white").save(path, "JPEG")
        out.append(path)
    return out


def _structured(time: str) -> dict:
    return {
        "response": json.dumps(
            {"vendor": "Test Shop", "total": 6.36, "time": time, "line_items": []}
        )
    }


class TestMultiImage:
    @patch("alibi.extraction.structurer._call_ollama_text")
    @patch("alibi.extraction.ocr.ocr_image_with_retry")
    def test_full_llm_branch_applies_the_marker(self, mock_ocr, mock_llm, pages):
        mock_ocr.side_effect = [(PM_TEXT, False), ("page two", False)]
        mock_llm.return_value = _structured("01:34")
        result = extract_from_images(pages, doc_type="receipt", ollama_url="http://t")
        assert result["time"] == "13:34"

    @patch("alibi.extraction.vision._extract_pages")
    def test_any_branch_result_is_finalized(self, mock_pages, pages):
        mock_pages.return_value = {"time": "01:34", "raw_text": PM_TEXT}
        assert extract_from_images(pages)["time"] == "13:34"

    @patch("alibi.extraction.vision._extract_pages")
    def test_impossible_hour_dropped(self, mock_pages, pages):
        mock_pages.return_value = {"time": "26:44", "raw_text": "no clock here"}
        assert "time" not in extract_from_images(pages)

    @patch("alibi.extraction.vision._extract_pages")
    def test_24h_time_with_pm_stays(self, mock_pages, pages):
        mock_pages.return_value = {"time": "14:44", "raw_text": "14:44 PM"}
        assert extract_from_images(pages)["time"] == "14:44"


class TestSingleImageFallback:
    @patch("alibi.extraction.vision._extract_from_image_legacy")
    @patch("alibi.extraction.structurer._call_ollama_text")
    @patch("alibi.extraction.ocr._call_ollama_ocr")
    def test_low_confidence_fallback_keeps_the_stage_one_text(
        self, mock_ocr, mock_llm, mock_legacy, pages
    ):
        mock_ocr.return_value = {"response": "garbled text 01:34 μ.μ."}
        mock_llm.return_value = {
            "response": json.dumps(
                {
                    "total": 999.99,
                    "line_items": [
                        {"name": "X", "quantity": 1, "unit_price": 1, "total_price": 50}
                    ],
                }
            )
        }
        mock_legacy.return_value = {"vendor": "Legacy", "time": "01:34"}
        result = extract_from_image(pages[0], doc_type="receipt", ollama_url="http://t")
        mock_legacy.assert_called_once()
        assert result["time"] == "13:34"


class TestPdf:
    @patch("alibi.extraction.pdf._extract_pdf_with_parser")
    @patch("alibi.extraction.pdf.extract_text_from_pdf")
    def test_text_path_uses_the_text_layer(self, mock_text, mock_parser, tmp_path):
        mock_text.return_value = (PM_TEXT * 4, [])
        mock_parser.return_value = {"vendor": "Test Shop", "time": "01:34"}
        result = extract_from_pdf(tmp_path / "a.pdf", doc_type="receipt")
        assert result["time"] == "13:34"

    @patch("alibi.extraction.pdf._extract_pdf_via_vision")
    @patch("alibi.extraction.pdf.extract_text_from_pdf")
    def test_vision_path_uses_the_ocr_text(self, mock_text, mock_vision, tmp_path):
        mock_text.return_value = ("", [])
        mock_vision.return_value = {"time": "01:34", "raw_text": PM_TEXT}
        result = extract_from_pdf(tmp_path / "a.pdf", doc_type="receipt")
        assert result["time"] == "13:34"
