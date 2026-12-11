"""Tests for structurer module (Stage 2)."""

import json
from unittest.mock import patch

import pytest

from alibi.extraction.structurer import structure_ocr_text
from alibi.extraction.vision import VisionExtractionError


class TestStructureOcrText:
    """Tests for text structuring."""

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_basic_structuring(self, mock_call):
        mock_call.return_value = {
            "response": json.dumps(
                {
                    "vendor": "SuperMarket",
                    "date": "2024-01-15",
                    "total": 12.50,
                    "currency": "EUR",
                    "line_items": [
                        {"name": "Bread", "total_price": 2.50},
                        {"name": "Milk", "total_price": 10.00},
                    ],
                }
            )
        }
        result = structure_ocr_text(
            "SuperMarket\nBread 2.50\nMilk 10.00\nTotal 12.50",
            doc_type="receipt",
            model="qwen3:30b",
            ollama_url="http://test:11434",
        )
        assert result["vendor"] == "SuperMarket"
        assert result["total"] == 12.50
        assert len(result["line_items"]) == 2

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_error_response(self, mock_call):
        mock_call.return_value = {"error": "model not loaded"}
        with pytest.raises(VisionExtractionError, match="Structure error"):
            structure_ocr_text(
                "text", model="qwen3:30b", ollama_url="http://test:11434"
            )

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_no_response_field(self, mock_call):
        mock_call.return_value = {"unexpected": "format"}
        with pytest.raises(VisionExtractionError, match="Unexpected"):
            structure_ocr_text(
                "text", model="qwen3:30b", ollama_url="http://test:11434"
            )

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_with_emphasis_prompt(self, mock_call):
        mock_call.return_value = {
            "response": json.dumps({"vendor": "Test", "total": 5.00})
        }
        result = structure_ocr_text(
            "text",
            model="qwen3:30b",
            ollama_url="http://test:11434",
            emphasis_prompt="Custom emphasis prompt with text\n{...}",
        )
        # Should use the emphasis prompt verbatim (reasoning is now disabled
        # via the think=false request field, not an in-prompt /no_think prefix).
        call_args = mock_call.call_args
        assert call_args[0][2] == "Custom emphasis prompt with text\n{...}"
        # An emphasis prompt is unconstrained by default (its shape may differ
        # from the extraction schema — micro-prompts, enrichment item-lists).
        assert call_args.kwargs.get("response_format") is None
        assert result["vendor"] == "Test"

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_caller_response_format_wins_over_emphasis(self, mock_call):
        """An enrichment caller's own item-list schema constrains decoding even
        with an emphasis prompt of a different shape — the malformed-JSON fix."""
        mock_call.return_value = {"response": json.dumps({"items": []})}
        schema = {"type": "object", "properties": {"items": {"type": "array"}}}
        structure_ocr_text(
            "",
            model="gemma4:12b-mlx",
            ollama_url="http://test:11434",
            emphasis_prompt="Give me states\n{...}",
            response_format=schema,
        )
        # Used verbatim (not overridden by the doc extraction schema).
        assert mock_call.call_args.kwargs.get("response_format") is schema

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_emphasis_schema_enforced_when_opted_in(self, mock_call):
        """A correction/emphasis retry opts into the extraction schema."""
        mock_call.return_value = {
            "response": json.dumps({"vendor": "Test", "total": 5.00})
        }
        structure_ocr_text(
            "text",
            model="qwen3:30b",
            ollama_url="http://test:11434",
            emphasis_prompt="Correct this and return the standard schema\n{...}",
            enforce_schema=True,
        )
        fmt = mock_call.call_args.kwargs.get("response_format")
        assert isinstance(fmt, dict)
        assert "line_items" in fmt.get("properties", {})

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_schema_enforced_for_default_path(self, mock_call):
        """Non-emphasis extraction constrains output to the JSON schema."""
        mock_call.return_value = {"response": json.dumps({"vendor": "Test"})}
        structure_ocr_text("text", model="qwen3:30b", ollama_url="http://test:11434")
        fmt = mock_call.call_args.kwargs.get("response_format")
        assert isinstance(fmt, dict)
        assert "line_items" in fmt.get("properties", {})

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_no_images_in_request(self, mock_call):
        """Verify the text-only API call doesn't include images field."""
        mock_call.return_value = {"response": json.dumps({"vendor": "Test"})}
        structure_ocr_text("text", model="qwen3:30b", ollama_url="http://test:11434")
        # The _call_ollama_text function doesn't accept images at all
        call_args = mock_call.call_args
        # It takes (ollama_url, model, prompt, timeout) — no images param
        assert len(call_args[0]) == 4

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_escalates_budget_on_truncation(self, mock_call):
        """A truncated (done_reason=length) response triggers one larger retry."""
        from alibi.config import get_config

        cfg = get_config()
        mock_call.side_effect = [
            {"response": "", "done_reason": "length", "eval_count": 4096},
            {"response": json.dumps({"vendor": "Big"}), "done_reason": "stop"},
        ]
        result = structure_ocr_text(
            "text", model="gemma4:12b-mlx", ollama_url="http://test:11434"
        )
        assert mock_call.call_count == 2
        retry = mock_call.call_args_list[1]
        assert retry.kwargs.get("num_predict") == cfg.ollama_num_predict_escalated
        assert retry.kwargs.get("num_ctx") == cfg.ollama_num_ctx_escalated
        assert result["vendor"] == "Big"

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_no_escalation_when_not_truncated(self, mock_call):
        """A normal (done_reason=stop) response is used directly, no retry."""
        mock_call.return_value = {
            "response": json.dumps({"vendor": "Small"}),
            "done_reason": "stop",
        }
        structure_ocr_text(
            "text", model="gemma4:12b-mlx", ollama_url="http://test:11434"
        )
        assert mock_call.call_count == 1

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_json_in_code_block(self, mock_call):
        mock_call.return_value = {
            "response": '```json\n{"vendor": "Test", "total": 5.00}\n```'
        }
        result = structure_ocr_text(
            "text", model="qwen3:30b", ollama_url="http://test:11434"
        )
        assert result["vendor"] == "Test"


class TestPromptConstruction:
    """Tests for prompt construction in structurer."""

    def test_text_extraction_prompt_contains_ocr_text(self):
        from alibi.extraction.prompts import get_text_extraction_prompt

        prompt = get_text_extraction_prompt("Hello World Receipt", "receipt")
        assert "Hello World Receipt" in prompt
        assert "BEGIN OCR TEXT" in prompt
        assert "END OCR TEXT" in prompt

    def test_text_extraction_prompt_strips_vision_preamble(self):
        from alibi.extraction.prompts import get_text_extraction_prompt

        prompt = get_text_extraction_prompt("test", "receipt")
        # Should not contain vision-specific instructions
        assert "Analyze this receipt image" not in prompt

    def test_text_extraction_prompt_universal_mode(self):
        from alibi.extraction.prompts import get_text_extraction_prompt

        prompt = get_text_extraction_prompt("test", "receipt", mode="universal")
        assert "test" in prompt
        # Universal mode uses different base prompt
        assert "BEGIN OCR TEXT" in prompt

    def test_text_extraction_prompt_mentions_doc_type(self):
        from alibi.extraction.prompts import get_text_extraction_prompt

        prompt = get_text_extraction_prompt("text", "invoice")
        assert "invoice" in prompt.lower()


class TestEmptySchemaOutput:
    """An empty object from schema-constrained decoding is retried without it."""

    _RECEIPT = {"vendor": "Test Shop", "total": 3.0, "line_items": []}

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_empty_object_retried_unconstrained(self, mock_call):
        mock_call.side_effect = [
            {"response": "{}"},
            {"response": json.dumps(self._RECEIPT)},
        ]
        result = structure_ocr_text(
            "Test Shop\nMilk 3.00\nTOTAL 3.00",
            doc_type="receipt",
            model="gemma4:12b-mlx",
            ollama_url="http://test:11434",
        )
        assert result["vendor"] == "Test Shop"
        assert mock_call.call_count == 2
        assert mock_call.call_args_list[0].kwargs["response_format"] is not None
        assert mock_call.call_args_list[1].kwargs["response_format"] is None

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_non_empty_result_not_retried(self, mock_call):
        mock_call.return_value = {"response": json.dumps(self._RECEIPT)}
        structure_ocr_text(
            "text", doc_type="receipt", model="m", ollama_url="http://test:11434"
        )
        assert mock_call.call_count == 1

    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_caller_schema_not_retried(self, mock_call):
        mock_call.return_value = {"response": "{}"}
        result = structure_ocr_text(
            "text",
            model="m",
            ollama_url="http://test:11434",
            emphasis_prompt="list items",
            response_format={"type": "object", "properties": {}},
        )
        assert result == {}
        assert mock_call.call_count == 1

    @patch("alibi.extraction.structurer.get_config")
    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_no_retry_when_structured_output_disabled(self, mock_call, mock_cfg):
        mock_cfg.return_value.ollama_structured_output = False
        mock_cfg.return_value.gemini_extraction_enabled = False
        mock_cfg.return_value.ollama_num_predict_escalated = 0
        mock_cfg.return_value.ollama_num_predict = 0
        mock_call.return_value = {"response": "{}"}
        structure_ocr_text(
            "text", doc_type="receipt", model="m", ollama_url="http://test:11434"
        )
        assert mock_call.call_count == 1
        assert mock_call.call_args.kwargs["response_format"] is None


class TestQwen4ThinkingDisabled:
    """qwen4 is a hybrid reasoning model: structuring must send think=false."""

    @patch("alibi.extraction.structurer.httpx.Client")
    def test_qwen4_request_sets_think_false(self, mock_client_cls):
        from alibi.extraction.structurer import _call_ollama_text

        client = mock_client_cls.return_value.__enter__.return_value
        client.post.return_value.json.return_value = {
            "response": "{}",
            "message": {"content": "{}"},
            "done_reason": "stop",
        }
        _call_ollama_text("http://test:11434", "qwen4:35b-a3b", "prompt", 10.0)
        body = client.post.call_args.kwargs["json"]
        assert body["think"] is False


class TestReplyLogging:
    @patch("alibi.extraction.structurer._call_ollama_text")
    def test_reply_is_logged_at_debug_and_truncated(self, mock_call, caplog):
        import logging

        payload = json.dumps({"vendor": "X", "note": "n" * 6000})
        mock_call.return_value = {"response": payload}
        with caplog.at_level(logging.DEBUG, logger="alibi.extraction.structurer"):
            structure_ocr_text(
                "X\nTotal 1.00",
                doc_type="receipt",
                model="m",
                ollama_url="http://test:11434",
            )
        logged = [
            r.getMessage() for r in caplog.records if "LLM reply" in r.getMessage()
        ]
        assert len(logged) == 1
        assert logged[0].startswith("LLM reply model=m chars=")
        assert payload[:4000] in logged[0] and payload[:4001] not in logged[0]
