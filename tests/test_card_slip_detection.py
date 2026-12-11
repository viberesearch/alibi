"""Tests for card terminal slip detection and reclassification.

Tests that the pipeline correctly classifies card terminal slips as
payment_confirmation instead of receipt, via both LLM vision detection
and post-extraction heuristic reclassification.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from alibi.db.connection import DatabaseManager
from alibi.db.models import DocumentType, RecordType
from alibi.processing.pipeline import ProcessingPipeline, ProcessingResult


@pytest.fixture
def db_manager(tmp_path: Path) -> DatabaseManager:
    """Create a fresh DB for testing."""
    from alibi.config import Config

    config = Config(db_path=tmp_path / "test.db")
    db = DatabaseManager(config)
    db.initialize()
    return db


@pytest.fixture
def pipeline(db_manager: DatabaseManager) -> ProcessingPipeline:
    """Create a pipeline with the test DB."""
    return ProcessingPipeline(db=db_manager)


def _mock_extraction(
    vendor: str = "Nut Cracker House",
    total: float = 12.45,
    doc_date: str = "2025-01-15",
    time: str = "14:30:00",
    payment_method: str | None = None,
    card_last4: str | None = None,
    authorization_code: str | None = None,
    terminal_id: str | None = None,
    document_type: str | None = None,
    line_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a mock extraction result."""
    result: dict[str, Any] = {
        "vendor": vendor,
        "total": total,
        "date": doc_date,
        "time": time,
        "currency": "EUR",
        "raw_text": f"Document from {vendor}",
        "line_items": line_items or [],
    }
    if payment_method:
        result["payment_method"] = payment_method
    if card_last4:
        result["card_last4"] = card_last4
    if authorization_code:
        result["authorization_code"] = authorization_code
    if terminal_id:
        result["terminal_id"] = terminal_id
    if document_type:
        result["document_type"] = document_type
    return result


def _process_with_mock(
    pipeline: ProcessingPipeline,
    tmp_path: Path,
    filename: str,
    extraction: dict[str, Any],
    vision_type: str = "receipt",
) -> ProcessingResult:
    """Process a mock file through the pipeline."""
    file_path = tmp_path / filename
    file_path.write_text(f"mock content for {filename}")

    with (
        patch.object(pipeline, "_extract_document", return_value=extraction),
        patch(
            "alibi.processing.pipeline.vision_detect_document_type",
            return_value=vision_type,
        ),
        patch(
            "alibi.matching.duplicates.compute_perceptual_hash",
            return_value="0000000000000000",
        ),
    ):
        return pipeline.process_file(file_path)


class TestVisionTypeDetection:
    """Test that vision-based type detection classifies card slips correctly."""

    def test_vision_detects_payment_confirmation(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """When vision returns payment_confirmation, record_type is PAYMENT."""
        extraction = _mock_extraction(
            payment_method="card",
            card_last4="7514",
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "card_slip.jpg",
            extraction,
            vision_type="payment_confirmation",
        )

        assert result.success
        assert result.document_id is not None
        assert result.record_type == RecordType.PAYMENT

    def test_vision_detects_receipt(self, pipeline: ProcessingPipeline, tmp_path: Path):
        """When vision returns receipt, record_type is PURCHASE."""
        extraction = _mock_extraction(
            line_items=[
                {
                    "name": "Milk",
                    "quantity": 1,
                    "unit_price": 2.50,
                    "total_price": 2.50,
                },
            ]
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "receipt.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PURCHASE

    def test_vision_failure_falls_back_to_receipt(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """If vision detection fails, default to receipt (PURCHASE)."""
        extraction = _mock_extraction(
            line_items=[
                {
                    "name": "Bread",
                    "quantity": 1,
                    "unit_price": 1.80,
                    "total_price": 1.80,
                },
            ]
        )
        file_path = tmp_path / "receipt.jpg"
        file_path.write_text("mock content")

        with (
            patch.object(pipeline, "_extract_document", return_value=extraction),
            patch(
                "alibi.processing.pipeline.vision_detect_document_type",
                side_effect=Exception("Ollama down"),
            ),
            patch(
                "alibi.matching.duplicates.compute_perceptual_hash",
                return_value="0000000000000000",
            ),
        ):
            result = pipeline.process_file(file_path)

        assert result.success
        assert result.record_type == RecordType.PURCHASE

    def test_vision_other_falls_back_to_receipt(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """If vision returns 'other', default to receipt for images."""
        extraction = _mock_extraction(
            line_items=[
                {
                    "name": "Eggs",
                    "quantity": 1,
                    "unit_price": 3.00,
                    "total_price": 3.00,
                },
            ]
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "photo.jpg",
            extraction,
            vision_type="other",
        )

        assert result.success
        assert result.record_type == RecordType.PURCHASE

    def test_pdf_still_defaults_to_invoice(self, pipeline: ProcessingPipeline):
        """PDFs should still default to invoice (no vision detection)."""
        doc_type = pipeline._detect_document_type(Path("/fake/doc.pdf"))
        assert doc_type == DocumentType.INVOICE

    def test_txt_returns_other(self, pipeline: ProcessingPipeline):
        """Unsupported file types return OTHER."""
        doc_type = pipeline._detect_document_type(Path("/fake/doc.txt"))
        assert doc_type == DocumentType.OTHER


class TestHeuristicReclassification:
    """Test the post-extraction heuristic that catches misclassified card slips."""

    def test_no_items_with_card_details_reclassified(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """Card slip with no real items + card_last4 gets reclassified."""
        extraction = _mock_extraction(
            payment_method="contactless",
            card_last4="4321",
            line_items=[],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "card_slip.jpg",
            extraction,
            vision_type="receipt",  # Vision got it wrong
        )

        assert result.success
        assert result.record_type == RecordType.PAYMENT

    def test_phantom_items_with_card_details_reclassified(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """Card slip with phantom items (PURCHASE, SALE) + card_last4 reclassified."""
        extraction = _mock_extraction(
            payment_method="card",
            card_last4="9876",
            line_items=[
                {"name": "PURCHASE", "total_price": 12.45},
                {"name": "TOTAL", "total_price": 12.45},
            ],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "terminal.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PAYMENT

    def test_terminal_id_triggers_reclassification(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """Terminal ID alone (without card_last4) should trigger reclassification."""
        extraction = _mock_extraction(
            terminal_id="TID-12345",
            line_items=[],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "slip.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PAYMENT

    def test_auth_code_triggers_reclassification(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """Authorization code without card details triggers reclassification."""
        extraction = _mock_extraction(
            authorization_code="AUTH-789",
            line_items=[],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "auth.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PAYMENT

    def test_real_receipt_not_reclassified(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """A real receipt with items should NOT be reclassified."""
        extraction = _mock_extraction(
            payment_method="card",
            card_last4="1234",
            line_items=[
                {
                    "name": "Milk",
                    "quantity": 2,
                    "unit_price": 1.50,
                    "total_price": 3.00,
                },
                {
                    "name": "Bread",
                    "quantity": 1,
                    "unit_price": 2.00,
                    "total_price": 2.00,
                },
            ],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "receipt.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PURCHASE

    def test_no_payment_details_not_reclassified(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        """Empty receipt without payment details stays as receipt."""
        extraction = _mock_extraction(
            line_items=[],
        )
        result = _process_with_mock(
            pipeline,
            tmp_path,
            "empty.jpg",
            extraction,
            vision_type="receipt",
        )

        assert result.success
        assert result.record_type == RecordType.PURCHASE


class TestLooksLikePaymentConfirmation:
    """Unit tests for the _looks_like_payment_confirmation static method."""

    def test_empty_data(self):
        assert not ProcessingPipeline._looks_like_payment_confirmation({})

    def test_none_like(self):
        assert not ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": None}
        )

    def test_no_items_with_card(self):
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": [], "card_last4": "1234"}
        )

    def test_phantom_items_with_card(self):
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [
                    {"name": "PURCHASE"},
                    {"name": "TOTAL"},
                ],
                "card_last4": "5678",
            }
        )

    def test_real_items_with_card_false(self):
        """Real items present -> not a payment confirmation."""
        assert not ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [
                    {"name": "Milk"},
                    {"name": "PURCHASE"},
                ],
                "card_last4": "1234",
            }
        )

    def test_no_items_no_payment_details_false(self):
        """No items but no payment details -> not a payment confirmation."""
        assert not ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": []}
        )

    def test_terminal_id_only(self):
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": [], "terminal_id": "TID-001"}
        )

    def test_authorization_code_only(self):
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": [], "authorization_code": "AUTH-001"}
        )

    def test_payment_and_sale_phantom(self):
        """PAYMENT and SALE are phantom names."""
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [
                    {"name": "Payment"},
                    {"name": "sale"},
                ],
                "card_last4": "0000",
            }
        )

    def test_russian_card_slip_raw_text(self):
        """A Russian card slip (no real items) with Cyrillic payment markers."""
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [],
                "raw_text": "ОПЛАТА КАРТА МИР\nКОД АВТОРИЗАЦИИ 123456\nИТОГО 540 ₽",
            }
        )

    def test_russian_phantom_total_item(self):
        """A Russian total line as a phantom item alongside card details."""
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [{"name": "ИТОГО"}, {"name": "ОПЛАТА"}],
                "card_last4": "0000",
            }
        )


class TestVisionTypeMap:
    """Test the _VISION_TYPE_MAP class attribute."""

    def test_all_expected_types_mapped(self):
        assert ProcessingPipeline._VISION_TYPE_MAP["receipt"] == DocumentType.RECEIPT
        assert ProcessingPipeline._VISION_TYPE_MAP["invoice"] == DocumentType.INVOICE
        assert (
            ProcessingPipeline._VISION_TYPE_MAP["payment_confirmation"]
            == DocumentType.PAYMENT_CONFIRMATION
        )
        assert (
            ProcessingPipeline._VISION_TYPE_MAP["statement"] == DocumentType.STATEMENT
        )
        assert ProcessingPipeline._VISION_TYPE_MAP["warranty"] == DocumentType.WARRANTY

    def test_other_not_in_map(self):
        assert "other" not in ProcessingPipeline._VISION_TYPE_MAP


class TestTurkishCardSlipReclassification:
    """Card terminal slips (esp. Turkish) misclassified as receipts.

    Regression for the case where the only "line items" are total/tax/bank
    artifacts (e.g. "TOPLAM *", "M.GIDA %05 *", "TÜRKİYE BANKASI") and the
    structured card fields may be absent -- the slip must still be detected
    as a payment confirmation from the raw-text payment markers.
    """

    def test_junk_total_tax_items_are_not_real(self):
        for junk in [
            "TOPLAM   *346,00",
            "KDV   *",
            "M.GIDA   %05 *",
            "TÜRKİYE BANKASI",
            "ZIRAAT BANKASI Transaction",
            "*2.",
            "Ziraat Bankası T.C. ISYERI: 00000000695548 POS:01 BATCH NO:001523",
        ]:
            assert ProcessingPipeline._is_junk_item(junk), junk

    def test_real_products_are_not_junk(self):
        for real in ["Milk", "EKMEK", "Soft Facial Tissue", "Sugar 1kg", "Red Bull"]:
            assert not ProcessingPipeline._is_junk_item(real), real

    def test_long_product_names_are_not_junk(self):
        for real in [
            "Алма ақ құйма өлшемді / Яблоки белый налив весовые, кг",
            'Пиво "Тестовое" светлое нефильтрованное пастеризованное, 500 мл',
            "Barcode: 4600000000017 TEST BRAND ENERGY DRINK 250 ML x2",
        ]:
            assert len(real) > 50
            assert not ProcessingPipeline._is_junk_item(real), real

    def test_long_slip_text_with_number_runs_is_junk(self):
        assert ProcessingPipeline._is_junk_item(
            "Документ по чеку 4321098 Платеж успешно совершен 987654321012"
        )

    def test_kz_receipt_after_card_slip_stays_receipt(self):
        """One long bilingual item + card slip on top -> still a receipt."""
        extraction = {
            "vendor": 'ТОО "Тестовый магазин"',
            "card_last4": "4321",
            "authorization_code": "123456",
            "terminal_id": "12345678",
            "payment_method": "card",
            "line_items": [
                {
                    "name": "Алма ақ құйма өлшемді / Яблоки белый налив весовые, кг",
                    "total_price": 1000.0,
                }
            ],
            "raw_text": "Оплата Сумма: 1000 Карта: *4321 VISA RRN: 123456789012",
        }
        assert not ProcessingPipeline._looks_like_payment_confirmation(extraction)

    def test_turkish_slip_no_card_fields_reclassified_via_raw_text(self):
        """No real items + AUTH/VISA/TOPLAM in raw text -> payment confirmation."""
        extraction = {
            "vendor": "RAMIS GUNGOR",
            "currency": "TRY",
            "line_items": [
                {"name": "T.GIDA %00 *"},
                {"name": "KDV *"},
                {"name": "TOPLAM *346,00"},
            ],
            "raw_text": (
                "RAMIS GUNGOR\nTOPLAM *346,00\nKREDI *346,00\nSALE\n"
                "VISA/kredi\nAMOUNT 346,00 TL\nAUTH CODE:736464\n"
                "CARDHOLDER COPY\nGOODS OR SERVICES RECEIVED"
            ),
        }
        assert ProcessingPipeline._looks_like_payment_confirmation(extraction)

    def test_turkish_slip_with_bank_name_item_reclassified(self):
        extraction = {
            "vendor": "PETEK PASTANESI",
            "currency": "TRY",
            "payment_method": "card",
            "line_items": [{"name": "TÜRKİYE BANKASI"}],
            "raw_text": "SATIŞ\nVISA\nBATCH NO: 000147\nKART HAMİLİ NÜSHASI",
        }
        assert ProcessingPipeline._looks_like_payment_confirmation(extraction)

    def test_real_receipt_with_card_footer_stays_receipt(self):
        """Grocery receipt with real products + card footer is NOT a payment."""
        extraction = {
            "vendor": "FRESKO",
            "line_items": [
                {"name": "Milk", "total_price": 2.5},
                {"name": "Bread", "total_price": 1.8},
            ],
            "raw_text": "FRESKO\nVISA payWave\nAUTH CODE 123\nTOPLAM 4.30",
            "card_last4": "1234",
        }
        assert not ProcessingPipeline._looks_like_payment_confirmation(extraction)

    def test_itemless_without_payment_signal_not_reclassified(self):
        extraction = {"line_items": [], "raw_text": "just some random text"}
        assert not ProcessingPipeline._looks_like_payment_confirmation(extraction)


class TestSberbankSlipDetection:
    """Russian acquirer slips (e.g. Sberbank) must reclassify to payment
    confirmation even when the extractor emitted fee/summary line items."""

    _SBER_RAW_TEXT = (
        "Кофемания Никитская\n"
        "ПАО СБЕРБАНК\n"
        "ЧЕК 0045 ОПЛАТА\n"
        "MIR Карта:(E4) **7631\n"
        "Сумма (Руб): 13130.00\n"
        "Комиссия за операцию - 0 Руб.\n"
        "ОДОБРЕНО\n"
    )

    def test_commission_line_is_junk(self):
        assert ProcessingPipeline._is_junk_item("Комиссия за операцию")

    def test_summary_line_is_junk(self):
        assert ProcessingPipeline._is_junk_item("Сумма (Руб):")

    def test_bank_name_is_junk(self):
        assert ProcessingPipeline._is_junk_item("ПАО СБЕРБАНК")

    def test_sber_slip_with_fee_items_reclassified(self):
        """Fee/summary items don't count as real items, so the slip
        reclassifies on Russian payment markers in the raw text."""
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [
                    {"name": "Комиссия за операцию", "total_price": 0.0},
                    {"name": "Сумма (Руб)", "total_price": 13130.0},
                ],
                "raw_text": self._SBER_RAW_TEXT,
            }
        )

    def test_odobreno_marker_alone_triggers(self):
        assert ProcessingPipeline._looks_like_payment_confirmation(
            {"line_items": [], "raw_text": "Оплата 1410.00 ОДОБРЕНО"}
        )

    def test_russian_receipt_with_real_items_not_reclassified(self):
        """A real Russian receipt paid by card keeps its items and stays
        a receipt."""
        assert not ProcessingPipeline._looks_like_payment_confirmation(
            {
                "line_items": [
                    {"name": "Накаяма 350мл", "total_price": 860.0},
                ],
                "raw_text": "КОФЕМАНИЯ ... ОПЛАТА КАРТА",
                "payment_method": "card",
            }
        )


class TestSlipJunkItemsCleared:
    """A card slip has no basket: its junk "items" must not reach the YAML."""

    _SBER = (
        "Кофемания\nПАО СБЕРБАНК Оплата\nСумма (Руб): 1441.00\n"
        "Комиссия за операцию - 0 Руб.\nОДОБРЕНО\nRRN: 632890317524\n"
    )

    def test_reclassified_slip_ends_with_no_line_items(
        self, pipeline: ProcessingPipeline
    ):
        data = {
            "line_items": [
                {"name": "Комиссия за операцию", "total_price": 1441.0},
                {"name": "Сумма (Руб): Комиссия за операцию - 0 Руб. RRN:"},
            ],
            "raw_text": self._SBER,
        }
        doc_type = pipeline._apply_type_overrides(DocumentType.RECEIPT, data)
        assert doc_type == DocumentType.PAYMENT_CONFIRMATION
        assert data["line_items"] == []

    def test_slip_typed_by_the_extractor_is_cleaned_too(
        self, pipeline: ProcessingPipeline
    ):
        data = {
            "line_items": [{"name": "T.GIDA %10 *", "total_price": 99.0}],
            "raw_text": "KREDI KARTI\nAUTH CODE 1234",
        }
        pipeline._apply_type_overrides(DocumentType.PAYMENT_CONFIRMATION, data)
        assert data["line_items"] == []

    def test_slip_with_one_real_item_keeps_it(self, pipeline: ProcessingPipeline):
        data = {
            "line_items": [
                {"name": "Комиссия за операцию", "total_price": 0.0},
                {"name": "Яблоки Гала", "total_price": 1515.0},
            ],
            "raw_text": self._SBER,
        }
        pipeline._apply_type_overrides(DocumentType.PAYMENT_CONFIRMATION, data)
        assert len(data["line_items"]) == 2

    def test_slip_with_one_service_payment_keeps_it(self, pipeline: ProcessingPipeline):
        data = {"line_items": [{"name": "Оплата парковки", "total_price": 5.0}]}
        pipeline._clear_slip_junk_items(data)
        assert len(data["line_items"]) == 1

    @pytest.mark.parametrize(
        "name",
        ["Оплата", "Оплата картой", "Оплата покупки", "Платеж за товары и услуги"],
    )
    def test_slip_payment_labels_stay_junk(
        self, pipeline: ProcessingPipeline, name: str
    ):
        data = {"line_items": [{"name": name, "total_price": 5.0}]}
        pipeline._clear_slip_junk_items(data)
        assert data["line_items"] == []

    def test_receipt_with_card_payment_line_stays_a_receipt(
        self, pipeline: ProcessingPipeline
    ):
        data = {
            "line_items": [{"name": "Пирог с капустой", "total_price": 179.9}],
            "raw_text": "Пирог с капустой 179.90\nОплата картой 179.90",
        }
        doc_type = pipeline._apply_type_overrides(DocumentType.RECEIPT, data)
        assert doc_type == DocumentType.RECEIPT
        assert len(data["line_items"]) == 1

    def test_turkish_tax_line_is_junk(self):
        assert ProcessingPipeline._is_junk_item("T.GIDA")
        assert not ProcessingPipeline._is_junk_item("Toz şeker")


class TestMissingCriticalFields:
    def test_receipt_without_vendor_and_date_is_flagged(self):
        gaps = ProcessingPipeline._missing_critical_fields(
            {"total": 5.0, "vendor": None, "date": ""}, DocumentType.RECEIPT
        )
        assert gaps == ["vendor", "date"]

    def test_complete_receipt_has_no_gaps(self):
        data = {"vendor": "V", "date": "2026-01-01", "total": 5.0}
        assert (
            ProcessingPipeline._missing_critical_fields(data, DocumentType.RECEIPT)
            == []
        )

    def test_invoice_uses_issuer_and_issue_date(self):
        data = {"issuer": "V", "issue_date": "2026-01-01", "amount": 5.0}
        assert (
            ProcessingPipeline._missing_critical_fields(data, DocumentType.INVOICE)
            == []
        )

    def test_slip_without_vendor_is_not_flagged(self):
        assert (
            ProcessingPipeline._missing_critical_fields(
                {"total": 5.0}, DocumentType.PAYMENT_CONFIRMATION
            )
            == []
        )

    def test_write_cache_flags_missing_vendor_and_date(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        from alibi.processing.pipeline import _ExtractionMeta

        def written(data: dict[str, Any], doc_type: DocumentType) -> bool:
            with patch("alibi.processing.pipeline.write_yaml_cache") as write:
                pipeline._write_cache(
                    tmp_path / "r.jpg",
                    data,
                    doc_type,
                    _ExtractionMeta(confidence=0.95),
                )
            return write.call_args.kwargs["needs_review"]

        assert written({"total": 5.0}, DocumentType.RECEIPT) is True
        full = {"vendor": "V", "date": "2026-01-01", "total": 5.0}
        assert written(full, DocumentType.RECEIPT) is False
        assert written({"total": 5.0}, DocumentType.PAYMENT_CONFIRMATION) is False

    def test_partial_cross_check_needs_review(
        self, pipeline: ProcessingPipeline, tmp_path: Path
    ):
        from alibi.processing.pipeline import _ExtractionMeta

        full = {"vendor": "V", "date": "2026-01-01", "total": 5.0}
        with patch("alibi.processing.pipeline.write_yaml_cache") as write:
            pipeline._write_cache(
                tmp_path / "r.jpg",
                full,
                DocumentType.RECEIPT,
                _ExtractionMeta(confidence=0.95, ocr_cross_check="partial"),
            )
        assert write.call_args.kwargs["needs_review"] is True
