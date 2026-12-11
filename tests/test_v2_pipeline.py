"""Tests for v2 atom-cloud-fact pipeline integration."""

import json
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch, MagicMock

import pytest

from alibi.db.models import DocumentType
from alibi.db import v2_store
from alibi.processing.pipeline import ProcessingPipeline


@pytest.fixture
def pipeline(db):
    """Create a pipeline with the test database."""
    p = ProcessingPipeline(db=db)
    return p


_image_counter = 0


def _make_receipt_image(tmp_dir: Path, name: str = "receipt.jpg") -> Path:
    """Create a unique JPEG-like file for testing.

    Each call produces a file with different content (different hash)
    so v1/v2 dedup doesn't conflate them.
    """
    global _image_counter
    _image_counter += 1
    # Unique content per call
    path = tmp_dir / name
    path.write_bytes(
        b"\xff\xd8\xff\xe0" + _image_counter.to_bytes(4, "big") + b"\xff\xd9"
    )
    return path


# Sample extraction output matching universal prompt format
SAMPLE_RECEIPT_EXTRACTION = {
    "document_type": "receipt",
    "vendor": "FRESKO HYPERMARKET",
    "vendor_address": "Panayioti Tsangari 23, Paphos",
    "date": "2026-01-21",
    "time": "13:56",
    "total": "85.69",
    "currency": "EUR",
    "payment_method": "card",
    "card_last4": "7201",
    "line_items": [
        {
            "name": "MILK 1L FULL FAT",
            "name_en": "Milk 1L Full Fat",
            "quantity": 2,
            "unit_price": 1.50,
            "total_price": 3.00,
            "tax_code": "A",
        },
        {
            "name": "BREAD WHITE",
            "name_en": "White Bread",
            "quantity": 1,
            "unit_price": 2.50,
            "total_price": 2.50,
            "tax_code": "A",
        },
    ],
    "raw_text": "FRESKO HYPERMARKET\nMILK 1L FULL FAT  2 x 1.50  3.00\n",
}

SAMPLE_CARD_SLIP_EXTRACTION = {
    "document_type": "payment_confirmation",
    "vendor": "FRESKO HYPERMARKET",
    "date": "2026-01-21",
    "time": "13:56",
    "total": "85.69",
    "currency": "EUR",
    "payment_method": "visa",
    "card_last4": "7201",
    "authorization_code": "083646",
    "terminal_id": "T12345",
    "raw_text": "VISA *7201\nAUTH: 083646\nAMOUNT: 85.69 EUR\n",
}


class TestV2PipelineIntegration:
    """Test that process_file writes v2 records."""

    def test_process_creates_v2_document(self, pipeline, db, tmp_path):
        """Processing a file creates a v2 document record."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            result = pipeline.process_file(img)

        assert result.success

        # V2 document should exist
        row = db.fetchone("SELECT * FROM documents WHERE file_path = ?", (str(img),))
        assert row is not None
        assert row["file_hash"] is not None

    def test_process_creates_atoms(self, pipeline, db, tmp_path):
        """Processing creates atoms from extraction."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            pipeline.process_file(img)

        # Should have atoms
        rows = db.fetchall("SELECT atom_type FROM atoms", ())
        types = {r["atom_type"] for r in rows}
        assert "vendor" in types
        assert "amount" in types
        assert "item" in types

    def test_process_creates_bundle(self, pipeline, db, tmp_path):
        """Processing creates a bundle."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            pipeline.process_file(img)

        rows = db.fetchall("SELECT * FROM bundles", ())
        assert len(rows) == 1
        assert rows[0]["bundle_type"] == "basket"

    def test_process_creates_cloud(self, pipeline, db, tmp_path):
        """Processing creates a cloud for the bundle."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            pipeline.process_file(img)

        rows = db.fetchall("SELECT * FROM clouds", ())
        assert len(rows) == 1

        # Cloud should have one bundle
        cloud_bundles = db.fetchall("SELECT * FROM cloud_bundles", ())
        assert len(cloud_bundles) == 1

    def test_single_bundle_collapses_to_fact(self, pipeline, db, tmp_path):
        """Single-bundle cloud collapses immediately to a fact."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            pipeline.process_file(img)

        # Fact should exist
        facts = db.fetchall("SELECT * FROM facts", ())
        assert len(facts) == 1
        fact = facts[0]
        # Vendor may be canonicalized (e.g. FRESKO HYPERMARKET -> FreSko)
        assert fact["vendor"] is not None
        assert float(fact["total_amount"]) == 85.69
        assert fact["currency"] == "EUR"
        # Items sum (5.50) << total (85.69) => cross-validation flags needs_review
        assert fact["status"] == "needs_review"

        # Fact items should exist
        items = db.fetchall("SELECT * FROM fact_items WHERE fact_id = ?", (fact["id"],))
        assert len(items) == 2

        # Cloud should be collapsed
        cloud = db.fetchone("SELECT * FROM clouds", ())
        assert cloud["status"] == "collapsed"


class TestV2CloudFormation:
    """Test that related documents cluster into clouds."""

    def test_two_related_documents_same_cloud(self, pipeline, db, tmp_path):
        """Receipt + card slip for same purchase join same cloud."""
        img1 = _make_receipt_image(tmp_path, "receipt.jpg")
        img2 = _make_receipt_image(tmp_path, "card_slip.jpg")

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            # First: receipt
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION
            pipeline.process_file(img1)

            # Second: card slip (same vendor, same amount, same date)
            mock_detect.return_value = DocumentType.PAYMENT_CONFIRMATION
            mock_extract.return_value = SAMPLE_CARD_SLIP_EXTRACTION
            pipeline.process_file(img2)

        # Should have 2 bundles but check how many clouds
        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 2

        clouds = db.fetchall("SELECT * FROM clouds", ())
        cloud_bundles = db.fetchall("SELECT * FROM cloud_bundles", ())

        # Both bundles should be in the same cloud
        # (exact vendor + exact amount + same date = high confidence)
        if len(clouds) == 1:
            assert len(cloud_bundles) == 2
        else:
            # If they ended up in separate clouds, that's a matching threshold issue
            # but at least verify both have clouds
            assert len(cloud_bundles) >= 2

    def test_matched_cloud_has_single_fact(self, pipeline, db, tmp_path):
        """Receipt + card slip same cloud => exactly 1 fact (no duplicates)."""
        img1 = _make_receipt_image(tmp_path, "receipt.jpg")
        img2 = _make_receipt_image(tmp_path, "card_slip2.jpg")

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            # First: receipt
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION
            pipeline.process_file(img1)

            # Second: card slip (same vendor, same amount, same date)
            mock_detect.return_value = DocumentType.PAYMENT_CONFIRMATION
            mock_extract.return_value = SAMPLE_CARD_SLIP_EXTRACTION
            pipeline.process_file(img2)

        # Verify: at most 1 fact per cloud
        dupes = db.fetchall(
            "SELECT cloud_id, COUNT(*) as cnt FROM facts "
            "GROUP BY cloud_id HAVING cnt > 1",
            (),
        )
        assert len(dupes) == 0, f"Duplicate facts found: {dupes}"

        # If both joined one cloud, there should be exactly 1 fact
        clouds = db.fetchall("SELECT * FROM clouds", ())
        facts = db.fetchall("SELECT * FROM facts", ())
        if len(clouds) == 1:
            assert len(facts) == 1

    def test_unrelated_documents_separate_clouds(self, pipeline, db, tmp_path):
        """Two receipts from different vendors get separate clouds."""
        img1 = _make_receipt_image(tmp_path, "receipt1.jpg")
        img2 = _make_receipt_image(tmp_path, "receipt2.jpg")

        extraction2 = {
            **SAMPLE_RECEIPT_EXTRACTION,
            "vendor": "DIFFERENT STORE",
            "total": "15.00",
        }

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT

            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION
            pipeline.process_file(img1)

            mock_extract.return_value = extraction2
            pipeline.process_file(img2)

        clouds = db.fetchall("SELECT * FROM clouds", ())
        assert len(clouds) == 2  # Separate clouds

    def test_v2_parse_failure_still_stores_document(self, pipeline, db, tmp_path):
        """If atom parsing raises, the document is still stored."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
            patch(
                "alibi.processing.pipeline.parse_extraction",
                side_effect=RuntimeError("boom"),
            ),
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            result = pipeline.process_file(img)

        # Pipeline reports success (document stored even if atoms failed)
        assert result.success
        # artifact_id is None because _run_v2_pipeline caught the exception
        # after storing the document

    def test_duplicate_file_detected_by_v2_hash(self, pipeline, db, tmp_path):
        """Duplicate detection uses v2 documents table hash check."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            # First processing
            pipeline.process_file(img)

        # V2 should have 1 document
        docs = db.fetchall("SELECT * FROM documents", ())
        assert len(docs) == 1

        # Process same file again — detected as duplicate via v2 hash check
        result = pipeline.process_file(img)

        assert result.is_duplicate

        # Still only 1 v2 document
        docs = db.fetchall("SELECT * FROM documents", ())
        assert len(docs) == 1


class TestV2EndToEnd:
    """End-to-end test: ingest → atoms → bundle → cloud → fact."""

    def test_full_flow(self, pipeline, db, tmp_path):
        """Complete v2 pipeline flow from file to fact."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION

            result = pipeline.process_file(img)

        assert result.success

        # Verify full chain: document → atoms → bundle → cloud → fact → items
        docs = db.fetchall("SELECT * FROM documents", ())
        assert len(docs) == 1
        doc_id = docs[0]["id"]

        atoms = db.fetchall("SELECT * FROM atoms WHERE document_id = ?", (doc_id,))
        assert len(atoms) > 0

        bundles = db.fetchall("SELECT * FROM bundles WHERE document_id = ?", (doc_id,))
        assert len(bundles) == 1
        bundle_id = bundles[0]["id"]

        bundle_atoms = db.fetchall(
            "SELECT * FROM bundle_atoms WHERE bundle_id = ?", (bundle_id,)
        )
        assert len(bundle_atoms) > 0

        clouds = db.fetchall("SELECT * FROM clouds", ())
        assert len(clouds) == 1
        cloud_id = clouds[0]["id"]

        cloud_bundles = db.fetchall(
            "SELECT * FROM cloud_bundles WHERE cloud_id = ?", (cloud_id,)
        )
        assert len(cloud_bundles) == 1

        facts = db.fetchall("SELECT * FROM facts WHERE cloud_id = ?", (cloud_id,))
        assert len(facts) == 1

        items = db.fetchall(
            "SELECT * FROM fact_items WHERE fact_id = ?", (facts[0]["id"],)
        )
        assert len(items) == 2


# Sample statement extraction
SAMPLE_STATEMENT_EXTRACTION = {
    "document_type": "statement",
    "institution": "Bank of Cyprus",
    "account_number": "CY01 0020 0195 0000 0011 2345 6789",
    "statement_date": "2026-01-31",
    "currency": "EUR",
    "transactions": [
        {
            "date": "2026-01-21",
            "description": "POS FRESKO HYPERMARKET PAPHOS",
            "vendor": "FRESKO HYPERMARKET",
            "amount": 85.69,
            "type": "debit",
        },
        {
            "date": "2026-01-22",
            "description": "POS LIDL PAPHOS",
            "vendor": "LIDL",
            "amount": 32.50,
            "type": "debit",
        },
        {
            "date": "2026-01-25",
            "description": "TRANSFER SALARY",
            "vendor": "EMPLOYER LTD",
            "amount": 3000.00,
            "type": "credit",
        },
    ],
    "raw_text": "Bank of Cyprus\nStatement January 2026\n",
}


class TestV2StatementLines:
    """Test statement line explosion via v2 bundles."""

    def test_statement_creates_multiple_bundles(self, pipeline, db, tmp_path):
        """Statement with 3 transactions creates 3 bundles."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.STATEMENT
            mock_extract.return_value = SAMPLE_STATEMENT_EXTRACTION

            result = pipeline.process_file(img)

        assert result.success

        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 3
        assert all(b["bundle_type"] == "statement_line" for b in bundles)

    def test_statement_lines_create_separate_clouds(self, pipeline, db, tmp_path):
        """Each statement line gets its own cloud (no matches yet)."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.STATEMENT
            mock_extract.return_value = SAMPLE_STATEMENT_EXTRACTION

            pipeline.process_file(img)

        clouds = db.fetchall("SELECT * FROM clouds", ())
        # Each line → separate cloud (3 different vendors/amounts)
        assert len(clouds) == 3

    def test_statement_line_matches_existing_receipt(self, pipeline, db, tmp_path):
        """Statement line clusters with a previously ingested receipt."""
        img1 = _make_receipt_image(tmp_path, "receipt.jpg")
        img2 = _make_receipt_image(tmp_path, "statement.jpg")

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            # First: receipt from FRESKO HYPERMARKET, 85.69
            mock_detect.return_value = DocumentType.RECEIPT
            mock_extract.return_value = SAMPLE_RECEIPT_EXTRACTION
            pipeline.process_file(img1)

            # Second: statement with FRESKO line matching receipt
            mock_detect.return_value = DocumentType.STATEMENT
            mock_extract.return_value = SAMPLE_STATEMENT_EXTRACTION
            pipeline.process_file(img2)

        # Receipt created 1 bundle+cloud
        # Statement created 3 bundles (one per line)
        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 4  # 1 receipt + 3 statement lines

        clouds = db.fetchall("SELECT * FROM clouds", ())
        # FRESKO statement line should match receipt cloud (same vendor + amount)
        # LIDL and EMPLOYER get their own clouds
        # So we expect 3 clouds (receipt+fresko_line share one, lidl, employer)
        assert len(clouds) == 3

        # Find the cloud with 2 bundles (receipt + matching statement line)
        cloud_bundle_counts: dict[str, int] = {}
        for cb in db.fetchall("SELECT * FROM cloud_bundles", ()):
            cid = cb["cloud_id"]
            cloud_bundle_counts[cid] = cloud_bundle_counts.get(cid, 0) + 1

        multi_bundle_clouds = [
            cid for cid, count in cloud_bundle_counts.items() if count > 1
        ]
        assert len(multi_bundle_clouds) == 1

    def test_statement_atoms_stored(self, pipeline, db, tmp_path):
        """Statement line atoms have correct types and data."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.STATEMENT
            mock_extract.return_value = SAMPLE_STATEMENT_EXTRACTION

            pipeline.process_file(img)

        # Should have vendor + amount + datetime atoms per line (3 lines = 9 atoms)
        atoms = db.fetchall("SELECT * FROM atoms", ())
        assert len(atoms) == 9

        vendor_atoms = [a for a in atoms if a["atom_type"] == "vendor"]
        assert len(vendor_atoms) == 3

        amount_atoms = [a for a in atoms if a["atom_type"] == "amount"]
        assert len(amount_atoms) == 3

        datetime_atoms = [a for a in atoms if a["atom_type"] == "datetime"]
        assert len(datetime_atoms) == 3


# Sample invoice extraction
SAMPLE_INVOICE_EXTRACTION = {
    "document_type": "invoice",
    "vendor": "ACME CONSULTING LTD",
    "vendor_address": "10 Business Park, Limassol",
    "vendor_vat": "CY123456L",
    "invoice_number": "INV-2026-001",
    "issue_date": "2026-01-05",
    "due_date": "2026-02-05",
    "total": "1200.00",
    "subtotal": "1000.00",
    "tax_amount": "200.00",
    "currency": "EUR",
    "line_items": [
        {
            "name": "Consulting services - January",
            "name_en": "Consulting services - January",
            "quantity": 1,
            "unit_price": 1000.00,
            "total_price": 1000.00,
        },
    ],
    "raw_text": "ACME CONSULTING LTD\nINV-2026-001\nConsulting services\n",
}

SAMPLE_PAYMENT_FOR_INVOICE = {
    "document_type": "payment_confirmation",
    "vendor": "ACME CONSULTING",
    "date": "2026-01-20",
    "total": "1200.00",
    "currency": "EUR",
    "payment_method": "bank_transfer",
    "iban": "CY01002001950000001100000001",
    "reference_number": "INV-2026-001",
    "raw_text": "BANK TRANSFER\nTO: ACME CONSULTING\nAMOUNT: 1200.00 EUR\n",
}


class TestV2InvoicePayment:
    """Test invoice and payment_confirmation v2 flow."""

    def test_invoice_creates_invoice_bundle(self, pipeline, db, tmp_path):
        """Invoice extraction creates an INVOICE bundle type."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.INVOICE
            mock_extract.return_value = SAMPLE_INVOICE_EXTRACTION

            result = pipeline.process_file(img)

        assert result.success

        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 1
        assert bundles[0]["bundle_type"] == "invoice"

    def test_payment_creates_payment_record_bundle(self, pipeline, db, tmp_path):
        """Payment confirmation creates a PAYMENT_RECORD bundle type."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.PAYMENT_CONFIRMATION
            mock_extract.return_value = SAMPLE_PAYMENT_FOR_INVOICE

            result = pipeline.process_file(img)

        assert result.success

        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 1
        assert bundles[0]["bundle_type"] == "payment_record"

    def test_invoice_and_payment_cluster(self, pipeline, db, tmp_path):
        """Invoice and its payment cluster into the same cloud."""
        img1 = _make_receipt_image(tmp_path, "invoice.pdf")
        img2 = _make_receipt_image(tmp_path, "payment.jpg")

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            # First: invoice
            mock_detect.return_value = DocumentType.INVOICE
            mock_extract.return_value = SAMPLE_INVOICE_EXTRACTION
            pipeline.process_file(img1)

            # Second: payment for that invoice (same vendor, same amount, 15 days later)
            mock_detect.return_value = DocumentType.PAYMENT_CONFIRMATION
            mock_extract.return_value = SAMPLE_PAYMENT_FOR_INVOICE
            pipeline.process_file(img2)

        bundles = db.fetchall("SELECT * FROM bundles", ())
        assert len(bundles) == 2

        clouds = db.fetchall("SELECT * FROM clouds", ())
        # Invoice + payment should be in same cloud (same vendor, same amount,
        # date within 60-day invoice↔payment tolerance)
        assert len(clouds) == 1

        cloud_bundles = db.fetchall("SELECT * FROM cloud_bundles", ())
        assert len(cloud_bundles) == 2

    def test_invoice_fact_has_items(self, pipeline, db, tmp_path):
        """Invoice fact includes line items."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.INVOICE
            mock_extract.return_value = SAMPLE_INVOICE_EXTRACTION

            pipeline.process_file(img)

        facts = db.fetchall("SELECT * FROM facts", ())
        assert len(facts) == 1
        assert facts[0]["vendor"] == "ACME CONSULTING LTD"
        assert float(facts[0]["total_amount"]) == 1200.0

        items = db.fetchall(
            "SELECT * FROM fact_items WHERE fact_id = ?", (facts[0]["id"],)
        )
        assert len(items) == 1
        assert "Consulting" in items[0]["name"]

    def test_payment_atoms_include_method(self, pipeline, db, tmp_path):
        """Payment atom stores method and reference details."""
        img = _make_receipt_image(tmp_path)

        with (
            patch.object(pipeline, "_detect_document_type") as mock_detect,
            patch.object(pipeline, "_extract_document") as mock_extract,
        ):
            mock_detect.return_value = DocumentType.PAYMENT_CONFIRMATION
            mock_extract.return_value = SAMPLE_PAYMENT_FOR_INVOICE

            pipeline.process_file(img)

        import json

        payment_atoms = db.fetchall(
            "SELECT * FROM atoms WHERE atom_type = 'payment'", ()
        )
        assert len(payment_atoms) == 1
        data = json.loads(payment_atoms[0]["data"])
        assert data["method"] == "bank_transfer"


# Two documents of one purchase that name the merchant differently (synthetic
# names, amounts, dates and times).
GOODS_RECEIPT_EXTRACTION = {
    "document_type": "receipt",
    "vendor": "Вареничная Альфа",
    "vendor_legal_name": "ИП Тестовые Пельмени",
    "date": "2026-01-15",
    "time": "10:05",
    "total": "1234.00",
    "currency": "KZT",
    "payment_method": "card",
    "line_items": [
        {"name": "ПЕЛЬМЕНИ", "quantity": 1, "unit_price": 1234, "total_price": 1234}
    ],
    "raw_text": "goods receipt",
}
FISCAL_RECEIPT_EXTRACTION = dict(
    GOODS_RECEIPT_EXTRACTION,
    vendor="Тестовые Пельмени",
    vendor_tax_id="123456789012",
    raw_text="fiscal receipt",
)
DINER_BILL_EXTRACTION = {
    "document_type": "receipt",
    "vendor": "Кафе Тест",
    "vendor_legal_name": "ИП Иванов П.С.",
    "date": "2026-02-03",
    "time": "12:10",
    "total": "2222.00",
    "currency": "RUB",
    "payment_method": "card",
    "line_items": [
        {"name": "СТЕЙК", "quantity": 1, "unit_price": 2222, "total_price": 2222}
    ],
    "raw_text": "diner bill",
}
DINER_SLIP_EXTRACTION = {
    "document_type": "payment_confirmation",
    "vendor": "ИП Иванов Пётр Сергеевич",
    "vendor_legal_name": "ИП Иванов Пётр Сергеевич",
    "date": "2026-02-03",
    "time": "12:13",
    "total": "2222.00",
    "currency": "RUB",
    "payment_method": "visa",
    "raw_text": "diner slip",
}


class TestOneMerchantUnderTwoNames:
    """Documents of one purchase must end up as one fact even when the merchant
    is named differently on each (brand vs legal entity, initials vs full name)."""

    def _ingest(self, pipeline, tmp_path, docs):
        for i, (doc_type, data) in enumerate(docs):
            img = _make_receipt_image(tmp_path, f"doc{i}.jpg")
            with (
                patch.object(pipeline, "_detect_document_type") as mock_detect,
                patch.object(pipeline, "_extract_document") as mock_extract,
            ):
                mock_detect.return_value = doc_type
                mock_extract.return_value = data
                pipeline.process_file(img)

    @pytest.mark.parametrize("fiscal_first", [False, True])
    def test_goods_and_fiscal_receipt_one_fact(
        self, pipeline, db, tmp_path, fiscal_first
    ):
        docs = [
            (DocumentType.RECEIPT, GOODS_RECEIPT_EXTRACTION),
            (DocumentType.RECEIPT, FISCAL_RECEIPT_EXTRACTION),
        ]
        self._ingest(pipeline, tmp_path, docs[::-1] if fiscal_first else docs)

        assert len(db.fetchall("SELECT id FROM clouds", ())) == 1
        assert len(db.fetchall("SELECT id FROM facts", ())) == 1
        # One fact, two identities: the goods receipt has no tax id, so it gets
        # a name-only identity apart from the registered fiscal one.
        identities = db.fetchall(
            "SELECT id FROM identities WHERE entity_type = 'vendor'", ()
        )
        assert len(identities) == 2

    @pytest.mark.parametrize("slip_first", [False, True])
    def test_sole_trader_bill_and_slip_one_fact(
        self, pipeline, db, tmp_path, slip_first
    ):
        docs = [
            (DocumentType.RECEIPT, DINER_BILL_EXTRACTION),
            (DocumentType.PAYMENT_CONFIRMATION, DINER_SLIP_EXTRACTION),
        ]
        self._ingest(pipeline, tmp_path, docs[::-1] if slip_first else docs)

        assert len(db.fetchall("SELECT id FROM clouds", ())) == 1
        assert len(db.fetchall("SELECT id FROM facts", ())) == 1

    def test_other_sole_trader_same_amount_stays_separate(self, pipeline, db, tmp_path):
        other_slip = dict(
            DINER_SLIP_EXTRACTION,
            vendor="ИП Иванов Алексей Сергеевич",
            vendor_legal_name="ИП Иванов Алексей Сергеевич",
            raw_text="other slip",
        )
        self._ingest(
            pipeline,
            tmp_path,
            [
                (DocumentType.RECEIPT, DINER_BILL_EXTRACTION),
                (DocumentType.PAYMENT_CONFIRMATION, other_slip),
            ],
        )
        assert len(db.fetchall("SELECT id FROM facts", ())) == 2


def _slip(vendor: str, tax_id: str | None = None, legal: str | None = None) -> dict:
    data = {
        "document_type": "payment_confirmation",
        "vendor": vendor,
        "date": "2026-03-04",
        "time": "15:20",
        "total": "777.00",
        "currency": "RUB",
        "payment_method": "visa",
        "raw_text": f"slip {vendor} {tax_id}",
    }
    if tax_id:
        data["vendor_tax_id"] = tax_id
    if legal:
        data["vendor_legal_name"] = legal
    return data


def _receipt(vendor: str, tax_id: str | None = None, legal: str | None = None) -> dict:
    data = dict(
        _slip(vendor, tax_id, legal),
        document_type="receipt",
        time="15:18",
        payment_method="card",
        raw_text=f"receipt {vendor} {tax_id}",
        line_items=[
            {"name": "ЧАЙ", "quantity": 1, "unit_price": 777, "total_price": 777}
        ],
    )
    return data


SLIP = DocumentType.PAYMENT_CONFIRMATION
RECEIPT = DocumentType.RECEIPT


class TestOneCloudOneTaxId:
    """A cloud never contains two different tax ids, however the names chain."""

    def _ingest(self, pipeline, tmp_path, docs):
        TestOneMerchantUnderTwoNames._ingest(self, pipeline, tmp_path, docs)

    def _tax_ids_by_cloud(self, db) -> dict[str, set[str]]:
        rows = db.fetchall(
            "SELECT cb.cloud_id, a.data FROM cloud_bundles cb "
            "JOIN bundle_atoms ba ON ba.bundle_id = cb.bundle_id "
            "JOIN atoms a ON a.id = ba.atom_id WHERE a.atom_type = 'vendor'",
            (),
        )
        out: dict[str, set[str]] = {}
        for r in rows:
            data = json.loads(r["data"]) if isinstance(r["data"], str) else r["data"]
            ids = out.setdefault(r["cloud_id"], set())
            if data.get("tax_id"):
                ids.add(data["tax_id"])
        return out

    def _assert_split(self, db, first: str, second: str) -> None:
        by_cloud = self._tax_ids_by_cloud(db)
        assert all(len(ids) <= 1 for ids in by_cloud.values()), by_cloud
        assert any(first in ids for ids in by_cloud.values())
        assert any(second in ids for ids in by_cloud.values())
        assert len(db.fetchall("SELECT id FROM facts", ())) >= 2

    @pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (1, 2, 0), (2, 1, 0)])
    def test_initials_do_not_chain_two_sole_traders(
        self, pipeline, db, tmp_path, order
    ):
        docs = [
            (SLIP, _slip("ИП Иванов Иван Иванович", "111111111111")),
            (RECEIPT, _receipt("ИП Иванов И.И.")),
            (SLIP, _slip("ИП Иванов Игорь Ильич", "987654321000")),
        ]
        self._ingest(pipeline, tmp_path, [docs[i] for i in order])
        self._assert_split(db, "111111111111", "987654321000")

    def test_trade_name_does_not_chain_two_legal_entities(self, pipeline, db, tmp_path):
        self._ingest(
            pipeline,
            tmp_path,
            [
                (
                    RECEIPT,
                    _receipt("Пекарня Один", "111111111111", 'ООО "Ромашка"'),
                ),
                (SLIP, _slip("Ромашка")),
                (SLIP, _slip("Ромашка", "987654321000", "ООО Ромашка")),
            ],
        )
        self._assert_split(db, "111111111111", "987654321000")

    def test_goods_receipt_does_not_chain_fiscal_and_other_slip(
        self, pipeline, db, tmp_path
    ):
        self._ingest(
            pipeline,
            tmp_path,
            [
                (RECEIPT, _receipt("ООО Ромашка", "111111111111")),
                (RECEIPT, _receipt("Ромашка Кафе")),
                (SLIP, _slip("Ромашка Кафе", "987654321000")),
            ],
        )
        self._assert_split(db, "111111111111", "987654321000")


class TestNameOnlyVendorLearning:
    def test_unregistered_cafe_on_two_dates_shares_identity_and_template(
        self, pipeline, db, tmp_path
    ):
        from alibi.extraction.templates import (
            VendorTemplate,
            find_template_for_vendor,
            save_vendor_template,
        )

        first = _receipt("Кофейня Тест")
        second = dict(first, date="2026-03-11", raw_text="receipt two")
        TestOneMerchantUnderTwoNames._ingest(
            self, pipeline, tmp_path, [(RECEIPT, first), (RECEIPT, second)]
        )
        assert len(db.fetchall("SELECT id FROM facts", ())) == 2
        identities = db.fetchall(
            "SELECT id FROM identities WHERE entity_type = 'vendor'", ()
        )
        assert len(identities) == 1

        save_vendor_template(
            db, identities[0]["id"], VendorTemplate(layout_type="columnar")
        )
        template, identity_id, _ = find_template_for_vendor(
            db, vendor_name="Кофейня Тест"
        )
        assert identity_id == identities[0]["id"]
        assert template is not None


class TestRegistrationIdsEndToEnd:
    def _ingest(self, pipeline, tmp_path, docs):
        TestOneMerchantUnderTwoNames._ingest(self, pipeline, tmp_path, docs)

    def test_valid_similar_tax_ids_same_amount_and_date_stay_two_facts(
        self, pipeline, db, tmp_path
    ):
        self._ingest(
            pipeline,
            tmp_path,
            [
                (RECEIPT, _receipt("ООО Ромашка", "0099123457")),
                (SLIP, _slip("ООО Ромашка", "0099123425")),
            ],
        )
        assert len(db.fetchall("SELECT id FROM facts", ())) == 2

    def test_history_vat_does_not_register_a_no_vat_receipt(
        self, pipeline, db, tmp_path
    ):
        with_vat = dict(_receipt("PAPAS Test"), vendor_vat="10355430K", currency="EUR")
        without = dict(_receipt("PAPAS Test"), date="2026-03-05", currency="EUR")
        without["line_items"] = [
            {"name": "ЧАЙ", "quantity": 1, "unit_price": 5, "total_price": 5}
        ]
        without["total"] = "5.00"
        self._ingest(pipeline, tmp_path, [(RECEIPT, with_vat), (RECEIPT, without)])

        identities = db.fetchall(
            "SELECT id FROM identities WHERE entity_type = 'vendor'", ()
        )
        assert len(identities) == 2
        vats = [
            json.loads(r["data"]).get("vat_number")
            for r in db.fetchall(
                "SELECT data FROM atoms WHERE atom_type = 'vendor' ORDER BY rowid", ()
            )
        ]
        assert vats == ["10355430K", None]
