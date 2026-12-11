"""A corrected .alibi.yaml wins over values re-derived from its raw_text.

``lt process -p <image>`` ingests from the YAML in the store when one exists.
Jurisdiction inference, date validation and fact collapse must not undo what a
person (or an earlier run with strong evidence) put in that YAML.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from alibi.normalizers.jurisdiction import apply_jurisdiction
from alibi.processing.pipeline import ProcessingPipeline

# Synthetic KZ receipt text: no tenge cue, but the Russian-style VAT word that
# the jurisdiction layer reads as a Russia signal.
_KZ_TEXT_WITH_RU_CUE = "МАГАЗИН ТЕСТ\nХлеб 1 шт 250\nНДС 12%\nИТОГО 250"


def _yaml_data(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "document_type": "receipt",
        "vendor": "Test Shop",
        "date": "2026-09-07",
        "total": "250.00",
        "currency": "KZT",
        "country": "KZ",
        "country_basis": "document",
        "raw_text": _KZ_TEXT_WITH_RU_CUE,
        "line_items": [{"name": "Bread", "quantity": 1, "total_price": "250.00"}],
    }
    data.update(over)
    return data


def _ingest(
    db: Any, tmp_path: Path, data: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run process_file with ``data`` served as the stored YAML.

    Returns (documents.raw_extraction, the single facts row).
    """
    image = tmp_path / "receipt.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0" + b"synthetic-" + str(data).encode())
    pipeline = ProcessingPipeline(db=db)
    pipeline.config.optimize_images = False
    with patch(
        "alibi.processing.pipeline.read_yaml_with_meta",
        return_value=(data, {"version": 5}),
    ):
        result = pipeline.process_file(image)
    assert result.success, result.error
    doc = db.fetchone("SELECT raw_extraction FROM documents")
    facts = db.fetchall("SELECT * FROM facts")
    assert len(facts) == 1
    return json.loads(doc["raw_extraction"]), dict(facts[0])


@pytest.mark.parametrize("basis", ["document", "fiscal_qr", "manual"])
def test_yaml_country_and_currency_survive_reingest(
    db_manager: Any, tmp_path: Path, basis: str
) -> None:
    raw, fact = _ingest(db_manager, tmp_path, _yaml_data(country_basis=basis))
    assert (raw["country"], raw["currency"], raw["country_basis"]) == (
        "KZ",
        "KZT",
        basis,
    )
    assert (fact["country"], fact["currency"]) == ("KZ", "KZT")


def test_yaml_empty_currency_is_filled_from_its_country() -> None:
    data = _yaml_data(country_basis="manual")
    del data["currency"]
    apply_jurisdiction(data)
    assert (data["country"], data["currency"]) == ("KZ", "KZT")


def test_fresh_extraction_still_infers_from_text() -> None:
    data = {"raw_text": _KZ_TEXT_WITH_RU_CUE, "currency": "EUR"}
    apply_jurisdiction(data)
    assert (data["country"], data["currency"]) == ("RU", "RUB")
    assert data["country_basis"] == "document"


def test_yaml_date_is_not_replaced_by_raw_text_date(
    db_manager: Any, tmp_path: Path
) -> None:
    data = _yaml_data(
        date="2026-09-07",
        country="LT",
        currency="EUR",
        raw_text="UAB TEST\nPVM kodas LT100000000000\n2025-09-07 13:44:54\nTOTAL 2.50",
        total="2.50",
        line_items=[{"name": "Bread", "quantity": 1, "total_price": "2.50"}],
    )
    raw, fact = _ingest(db_manager, tmp_path, data)
    assert raw["date"] == "2026-09-07"
    assert str(fact["event_date"]) == "2026-09-07"


def test_fresh_extraction_still_corrects_date_from_raw_text() -> None:
    p = ProcessingPipeline()
    data = {"date": "2026-09-07", "raw_text": "SHOP\n2025-09-07 13:44:54\nTOTAL 2.50"}
    p._strip_pipeline_meta(data, None)
    assert data["date"] == "2025-09-07"
    p.close()


def test_fact_country_falls_back_to_document_country_without_vendor(
    db_manager: Any, tmp_path: Path
) -> None:
    raw, fact = _ingest(db_manager, tmp_path, _yaml_data(vendor=""))
    assert not raw.get("vendor")
    assert fact["country"] == "KZ"


def test_yaml_hash_kept_when_content_overrides_the_yaml_type(
    db_manager: Any, tmp_path: Path
) -> None:
    """A YAML in receipt/ retyped by content still gets its hash recorded."""
    import hashlib

    from alibi.extraction.yaml_cache import write_yaml_cache

    image = tmp_path / "slip.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0synthetic-slip")
    data = _yaml_data(
        line_items=[{"name": "ИТОГО", "total_price": "250.00"}],
        card_last4="4321",
        authorization_code="123456",
        payment_method="card",
    )
    from alibi.processing.pipeline import compute_file_hash

    yaml_path = write_yaml_cache(
        image, data, "receipt", file_hash=compute_file_hash(image)
    )
    assert yaml_path is not None and yaml_path.parent.name == "receipt"

    pipeline = ProcessingPipeline(db=db_manager)
    pipeline.config.optimize_images = False
    result = pipeline.process_file(image)
    assert result.success, result.error

    doc = db_manager.fetchone("SELECT raw_extraction, yaml_hash FROM documents")
    assert json.loads(doc["raw_extraction"])["document_type"] == (
        "payment_confirmation"
    )
    assert doc["yaml_hash"] == hashlib.sha256(yaml_path.read_bytes()).hexdigest()
