"""Tests for the legacy-jurisdiction pass (documents stored without country_basis)."""

import hashlib
from pathlib import Path

import pytest
import yaml

from alibi.db.connection import DatabaseManager
from alibi.processing.legacy_jurisdiction import rederive_legacy_jurisdiction
from tests.test_trip_context import _atoms, _doc, _fact, _join, _store

_LIMASSOL = (
    "FRESH MARKET\nMakarios Ave 5, Limassol\nSMOKED TURKEY 100G 2.50\nΦΠΑ 19%\n"
    "Total 12.00"
)
_ISTANBUL = "MARKET\nIstiklal Cd 5, Istanbul\nKDV %18\nToplam 250,00 TL"
_TURKEY_ONLY = "DELI\nSMOKED TURKEY 100G 2.50\nTotal 2.50"


@pytest.fixture(autouse=True)
def _no_fx_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alibi.services.fx.get_eur_per_unit", lambda *a, **k: None)


def _yaml(db: DatabaseManager, doc_id: str) -> dict:
    return yaml.safe_load(Path(_doc(db, doc_id)["yaml_path"]).read_text("utf-8"))


def test_legacy_turkey_misread_becomes_cyprus_in_euro(
    db_manager: DatabaseManager,
) -> None:
    """The product word 'TURKEY' made a Limassol receipt Turkish (TRY)."""
    doc, fact = _store(
        db_manager,
        "legacy",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_LIMASSOL,
    )

    report = rederive_legacy_jurisdiction(db_manager)

    assert (report.examined, report.updated) == (1, 1)
    assert _fact(db_manager, fact) == ("CY", "EUR")
    stored = _yaml(db_manager, doc)
    assert (stored["country"], stored["country_basis"], stored["currency"]) == (
        "CY",
        "document",
        "EUR",
    )
    assert _doc(db_manager, doc)["raw"]["country_basis"] == "document"
    assert _atoms(db_manager, doc)["vendor"]["country"] == "CY"
    assert _atoms(db_manager, doc)["amount"]["currency"] == "EUR"
    row = db_manager.fetchone("SELECT yaml_hash FROM documents WHERE id = ?", (doc,))
    assert (
        row["yaml_hash"]
        == hashlib.sha256(
            Path(_doc(db_manager, doc)["yaml_path"]).read_bytes()
        ).hexdigest()
    )


def test_legacy_canada_label_on_a_cyprus_address_becomes_cyprus(
    db_manager: DatabaseManager,
) -> None:
    _, fact = _store(
        db_manager,
        "parklane",
        "2026-03-08",
        country="CA",
        basis=None,
        raw_text="PARKLANE\nOceania Beach, Limassol, Cyprus\nTotal 25.50",
    )

    rederive_legacy_jurisdiction(db_manager)

    assert _fact(db_manager, fact) == ("CY", "EUR")


def test_real_turkish_legacy_receipt_stays_turkish(
    db_manager: DatabaseManager,
) -> None:
    doc, fact = _store(
        db_manager,
        "istanbul",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_ISTANBUL,
    )

    report = rederive_legacy_jurisdiction(db_manager)

    assert (report.updated, report.confirmed) == (0, 1)
    assert _fact(db_manager, fact) == ("TR", "TRY")
    assert _yaml(db_manager, doc)["country_basis"] == "document"


def test_turkey_with_no_turkish_cue_is_cleared(db_manager: DatabaseManager) -> None:
    """Only the word in an item line: the stored country has no evidence."""
    doc, fact = _store(
        db_manager,
        "deli",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_TURKEY_ONLY,
    )

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 1
    assert _fact(db_manager, fact)[0] is None
    stored = _yaml(db_manager, doc)
    assert stored["country"] is None and "country_basis" not in stored
    # Now a weak candidate: trip context may give it the country of its days.
    assert _doc(db_manager, doc)["raw"].get("country") is None


def test_country_other_than_turkey_is_kept_when_no_rule_sees_evidence(
    db_manager: DatabaseManager,
) -> None:
    """Canada can rest on evidence the rules do not know (a province code)."""
    doc, fact = _store(
        db_manager,
        "ontario",
        "2026-04-27",
        country="CA",
        basis=None,
        currency="CAD",
        raw_text="THAI EXPRESS\nHalton Hills, ON L7G 0J1\nTOTAL $19.52",
    )

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 0
    assert _fact(db_manager, fact) == ("CA", "CAD")


def test_documents_with_a_basis_are_untouched(db_manager: DatabaseManager) -> None:
    kept = [
        _store(
            db_manager,
            f"d{i}",
            "2026-05-22",
            country="TR",
            basis=b,
            currency="TRY",
            raw_text=_LIMASSOL,
        )
        for i, b in enumerate(["manual", "trip", "document", "fiscal_qr", "script"])
    ]

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.examined == 0
    assert all(_fact(db_manager, f) == ("TR", "TRY") for _, f in kept)


def test_dry_run_writes_nothing_and_a_second_run_changes_nothing(
    db_manager: DatabaseManager,
) -> None:
    doc, fact = _store(
        db_manager,
        "legacy",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_LIMASSOL,
    )
    path = Path(_doc(db_manager, doc)["yaml_path"])
    before = path.read_bytes()

    dry = rederive_legacy_jurisdiction(db_manager, dry_run=True)

    assert dry.updated == 1
    assert path.read_bytes() == before
    assert _fact(db_manager, fact) == ("TR", "TRY")

    rederive_legacy_jurisdiction(db_manager)
    again = rederive_legacy_jurisdiction(db_manager)

    assert (again.examined, again.updated, again.confirmed) == (0, 0, 0)
    assert _fact(db_manager, fact) == ("CY", "EUR")


def test_pending_owner_edit_is_skipped_and_reported(
    db_manager: DatabaseManager,
) -> None:
    doc, fact = _store(
        db_manager,
        "edited",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_LIMASSOL,
    )
    path = Path(_doc(db_manager, doc)["yaml_path"])
    edited = yaml.safe_load(path.read_text("utf-8"))
    edited["vendor"] = "Fresh Market (owner edit)"
    path.write_text(yaml.dump(edited, allow_unicode=True), "utf-8")
    text = path.read_text("utf-8")

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 0
    assert [s.document_id for s in report.skipped] == [doc]
    assert path.read_text("utf-8") == text
    assert _fact(db_manager, fact) == ("TR", "TRY")


def test_purchase_with_two_documents_changes_together(
    db_manager: DatabaseManager,
) -> None:
    """Receipt and card slip of one purchase both get the new country."""
    receipt, fact = _store(
        db_manager,
        "receipt",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_LIMASSOL,
    )
    slip, _ = _store(
        db_manager,
        "slip",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text="VISA\nLimassol\nAmount EUR 12,00",
    )
    _join(db_manager, slip, fact)

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 2
    assert _fact(db_manager, fact) == ("CY", "EUR")
    assert _doc(db_manager, slip)["raw"]["country"] == "CY"


def test_purchase_with_a_strong_document_of_another_country_is_left_alone(
    db_manager: DatabaseManager,
) -> None:
    legacy, fact = _store(
        db_manager,
        "legacy",
        "2026-05-22",
        country="TR",
        basis=None,
        currency="TRY",
        raw_text=_LIMASSOL,
    )
    manual, _ = _store(
        db_manager,
        "manual",
        "2026-05-22",
        country="KZ",
        basis="manual",
        currency="KZT",
    )
    _join(db_manager, manual, fact)

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 0 and len(report.skipped) == 1
    assert _doc(db_manager, legacy)["raw"]["country"] == "TR"


def test_yaml_with_a_multi_line_quoted_currency_is_patched(
    db_manager: DatabaseManager,
) -> None:
    """Legacy YAMLs hold `currency: '` + blank line + `'` (a stored newline)."""
    doc, fact = _store(
        db_manager,
        "newline",
        "2026-05-22",
        country=None,
        basis=None,
        raw_text=_LIMASSOL,
    )
    path = Path(_doc(db_manager, doc)["yaml_path"])
    text = path.read_text("utf-8")
    text = "\n".join(
        "currency: '\n\n  '" if ln.startswith("currency:") else ln
        for ln in text.splitlines()
    )
    path.write_text(text + "\n", "utf-8")
    db_manager.execute(
        "UPDATE documents SET yaml_hash = ? WHERE id = ?",
        (hashlib.sha256(path.read_bytes()).hexdigest(), doc),
    )

    report = rederive_legacy_jurisdiction(db_manager)

    assert report.updated == 1 and not report.skipped
    stored = yaml.safe_load(path.read_text("utf-8"))
    assert (stored["country"], stored["currency"]) == ("CY", "EUR")
