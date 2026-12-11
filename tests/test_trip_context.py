"""Tests for trip-context country inference."""

import hashlib
import json
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.db.connection import DatabaseManager
from alibi.normalizers.jurisdiction import apply_jurisdiction
from alibi.processing.trip_context import (
    apply_trip_context,
    country_from_neighbours,
    reapply_trip_context,
)


class _FakeDB:
    def __init__(self, countries: list[str]) -> None:
        self._rows = [{"country": c} for c in countries]

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, str]]:
        return self._rows


def _cyrillic_bill() -> dict[str, Any]:
    ext: dict[str, Any] = {
        "vendor": "АЛАЗАНИ",
        "raw_text": "Хинкали 2 шт\nИтого 30140",
        "date": "2026-06-18",
    }
    apply_jurisdiction(ext)
    return ext


def test_script_only_country_follows_trip() -> None:
    ext = _cyrillic_bill()
    assert (ext["country"], ext["country_basis"]) == ("RU", "script")
    apply_trip_context(_FakeDB(["KZ", "KZ", "KZ"]), ext)  # type: ignore[arg-type]
    assert (ext["country"], ext["currency"], ext["country_basis"]) == (
        "KZ",
        "KZT",
        "trip",
    )


def test_trip_decision_survives_reprocessing() -> None:
    ext = _cyrillic_bill()
    apply_trip_context(_FakeDB(["KZ", "KZ"]), ext)  # type: ignore[arg-type]
    apply_jurisdiction(ext)  # cached-YAML pass re-runs jurisdiction
    assert (ext["country"], ext["currency"]) == ("KZ", "KZT")


def test_document_signal_is_not_overridden() -> None:
    ext = {"raw_text": "ИТОГ 500 руб\nНДС 20%", "date": "2026-06-18"}
    apply_jurisdiction(ext)
    apply_trip_context(_FakeDB(["KZ", "KZ", "KZ"]), ext)  # type: ignore[arg-type]
    assert ext["country"] == "RU"


def test_mixed_or_sparse_neighbours_give_nothing() -> None:
    d = date(2026, 6, 18)
    assert country_from_neighbours(_FakeDB(["KZ"]), d) is None  # type: ignore[arg-type]
    assert country_from_neighbours(_FakeDB(["KZ", "RU"]), d) is None  # type: ignore[arg-type]


def test_neighbour_country_must_share_script() -> None:
    ext = _cyrillic_bill()
    apply_trip_context(_FakeDB(["AT", "AT", "AT"]), ext)  # type: ignore[arg-type]
    assert ext["country"] == "RU"


# ---------------------------------------------------------------------------
# Batch pass (real database)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_fx_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pass re-stamps EUR rates; keep tests off the network."""
    monkeypatch.setattr("alibi.services.fx.get_eur_per_unit", lambda *a, **k: None)


def _store(
    db: DatabaseManager,
    name: str,
    day: str,
    *,
    country: str | None,
    basis: str | None,
    currency: str = "EUR",
    yaml_path: Path | None = None,
    with_yaml: bool = True,
    raw_text: str = "Ice cream 2 pcs\nTotal 12.00",
    fact_country: str | None = "same",
) -> tuple[str, str]:
    """Insert a document with a vendor atom, a bundle, a cloud and a fact.

    Unless ``with_yaml`` is False the document gets an .alibi.yaml (written
    here unless ``yaml_path`` points at an existing one) whose hash is stored,
    as after a normal ingestion.
    """
    suffix = uuid.uuid4().hex[:8]
    doc_id, atom_id, bundle_id, cloud_id, fact_id = (
        f"{p}-{suffix}" for p in ("doc", "atom", "bundle", "cloud", "fact")
    )
    raw: dict[str, Any] = {
        "vendor": "Cafe Test",
        "raw_text": raw_text,
        "date": day,
        "currency": currency,
    }
    if country:
        raw["country"] = country
    if basis:
        raw["country_basis"] = basis
    vendor_data = {"name": "Cafe Test"}
    if country:
        vendor_data["country"] = country
    if with_yaml and yaml_path is None:
        yaml_path = Path(db.db_path).parent / f"{name}-{suffix}.alibi.yaml"
        yaml_path.write_text(
            yaml.dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    yaml_hash = (
        hashlib.sha256(yaml_path.read_bytes()).hexdigest()
        if with_yaml and yaml_path is not None
        else None
    )
    if fact_country == "same":
        fact_country = country
    with db.transaction() as cur:
        cur.execute(
            "INSERT INTO documents (id, file_path, file_hash, raw_extraction, "
            "yaml_path, yaml_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                f"/tmp/{name}.jpg",
                suffix,
                json.dumps(raw),
                str(yaml_path) if with_yaml and yaml_path else None,
                yaml_hash,
            ),
        )
        cur.execute(
            "INSERT INTO atoms (id, document_id, atom_type, data) "
            "VALUES (?, ?, 'vendor', ?)",
            (atom_id, doc_id, json.dumps(vendor_data)),
        )
        cur.execute(
            "INSERT INTO atoms (id, document_id, atom_type, data) "
            "VALUES (?, ?, 'amount', ?)",
            (
                f"amt-{suffix}",
                doc_id,
                json.dumps({"value": "12.00", "currency": currency}),
            ),
        )
        cur.execute(
            "INSERT INTO clouds (id, status) VALUES (?, 'collapsed')", (cloud_id,)
        )
        cur.execute(
            "INSERT INTO bundles (id, document_id, bundle_type, cloud_id) "
            "VALUES (?, ?, 'basket', ?)",
            (bundle_id, doc_id, cloud_id),
        )
        cur.execute(
            "INSERT INTO cloud_bundles (cloud_id, bundle_id, match_type) "
            "VALUES (?, ?, 'exact_amount')",
            (cloud_id, bundle_id),
        )
        cur.execute(
            "INSERT INTO facts (id, cloud_id, fact_type, vendor, total_amount, "
            "currency, country, event_date) "
            "VALUES (?, ?, 'purchase', 'Cafe Test', 12.0, ?, ?, ?)",
            (fact_id, cloud_id, currency, fact_country, day),
        )
    return doc_id, fact_id


def _fact(db: DatabaseManager, fact_id: str) -> tuple[Any, Any]:
    row = db.fetchone("SELECT country, currency FROM facts WHERE id = ?", (fact_id,))
    return row["country"], row["currency"]


def _basis(db: DatabaseManager, doc_id: str) -> Any:
    row = db.fetchone("SELECT raw_extraction FROM documents WHERE id = ?", (doc_id,))
    return json.loads(row["raw_extraction"]).get("country_basis")


def _kz_trip(db: DatabaseManager) -> None:
    _store(db, "kz1", "2026-06-17", country="KZ", basis="document", currency="KZT")
    _store(db, "kz2", "2026-06-19", country="KZ", basis="fiscal_qr", currency="KZT")


def test_pass_gives_first_document_of_a_trip_its_country(
    db_manager: DatabaseManager, tmp_path: Path
) -> None:
    yaml_file = tmp_path / "first.alibi.yaml"
    yaml_file.write_text("vendor: Cafe Test\ndate: '2026-06-18'\ncurrency: ''\n")
    doc, fact = _store(
        db_manager,
        "first",
        "2026-06-18",
        country=None,
        basis=None,
        currency="",
        yaml_path=yaml_file,
    )
    _kz_trip(db_manager)

    report = reapply_trip_context(db_manager)

    assert (report.examined, report.updated) == (1, 1)
    assert _fact(db_manager, fact) == ("KZ", "KZT")
    assert _basis(db_manager, doc) == "trip"
    atoms = {
        r["atom_type"]: json.loads(r["data"])
        for r in db_manager.fetchall(
            "SELECT atom_type, data FROM atoms WHERE document_id = ?", (doc,)
        )
    }
    assert atoms["vendor"]["country"] == "KZ"
    assert atoms["amount"]["currency"] == "KZT"
    yaml_doc = yaml.safe_load(yaml_file.read_text())
    assert (yaml_doc["country"], yaml_doc["country_basis"]) == ("KZ", "trip")
    assert yaml_doc["currency"] == "KZT"
    stored = db_manager.fetchone("SELECT yaml_hash FROM documents WHERE id = ?", (doc,))
    assert stored["yaml_hash"] == hashlib.sha256(yaml_file.read_bytes()).hexdigest()


def test_pass_never_overrides_strong_bases(db_manager: DatabaseManager) -> None:
    _kz_trip(db_manager)
    kept = [
        _store(db_manager, f"s{i}", "2026-06-18", country="RU", basis=b, currency="RUB")
        for i, b in enumerate(["fiscal_qr", "document", "manual", "trip"])
    ]

    report = reapply_trip_context(db_manager)

    assert report.examined == 0
    for doc, fact in kept:
        assert _fact(db_manager, fact) == ("RU", "RUB")
        assert _basis(db_manager, doc) in {"fiscal_qr", "document", "manual", "trip"}


def test_pass_ignores_weak_guesses_as_evidence(db_manager: DatabaseManager) -> None:
    for i in range(3):
        _store(
            db_manager, f"w{i}", "2026-06-17", country="RU", basis="script",
            currency="RUB",
        )  # fmt: skip
    _, fact = _store(db_manager, "none", "2026-06-18", country=None, basis=None)

    assert reapply_trip_context(db_manager).updated == 0
    assert _fact(db_manager, fact) == (None, "EUR")


def test_pass_keeps_script_country_outside_script_group(
    db_manager: DatabaseManager,
) -> None:
    _store(db_manager, "at1", "2026-06-17", country="AT", basis="document")
    _store(db_manager, "at2", "2026-06-19", country="AT", basis="document")
    _, fact = _store(
        db_manager, "ru", "2026-06-18", country="RU", basis="script", currency="RUB"
    )

    assert reapply_trip_context(db_manager).updated == 0
    assert _fact(db_manager, fact) == ("RU", "RUB")


def test_pass_dry_run_writes_nothing(db_manager: DatabaseManager) -> None:
    doc, fact = _store(db_manager, "first", "2026-06-18", country=None, basis=None)
    _kz_trip(db_manager)

    report = reapply_trip_context(db_manager, dry_run=True)

    assert report.updated == 1 and report.changes[0].country_after == "KZ"
    assert _fact(db_manager, fact) == (None, "EUR")
    assert _basis(db_manager, doc) is None


def test_pass_leaves_fact_that_has_a_strong_document(
    db_manager: DatabaseManager,
) -> None:
    _, fact = _store(
        db_manager, "slip", "2026-06-18", country="RU", basis="script", currency="RUB"
    )
    strong_doc, _ = _store(
        db_manager,
        "receipt",
        "2026-06-18",
        country="RU",
        basis="document",
        currency="RUB",
    )
    _join(db_manager, strong_doc, fact)  # one purchase, two documents
    _kz_trip(db_manager)
    # 3 KZ facts against the anchored RU fact: 75%, so the vote alone would
    # move the slip; only the strong document stops it.
    _store(
        db_manager, "kz3", "2026-06-18", country="KZ", basis="document", currency="KZT"
    )

    report = reapply_trip_context(db_manager)

    assert report.changes == []
    assert _fact(db_manager, fact) == ("RU", "RUB")


# ---------------------------------------------------------------------------
# Review fixes: pending YAML edits, per-fact currency, legacy bases, counts
# ---------------------------------------------------------------------------


def _join(db: DatabaseManager, doc_id: str, fact_id: str) -> None:
    """Move ``doc_id`` into ``fact_id``'s cloud (one purchase, two documents)."""
    cloud = db.fetchone("SELECT cloud_id FROM facts WHERE id = ?", (fact_id,))
    bundle = db.fetchone(
        "SELECT id, cloud_id FROM bundles WHERE document_id = ?", (doc_id,)
    )
    with db.transaction() as cur:
        cur.execute("DELETE FROM facts WHERE cloud_id = ?", (bundle["cloud_id"],))
        cur.execute("DELETE FROM cloud_bundles WHERE bundle_id = ?", (bundle["id"],))
        cur.execute(
            "UPDATE bundles SET cloud_id = ? WHERE id = ?",
            (cloud["cloud_id"], bundle["id"]),
        )
        cur.execute(
            "INSERT INTO cloud_bundles (cloud_id, bundle_id, match_type) "
            "VALUES (?, ?, 'exact_amount')",
            (cloud["cloud_id"], bundle["id"]),
        )


def _doc(db: DatabaseManager, doc_id: str) -> dict[str, Any]:
    row = db.fetchone(
        "SELECT raw_extraction, yaml_path, yaml_hash FROM documents WHERE id = ?",
        (doc_id,),
    )
    return {"raw": json.loads(row["raw_extraction"]), **dict(row)}


def _atoms(db: DatabaseManager, doc_id: str) -> dict[str, dict[str, Any]]:
    return {
        r["atom_type"]: json.loads(r["data"])
        for r in db.fetchall(
            "SELECT atom_type, data FROM atoms WHERE document_id = ?", (doc_id,)
        )
    }


def test_pass_skips_document_with_pending_yaml_edit(
    db_manager: DatabaseManager,
) -> None:
    """An owner edit not yet ingested is neither overwritten nor marked ingested."""
    doc, fact = _store(
        db_manager, "edited", "2026-06-18", country="RU", basis="script",
        currency="RUB",
    )  # fmt: skip
    _kz_trip(db_manager)
    before = _doc(db_manager, doc)
    yaml_file = Path(before["yaml_path"])
    edited = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    edited.update(country="BY", country_basis="manual", currency="BYN")
    yaml_file.write_text(yaml.dump(edited, allow_unicode=True), encoding="utf-8")
    edited_text = yaml_file.read_text(encoding="utf-8")

    report = reapply_trip_context(db_manager)

    assert report.updated == 0
    assert [s.document_id for s in report.skipped] == [doc]
    assert yaml_file.read_text(encoding="utf-8") == edited_text
    after = _doc(db_manager, doc)
    assert after["yaml_hash"] == before["yaml_hash"]
    assert after["raw"]["country_basis"] == "script"
    assert _fact(db_manager, fact) == ("RU", "RUB")


def test_pass_reads_basis_from_yaml(db_manager: DatabaseManager) -> None:
    """A manual basis in the ingested YAML is strong even if the DB copy is stale."""
    doc, fact = _store(
        db_manager, "manual", "2026-06-18", country="RU", basis="script",
        currency="RUB",
    )  # fmt: skip
    _kz_trip(db_manager)
    yaml_file = Path(_doc(db_manager, doc)["yaml_path"])
    data = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    data["country_basis"] = "manual"
    yaml_file.write_text(yaml.dump(data, allow_unicode=True), encoding="utf-8")
    with db_manager.transaction() as cur:
        cur.execute(
            "UPDATE documents SET yaml_hash = ? WHERE id = ?",
            (hashlib.sha256(yaml_file.read_bytes()).hexdigest(), doc),
        )

    report = reapply_trip_context(db_manager)

    assert report.examined == 0 and report.updated == 0
    assert _fact(db_manager, fact) == ("RU", "RUB")


def test_pass_skips_document_without_yaml(db_manager: DatabaseManager) -> None:
    """Without a YAML file the DB is left alone, so a re-ingest cannot revert it."""
    doc, fact = _store(
        db_manager, "noyaml", "2026-06-18", country=None, basis=None, with_yaml=False
    )
    _kz_trip(db_manager)

    report = reapply_trip_context(db_manager)

    assert report.updated == 0
    assert [s.document_id for s in report.skipped] == [doc]
    assert _fact(db_manager, fact) == (None, "EUR")
    assert _doc(db_manager, doc)["raw"].get("country_basis") is None


def test_pass_decides_fact_currency_once_per_fact(
    db_manager: DatabaseManager,
) -> None:
    """A slip printed in EUR must not reset a KZT fact back to EUR."""
    receipt, fact = _store(
        db_manager, "a-receipt", "2026-06-18", country="RU", basis="script",
        currency="RUB", raw_text="Мороженое 2 шт\nИТОГО 12.00",
    )  # fmt: skip
    slip, _ = _store(
        db_manager, "b-slip", "2026-06-18", country=None, basis=None,
        currency="EUR", raw_text="CARD PAYMENT\nTOTAL 12.00 EUR",
    )  # fmt: skip
    _join(db_manager, slip, fact)
    _kz_trip(db_manager)

    reapply_trip_context(db_manager)

    assert _fact(db_manager, fact) == ("KZ", "KZT")
    assert _doc(db_manager, receipt)["raw"]["currency"] == "KZT"
    assert _doc(db_manager, slip)["raw"]["currency"] == "EUR"
    assert _atoms(db_manager, slip)["amount"]["currency"] == "EUR"


def test_pass_keeps_legacy_country_without_basis(
    db_manager: DatabaseManager,
) -> None:
    """Documents ingested before country_basis existed keep their country."""
    _store(db_manager, "at1", "2026-06-17", country="AT", basis="document")
    _store(db_manager, "at2", "2026-06-19", country="AT", basis="document")
    doc, fact = _store(db_manager, "de", "2026-06-18", country="DE", basis=None)

    report = reapply_trip_context(db_manager)

    assert (report.examined, report.updated) == (0, 0)
    assert _fact(db_manager, fact) == ("DE", "EUR")
    assert _doc(db_manager, doc)["raw"]["country"] == "DE"


def test_pass_keeps_atoms_when_fact_keeps_currency(
    db_manager: DatabaseManager,
) -> None:
    """A weak document on a fact backed by a strong one is left consistent."""
    slip, fact = _store(
        db_manager, "slip", "2026-06-18", country="RU", basis="script", currency="RUB"
    )
    strong, _ = _store(
        db_manager, "receipt", "2026-06-18", country="RU", basis="document",
        currency="RUB",
    )  # fmt: skip
    _join(db_manager, strong, fact)
    _kz_trip(db_manager)
    # Enough KZ neighbours to outvote the backed RU fact (3 of 4).
    _store(
        db_manager, "kz3", "2026-06-18", country="KZ", basis="document", currency="KZT"
    )

    reapply_trip_context(db_manager)

    assert _fact(db_manager, fact) == ("RU", "RUB")
    atoms = _atoms(db_manager, slip)
    assert atoms["amount"]["currency"] == "RUB"
    assert atoms["vendor"]["country"] == "RU"
    assert _doc(db_manager, slip)["raw"]["currency"] == "RUB"


def test_pass_does_not_count_basis_only_change(db_manager: DatabaseManager) -> None:
    """Confirming a script guess is recorded but not counted as an update."""
    _store(
        db_manager, "ru1", "2026-06-17", country="RU", basis="document", currency="RUB"
    )
    _store(
        db_manager, "ru2", "2026-06-19", country="RU", basis="document", currency="RUB"
    )
    doc, fact = _store(
        db_manager, "ru", "2026-06-18", country="RU", basis="script", currency="RUB"
    )

    report = reapply_trip_context(db_manager)

    assert (report.examined, report.updated) == (1, 0)
    assert _basis(db_manager, doc) == "trip"
    assert _fact(db_manager, fact) == ("RU", "RUB")


# ---------------------------------------------------------------------------
# Second review: currency conflicts, skip noise, rollback, YAML preservation
# ---------------------------------------------------------------------------


def _yaml_bytes(db: DatabaseManager, doc_id: str) -> bytes:
    return Path(_doc(db, doc_id)["yaml_path"]).read_bytes()


def test_pass_leaves_purchase_whose_currencies_disagree(
    db_manager: DatabaseManager,
) -> None:
    """A KZ receipt cannot take KZT while its fact keeps a printed EUR."""
    receipt, fact = _store(
        db_manager, "a-receipt", "2026-06-18", country="RU", basis="script",
        currency="RUB", raw_text="Мороженое 2 шт\nИТОГО 12.00",
    )  # fmt: skip
    slip, _ = _store(
        db_manager, "b-slip", "2026-06-18", country=None, basis=None,
        currency="EUR", raw_text="CARD PAYMENT\nTOTAL 12.00 EUR",
    )  # fmt: skip
    _join(db_manager, slip, fact)
    with db_manager.transaction() as cur:
        cur.execute("UPDATE facts SET currency = 'EUR' WHERE id = ?", (fact,))
    _kz_trip(db_manager)
    yaml_before = _yaml_bytes(db_manager, receipt)

    report = reapply_trip_context(db_manager)

    assert report.changes == []
    assert {s.document_id for s in report.skipped} == {receipt, slip}
    assert all("currenc" in s.reason for s in report.skipped)
    assert _fact(db_manager, fact) == ("RU", "EUR")
    raw = _doc(db_manager, receipt)["raw"]
    assert (raw["country"], raw["currency"], raw["country_basis"]) == (
        "RU",
        "RUB",
        "script",
    )
    assert _atoms(db_manager, receipt)["amount"]["currency"] == "RUB"
    assert _yaml_bytes(db_manager, receipt) == yaml_before


def test_pass_reports_skips_only_where_it_would_change(
    db_manager: DatabaseManager,
) -> None:
    """No trip evidence, or a strong anchor: a missing YAML is not reported."""
    _store(
        db_manager, "lonely", "2026-01-05", country=None, basis=None, with_yaml=False
    )
    slip, fact = _store(
        db_manager, "slip", "2026-06-18", country="RU", basis="script",
        currency="RUB", with_yaml=False,
    )  # fmt: skip
    strong, _ = _store(
        db_manager, "receipt", "2026-06-18", country="RU", basis="document",
        currency="RUB",
    )  # fmt: skip
    _join(db_manager, strong, fact)
    _kz_trip(db_manager)
    _store(
        db_manager, "kz3", "2026-06-18", country="KZ", basis="document", currency="KZT"
    )

    report = reapply_trip_context(db_manager)

    assert report.skipped == []


def test_pending_skip_names_the_reingest_command(db_manager: DatabaseManager) -> None:
    doc, _ = _store(db_manager, "edited", "2026-06-18", country=None, basis=None)
    _kz_trip(db_manager)
    Path(_doc(db_manager, doc)["yaml_path"]).write_text("note: edited\n")

    report = reapply_trip_context(db_manager)

    assert [s.document_id for s in report.skipped] == [doc]
    assert "lt reingest --scan" in report.skipped[0].reason
    assert "lt process" not in report.skipped[0].reason


def test_pass_restores_yaml_when_a_group_write_fails(
    db_manager: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed YAML write rolls back the group's other YAML files."""
    import alibi.processing.trip_context as tc

    first, fact = _store(db_manager, "a", "2026-06-18", country=None, basis=None)
    second, _ = _store(db_manager, "b", "2026-06-18", country=None, basis=None)
    _join(db_manager, second, fact)
    _kz_trip(db_manager)
    originals = {d: _yaml_bytes(db_manager, d) for d in (first, second)}
    real = tc._patch_yaml_file
    calls: list[Path] = []

    def flaky(path: Path, original: bytes, values: dict[str, Any]) -> str:
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(path, original, values)

    monkeypatch.setattr(tc, "_patch_yaml_file", flaky)

    report = reapply_trip_context(db_manager)

    assert len(calls) == 2
    assert (report.updated, report.changes) == (0, [])
    assert {d: _yaml_bytes(db_manager, d) for d in originals} == originals
    assert _fact(db_manager, fact) == (None, "EUR")


def test_edit_saved_during_the_pass_is_not_overwritten(
    db_manager: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An owner edit saved after the pass read the YAML stays pending."""
    import alibi.processing.trip_context as tc

    doc, fact = _store(db_manager, "a", "2026-06-18", country=None, basis=None)
    _kz_trip(db_manager)
    path = Path(_doc(db_manager, doc)["yaml_path"])
    stored_hash = _doc(db_manager, doc)["yaml_hash"]
    real = tc._apply_group

    def edit_then_apply(*args: Any, **kwargs: Any) -> Any:
        path.write_text(path.read_text() + "note: owner edit\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(tc, "_apply_group", edit_then_apply)

    report = reapply_trip_context(db_manager)

    assert report.changes == []
    assert [s.document_id for s in report.skipped] == [doc]
    assert path.read_text().endswith("note: owner edit\n")
    assert _doc(db_manager, doc)["yaml_hash"] == stored_hash
    assert _fact(db_manager, fact) == (None, "EUR")


def test_pass_continues_after_a_database_failure(
    db_manager: DatabaseManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DB error restores that group's YAML and the pass goes on."""
    import alibi.processing.trip_context as tc

    failed, failed_fact = _store(
        db_manager, "a", "2026-06-18", country=None, basis=None
    )
    ok, ok_fact = _store(db_manager, "b", "2026-06-18", country=None, basis=None)
    _kz_trip(db_manager)
    original = _yaml_bytes(db_manager, failed)
    real = tc._update_db
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(tc, "_update_db", flaky)

    report = reapply_trip_context(db_manager)

    assert report.updated == 1 and report.changes[0].document_id == ok
    assert [s.document_id for s in report.skipped] == [failed]
    assert _yaml_bytes(db_manager, failed) == original
    assert _fact(db_manager, failed_fact) == (None, "EUR")
    assert _fact(db_manager, ok_fact) == ("KZ", "KZT")


def test_pass_keeps_yaml_comments_and_tracks_version(
    db_manager: DatabaseManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the country fields change; the YAML versioner is told."""
    tracked: list[Path] = []

    class _Versioner:
        def track(self, path: Path) -> None:
            tracked.append(path)

    monkeypatch.setattr(
        "alibi.mycelium.yaml_versioning.get_yaml_versioner", lambda: _Versioner()
    )
    yaml_file = tmp_path / "noted.alibi.yaml"
    yaml_file.write_text(
        "# owner note: paid by card\n"
        "vendor: Cafe Test  # checked\n"
        "date: '2026-06-18'\n"
        "currency: ''\n"
        "country_basis: script  # guessed\n",
        encoding="utf-8",
    )
    doc, _ = _store(
        db_manager, "noted", "2026-06-18", country=None, basis="script",
        currency="", yaml_path=yaml_file,
    )  # fmt: skip
    _kz_trip(db_manager)

    reapply_trip_context(db_manager)

    text = yaml_file.read_text(encoding="utf-8")
    assert text.startswith("# owner note: paid by card\nvendor: Cafe Test  # checked\n")
    assert "country_basis: trip  # guessed\n" in text
    assert yaml.safe_load(text)["country"] == "KZ"
    assert tracked == [yaml_file]


def test_receipt_printed_in_another_currency_keeps_no_country(
    db_manager: DatabaseManager,
) -> None:
    """A layover shop receipt in EUR during a KZ trip is not a KZ receipt."""
    from alibi.processing.trip_context import apply_trip_context

    _kz_trip(db_manager)
    receipt = {
        "document_type": "receipt",
        "date": "2026-06-18",
        "currency": "EUR",
        "raw_text": "AIRPORT SHOP\nTotal in EUR 12,00",
    }
    slip = {**receipt, "document_type": "payment_confirmation"}

    apply_trip_context(db_manager, receipt)
    apply_trip_context(db_manager, slip)

    assert receipt.get("country") is None and receipt["currency"] == "EUR"
    assert (slip["country"], slip["country_basis"]) == ("KZ", "trip")


def test_greek_script_receipt_follows_a_greek_trip() -> None:
    """Greek script alone is a weak Cyprus guess; Greek neighbours decide."""
    ext: dict[str, Any] = {
        "raw_text": "ΚΑΤΑΣΤΗΜΑ\nΚΑΦΕΣ ΕΛΛΗΝΙΚΟΣ 2,50\nΣΥΝΟΛΟ 2,50",
        "date": "2026-11-16",
    }
    apply_jurisdiction(ext)
    assert (ext["country"], ext["country_basis"]) == ("CY", "script")
    apply_trip_context(_FakeDB(["GR", "GR", "GR"]), ext)  # type: ignore[arg-type]
    assert (ext["country"], ext["currency"], ext["country_basis"]) == (
        "GR",
        "EUR",
        "trip",
    )


def test_not_applied_notice_names_the_document_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The 'prints GBP' line says which document, and is not repeated."""
    from alibi.processing import trip_context

    trip_context._LOGGED_NOT_APPLIED.clear()
    ext = {
        "document_type": "receipt",
        "date": "2026-12-09",
        "raw_text": "SHOP\nTotal £12.50",
    }
    db = _FakeDB(["CA", "CA", "CA"])
    with caplog.at_level("DEBUG", logger=trip_context.logger.name):
        apply_trip_context(db, dict(ext), label="IMG_0526.jpeg")  # type: ignore[arg-type]
        apply_trip_context(db, dict(ext), label="IMG_0526.jpeg")  # type: ignore[arg-type]
    notices = [r for r in caplog.records if "not applied" in r.getMessage()]
    assert "IMG_0526.jpeg" in notices[0].getMessage()
    assert [r.levelname for r in notices] == ["INFO", "DEBUG"]
