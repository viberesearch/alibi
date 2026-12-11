"""Tests for YAML-first pipeline architecture.

Covers: yaml_cache new functions, v2_store additions, pipeline Phase A/B split,
service layer reingest, and watcher YAML event routing.
"""

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from alibi.db import v2_store
from alibi.extraction.yaml_cache import (
    YAML_SUFFIX,
    YAML_VERSION,
    compute_yaml_hash,
    get_yaml_path,
    read_yaml_with_meta,
    resolve_source_from_yaml,
    write_yaml_cache,
)

# ---------------------------------------------------------------------------
# yaml_cache: read_yaml_with_meta
# ---------------------------------------------------------------------------


class TestReadYamlWithMeta:
    """Tests for read_yaml_with_meta."""

    def test_returns_data_and_meta(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(
            source,
            {"vendor": "ACME", "total": 10.0},
            "receipt",
            file_hash="abc123",
            perceptual_hash="def456",
        )

        result = read_yaml_with_meta(source, doc_type="receipt")
        assert result is not None
        extracted, meta = result
        assert extracted["vendor"] == "ACME"
        assert meta["version"] == YAML_VERSION
        assert meta["file_hash"] == "abc123"
        assert meta["perceptual_hash"] == "def456"

    def test_returns_none_when_missing(self, tmp_path: Path) -> None:
        source = tmp_path / "missing.jpg"
        assert read_yaml_with_meta(source) is None

    def test_returns_none_on_version_mismatch(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        yaml_path = get_yaml_path(source, doc_type="receipt")
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(yaml.dump({"_meta": {"version": 999}, "vendor": "X"}))
        assert read_yaml_with_meta(source, doc_type="receipt") is None

    def test_returns_none_on_invalid_yaml(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        yaml_path = get_yaml_path(source, doc_type="receipt")
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.write_text(": invalid: yaml: [")
        assert read_yaml_with_meta(source, doc_type="receipt") is None

    def test_document_group(self, tmp_path: Path) -> None:
        folder = tmp_path / "invoice-acme"
        folder.mkdir()
        write_yaml_cache(
            folder,
            {"issuer": "ACME Corp", "amount": 100.0},
            "invoice",
            is_group=True,
            file_hash="group_hash",
        )

        result = read_yaml_with_meta(folder, is_group=True, doc_type="invoice")
        assert result is not None
        extracted, meta = result
        assert extracted["issuer"] == "ACME Corp"
        assert meta["file_hash"] == "group_hash"


# ---------------------------------------------------------------------------
# yaml_cache: compute_yaml_hash
# ---------------------------------------------------------------------------


class TestComputeYamlHash:
    """Tests for compute_yaml_hash."""

    def test_returns_sha256(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "X"}, "receipt")

        result = compute_yaml_hash(source, doc_type="receipt")
        assert result is not None
        assert len(result) == 64  # SHA-256 hex digest

        # Verify it matches
        yaml_path = get_yaml_path(source, doc_type="receipt")
        expected = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
        assert result == expected

    def test_returns_none_when_missing(self, tmp_path: Path) -> None:
        source = tmp_path / "missing.jpg"
        assert compute_yaml_hash(source) is None

    def test_changes_when_yaml_edited(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "X"}, "receipt")
        hash1 = compute_yaml_hash(source, doc_type="receipt")

        # Edit the YAML
        yaml_path = get_yaml_path(source, doc_type="receipt")
        data = yaml.safe_load(yaml_path.read_text())
        data["vendor"] = "Y"
        yaml_path.write_text(yaml.dump(data))
        hash2 = compute_yaml_hash(source, doc_type="receipt")

        assert hash1 != hash2


# ---------------------------------------------------------------------------
# yaml_cache: resolve_source_from_yaml
# ---------------------------------------------------------------------------


class TestResolveSourceFromYaml:
    """Tests for resolve_source_from_yaml."""

    def test_single_file(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "X"}, "receipt")
        yaml_path = get_yaml_path(source, doc_type="receipt")

        result = resolve_source_from_yaml(yaml_path)
        assert result is not None
        path, is_group = result
        assert path == source
        assert is_group is False

    def test_document_group(self, tmp_path: Path) -> None:
        folder = tmp_path / "invoice-acme"
        folder.mkdir()
        write_yaml_cache(folder, {"issuer": "ACME"}, "invoice", is_group=True)
        yaml_path = get_yaml_path(folder, is_group=True, doc_type="invoice")

        result = resolve_source_from_yaml(yaml_path)
        assert result is not None
        path, is_group = result
        assert path == folder
        assert is_group is True

    def test_source_deleted(self, tmp_path: Path) -> None:
        """Source file deleted but YAML remains — return best guess."""
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "X"}, "receipt")
        yaml_path = get_yaml_path(source, doc_type="receipt")
        source.unlink()  # delete source

        result = resolve_source_from_yaml(yaml_path)
        assert result is not None
        path, is_group = result
        assert path == source  # source_path from _meta
        assert is_group is False


# ---------------------------------------------------------------------------
# yaml_cache: write_yaml_cache with file_hash / perceptual_hash
# ---------------------------------------------------------------------------


class TestWriteYamlCacheV5:
    """Tests for write_yaml_cache v5 with hash fields."""

    def test_stores_file_hash_in_meta(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(
            source,
            {"vendor": "ACME"},
            "receipt",
            file_hash="sha256_abc",
            perceptual_hash="dhash_def",
        )

        yaml_path = get_yaml_path(source, doc_type="receipt")
        data = yaml.safe_load(yaml_path.read_text())
        assert data["_meta"]["version"] == 5
        assert data["_meta"]["file_hash"] == "sha256_abc"
        assert data["_meta"]["perceptual_hash"] == "dhash_def"

    def test_omits_hashes_when_none(self, tmp_path: Path) -> None:
        source = tmp_path / "receipt.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "ACME"}, "receipt")

        yaml_path = get_yaml_path(source, doc_type="receipt")
        data = yaml.safe_load(yaml_path.read_text())
        assert "file_hash" not in data["_meta"]
        assert "perceptual_hash" not in data["_meta"]


# ---------------------------------------------------------------------------
# v2_store: new functions
# ---------------------------------------------------------------------------


class TestV2StoreNewFunctions:
    """Tests for get_document_by_path and update_yaml_hash."""

    def test_get_document_by_path(self, db: Any) -> None:
        from alibi.db import v2_store
        from alibi.db.models import Document

        doc = Document(
            id="test-doc-1",
            file_path="/tmp/receipt.jpg",
            file_hash="abc123",
        )
        v2_store.store_document(db, doc)

        result = v2_store.get_document_by_path(db, "/tmp/receipt.jpg")
        assert result is not None
        assert result["id"] == "test-doc-1"

    def test_get_document_by_path_not_found(self, db: Any) -> None:
        from alibi.db import v2_store

        result = v2_store.get_document_by_path(db, "/nonexistent")
        assert result is None

    def test_update_yaml_hash(self, db: Any) -> None:
        from alibi.db import v2_store
        from alibi.db.models import Document

        doc = Document(
            id="test-doc-2",
            file_path="/tmp/receipt.jpg",
            file_hash="abc123",
        )
        v2_store.store_document(db, doc)

        v2_store.update_yaml_hash(db, "test-doc-2", "yaml_hash_xyz")

        result = v2_store.get_document_by_hash(db, "abc123")
        assert result is not None
        assert result["yaml_hash"] == "yaml_hash_xyz"

    def test_store_document_with_yaml_hash(self, db: Any) -> None:
        from alibi.db import v2_store
        from alibi.db.models import Document

        doc = Document(
            id="test-doc-3",
            file_path="/tmp/receipt.jpg",
            file_hash="def456",
            yaml_hash="initial_hash",
        )
        v2_store.store_document(db, doc)

        result = v2_store.get_document_by_hash(db, "def456")
        assert result is not None
        assert result["yaml_hash"] == "initial_hash"


# ---------------------------------------------------------------------------
# Pipeline: ingest_from_yaml
# ---------------------------------------------------------------------------


class TestIngestFromYaml:
    """Tests for the public ingest_from_yaml method."""

    def test_returns_error_when_no_yaml(self, db: Any, tmp_path: Path) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "missing.jpg"
        source.touch()

        pipeline = ProcessingPipeline(db)
        result = pipeline.ingest_from_yaml(db, source)
        assert not result.success
        assert "No valid .alibi.yaml" in (result.error or "")

    def test_returns_error_when_no_file_hash(self, db: Any, tmp_path: Path) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "receipt.jpg"
        source.touch()
        # Write YAML without file_hash
        write_yaml_cache(source, {"vendor": "X"}, "receipt")

        # Delete the source so there's no way to compute hash
        source.unlink()

        pipeline = ProcessingPipeline(db)
        result = pipeline.ingest_from_yaml(db, source)
        assert not result.success
        assert "file_hash" in (result.error or "")


# ---------------------------------------------------------------------------
# Service: check_yaml_changed / scan_yaml_corrections
# ---------------------------------------------------------------------------


class TestCheckYamlChanged:
    """The YAML compared is the document's own, under its user and type folders."""

    def _ingested(self, db: Any, tmp_path: Path) -> tuple[Path, Path]:
        from alibi.db import v2_store
        from alibi.db.models import Document

        source = tmp_path / "inbox" / "receipt_0001.jpg"
        source.parent.mkdir()
        source.touch()
        yaml_path = write_yaml_cache(
            source,
            {"vendor": "Test Shop", "total": 12.5},
            "receipt",
            file_hash="hash-0001",
            user_id="user-a",
        )
        assert yaml_path is not None
        assert "user-a" in yaml_path.parts and "receipt" in yaml_path.parts
        v2_store.store_document(
            db,
            Document(
                id="doc-0001",
                file_path=str(source.resolve()),
                file_hash="hash-0001",
                yaml_hash=hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
                yaml_path=str(yaml_path),
            ),
        )
        return source, yaml_path

    def test_unchanged_yaml_in_typed_folder(self, db: Any, tmp_path: Path) -> None:
        from alibi.services.ingestion import check_yaml_changed

        source, _ = self._ingested(db, tmp_path)
        assert check_yaml_changed(db, source) is False

    def test_edited_yaml_in_typed_folder(self, db: Any, tmp_path: Path) -> None:
        from alibi.services.ingestion import check_yaml_changed

        source, yaml_path = self._ingested(db, tmp_path)
        yaml_path.write_text(
            yaml_path.read_text().replace("Test Shop", "Test Shop Ltd")
        )
        assert check_yaml_changed(db, source) is True

    def test_scan_finds_edited_yaml(self, db: Any, tmp_path: Path) -> None:
        from alibi.services.ingestion import scan_yaml_corrections

        source, yaml_path = self._ingested(db, tmp_path)
        assert scan_yaml_corrections(db) == []
        yaml_path.write_text(yaml_path.read_text().replace("12.5", "13.5"))
        assert [p.resolve() for p in scan_yaml_corrections(db)] == [source.resolve()]

    def test_yaml_without_document_in_typed_folder(
        self, db: Any, tmp_path: Path
    ) -> None:
        """A YAML left from a deleted document is not reported for re-ingestion."""
        from alibi.services.ingestion import check_yaml_changed, scan_yaml_corrections

        source = tmp_path / "receipt_0002.jpg"
        source.touch()
        write_yaml_cache(source, {"vendor": "Gone Shop"}, "receipt", file_hash="h2")
        assert check_yaml_changed(db, source) is False
        assert scan_yaml_corrections(db) == []


# ---------------------------------------------------------------------------
# Watcher: YAML event routing
# ---------------------------------------------------------------------------


class TestWatcherYamlRouting:
    """Tests for DebouncedEventHandler YAML routing."""

    def test_yaml_modified_routes_to_yaml_callback(self) -> None:
        from alibi.daemon.watcher_service import DebouncedEventHandler

        doc_cb = MagicMock()
        yaml_cb = MagicMock()
        handler = DebouncedEventHandler(
            process_callback=doc_cb,
            yaml_callback=yaml_cb,
        )

        event = MagicMock()
        event.is_directory = False
        event.src_path = "/inbox/receipt.alibi.yaml"

        handler.on_modified(event)

        # Should be in yaml pending, not document pending
        assert "/inbox/receipt.alibi.yaml" in handler.pending_yaml
        assert "/inbox/receipt.alibi.yaml" not in handler.pending

    def test_yaml_deleted_calls_delete_callback(self) -> None:
        from alibi.daemon.watcher_service import DebouncedEventHandler

        doc_cb = MagicMock()
        delete_cb = MagicMock()
        handler = DebouncedEventHandler(
            process_callback=doc_cb,
            yaml_delete_callback=delete_cb,
        )

        event = MagicMock()
        event.is_directory = False
        event.src_path = "/inbox/receipt.alibi.yaml"

        handler.on_deleted(event)
        delete_cb.assert_not_called()  # waits for deletions to settle
        _age_deletions(handler, 11)
        handler.process_pending()

        delete_cb.assert_called_once()

    def _deleting_handler(self, delete_cb: Any) -> Any:
        from alibi.daemon.watcher_service import DebouncedEventHandler

        return DebouncedEventHandler(
            process_callback=MagicMock(), yaml_delete_callback=delete_cb
        )

    def _event(self, path: str) -> Any:
        event = MagicMock()
        event.is_directory = False
        event.src_path = path
        event.dest_path = path
        return event

    def test_yaml_written_back_is_not_deleted(self) -> None:
        """An editor saving by delete + write (or temp + rename)."""
        delete_cb = MagicMock()
        handler = self._deleting_handler(delete_cb)
        handler.on_deleted(self._event("/store/a.alibi.yaml"))
        handler.on_created(self._event("/store/a.alibi.yaml"))
        handler.on_deleted(self._event("/store/b.alibi.yaml"))
        handler.on_moved(self._event("/store/b.alibi.yaml"))
        _age_deletions(handler, 11)
        handler.process_pending()
        delete_cb.assert_not_called()

    def test_bulk_yaml_deletion_deletes_nothing(self) -> None:
        delete_cb = MagicMock()
        handler = self._deleting_handler(delete_cb)
        for i in range(6):
            handler.on_deleted(self._event(f"/store/receipt/r{i}.alibi.yaml"))
        _age_deletions(handler, 11)
        handler.process_pending()
        delete_cb.assert_not_called()
        assert handler.pending_yaml_deletes == {}

    def test_slow_sweep_is_capped_too(self) -> None:
        """Deletions 11 s apart still count against the 5-minute window."""
        delete_cb = MagicMock()
        handler = self._deleting_handler(delete_cb)
        for i in range(8):
            handler.on_deleted(self._event(f"/store/receipt/s{i}.alibi.yaml"))
            _age_deletions(handler, 11)
            handler.process_pending()
        assert delete_cb.call_count == 5

    def test_each_deletion_waits_only_for_itself(self) -> None:
        """A deletion is due 10 s after it happened, whatever follows it."""
        delete_cb = MagicMock()
        handler = self._deleting_handler(delete_cb)
        handler.on_deleted(self._event("/store/receipt/t0.alibi.yaml"))
        _age_deletions(handler, 9)
        handler.on_deleted(self._event("/store/receipt/t1.alibi.yaml"))
        _age_deletions(handler, 2)
        handler.process_pending()
        delete_cb.assert_called_once_with(Path("/store/receipt/t0.alibi.yaml"))

    def test_yaml_created_ignored(self) -> None:
        from alibi.daemon.watcher_service import DebouncedEventHandler

        doc_cb = MagicMock()
        yaml_cb = MagicMock()
        handler = DebouncedEventHandler(
            process_callback=doc_cb,
            yaml_callback=yaml_cb,
        )

        event = MagicMock()
        event.is_directory = False
        event.src_path = "/inbox/receipt.alibi.yaml"

        handler.on_created(event)

        # YAML creation should be ignored (our pipeline creates it)
        assert len(handler.pending) == 0
        assert len(handler.pending_yaml) == 0

    def test_regular_file_not_routed_to_yaml(self) -> None:
        from alibi.daemon.watcher_service import DebouncedEventHandler

        doc_cb = MagicMock()
        yaml_cb = MagicMock()
        handler = DebouncedEventHandler(
            process_callback=doc_cb,
            yaml_callback=yaml_cb,
        )

        event = MagicMock()
        event.is_directory = False
        event.src_path = "/inbox/receipt.jpg"

        handler.on_created(event)

        assert "/inbox/receipt.jpg" in handler.pending
        assert len(handler.pending_yaml) == 0


class TestIngestFromYamlPrefersOwnYaml:
    """Re-ingest reads the YAML recorded on the document, not a same-stem one."""

    def test_recorded_yaml_wins_over_default_path(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.db import v2_store
        from alibi.db.models import Document
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "trip_b" / "IMG_0003.jpg"
        source.parent.mkdir()
        source.write_bytes(b"\xff\xd8\xff\xe0synthetic-own")
        own = write_yaml_cache(
            source,
            {"vendor": "Own Shop", "total": 4.0, "date": "2026-09-07"},
            "receipt",
            file_hash=compute_file_hash_for_test(source),
            user_id="user-b",
        )
        assert own is not None
        # Another document's YAML with the same stem at the default location.
        other = tmp_path / "trip_a" / "IMG_0003.jpg"
        other.parent.mkdir()
        other.touch()
        default = write_yaml_cache(
            other, {"vendor": "Other Shop", "total": 9.0}, "unsorted", file_hash="h-o"
        )
        assert default == get_yaml_path(source)

        v2_store.store_document(
            db,
            Document(
                id="doc-own",
                file_path=str(source.resolve()),
                file_hash=compute_file_hash_for_test(source),
                yaml_path=str(own),
            ),
        )
        result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert result.success, result.error
        doc = db.fetchone(
            "SELECT raw_extraction, yaml_path, yaml_hash FROM documents "
            "WHERE file_path = ?",
            (str(source.resolve()),),
        )
        assert "Own Shop" in doc["raw_extraction"]
        assert doc["yaml_path"] == str(own)
        assert doc["yaml_hash"] == hashlib.sha256(own.read_bytes()).hexdigest()


def compute_file_hash_for_test(path: Path) -> str:
    from alibi.processing.pipeline import compute_file_hash

    return compute_file_hash(path)


class TestSameFileNameTwoDocuments:
    """Two photos named alike (IMG_1191.jpeg from two trips) keep separate YAMLs."""

    def _process(self, db: Any, path: Path, vendor: str, ctx: Any) -> Any:
        from alibi.processing.pipeline import ProcessingPipeline

        pipeline = ProcessingPipeline(db=db)
        pipeline.config.optimize_images = False
        data = {
            "document_type": "receipt",
            "vendor": vendor,
            "date": "2026-09-07",
            "total": 5.0,
            "currency": "EUR",
            "line_items": [{"name": "Bread", "quantity": 1, "total_price": 5.0}],
        }
        with patch.object(
            ProcessingPipeline, "_extract_document", return_value=dict(data)
        ) as extract:
            result = pipeline.process_file(path, folder_context=ctx)
        assert result.success, result.error
        return extract

    def _photo(self, tmp_path: Path, folder: str, content: bytes) -> Path:
        path = tmp_path / folder / "IMG_1191.jpeg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\xff\xd8\xff\xe0" + content)
        return path

    def _vendor(self, db: Any, path: Path) -> str:
        import json

        row = db.fetchone(
            "SELECT raw_extraction FROM documents WHERE file_path = ?",
            (str(path.resolve()),),
        )
        return json.loads(row["raw_extraction"])["vendor"]

    def test_folder_routed_second_photo_is_extracted(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.db.models import DocumentType
        from alibi.processing.folder_router import FolderContext

        ctx = FolderContext(doc_type=DocumentType.RECEIPT, user_id="u1")
        a = self._photo(tmp_path, "trip_a", b"photo-a")
        b = self._photo(tmp_path, "trip_b", b"photo-b")
        self._process(db, a, "Shop A", ctx)
        extract = self._process(db, b, "Shop B", ctx)

        assert extract.called
        assert self._vendor(db, a) == "Shop A"
        assert self._vendor(db, b) == "Shop B"
        paths = [r["yaml_path"] for r in db.fetchall("SELECT yaml_path FROM documents")]
        assert len(set(paths)) == 2 and all(Path(p).exists() for p in paths)

    def test_same_path_new_content_is_extracted(self, db: Any, tmp_path: Path) -> None:
        a = self._photo(tmp_path, "inbox", b"first photo")
        self._process(db, a, "Old Shop", None)
        a.write_bytes(b"\xff\xd8\xff\xe0" + b"another photo, same name")
        extract = self._process(db, a, "New Shop", None)
        assert extract.called

    def test_reingest_ignores_recorded_yaml_of_another_document(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        a = self._photo(tmp_path, "trip_a", b"photo-a")
        b = self._photo(tmp_path, "trip_b", b"photo-b")
        self._process(db, a, "Shop A", None)
        self._process(db, b, "Shop B", None)
        # A's record pointing at B's YAML (left by the old stem-only writes).
        b_yaml = db.fetchone(
            "SELECT yaml_path FROM documents WHERE file_path = ?",
            (str(b.resolve()),),
        )["yaml_path"]
        db.execute(
            "UPDATE documents SET yaml_path = ? WHERE file_path = ?",
            (b_yaml, str(a.resolve())),
        )
        result = ProcessingPipeline(db).ingest_from_yaml(db, a)
        assert result.success, result.error
        assert self._vendor(db, a) == "Shop A"


def test_scan_finds_edit_of_moved_original(db: Any, tmp_path: Path) -> None:
    """The YAML records the old path; the document is found by its file hash."""
    from alibi.db import v2_store
    from alibi.db.models import Document
    from alibi.services.ingestion import scan_yaml_corrections

    old = tmp_path / "archive" / "receipt_0009.jpg"
    old.parent.mkdir()
    old.touch()
    yaml_path = write_yaml_cache(old, {"vendor": "Test"}, "receipt", file_hash="h9")
    assert yaml_path is not None
    new = tmp_path / "payments" / "receipt_0009.jpg"
    v2_store.store_document(
        db,
        Document(
            id="doc-9",
            file_path=str(new.resolve()),
            file_hash="h9",
            yaml_hash=hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
            yaml_path=str(yaml_path),
        ),
    )
    assert scan_yaml_corrections(db) == []
    yaml_path.write_text(yaml_path.read_text().replace("Test", "Test Ltd"))
    assert scan_yaml_corrections(db) == [new.resolve()]


def test_broken_recorded_yaml_counts_as_changed(db: Any, tmp_path: Path) -> None:
    from alibi.db import v2_store
    from alibi.db.models import Document
    from alibi.services.ingestion import check_yaml_changed

    source = tmp_path / "receipt_0010.jpg"
    source.touch()
    yaml_path = write_yaml_cache(source, {"vendor": "T"}, "receipt", file_hash="h10")
    assert yaml_path is not None
    v2_store.store_document(
        db,
        Document(
            id="doc-10",
            file_path=str(source.resolve()),
            file_hash="h10",
            yaml_hash=hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
            yaml_path=str(yaml_path),
        ),
    )
    yaml_path.write_text("vendor: [unclosed\n")
    assert check_yaml_changed(db, source) is True


def test_source_for_yaml_prefers_document_recording_it(db: Any, tmp_path: Path) -> None:
    """Two documents with one hash: the YAML maps to the one that records it."""
    from alibi.db import v2_store
    from alibi.db.models import Document
    from alibi.services.ingestion import source_for_yaml

    old = tmp_path / "archive" / "receipt_0011.jpg"
    old.parent.mkdir()
    old.touch()
    yaml_path = write_yaml_cache(old, {"vendor": "T"}, "receipt", file_hash="h11")
    assert yaml_path is not None
    for doc_id, folder, recorded in (
        ("doc-a", "copy_a", None),
        ("doc-b", "copy_b", yaml_path),
    ):
        v2_store.store_document(
            db,
            Document(
                id=doc_id,
                file_path=str(tmp_path / folder / "receipt_0011.jpg"),
                file_hash="h11",
                yaml_path=str(recorded) if recorded else None,
            ),
        )
    resolved = source_for_yaml(db, yaml_path)
    assert resolved is not None
    assert resolved[0] == tmp_path / "copy_b" / "receipt_0011.jpg"


class TestOnYamlDeleted:
    """The daemon removes only the document whose recorded YAML was deleted."""

    def _doc(self, db: Any, doc_id: str, source: Path, yaml_path: Path | None) -> None:
        from alibi.db import v2_store
        from alibi.db.models import Document

        v2_store.store_document(
            db,
            Document(
                id=doc_id,
                file_path=str(source.resolve()),
                file_hash=f"h-{doc_id}",
                yaml_path=str(yaml_path) if yaml_path else None,
            ),
        )

    def _ids(self, db: Any) -> set[str]:
        return {r["id"] for r in db.fetchall("SELECT id FROM documents")}

    def test_deletes_document_recording_the_yaml(self, db: Any, tmp_path: Path) -> None:
        from alibi.daemon.handlers import DocumentHandler

        source = tmp_path / "IMG_0201.jpeg"
        source.touch()
        yaml_path = write_yaml_cache(source, {"vendor": "T"}, "receipt")
        assert yaml_path is not None
        self._doc(db, "doc-own", source, yaml_path)
        yaml_path.unlink()
        assert DocumentHandler(db=db).on_yaml_deleted(yaml_path) is True
        assert self._ids(db) == set()

    def test_stale_copy_naming_the_source_keeps_document(
        self, db: Any, tmp_path: Path
    ) -> None:
        """A stale YAML copy records the document's path; the document's own
        YAML is elsewhere, so deleting the copy keeps the document."""
        from alibi.daemon.handlers import DocumentHandler

        source = tmp_path / "IMG_0202.jpeg"
        source.touch()
        own = write_yaml_cache(source, {"vendor": "T"}, "receipt")
        stale = write_yaml_cache(source, {"vendor": "T"}, "invoice")
        assert own is not None and stale is not None
        self._doc(db, "doc-kept", source, own)
        # Same file name, other folder, no recorded YAML.
        other = tmp_path / "other" / "IMG_0202.jpeg"
        other.parent.mkdir()
        other.touch()
        self._doc(db, "doc-other", other, None)
        stale.unlink()
        assert DocumentHandler(db=db).on_yaml_deleted(stale) is False
        assert self._ids(db) == {"doc-kept", "doc-other"}

    def test_recreated_yaml_is_not_a_deletion(self, db: Any, tmp_path: Path) -> None:
        from alibi.daemon.handlers import DocumentHandler

        source = tmp_path / "IMG_0203.jpeg"
        source.touch()
        yaml_path = write_yaml_cache(source, {"vendor": "T"}, "receipt")
        assert yaml_path is not None
        self._doc(db, "doc-saved", source, yaml_path)
        assert DocumentHandler(db=db).on_yaml_deleted(yaml_path) is False
        assert self._ids(db) == {"doc-saved"}


# Synthetic readings: one vendor, two different receipts.
_READING_A = """CORNER SHOP LTD
VAT 10999999X TEL 22000000
Bread 2.40
Milk 1.85
Eggs 3.20
TOTAL 7.45
CARD 7.45
07.09.2026 10:14
Receipt No 004211
"""
# The same receipt read again by another engine: decimal commas, a lost line.
_READING_A_AGAIN = """CORNER SHOP LTD
VAT 10999999X TEL 22000000
Bread 2,40
Milk 1,85
Eggs 3,20
TOTAL 7,45
07.09.2026 10:14
Receipt No 004211
"""
_READING_B = """CORNER SHOP LTD
VAT 10999999X TEL 22000000
Milk 1.85
Cheese 4.10
TOTAL 5.95
CARD 5.95
12.09.2026 18:02
Receipt No 004377
"""


def _receipt_data(reading: str = _READING_A) -> dict[str, Any]:
    return {
        "document_type": "receipt",
        "vendor": "Corner Shop",
        "date": "2026-09-07",
        "total": 7.45,
        "currency": "EUR",
        "raw_text": reading,
        "line_items": [{"name": "Bread", "quantity": 1, "total_price": 7.45}],
    }


def _read_as(text: str | None) -> Any:
    from alibi.processing.pipeline import ProcessingPipeline

    return patch.object(ProcessingPipeline, "_read_source_text", return_value=text)


def test_reingest_after_source_change_keeps_one_document(
    db: Any, tmp_path: Path
) -> None:
    """A source saved over after extraction: the re-ingest replaces the
    document at that path and the YAML records the new file hash, so a later
    edit is still detected."""
    from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash
    from alibi.services.ingestion import check_yaml_changed

    source = tmp_path / "inbox" / "IMG_0204.jpeg"
    source.parent.mkdir()
    source.write_bytes(b"\xff\xd8\xff\xe0first scan")
    pipeline = ProcessingPipeline(db=db)
    pipeline.config.optimize_images = False
    with patch.object(
        ProcessingPipeline, "_extract_document", return_value=_receipt_data()
    ):
        assert pipeline.process_file(source).success
    yaml_path = Path(db.fetchone("SELECT yaml_path FROM documents")["yaml_path"])
    yaml_path.write_text("# checked by hand\n" + yaml_path.read_text())

    source.write_bytes(b"\xff\xd8\xff\xe0second scan, same receipt")
    with _read_as(_READING_A_AGAIN):
        result = ProcessingPipeline(db).ingest_from_yaml(db, source)
    assert result.success, result.error

    rows = db.fetchall("SELECT file_hash, yaml_path FROM documents")
    new_hash = compute_file_hash(source)
    assert [(r["file_hash"], r["yaml_path"]) for r in rows] == [
        (new_hash, str(yaml_path))
    ]
    text = yaml_path.read_text()
    assert text.startswith("# checked by hand\n")
    assert yaml.safe_load(text)["_meta"]["file_hash"] == new_hash
    assert check_yaml_changed(db, source) is False
    yaml_path.write_text(text.replace("Corner Shop", "Corner Shop Ltd"))
    assert check_yaml_changed(db, source) is True


def _receipt_photo(path: Path, seed: int, quality: int = 90) -> None:
    """A synthetic receipt-like picture; another seed is another picture."""
    import random

    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    img = Image.new("RGB", (240, 480), "white")
    draw = ImageDraw.Draw(img)
    for y in range(20, 460, 24):
        draw.rectangle((20, y, 20 + rng.randint(40, 200), y + 10), fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=quality)


class _ReingestHelpers:
    def _ingest(self, db: Any, source: Path, reading: str = _READING_A) -> Path:
        from alibi.processing.pipeline import ProcessingPipeline

        pipeline = ProcessingPipeline(db=db)
        pipeline.config.optimize_images = False
        with patch.object(
            ProcessingPipeline, "_extract_document", return_value=_receipt_data(reading)
        ):
            assert pipeline.process_file(source).success
        return Path(
            db.fetchone(
                "SELECT yaml_path FROM documents WHERE file_path = ?",
                (str(source.resolve()),),
            )["yaml_path"]
        )

    def _rows(self, db: Any) -> list[tuple[str, str]]:
        return [
            (r["file_path"], r["file_hash"])
            for r in db.fetchall(
                "SELECT file_path, file_hash FROM documents ORDER BY file_path"
            )
        ]

    def _refused(
        self, db: Any, source: Path, yaml_path: Path, reading: str | None
    ) -> str:
        from alibi.processing.pipeline import ProcessingPipeline

        before, yaml_before = self._rows(db), yaml_path.read_bytes()
        with _read_as(reading):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert not result.success
        assert self._rows(db) == before
        assert yaml_path.read_bytes() == yaml_before
        return result.error or ""


class TestReingestAfterSourceChange(_ReingestHelpers):
    """Re-ingest from YAML only when the changed file is the same document."""

    def test_resaved_picture_is_reingested(self, db: Any, tmp_path: Path) -> None:
        from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash

        source = tmp_path / "inbox" / "IMG_0301.jpeg"
        _receipt_photo(source, seed=1, quality=90)
        self._ingest(db, source)
        _receipt_photo(source, seed=1, quality=60)  # same picture, new bytes
        with _read_as(_READING_A_AGAIN):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert result.success, result.error
        assert self._rows(db) == [(str(source.resolve()), compute_file_hash(source))]

    def test_look_alike_picture_of_another_receipt_is_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        """Same picture by image hash, another receipt by its text."""
        source = tmp_path / "inbox" / "IMG_0302.jpeg"
        _receipt_photo(source, seed=1)
        yaml_path = self._ingest(db, source)
        _receipt_photo(source, seed=1, quality=60)
        error = self._refused(db, source, yaml_path, _READING_B)
        assert "different picture" in error

    def test_unreadable_new_file_is_refused(self, db: Any, tmp_path: Path) -> None:
        source = tmp_path / "inbox" / "IMG_0305.jpeg"
        _receipt_photo(source, seed=1)
        yaml_path = self._ingest(db, source)
        _receipt_photo(source, seed=2)
        assert "could not be read" in self._refused(db, source, yaml_path, None)

    def test_yaml_without_a_stored_reading_is_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        source = tmp_path / "inbox" / "IMG_0306.jpeg"
        _receipt_photo(source, seed=1)
        yaml_path = self._ingest(db, source, reading="Corner Shop\nThank you\n")
        _receipt_photo(source, seed=1, quality=60)
        error = self._refused(db, source, yaml_path, _READING_A)
        assert "too little of the original's text" in error

    def test_bytes_of_another_document_are_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        a = tmp_path / "trip_a" / "IMG_0303.jpeg"
        b = tmp_path / "trip_b" / "IMG_0304.jpeg"
        _receipt_photo(a, seed=1)
        _receipt_photo(b, seed=3)
        self._ingest(db, a)
        self._ingest(db, b, reading=_READING_B)
        before = self._rows(db)
        a.write_bytes(b.read_bytes())
        with _read_as(_READING_B):
            result = ProcessingPipeline(db).ingest_from_yaml(db, a)
        assert not result.success
        assert "same content as document" in (result.error or "")
        assert self._rows(db) == before


class TestReingestGuardPdfAndPath(_ReingestHelpers):
    """The same-document check also covers PDFs, and a second live file with
    the bytes of another path's document is a duplicate, not a move."""

    def _pdf(self, path: Path, body: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4\n" + body)

    def _read_pdf_as(self, text: str) -> Any:
        return patch(
            "alibi.extraction.pdf.extract_text_from_pdf", return_value=(text, [])
        )

    def _ingest_pdf(self, db: Any, source: Path) -> Path:
        return self._ingest(db, source, reading=_READING_A)

    def test_changed_pdf_of_another_receipt_is_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "inbox" / "invoice.pdf"
        self._pdf(source, b"first")
        yaml_path = self._ingest_pdf(db, source)
        self._pdf(source, b"second")
        before, yaml_before = self._rows(db), yaml_path.read_bytes()
        with self._read_pdf_as(_READING_B):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert not result.success
        assert "different picture" in (result.error or "")
        assert self._rows(db) == before
        assert yaml_path.read_bytes() == yaml_before

    def test_resaved_pdf_with_the_same_text_is_reingested(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash

        source = tmp_path / "inbox" / "invoice.pdf"
        self._pdf(source, b"first")
        self._ingest_pdf(db, source)
        self._pdf(source, b"second, re-saved")
        with self._read_pdf_as(_READING_A_AGAIN):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert result.success, result.error
        assert self._rows(db) == [(str(source.resolve()), compute_file_hash(source))]

    def test_pdf_with_vision_page_markers_compares_by_facts(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "inbox" / "invoice.pdf"
        self._pdf(source, b"first")
        self._ingest(db, source, reading="--- PAGE 1 ---\n" + _READING_A)
        self._pdf(source, b"second")
        with self._read_pdf_as(_READING_A_AGAIN):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert result.success, result.error

    def test_pdf_without_a_text_layer_is_refused_as_unreadable(
        self, db: Any, tmp_path: Path
    ) -> None:
        source = tmp_path / "inbox" / "scan.pdf"
        self._pdf(source, b"first")
        yaml_path = self._ingest_pdf(db, source)
        self._pdf(source, b"second")
        with self._read_pdf_as("   \n"):
            error = self._refused_plain(db, source, yaml_path)
        assert "could not be read" in error

    def _refused_plain(self, db: Any, source: Path, yaml_path: Path) -> str:
        from alibi.processing.pipeline import ProcessingPipeline

        before, yaml_before = self._rows(db), yaml_path.read_bytes()
        result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert not result.success
        assert self._rows(db) == before
        assert yaml_path.read_bytes() == yaml_before
        return result.error or ""

    def test_second_live_file_with_the_bytes_of_another_document_is_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        a = tmp_path / "trip_a" / "IMG_0401.jpeg"
        _receipt_photo(a, seed=1)
        self._ingest(db, a)
        copy = tmp_path / "trip_b" / "IMG_0401_copy.jpeg"
        copy.parent.mkdir()
        copy.write_bytes(a.read_bytes())
        # The copy has no document and no YAML of its own: the YAML of the
        # original is the only one that describes these bytes.
        before = db.fetchall("SELECT id, file_path, yaml_path FROM documents")
        original = v2_store.get_document_by_path(db, str(a.resolve()))
        refusal = ProcessingPipeline(db)._source_change_refusal(
            None, original, original["file_hash"], copy, {}, {}
        )
        assert refusal and "duplicate, not a move" in refusal
        assert db.fetchall("SELECT id, file_path, yaml_path FROM documents") == before

    def test_moved_file_whose_old_path_is_gone_is_not_refused(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        a = tmp_path / "inbox" / "IMG_0402.jpeg"
        _receipt_photo(a, seed=1)
        self._ingest(db, a)
        moved = tmp_path / "archive" / "IMG_0402.jpeg"
        moved.parent.mkdir()
        a.rename(moved)
        doc = v2_store.get_document_by_path(db, str(a.resolve()))
        refusal = ProcessingPipeline(db)._source_change_refusal(
            None, doc, doc["file_hash"], moved, {}, {}
        )
        assert refusal is None


class TestReingestAfterMove(_ReingestHelpers):
    """Same bytes at a new path, old path gone: the document follows the file
    in place instead of being deleted and rebuilt."""

    def _moved(self, db: Any, tmp_path: Path) -> tuple[Path, Path, Path]:
        from alibi.annotations.store import add_annotation

        old = tmp_path / "inbox" / "IMG_0601.jpeg"
        _receipt_photo(old, seed=1)
        yaml_path = self._ingest(db, old)
        fact_id = db.fetchone("SELECT id FROM facts")["id"]
        add_annotation(db, "note", "fact", fact_id, "note", "kept across the move")
        new = tmp_path / "archive" / "IMG_0601.jpeg"
        new.parent.mkdir()
        old.rename(new)
        return old, new, yaml_path

    def test_move_updates_the_document_in_place(self, db: Any, tmp_path: Path) -> None:
        from alibi.services.ingestion import check_yaml_changed, reingest_from_yaml

        _old, new, yaml_path = self._moved(db, tmp_path)
        before = {
            t: [tuple(r) for r in db.fetchall(f"SELECT * FROM {t} ORDER BY id")]
            for t in ("facts", "fact_items", "annotations", "clouds", "atoms")
        }
        doc_before = dict(db.fetchone("SELECT * FROM documents"))

        result = reingest_from_yaml(db, new)

        assert result.success and result.relocated, result.error
        assert result.document_id == doc_before["id"]
        doc = dict(db.fetchone("SELECT * FROM documents"))
        assert doc["file_path"] == str(new)
        assert {
            k: v for k, v in doc.items() if k not in ("file_path", "yaml_hash")
        } == {
            k: v for k, v in doc_before.items() if k not in ("file_path", "yaml_hash")
        }
        for table, rows in before.items():
            assert [
                tuple(r) for r in db.fetchall(f"SELECT * FROM {table} ORDER BY id")
            ] == rows, table
        meta = yaml.safe_load(yaml_path.read_text())["_meta"]
        assert meta["source"] == str(new)
        assert meta["source_path"] == str(new.resolve())
        assert doc["yaml_hash"] == hashlib.sha256(yaml_path.read_bytes()).hexdigest()
        assert not check_yaml_changed(db, new)  # the move is not read as an edit

    def test_move_keeps_user_confirmed_items(self, db: Any, tmp_path: Path) -> None:
        from alibi.services.ingestion import reingest_from_yaml

        _old, new, _yaml = self._moved(db, tmp_path)
        item = db.fetchone("SELECT id FROM fact_items LIMIT 1")["id"]
        db.execute(
            "UPDATE fact_items SET category = 'Dairy', category_reviewed_by = 'user' "
            "WHERE id = ?",
            (item,),
        )
        db.get_connection().commit()
        assert reingest_from_yaml(db, new).relocated
        row = db.fetchone(
            "SELECT category, category_reviewed_by FROM fact_items WHERE id = ?",
            (item,),
        )
        assert (row["category"], row["category_reviewed_by"]) == ("Dairy", "user")

    def test_move_with_an_edited_yaml_applies_the_edit_at_the_new_path(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.services.ingestion import reingest_from_yaml

        _old, new, yaml_path = self._moved(db, tmp_path)
        yaml_path.write_text(
            yaml_path.read_text().replace("Corner Shop", "Corner Shop Ltd")
        )
        result = reingest_from_yaml(db, new)
        assert result.success and not result.relocated, result.error
        assert [
            r["file_path"] for r in db.fetchall("SELECT file_path FROM documents")
        ] == [str(new)]
        assert (
            db.fetchone("SELECT value FROM annotations WHERE target_type = 'fact'")[
                "value"
            ]
            == "kept across the move"
        )

    def test_a_failed_path_update_puts_the_yaml_back(
        self, db: Any, tmp_path: Path
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        _old, new, yaml_path = self._moved(db, tmp_path)
        yaml_before = yaml_path.read_bytes()
        doc_before = dict(db.fetchone("SELECT * FROM documents"))
        with patch.object(db, "execute", side_effect=RuntimeError("db down")):
            with pytest.raises(RuntimeError):
                ProcessingPipeline(db).ingest_from_yaml(db, new)
        assert yaml_path.read_bytes() == yaml_before
        assert dict(db.fetchone("SELECT * FROM documents")) == doc_before


class TestReingestIsAtomic:
    """A failed rebuild leaves the old document, its facts and annotations."""

    def _state(self, db: Any) -> dict[str, Any]:
        return {
            t: [tuple(r) for r in db.fetchall(f"SELECT * FROM {t} ORDER BY 1")]
            for t in ("documents", "facts", "fact_items", "annotations", "clouds")
        }

    def _annotated(self, db: Any, source: Path) -> Path:
        from alibi.annotations.store import add_annotation

        yaml_path = TestReingestAfterSourceChange()._ingest(db, source)
        fact_id = db.fetchone("SELECT id FROM facts")["id"]
        add_annotation(db, "note", "fact", fact_id, "note", "kept on failure")
        return yaml_path

    @pytest.mark.parametrize("source_changed", [False, True])
    def test_failed_rebuild_changes_nothing(
        self, db: Any, tmp_path: Path, source_changed: bool
    ) -> None:
        from alibi.processing.pipeline import ProcessingPipeline

        source = tmp_path / "inbox" / "IMG_0401.jpeg"
        _receipt_photo(source, seed=1)
        yaml_path = self._annotated(db, source)
        yaml_path.write_text(yaml_path.read_text().replace("Corner Shop", "Corner"))
        if source_changed:
            _receipt_photo(source, seed=1, quality=60)
        before, yaml_before = self._state(db), yaml_path.read_bytes()

        with (
            _read_as(_READING_A_AGAIN),
            patch.object(
                ProcessingPipeline,
                "_process_v2_bundle",
                side_effect=RuntimeError("crash mid-rebuild"),
            ),
        ):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)

        assert not result.success
        assert "old document was kept" in (result.error or "")
        assert self._state(db) == before
        assert yaml_path.read_bytes() == yaml_before  # file hash put back

        with _read_as(_READING_A_AGAIN):  # a retry works
            assert ProcessingPipeline(db).ingest_from_yaml(db, source).success
        assert db.fetchone("SELECT COUNT(*) AS n FROM documents")["n"] == 1
        assert db.fetchone("SELECT value FROM annotations WHERE target_type = 'fact'")[
            "value"
        ] == ("kept on failure")

    def test_retry_after_a_crash_between_yaml_and_db(
        self, db: Any, tmp_path: Path
    ) -> None:
        """Killed after the YAML got the new file hash, before the commit."""
        from alibi.extraction.yaml_cache import rewrite_yaml_file_hash
        from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash

        source = tmp_path / "inbox" / "IMG_0402.jpeg"
        _receipt_photo(source, seed=1)
        yaml_path = TestReingestAfterSourceChange()._ingest(db, source)
        old_hash = compute_file_hash(source)
        _receipt_photo(source, seed=1, quality=60)
        assert rewrite_yaml_file_hash(yaml_path, old_hash, compute_file_hash(source))

        with _read_as(_READING_A_AGAIN):
            result = ProcessingPipeline(db).ingest_from_yaml(db, source)
        assert result.success, result.error
        assert [
            r["file_hash"] for r in db.fetchall("SELECT file_hash FROM documents")
        ] == [compute_file_hash(source)]


def test_reingest_rebuilds_the_document_at_the_path_when_hashes_are_shared(
    db: Any, tmp_path: Path
) -> None:
    """Two documents with one file hash: the path's document is rebuilt and
    the other one is left alone."""
    from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash

    ingest = TestReingestAfterSourceChange()._ingest
    a = tmp_path / "trip_a" / "IMG_0501.jpeg"
    b = tmp_path / "trip_b" / "IMG_0502.jpeg"
    _receipt_photo(a, seed=1)
    _receipt_photo(b, seed=3)
    yaml_a = ingest(db, a)
    ingest(db, b, reading=_READING_B)
    b.write_bytes(a.read_bytes())  # pre-existing data: one hash, two documents
    db.execute(
        "UPDATE documents SET file_hash = ? WHERE file_path = ?",
        (compute_file_hash(a), str(b.resolve())),
    )
    db.get_connection().commit()
    doc_b = dict(
        db.fetchone("SELECT * FROM documents WHERE file_path = ?", (str(b.resolve()),))
    )
    facts_b = db.fetchall(
        "SELECT f.id FROM facts f JOIN clouds c ON c.id = f.cloud_id "
        "JOIN cloud_bundles cb ON cb.cloud_id = c.id "
        "JOIN bundles bu ON bu.id = cb.bundle_id WHERE bu.document_id = ?",
        (doc_b["id"],),
    )

    yaml_a.write_text(yaml_a.read_text().replace("Corner Shop", "Corner Shop Ltd"))
    for _ in range(2):  # whichever document the hash lookup returns first
        result = ProcessingPipeline(db).ingest_from_yaml(db, a)
        assert result.success, result.error

    rows = {
        r["file_path"]: dict(r)
        for r in db.fetchall("SELECT * FROM documents ORDER BY file_path")
    }
    assert set(rows) == {str(a.resolve()), str(b.resolve())}
    assert rows[str(b.resolve())] == doc_b
    assert rows[str(a.resolve())]["raw_extraction"].count("Corner Shop Ltd")
    assert (
        db.fetchall(
            "SELECT f.id FROM facts f JOIN clouds c ON c.id = f.cloud_id "
            "JOIN cloud_bundles cb ON cb.cloud_id = c.id "
            "JOIN bundles bu ON bu.id = cb.bundle_id WHERE bu.document_id = ?",
            (doc_b["id"],),
        )
        == facts_b
    )


def test_rewrite_yaml_file_hash_keeps_crlf(tmp_path: Path) -> None:
    from alibi.extraction.yaml_cache import rewrite_yaml_file_hash

    yaml_path = tmp_path / "r.alibi.yaml"
    yaml_path.write_bytes(b"# note\r\n_meta:\r\n  file_hash: aaa1\r\nvendor: T\r\n")
    assert rewrite_yaml_file_hash(yaml_path, "aaa1", "bbb2") is True
    assert yaml_path.read_bytes() == (
        b"# note\r\n_meta:\r\n  file_hash: bbb2\r\nvendor: T\r\n"
    )
    assert [p.name for p in tmp_path.iterdir()] == ["r.alibi.yaml"]


def _age_deletions(handler: Any, seconds: float) -> None:
    """Move every queued YAML deletion and the window `seconds` into the past."""
    handler.pending_yaml_deletes = {
        k: (path, at - seconds)
        for k, (path, at) in handler.pending_yaml_deletes.items()
    }
    handler._yaml_delete_times = type(handler._yaml_delete_times)(
        t - seconds for t in handler._yaml_delete_times
    )


def test_rewrite_yaml_file_hash_keeps_symlink(tmp_path: Path) -> None:
    from alibi.extraction.yaml_cache import rewrite_yaml_file_hash

    target = tmp_path / "real" / "r.alibi.yaml"
    target.parent.mkdir()
    target.write_text("_meta:\n  file_hash: aaa1\n")
    link = tmp_path / "r.alibi.yaml"
    link.symlink_to(target)
    assert rewrite_yaml_file_hash(link, "aaa1", "bbb2") is True
    assert link.is_symlink()
    assert "bbb2" in target.read_text()


def test_rewrite_yaml_meta_value_quotes_a_value_that_reads_as_a_number(
    tmp_path: Path,
) -> None:
    """An all-digit perceptual hash is quoted in place; the rest of the
    owner's file, long lines included, stays as written."""
    from alibi.extraction.yaml_cache import rewrite_yaml_meta_value

    long_note = "checked by hand: " + "the total and the items agree " * 6
    path = tmp_path / "IMG_0601.alibi.yaml"
    path.write_text(
        "_meta:\n  version: 5\n  perceptual_hash: e0c480929210d0e0\n"
        f"vendor: Corner Shop\nreview_note: '{long_note}'\n"
    )
    assert rewrite_yaml_meta_value(
        path, "perceptual_hash", "e0c480929210d0e0", "6860696969696969"
    )
    assert path.read_text() == (
        "_meta:\n  version: 5\n  perceptual_hash: '6860696969696969'\n"
        f"vendor: Corner Shop\nreview_note: '{long_note}'\n"
    )
