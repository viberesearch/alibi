"""Tests for alibi.services.ingestion."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from alibi.processing.pipeline import ProcessingResult
from alibi.processing.folder_router import FolderContext
from alibi.services import ingestion

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PIPELINE_TARGET = "alibi.services.ingestion.ProcessingPipeline"


def _make_result(path: Path, success: bool = True) -> ProcessingResult:
    return ProcessingResult(success=success, file_path=path)


# ---------------------------------------------------------------------------
# process_file
# ---------------------------------------------------------------------------


class TestProcessFile:
    def test_delegates_to_pipeline(self, tmp_path):
        doc = tmp_path / "receipt.jpg"
        doc.write_bytes(b"fake")
        expected = _make_result(doc)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = expected

            db = MagicMock()
            result = ingestion.process_file(db, doc)

        MockPipeline.assert_called_once_with(db)
        instance.process_file.assert_called_once_with(doc, folder_context=None)
        assert result is expected

    def test_converts_string_path(self, tmp_path):
        doc = tmp_path / "invoice.pdf"
        doc.write_bytes(b"fake")
        expected = _make_result(doc)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = expected

            db = MagicMock()
            result = ingestion.process_file(db, str(doc))

        call_args = instance.process_file.call_args
        assert isinstance(call_args.args[0], Path)
        assert result is expected

    def test_passes_folder_context(self, tmp_path):
        doc = tmp_path / "receipt.jpg"
        doc.write_bytes(b"fake")
        ctx = FolderContext()
        expected = _make_result(doc)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = expected

            ingestion.process_file(MagicMock(), doc, folder_context=ctx)

        instance.process_file.assert_called_once_with(doc, folder_context=ctx)


# ---------------------------------------------------------------------------
# process_batch
# ---------------------------------------------------------------------------


class TestProcessBatch:
    def test_converts_strings_to_paths(self, tmp_path):
        files = [tmp_path / f"doc{i}.jpg" for i in range(3)]
        for f in files:
            f.write_bytes(b"fake")

        expected = [_make_result(f) for f in files]

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_batch.return_value = expected

            db = MagicMock()
            result = ingestion.process_batch(db, [str(f) for f in files])

        call_args = instance.process_batch.call_args
        passed_paths = call_args.args[0]
        assert all(isinstance(p, Path) for p in passed_paths)
        assert result is expected

    def test_no_folder_context_passes_none(self, tmp_path):
        doc = tmp_path / "doc.jpg"
        doc.write_bytes(b"fake")

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_batch.return_value = [_make_result(doc)]

            ingestion.process_batch(MagicMock(), [doc])

        call_args = instance.process_batch.call_args
        assert call_args.kwargs.get("folder_contexts") is None

    def test_shared_folder_context_replicated(self, tmp_path):
        files = [tmp_path / f"doc{i}.jpg" for i in range(2)]
        for f in files:
            f.write_bytes(b"fake")

        ctx = FolderContext()

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_batch.return_value = [_make_result(f) for f in files]

            ingestion.process_batch(MagicMock(), files, folder_context=ctx)

        call_args = instance.process_batch.call_args
        contexts = call_args.kwargs.get("folder_contexts")
        assert contexts == [ctx, ctx]

    def test_empty_batch(self):
        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_batch.return_value = []

            result = ingestion.process_batch(MagicMock(), [])

        instance.process_batch.assert_called_once_with([], folder_contexts=None)
        assert result == []

    def test_emits_events_per_result(self, tmp_path):
        """Batch-ingested docs must be visible to event subscribers,
        exactly like process_file/process_document_group ingests."""
        files = [tmp_path / f"doc{i}.jpg" for i in range(2)]
        for f in files:
            f.write_bytes(b"fake")
        results = [_make_result(f) for f in files]

        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch.object(ingestion, "_finalize_ingestion"),
            patch.object(ingestion, "_emit_ingestion_events") as emit,
        ):
            MockPipeline.return_value.process_batch.return_value = results
            ingestion.process_batch(MagicMock(), files)

        assert emit.call_count == 2
        assert [c.args[0] for c in emit.call_args_list] == results


# ---------------------------------------------------------------------------
# process_document_group
# ---------------------------------------------------------------------------


class TestProcessDocumentGroup:
    def test_delegates_with_parent_as_folder_path(self, tmp_path):
        subdir = tmp_path / "scan"
        subdir.mkdir()
        pages = [subdir / f"page{i}.jpg" for i in range(2)]
        for p in pages:
            p.write_bytes(b"fake")

        expected = _make_result(subdir)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_document_group.return_value = expected

            db = MagicMock()
            result = ingestion.process_document_group(db, pages)

        instance.process_document_group.assert_called_once_with(
            subdir, pages, folder_context=None
        )
        assert result is expected

    def test_converts_string_paths(self, tmp_path):
        subdir = tmp_path / "scan"
        subdir.mkdir()
        pages = [subdir / f"page{i}.jpg" for i in range(2)]
        for p in pages:
            p.write_bytes(b"fake")

        expected = _make_result(subdir)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_document_group.return_value = expected

            ingestion.process_document_group(MagicMock(), [str(p) for p in pages])

        call_args = instance.process_document_group.call_args
        passed_files = call_args.args[1]
        assert all(isinstance(p, Path) for p in passed_files)

    def test_empty_list_still_delegates(self):
        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_document_group.return_value = ProcessingResult(
                success=False,
                file_path=Path("."),
                error="No supported files in folder",
            )

            result = ingestion.process_document_group(MagicMock(), [])

        instance.process_document_group.assert_called_once()
        assert result.success is False


# ---------------------------------------------------------------------------
# process_bytes
# ---------------------------------------------------------------------------


class TestProcessBytes:
    def test_persists_to_inbox_and_delegates(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        payload = b"fake image data"
        expected = ProcessingResult(success=True, file_path=Path("/tmp/x.jpg"))

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = expected

            db = MagicMock()
            result = ingestion.process_bytes(db, payload, "photo.jpg")

        assert result is expected
        call_args = instance.process_file.call_args
        called_path = call_args.args[0]
        assert called_path.suffix == ".jpg"
        assert called_path.exists(), "Persisted file should remain on disk"
        assert called_path.read_bytes() == payload
        # Cleanup
        called_path.unlink(missing_ok=True)

    def test_file_persists_after_processing(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        captured: list[Path] = []

        def fake_process_file(path, folder_context=None):
            captured.append(path)
            return ProcessingResult(success=True, file_path=path)

        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.side_effect = fake_process_file

            ingestion.process_bytes(MagicMock(), b"data", "doc.pdf")

        assert len(captured) == 1
        assert captured[0].exists(), "Persisted file should remain on disk"
        captured[0].unlink(missing_ok=True)

    def test_preserves_extension_from_filename(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        for ext in (".jpg", ".png", ".pdf"):
            with patch(PIPELINE_TARGET) as MockPipeline:
                instance = MockPipeline.return_value
                instance.process_file.return_value = ProcessingResult(
                    success=True, file_path=Path(f"/tmp/x{ext}")
                )

                ingestion.process_bytes(MagicMock(), b"x", f"document{ext}")

            call_args = instance.process_file.call_args
            path = call_args.args[0]
            assert path.suffix == ext
            path.unlink(missing_ok=True)

    def test_passes_folder_context_to_process_file(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        ctx = FolderContext(source="api")
        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = ProcessingResult(
                success=True, file_path=Path("/tmp/x.jpg")
            )

            ingestion.process_bytes(MagicMock(), b"data", "img.jpg", folder_context=ctx)

        call_args = instance.process_file.call_args
        assert call_args.kwargs.get("folder_context") is ctx
        call_args.args[0].unlink(missing_ok=True)

    def test_unknown_extension_uses_jpg_fallback(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = ProcessingResult(
                success=True, file_path=Path("/tmp/x.jpg")
            )

            ingestion.process_bytes(MagicMock(), b"data", "noextension")

        call_args = instance.process_file.call_args
        path = call_args.args[0]
        assert path.suffix == ".jpg"
        path.unlink(missing_ok=True)

    def test_source_prefix_in_filename(self, monkeypatch):
        monkeypatch.delenv("ALIBI_VAULT_PATH", raising=False)
        ctx = FolderContext(source="api")
        with patch(PIPELINE_TARGET) as MockPipeline:
            instance = MockPipeline.return_value
            instance.process_file.return_value = ProcessingResult(
                success=True, file_path=Path("/tmp/x.jpg")
            )

            ingestion.process_bytes(
                MagicMock(), b"data", "scan.jpg", folder_context=ctx
            )

        call_args = instance.process_file.call_args
        path = call_args.args[0]
        assert path.name.startswith("api_")
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# _finalize_ingestion
# ---------------------------------------------------------------------------


class TestFinalizeIngestion:
    """The post-fact finalizer that makes an upload analytics-ready in-process
    (the API server runs no event subscribers, so this cannot be deferred)."""

    def _good(self) -> ProcessingResult:
        return ProcessingResult(
            success=True, file_path=Path("/tmp/r.jpg"), document_id="doc-1"
        )

    @pytest.mark.parametrize(
        "result",
        [
            ProcessingResult(success=False, file_path=Path("/tmp/r.jpg")),
            ProcessingResult(
                success=True,
                file_path=Path("/tmp/r.jpg"),
                is_duplicate=True,
                document_id="doc-1",
            ),
            ProcessingResult(success=True, file_path=Path("/tmp/r.jpg")),  # no doc id
        ],
    )
    def test_skips_when_nothing_to_finalize(self, result):
        with patch("alibi.db.v2_store.get_facts_for_document") as gf:
            ingestion._finalize_ingestion(MagicMock(), result)
        gf.assert_not_called()

    def test_runs_all_steps_for_new_fact(self):
        db = MagicMock()
        with (
            patch(
                "alibi.db.v2_store.get_facts_for_document",
                return_value=[{"id": "fact-1"}],
            ),
            patch("alibi.services.reconcile.reconcile_fact") as reconcile,
            patch("alibi.services.fx.stamp_fact_rate") as stamp,
            patch(
                "alibi.enrichment.categorize.enrich_pending_categories"
            ) as categorize,
            patch(
                "alibi.services.dedup.deduplicate_facts",
                return_value=MagicMock(resolved=[], review=[]),
            ) as dedup,
            patch(
                "alibi.services.item_stars.refresh_item_stars_for_document"
            ) as refresh,
        ):
            ingestion._finalize_ingestion(db, self._good())

        reconcile.assert_called_once_with(db, "fact-1", apply=True)
        stamp.assert_called_once_with(db, "fact-1")
        categorize.assert_called_once_with(db, document_id="doc-1")
        dedup.assert_called_once_with(db, apply=False)
        refresh.assert_called_once_with(db, "doc-1")

    def test_one_step_failing_does_not_block_the_rest(self):
        db = MagicMock()
        with (
            patch(
                "alibi.db.v2_store.get_facts_for_document",
                return_value=[{"id": "fact-1"}],
            ),
            patch(
                "alibi.services.reconcile.reconcile_fact",
                side_effect=RuntimeError("boom"),
            ),
            patch("alibi.services.fx.stamp_fact_rate") as stamp,
            patch(
                "alibi.enrichment.categorize.enrich_pending_categories"
            ) as categorize,
            patch(
                "alibi.services.dedup.deduplicate_facts",
                return_value=MagicMock(resolved=[], review=[]),
            ),
            patch(
                "alibi.services.item_stars.refresh_item_stars_for_document"
            ) as refresh,
        ):
            # Must not raise despite the reconcile step blowing up.
            ingestion._finalize_ingestion(db, self._good())

        # Downstream steps still ran.
        stamp.assert_called_once()
        categorize.assert_called_once()
        refresh.assert_called_once()

    def test_reconcile_off_keeps_line_totals(self):
        with (
            patch(
                "alibi.db.v2_store.get_facts_for_document",
                return_value=[{"id": "fact-1"}],
            ),
            patch("alibi.services.reconcile.reconcile_fact") as reconcile,
            patch("alibi.services.fx.stamp_fact_rate") as stamp,
            patch("alibi.enrichment.categorize.enrich_pending_categories"),
            patch(
                "alibi.services.dedup.deduplicate_facts",
                return_value=MagicMock(resolved=[], review=[]),
            ),
            patch("alibi.services.item_stars.refresh_item_stars_for_document"),
        ):
            ingestion._finalize_ingestion(MagicMock(), self._good(), reconcile=False)

        reconcile.assert_not_called()
        stamp.assert_called_once()


class TestReingestFromYaml:
    """A YAML re-ingest makes a new fact, which must get its EUR rate,
    categories and analytics rows like an upload (2026-12-10: 38 re-ingested
    facts were left without an EUR rate)."""

    def test_finalizes_without_reconcile(self, tmp_path):
        result = ProcessingResult(
            success=True, file_path=tmp_path / "r.jpg", document_id="doc-1"
        )
        with (
            patch(PIPELINE_TARGET) as pipeline,
            patch.object(ingestion, "_finalize_ingestion") as finalize,
        ):
            pipeline.return_value.ingest_from_yaml.return_value = result
            db = MagicMock()
            ingestion.reingest_from_yaml(db, tmp_path / "r.jpg")

        finalize.assert_called_once_with(db, result, reconcile=False)


# ---------------------------------------------------------------------------
# refresh_trip_context (trip pass after uploads)
# ---------------------------------------------------------------------------

TRIP_TARGET = "alibi.services.maintenance.reapply_trip_context"


def _stored(path: Path) -> ProcessingResult:
    return ProcessingResult(success=True, file_path=path, document_id="doc-1")


class TestRefreshTripContext:
    def test_single_upload_runs_one_pass(self, tmp_path):
        doc = tmp_path / "receipt.jpg"
        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch(TRIP_TARGET) as trip,
        ):
            MockPipeline.return_value.process_file.return_value = _stored(doc)
            db = MagicMock()
            ingestion.process_file(db, doc)
        trip.assert_called_once_with(db)

    def test_caller_can_defer_the_pass(self, tmp_path):
        doc = tmp_path / "receipt.jpg"
        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch(TRIP_TARGET) as trip,
        ):
            MockPipeline.return_value.process_file.return_value = _stored(doc)
            ingestion.process_file(MagicMock(), doc, trip_context=False)
        trip.assert_not_called()

    def test_group_upload_runs_one_pass(self, tmp_path):
        pages = [tmp_path / "p1.jpg", tmp_path / "p2.jpg"]
        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch(TRIP_TARGET) as trip,
        ):
            MockPipeline.return_value.process_document_group.return_value = _stored(
                pages[0]
            )
            ingestion.process_document_group(MagicMock(), pages)
        trip.assert_called_once()

    def test_batch_runs_one_pass(self, tmp_path):
        paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch(TRIP_TARGET) as trip,
        ):
            MockPipeline.return_value.process_batch.return_value = [
                _stored(p) for p in paths
            ]
            ingestion.process_batch(MagicMock(), paths)
        trip.assert_called_once()

    @pytest.mark.parametrize(
        "result",
        [
            ProcessingResult(success=False, file_path=Path("x.jpg")),
            ProcessingResult(
                success=True,
                file_path=Path("x.jpg"),
                document_id="d",
                is_duplicate=True,
            ),
            ProcessingResult(success=True, file_path=Path("x.jpg")),
        ],
        ids=["failed", "duplicate", "no-document"],
    )
    def test_no_pass_without_a_new_document(self, result):
        with patch(TRIP_TARGET) as trip:
            ingestion.refresh_trip_context(MagicMock(), [result])
        trip.assert_not_called()

    def test_pass_failure_does_not_fail_the_upload(self, tmp_path):
        doc = tmp_path / "receipt.jpg"
        stored = _stored(doc)
        with (
            patch(PIPELINE_TARGET) as MockPipeline,
            patch(TRIP_TARGET, side_effect=RuntimeError("locked")),
        ):
            MockPipeline.return_value.process_file.return_value = stored
            assert ingestion.process_file(MagicMock(), doc) is stored
