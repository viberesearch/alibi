"""CLI integration tests using click.testing.CliRunner."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from alibi.cli import cli
from alibi.db.connection import DatabaseManager


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestDbInfo:
    """Tests for `lt db info`."""

    def test_lt_db_info(self, runner: CliRunner, db_manager: DatabaseManager) -> None:
        """lt db info returns schema version and row counts."""
        with patch("alibi.commands.maintenance.get_db", return_value=db_manager):
            result = runner.invoke(cli, ["db", "info"])

        assert result.exit_code == 0
        assert "Schema version" in result.output
        assert "documents" in result.output
        assert "facts" in result.output

    def test_lt_db_info_uninitialized(self, runner: CliRunner) -> None:
        """lt db info warns when DB is not initialized."""
        mock_db = MagicMock(spec=DatabaseManager)
        mock_db.is_initialized.return_value = False

        with patch("alibi.commands.maintenance.get_db", return_value=mock_db):
            result = runner.invoke(cli, ["db", "info"])

        assert result.exit_code == 0
        assert "not initialized" in result.output.lower()


class TestTransactionsList:
    """Tests for `lt transactions`."""

    def test_lt_transactions_list(
        self, runner: CliRunner, db_manager: DatabaseManager
    ) -> None:
        """lt transactions lists v1 transactions (empty = no error)."""
        with patch("alibi.commands.misc.get_db", return_value=db_manager):
            result = runner.invoke(cli, ["transactions"])

        assert result.exit_code == 0


class TestFactsList:
    """Tests for `lt facts list`."""

    def test_lt_facts_list(
        self, runner: CliRunner, db_manager: DatabaseManager
    ) -> None:
        """lt facts list returns v2 facts (empty = no error)."""
        with patch("alibi.commands.facts.get_db", return_value=db_manager):
            result = runner.invoke(cli, ["facts", "list"])

        assert result.exit_code == 0
        # Either shows facts or "No facts found"
        assert "facts" in result.output.lower() or "No facts" in result.output


class TestProcessDryRun:
    """Tests for `lt process -n` (dry run)."""

    def test_lt_process_dry_run(
        self, runner: CliRunner, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """lt process -n runs without modifying DB."""
        # Create a dummy inbox directory
        inbox = tmp_path / "inbox"
        inbox.mkdir()

        with (
            patch("alibi.commands.process.get_db", return_value=db_manager),
            patch("alibi.commands.process.get_config") as mock_config,
        ):
            mock_config.return_value.inbox_path = str(inbox)
            result = runner.invoke(cli, ["process", "-n"])

        # Should complete without error
        assert result.exit_code == 0


class TestProcessErrorSummary:
    """`lt process -p <file>` counts a failed extraction as an error, exits 1."""

    def test_failed_extraction_counted_and_explained(
        self, runner: CliRunner, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        from PIL import Image

        from alibi.extraction.vision import VisionExtractionError

        img = tmp_path / "bad.jpg"
        Image.new("RGB", (40, 40), "white").save(img, "JPEG")

        with (
            patch("alibi.commands.process.get_db", return_value=db_manager),
            patch("alibi.commands.process.get_config") as mock_config,
            patch(
                "alibi.processing.pipeline.extract_from_image",
                side_effect=VisionExtractionError("No JSON found in response: "),
            ),
        ):
            mock_config.return_value.get_inbox_path.return_value = None
            result = runner.invoke(cli, ["process", "-p", str(img)])

        assert result.exit_code == 1
        assert "Errors: 1" in result.output
        assert "Processed: 0" in result.output
        assert "No JSON found in response" in result.output


class TestMaintainTripContext:
    """Tests for `lt maintain trip-context` and the `lt process` hook."""

    def test_lt_maintain_trip_context(
        self, runner: CliRunner, db_manager: DatabaseManager
    ) -> None:
        """The command reports the documents it would update."""
        from alibi.processing.trip_context import TripChange, TripContextReport

        report = TripContextReport(
            examined=3,
            changes=[TripChange("d1", "a.jpg", None, "KZ", None, "KZT")],
        )
        with (
            patch("alibi.commands.maintenance.get_db", return_value=db_manager),
            patch(
                "alibi.services.maintenance.reapply_trip_context",
                return_value=report,
            ) as mock_pass,
        ):
            result = runner.invoke(cli, ["maintain", "trip-context", "-n"])

        assert result.exit_code == 0
        mock_pass.assert_called_once_with(db_manager, dry_run=True)
        assert "a.jpg" in result.output
        assert "Would update 1 of 3" in result.output

    def test_lt_maintain_trip_context_counts_only_real_changes(
        self, runner: CliRunner, db_manager: DatabaseManager
    ) -> None:
        """Basis-only confirmations are not listed as updates; skips are."""
        from alibi.processing.trip_context import (
            TripChange,
            TripContextReport,
            TripSkip,
        )

        report = TripContextReport(
            examined=3,
            changes=[
                TripChange("d1", "a.jpg", None, "KZ", "EUR", "KZT"),
                TripChange("d2", "b.jpg", "RU", "RU", "RUB", "RUB"),
            ],
            skipped=[TripSkip("d3", "c.jpg", "no .alibi.yaml file")],
        )
        with (
            patch("alibi.commands.maintenance.get_db", return_value=db_manager),
            patch(
                "alibi.services.maintenance.reapply_trip_context",
                return_value=report,
            ),
        ):
            result = runner.invoke(cli, ["maintain", "trip-context"])

        assert result.exit_code == 0
        assert "Updated 1 of 3" in result.output
        assert "b.jpg" not in result.output
        assert "1 confirmed" in result.output
        assert "c.jpg" in result.output and "no .alibi.yaml file" in result.output

    def test_lt_process_runs_trip_pass_once_after_a_batch(
        self, runner: CliRunner, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """A folder of several documents triggers one trip-context pass."""
        from alibi.processing.pipeline import ProcessingResult
        from alibi.processing.trip_context import TripContextReport

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        for name in ("a.jpg", "b.jpg"):
            (inbox / name).write_bytes(b"x")

        def fake_process(_db: object, path: Path, **_kw: object) -> ProcessingResult:
            return ProcessingResult(success=True, file_path=path)

        with (
            patch("alibi.commands.process.get_db", return_value=db_manager),
            patch("alibi.commands.process.get_config") as mock_config,
            patch("alibi.services.ingestion.process_file", side_effect=fake_process),
            patch(
                "alibi.services.maintenance.reapply_trip_context",
                return_value=TripContextReport(),
            ) as mock_pass,
        ):
            mock_config.return_value.get_inbox_path.return_value = inbox
            result = runner.invoke(cli, ["process"])

        assert result.exit_code == 0, result.output
        mock_pass.assert_called_once_with(db_manager)
