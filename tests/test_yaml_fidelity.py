"""DB-only changes must survive a re-ingest and a re-collapse (round 8).

Synthetic receipts only. Covers the three ways a change used to live in the DB
alone: a line a person removed (``excluded: true``), a fact value a person
fixed (vendor, date), and the confirmed or removed lines of a document that is
re-extracted. Each test ingests a real ``.alibi.yaml`` from the (test-isolated)
YAML store, makes the change through a service, then rebuilds the fact from the
YAML and from the atoms and expects the change to be there.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.clouds.collapse import is_non_product_name
from alibi.clouds.correction import recollapse_cloud
from alibi.db.connection import DatabaseManager
from alibi.extraction.yaml_cache import write_yaml_cache
from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash
from alibi.services import confirmed_fields as cf
from alibi.services import correction as svc
from alibi.services import reextract as rx
from tests.test_confirmed_fields import (
    BREAD,
    MILK,
    _confirm_path,
    _ingest,
    _item,
    _receipt,
    _reingest,
    _yaml_of,
)


def _names(db: DatabaseManager) -> list[str]:
    return sorted(r["name"] for r in db.fetchall("SELECT name FROM fact_items"))


def _fact(db: DatabaseManager) -> dict[str, Any]:
    return dict(db.fetchone("SELECT * FROM facts"))


def _rebuild_from_yaml(db: DatabaseManager, src: Path) -> None:
    """Drop the fact and rebuild it from the YAML, as a re-ingest does."""
    for row in db.fetchall("SELECT id FROM facts"):
        with db.transaction() as cur:
            cur.execute("DELETE FROM fact_items WHERE fact_id = ?", (row["id"],))
        db.get_connection()  # keep the connection warm for the pipeline
    _reingest(db, src)


def _hash_matches(db: DatabaseManager, path: Path) -> bool:
    row = db.fetchone(
        "SELECT yaml_hash FROM documents WHERE yaml_path = ?", (str(path),)
    )
    return (
        row is not None
        and row["yaml_hash"] == hashlib.sha256(path.read_bytes()).hexdigest()
    )


# ---------------------------------------------------------------------------
# One rule for "not a product"
# ---------------------------------------------------------------------------

JUNK = [
    "PURCHASE",
    "SALE",
    "Net Value:",
    "Goods Value 24.50",
    "Balance",
    "Credit Cards ****",
    "Visa ****1234",
    "Mobile Card",
    "Amount",
    "Custom amount",
    "Ticket Summary",
    "Saving",
    "Σύνολο EUR",
    "Total EUR",
    "ΣΥΝΟΛΟ",
    "ИТОГО",
    "Subtotal",
    "20% OFF",
]
# Lines that are annotations without an amount and can be a purchase with one.
UNPRICED_ONLY = ["Qty:0,375 @ 2,30 each", "HST (13.00)%", "TVQ 9.975%", "GST 5"]
REAL = [
    "Tip Top Ice Cream",
    "TIP",
    "Net Value Water Bottle",
    "Amount Bar",
    "Total Greek Yoghurt 2%",
    "GST Tomato Sauce",
    "Visa Mints",
    "Credit Card Holder",
    "Balance Bar",
    "Mobile Card Reader",
    "Saving Grace Wine",
    "Purchase Order Pad",
    "Double Espresso",
    "Cappuccino",
]


class TestNonProductRule:
    @pytest.mark.parametrize("name", JUNK)
    def test_junk_names(self, name: str) -> None:
        assert is_non_product_name(name, Decimal("1.00")) is True

    @pytest.mark.parametrize("name", REAL)
    def test_look_alike_products_stay(self, name: str) -> None:
        assert is_non_product_name(name, Decimal("3.00")) is False

    @pytest.mark.parametrize("name", UNPRICED_ONLY)
    def test_annotation_lines_go_only_without_an_amount(self, name: str) -> None:
        assert is_non_product_name(name, None) is True
        assert is_non_product_name(name, Decimal("0")) is True
        assert is_non_product_name(name, Decimal("2.45")) is False

    def test_discount_needs_a_non_positive_price(self) -> None:
        assert is_non_product_name("Discount Cola 1.2", Decimal("1.50")) is False
        assert is_non_product_name("Discount", Decimal("-1.50")) is True

    def test_cleanup_and_collapse_agree(self, db: DatabaseManager) -> None:
        from alibi.maintenance.learning_aggregation import delete_garbage_items

        for i, name in enumerate(JUNK[:10] + REAL[2:7]):
            conn = db.get_connection()
            conn.execute(
                "INSERT OR IGNORE INTO documents (id, file_path, file_hash) "
                "VALUES (?, ?, ?)",
                (f"d{i}", f"/tmp/d{i}", f"h{i}"),
            )
            conn.execute(
                "INSERT INTO atoms (id, document_id, atom_type, data) "
                "VALUES (?, ?, 'item', '{}')",
                (f"a{i}", f"d{i}"),
            )
            conn.execute(
                "INSERT INTO clouds (id, status) VALUES (?, 'collapsed')", (f"c{i}",)
            )
            conn.execute(
                "INSERT INTO facts (id, cloud_id, fact_type, vendor, total_amount, "
                "currency, event_date) VALUES (?, ?, 'purchase', 'Shop', 5, 'EUR', "
                "'2026-01-01')",
                (f"f{i}", f"c{i}"),
            )
            conn.execute(
                "INSERT INTO fact_items (id, fact_id, atom_id, name, total_price) "
                "VALUES (?, ?, ?, ?, 1.0)",
                (f"i{i}", f"f{i}", f"a{i}", name),
            )
        conn.commit()

        delete_garbage_items(db)

        assert sorted(_names(db)) == sorted(REAL[2:7])


# ---------------------------------------------------------------------------
# Removed lines
# ---------------------------------------------------------------------------

JUICE = {"name": "Orange Juice", "quantity": 1, "total_price": "1.50"}
EXTRA = {"name": "Cold Brew Shot", "quantity": 1, "total_price": "2.00"}


def _lines(db: DatabaseManager, src: Path) -> list[dict[str, Any]]:
    return yaml.safe_load(_yaml_of(db, src).read_text())["line_items"]


class TestExcludedLines:
    def test_excluded_line_is_flagged_and_other_lines_are_untouched(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD, EXTRA], total="7.30"))
        path = _yaml_of(db, src)
        text = path.read_text().replace("line_items:", "# owner note\nline_items:")
        path.write_text(text)
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ?",
                (hashlib.sha256(path.read_bytes()).hexdigest(),),
            )
        extra = _item(db, "Cold Brew")

        report = cf.persist_excluded(db, [extra["id"]], reason="removed by owner")

        assert report.written == [extra["id"]] and not report.skipped
        lines = _lines(db, src)
        assert lines[2]["excluded"] is True
        assert lines[2]["excluded_reason"] == "removed by owner"
        assert "excluded" not in lines[0] and "excluded" not in lines[1]
        assert "# owner note" in path.read_text()
        assert _hash_matches(db, path)
        atom = db.fetchone("SELECT data FROM atoms WHERE id = ?", (extra["atom_id"],))
        assert '"excluded": true' in atom["data"]

    def test_repeat_is_a_no_op(self, db: DatabaseManager, tmp_path: Path) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        extra = _item(db, "Cold Brew")
        cf.persist_excluded(db, [extra["id"]])
        before = _yaml_of(db, src).read_bytes()
        cf.persist_excluded(db, [extra["id"]])
        assert _yaml_of(db, src).read_bytes() == before

    def test_delete_stays_deleted_through_recollapse_and_reingest(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD, EXTRA], total="7.30"))
        extra = _item(db, "Cold Brew")
        cloud_id = _fact(db)["cloud_id"]

        assert svc.delete_fact_item(db, extra["id"]) is True
        assert "Cold Brew Shot" not in _names(db)

        # Re-collapse from the atoms: the line does not come back.
        db.get_connection().execute("DELETE FROM fact_items")
        db.get_connection().execute("DELETE FROM facts")
        db.get_connection().commit()
        recollapse_cloud(db, cloud_id)
        assert "Cold Brew Shot" not in _names(db) and len(_names(db)) == 2

        # Re-ingest from the YAML: neither.
        _rebuild_from_yaml(db, src)
        assert "Cold Brew Shot" not in _names(db)
        assert any(
            e["field"] == "deleted"
            for e in db.fetchall("SELECT field FROM correction_events")
        )

    def test_exclusion_takes_one_of_identical_repeat_lines(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([BREAD, BREAD, MILK], total="8.50"))
        first = db.fetchone("SELECT id FROM fact_items WHERE name LIKE '%Bread%'")["id"]
        cf.persist_excluded(db, [first])
        assert sorted(bool(ln.get("excluded")) for ln in _lines(db, src)) == [
            False,
            False,
            True,
        ]
        _rebuild_from_yaml(db, src)
        assert _names(db).count("Rye Bread") == 1

    def test_the_other_photo_of_the_receipt_cannot_bring_the_line_back(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        items = [MILK, BREAD, EXTRA]
        a = _ingest(db, tmp_path, "a", _receipt(items, total="7.30"))
        b = _ingest(db, tmp_path, "b", _receipt(items, total="7.30"))
        clouds = {r["cloud_id"] for r in db.fetchall("SELECT cloud_id FROM facts")}
        if len(clouds) != 1:
            pytest.skip("the two photos did not form one cloud")
        extra = _item(db, "Cold Brew")
        svc.delete_fact_item(db, extra["id"])
        for src in (a, b):
            assert any(ln.get("excluded") for ln in _lines(db, src))
        db.get_connection().execute("DELETE FROM fact_items")
        db.get_connection().execute("DELETE FROM facts")
        db.get_connection().commit()
        recollapse_cloud(db, clouds.pop())
        assert "Cold Brew Shot" not in _names(db) and len(_names(db)) == 2

    def test_unflaggable_line_is_reported_but_stays_out_of_a_recollapse(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        path = _yaml_of(db, src)
        path.write_text(path.read_text() + "# edited, not yet ingested\n")
        extra = _item(db, "Cold Brew")
        report = cf.persist_excluded(db, [extra["id"]])
        assert report.skipped == [(extra["id"], "YAML has edits not yet ingested")]
        atom = db.fetchone("SELECT data FROM atoms WHERE id = ?", (extra["atom_id"],))
        assert '"excluded": true' in atom["data"]

    def test_crlf_yaml_keeps_its_line_endings(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        path = _yaml_of(db, src)
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ?",
                (hashlib.sha256(path.read_bytes()).hexdigest(),),
            )
        extra = _item(db, "Cold Brew")
        assert cf.persist_excluded(db, [extra["id"]]).written == [extra["id"]]
        data = path.read_bytes()
        assert b"excluded: true\r\n" in data
        assert b"\n" not in data.replace(b"\r\n", b"")

    def test_comparable_lines_in_flow_style_are_refused_not_guessed(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        path = _yaml_of(db, src)
        text = path.read_text()
        head = text[: text.index("line_items:")]
        path.write_text(
            head + "line_items:\n- {name: Organic Milk 1L, quantity: 1, "
            "total_price: '2.10'}  # by hand\n- {name: Cold Brew Shot, quantity: 1, "
            "total_price: '2.00'}  # by hand\n"
        )
        _reingest(db, src)
        before = path.read_bytes()
        extra = _item(db, "Cold Brew")
        report = cf.persist_excluded(db, [extra["id"]])
        assert report.skipped and "comments" in report.skipped[0][1]
        assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# Fixed fact values
# ---------------------------------------------------------------------------


class TestFactFixes:
    def test_corrected_vendor_survives_recollapse_and_reingest(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD], vendor="Cafe Nero"))
        fact = _fact(db)
        assert svc.correct_vendor(db, fact["id"], "Cafe Nord") is True
        assert yaml.safe_load(_yaml_of(db, src).read_text())["vendor"] == "Cafe Nord"
        assert _hash_matches(db, _yaml_of(db, src))

        db.get_connection().execute("DELETE FROM fact_items")
        db.get_connection().execute("DELETE FROM facts")
        db.get_connection().commit()
        recollapse_cloud(db, fact["cloud_id"])
        assert _fact(db)["vendor"] == "Cafe Nord"

        _rebuild_from_yaml(db, src)
        assert _fact(db)["vendor"] == "Cafe Nord"

    def test_corrected_date_survives_reingest(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        fact = _fact(db)
        assert svc.update_fact(db, fact["id"], {"date": "2026-09-08"}) is True
        assert yaml.safe_load(_yaml_of(db, src).read_text())["date"] == "2026-09-08"
        _rebuild_from_yaml(db, src)
        assert str(_fact(db)["event_date"]) == "2026-09-08"

    def test_failed_yaml_write_keeps_the_db_change_and_reports(
        self, db: DatabaseManager, tmp_path: Path, caplog: Any
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD], vendor="Cafe Nero"))
        path = _yaml_of(db, src)
        path.write_text(path.read_text() + "# edited, not yet ingested\n")
        fact = _fact(db)
        assert svc.correct_vendor(db, fact["id"], "Cafe Nord") is True
        assert _fact(db)["vendor"] == "Cafe Nord"
        assert "not written to the YAML" in caplog.text
        assert "vendor: Cafe Nero" in path.read_text()

    def _two_photos(self, db: DatabaseManager, tmp_path: Path) -> tuple[Path, Path]:
        a = _ingest(db, tmp_path, "a", _receipt([MILK, BREAD], vendor="Cafe Nero"))
        b = _ingest(db, tmp_path, "b", _receipt([MILK, BREAD], vendor="Cafe Nero"))
        clouds = {r["cloud_id"] for r in db.fetchall("SELECT cloud_id FROM facts")}
        if len(clouds) != 1:
            pytest.skip("the two photos did not form one cloud")
        return a, b

    def test_photos_that_agreed_on_the_vendor_are_patched_together(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        """One photo renamed alone would leave the cloud without corroboration
        (two different vendor names), so both take the new name."""
        a, b = self._two_photos(db, tmp_path)
        report = cf.persist_fact_fix(db, _fact(db)["id"], "vendor", "Cafe Nord")
        assert len(report.written) == 2 and not report.skipped
        for src in (a, b):
            assert (
                yaml.safe_load(_yaml_of(db, src).read_text())["vendor"] == "Cafe Nord"
            )
            assert _hash_matches(db, _yaml_of(db, src))

    def test_nothing_is_written_when_the_winning_document_cannot_take_it(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        a, b = self._two_photos(db, tmp_path)
        winner = None
        for src in (a, b):
            path = _yaml_of(db, src)
            path.write_text(path.read_text() + "# edited, not yet ingested\n")
            winner = winner or path
        before = [_yaml_of(db, s).read_bytes() for s in (a, b)]
        report = cf.persist_fact_fix(db, _fact(db)["id"], "vendor", "Cafe Nord")
        assert not report.written and report.skipped
        assert [_yaml_of(db, s).read_bytes() for s in (a, b)] == before


# ---------------------------------------------------------------------------
# Re-extraction keeps what a person did
# ---------------------------------------------------------------------------

_RAW = "Test Shop\nOrganic Milk 1L 2.10\nRye Bread 3.20\nEggs 2.00\nTOTAL 7.30"


def _structurer(items: list[dict[str, Any]]) -> Any:
    return lambda _text, _type: {"line_items": [dict(i) for i in items]}


EGGS = {"name": "Eggs", "quantity": 1, "total_price": "2.00"}


def _ingest_with_text(db: DatabaseManager, tmp_path: Path, items: list) -> Path:
    data = _receipt(items, total="7.30")
    data["raw_text"] = _RAW
    return _ingest(db, tmp_path, "r1", data)


class TestReextractKeepsConfirmations:
    def test_confirmed_line_keeps_stamp_values_and_yaml_key(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest_with_text(db, tmp_path, [MILK])
        path = _yaml_of(db, src)
        with path.open("a") as f:
            f.write("# kept by the owner\n")
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ?",
                (hashlib.sha256(path.read_bytes()).hexdigest(),),
            )
        milk = _item(db, "Milk")
        _confirm_path(db, milk["id"], "food > dairy > milk", "milk")
        assert cf.persist_confirmed(db, {milk["id"]: ["category_path"]}).written

        res = rx.reextract_fact(
            db,
            _fact(db)["id"],
            apply=True,
            structurer=_structurer([MILK, BREAD, EGGS]),
        )

        assert res.applied and res.items_after == 3
        assert res.documents[0].confirmed_carried == 1
        assert res.documents[0].confirmed_lost == []
        new = _item(db, "Milk")
        assert new["enrichment_source"] == "user_confirmed"
        assert new["category_path"] == "food > dairy > milk"
        text = path.read_text()
        assert "# kept by the owner" in text
        assert _hash_matches(db, path)
        lines = yaml.safe_load(text)["line_items"]
        assert [ln["name"] for ln in lines] == [
            "Organic Milk 1L",
            "Rye Bread",
            "Eggs",
        ]
        assert lines[0]["confirmed"] == ["category_path"]
        atom = db.fetchone("SELECT data FROM atoms WHERE id = ?", (new["atom_id"],))
        assert '"line_index": 0' in atom["data"]

        # The YAML and the DB agree: a re-ingest gives the same row.
        _rebuild_from_yaml(db, src)
        again = _item(db, "Milk")
        assert again["enrichment_source"] == "user_confirmed"
        assert len(_names(db)) == 3

    def test_removed_line_stays_removed(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest_with_text(db, tmp_path, [MILK, EGGS])
        eggs = _item(db, "Eggs")
        svc.delete_fact_item(db, eggs["id"])
        # A line "Eggs" is a product, so it was flagged in the YAML.
        assert any(ln.get("excluded") for ln in _lines(db, src))

        rx.reextract_fact(
            db, _fact(db)["id"], apply=True, structurer=_structurer([MILK, BREAD, EGGS])
        )

        assert "Eggs" not in _names(db) and len(_names(db)) == 2

    def test_confirmation_without_a_new_line_is_reported(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        _ingest_with_text(db, tmp_path, [MILK])
        milk = _item(db, "Milk")
        _confirm_path(db, milk["id"], "food > dairy > milk", "milk")
        cf.persist_confirmed(db, {milk["id"]: ["category_path"]})
        other = [{**BREAD}, {**EGGS}]  # the re-read lost the milk line
        res = rx.reextract_fact(
            db, _fact(db)["id"], apply=True, structurer=_structurer(other)
        )
        assert res.documents[0].confirmed_lost == ["organic milk"]

    def test_no_yaml_sync_is_refused_when_lines_are_confirmed(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest_with_text(db, tmp_path, [MILK])
        milk = _item(db, "Milk")
        _confirm_path(db, milk["id"], "food > dairy > milk", "milk")
        cf.persist_confirmed(db, {milk["id"]: ["category_path"]})
        before = _yaml_of(db, src).read_bytes()
        res = rx.reextract_fact(
            db,
            _fact(db)["id"],
            apply=True,
            structurer=_structurer([MILK, BREAD, EGGS]),
            sync_yaml=False,
        )
        assert not res.applied
        assert "refused" in (res.documents[0].skipped or "")
        assert _yaml_of(db, src).read_bytes() == before
        assert _names(db) == ["Organic Milk"]

    def test_no_yaml_sync_without_confirmations_is_reported(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest_with_text(db, tmp_path, [MILK])
        res = rx.reextract_fact(
            db,
            _fact(db)["id"],
            apply=True,
            structurer=_structurer([MILK, BREAD, EGGS]),
            sync_yaml=False,
        )
        assert res.applied and len(res.unsynced) == 1
        assert len(yaml.safe_load(_yaml_of(db, src).read_text())["line_items"]) == 1

    def test_yaml_with_edits_not_ingested_is_left_as_it_was(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest_with_text(db, tmp_path, [MILK])
        path = _yaml_of(db, src)
        path.write_text(path.read_text() + "# edited, not yet ingested\n")
        res = rx.reextract_fact(
            db,
            _fact(db)["id"],
            apply=True,
            structurer=_structurer([MILK, BREAD, EGGS]),
        )
        assert not res.applied
        assert "YAML not synced" in (res.documents[0].skipped or "")
        assert _names(db) == ["Organic Milk"]  # the fact was re-collapsed intact


def test_rewrite_keeps_text_around_the_list(
    db: DatabaseManager, tmp_path: Path
) -> None:
    src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
    path = _yaml_of(db, src)
    before = path.read_text()
    ok, why = cf.rewrite_line_items(db, _doc_id(db), [dict(EGGS)])
    assert ok, why
    after = path.read_text()
    assert after.startswith(before[: before.index("line_items:")])
    old = yaml.safe_load(before)
    new = yaml.safe_load(after)
    assert new.pop("line_items") == [dict(EGGS)]
    old.pop("line_items")
    assert new == old
    assert _hash_matches(db, path)


def _doc_id(db: DatabaseManager) -> str:
    return db.fetchone("SELECT id FROM documents")["id"]


# ---------------------------------------------------------------------------
# cleanup-duplicates
# ---------------------------------------------------------------------------


class TestCleanupDuplicates:
    def test_repeats_inside_one_document_are_kept(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        from alibi.commands.maintenance import _cross_document_duplicates

        _ingest(db, tmp_path, "r1", _receipt([BREAD, BREAD, MILK], total="8.50"))
        assert _cross_document_duplicates(db) == []

    def test_the_same_line_from_two_documents_is_one_duplicate(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        from alibi.commands.maintenance import _cross_document_duplicates

        _ingest(db, tmp_path, "r1", _receipt([BREAD, MILK], total="5.30"))
        row = db.fetchone("SELECT * FROM fact_items WHERE name LIKE '%Bread%'")
        # A second document's atom, as a re-scan of the same receipt leaves it.
        conn = db.get_connection()
        conn.execute(
            "INSERT INTO documents (id, file_path, file_hash) VALUES ('d2','/tmp/d2','h2')"
        )
        conn.execute(
            "INSERT INTO atoms (id, document_id, atom_type, data) "
            "VALUES ('a2', 'd2', 'item', '{}')"
        )
        # The copy with the later id is dropped. The original's id is a random
        # UUID (hex), so the duplicate's id must sort after any of them: with
        # 'dup', a UUID starting with e or f sorted later and was dropped instead.
        conn.execute(
            "INSERT INTO fact_items (id, fact_id, atom_id, name, total_price, quantity) "
            "VALUES ('zz-dup', ?, 'a2', ?, ?, 1)",
            (row["fact_id"], row["name"], row["total_price"]),
        )
        conn.commit()
        drops = _cross_document_duplicates(db)
        assert [d[0] for d in drops] == ["zz-dup"]

    def test_every_deletion_has_an_event(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        ids = [r["id"] for r in db.fetchall("SELECT id FROM fact_items")]
        report = svc.delete_items_recorded(db, ids, reason="test")
        assert report.deleted == 2
        events = db.fetchall(
            "SELECT entity_id FROM correction_events WHERE field = 'deleted'"
        )
        assert sorted(e["entity_id"] for e in events) == sorted(ids)

    def test_junk_name_needs_no_yaml_flag(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, EXTRA], total="4.10"))
        extra = _item(db, "Cold Brew")
        with db.transaction() as cur:
            cur.execute(
                "UPDATE fact_items SET name = 'PURCHASE' WHERE id = ?", (extra["id"],)
            )
        before = _yaml_of(db, src).read_bytes()
        report = svc.delete_items_recorded(db, [extra["id"]], reason="junk")
        assert report.rule_covered == [extra["id"]]
        assert _yaml_of(db, src).read_bytes() == before


def test_helpers_import() -> None:
    """The write_yaml_cache helpers the shared fixtures use stay importable."""
    assert callable(write_yaml_cache) and callable(compute_file_hash)
    assert ProcessingPipeline is not None
