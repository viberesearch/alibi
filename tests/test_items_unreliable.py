"""A document marked ``items_unreliable`` keeps its items but not their analytics.

The YAML key (with an optional ``items_unreliable_reason``) is the source of
truth: the collapse copies it onto ``facts.items_unreliable``, the fact is held
at needs_review with the reason, and item-level readers select from
``reliable_fact_items`` (and the ``item_stars`` mirror leaves the fact out).
Synthetic receipts only.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from alibi.clouds.correction import recollapse_cloud
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager
from alibi.services import list_fact_items, list_fact_items_with_fact
from alibi.services.export_analytics import build_export_payload
from alibi.services.facts import review_reasons
from tests.test_confirmed_fields import BREAD, MILK, _ingest, _receipt, _yaml_of

REASON = "OCR hallucinated the item names; the photo is gone"


def _marked(**extra: object) -> dict:
    return {
        **_receipt([MILK, BREAD], total="5.30"),
        "items_unreliable": True,
        **extra,
    }


def _fact(db: DatabaseManager) -> dict:
    row = db.fetchone("SELECT * FROM facts")
    assert row is not None
    return dict(row)


def test_marked_document_keeps_items_and_amounts_and_needs_review(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "a", _marked(items_unreliable_reason=REASON))
    fact = _fact(db)
    assert fact["status"] == "needs_review"
    assert fact["items_unreliable"] == 1
    assert float(fact["total_amount"]) == 5.30
    assert review_reasons(db, fact["id"]) == [REASON]
    assert db.fetchone("SELECT COUNT(*) AS n FROM fact_items")["n"] == 2


def test_missing_reason_gets_a_default(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "a", _marked())
    assert review_reasons(db, _fact(db)["id"]) == ["item names are unreliable"]


def test_unmarked_document_is_unaffected(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "a", _receipt([MILK, BREAD], total="5.30"))
    fact = _fact(db)
    assert fact["items_unreliable"] == 0
    assert fact["status"] == "confirmed"
    assert db.fetchone("SELECT COUNT(*) AS n FROM item_stars")["n"] == 2


def test_items_stay_out_of_the_analytics_mirror_and_the_reliable_view(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "a", _marked())
    assert db.fetchone("SELECT COUNT(*) AS n FROM item_stars")["n"] == 0
    assert db.fetchone("SELECT COUNT(*) AS n FROM reliable_fact_items")["n"] == 0
    assert db.fetchone("SELECT COUNT(*) AS n FROM fact_items")["n"] == 2


def test_item_level_readers_skip_the_fact_but_the_detail_keeps_its_items(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "a", _marked())
    fact_id = _fact(db)["id"]
    assert list_fact_items_with_fact(db) == []
    assert v2_store.get_reliable_fact_items(db, fact_id) == []
    # The owner still sees what was read: the fact's own item list.
    assert len(v2_store.get_fact_items(db, fact_id)) == 2
    assert list_fact_items(db, {"fact_id": fact_id})["total"] == 2


def test_enrichment_candidates_skip_the_fact(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "a", _marked())
    db.get_connection().execute("UPDATE fact_items SET category = NULL")
    db.get_connection().commit()
    assert v2_store.list_fact_items_uncategorized(db) == []
    _ingest(db, tmp_path, "b", _receipt([MILK], total="2.10", vendor="Other Shop"))
    db.get_connection().execute("UPDATE fact_items SET category = NULL")
    db.get_connection().commit()
    names = [r["name"] for r in v2_store.list_fact_items_uncategorized(db)]
    assert len(names) == 1 and names[0].startswith("Organic Milk")


def test_analytics_export_sends_the_fact_without_its_items(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "a", _marked())
    payload = build_export_payload(db)
    assert len(payload["facts"]) == 1
    assert "items_unreliable" not in payload["facts"][0]
    assert payload["fact_items"] == []


def test_the_mark_survives_a_reingest_and_removing_it_restores_the_fact(
    db: DatabaseManager, tmp_path: Path
) -> None:
    src = _ingest(db, tmp_path, "a", _marked(items_unreliable_reason=REASON))
    path = _yaml_of(db, src)
    data = yaml.safe_load(path.read_text())
    assert data["items_unreliable"] is True

    from alibi.processing.pipeline import ProcessingPipeline

    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error
    assert _fact(db)["items_unreliable"] == 1
    assert review_reasons(db, _fact(db)["id"]) == [REASON]

    # The owner takes the mark out of the YAML: the next re-ingest rebuilds the
    # fact as an ordinary one, items back in the analytics.
    for key in ("items_unreliable", "items_unreliable_reason"):
        data.pop(key)
    path.write_text(yaml.safe_dump(data, allow_unicode=True))
    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error
    fact = _fact(db)
    assert fact["items_unreliable"] == 0
    assert fact["status"] == "confirmed"
    assert db.fetchone("SELECT COUNT(*) AS n FROM item_stars")["n"] == 2


def test_recollapse_keeps_the_mark(db: DatabaseManager, tmp_path: Path) -> None:
    _ingest(db, tmp_path, "a", _marked())
    cloud = _fact(db)["cloud_id"]
    recollapse_cloud(db, cloud)
    fact = _fact(db)
    assert fact["items_unreliable"] == 1
    assert fact["status"] == "needs_review"
    assert db.fetchone("SELECT COUNT(*) AS n FROM item_stars")["n"] == 0


def test_migration_48_reverses_cleanly(db: DatabaseManager) -> None:
    from alibi.db.migrate import migrate_down, migrate_up

    conn = db.get_connection()
    assert migrate_down(conn, 47) == 1
    cols = [r[1] for r in conn.execute("PRAGMA table_info(facts)")]
    assert "items_unreliable" not in cols
    views = [
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='view'")
    ]
    assert "reliable_fact_items" not in views
    assert migrate_up(conn) == 1


def test_cross_fact_item_readers_skip_the_unreliable_fact(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.query import search_facts

    _ingest(db, tmp_path, "a", _marked(vendor="Bad Shop"))
    _ingest(db, tmp_path, "b", _receipt([MILK], total="2.10", vendor="Good Shop"))
    bad = db.fetchone("SELECT id FROM facts WHERE vendor = 'Bad Shop'")["id"]
    good = db.fetchone("SELECT id FROM facts WHERE vendor = 'Good Shop'")["id"]
    # only the good fact's Milk comes back; the marked fact's own list stays open
    listed = list_fact_items(db, {"name": "Milk"})
    assert {i["fact_id"] for i in listed["fact_items"]} == {good}
    own = list_fact_items(db, {"fact_id": bad})
    assert own["total"] == 2
    assert search_facts(db, "Rye")["total"] == 0
    assert search_facts(db, "Milk")["total"] == 1


def test_owner_correction_is_not_propagated_into_unreliable_items(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.correction import update_fact_item

    _ingest(db, tmp_path, "a", _marked(vendor="Bad Shop"))
    _ingest(db, tmp_path, "b", _receipt([MILK], total="2.10", vendor="Good Shop"))
    other = _receipt([MILK], total="2.10", vendor="Third Shop")
    _ingest(db, tmp_path, "c", other)
    good = db.fetchone(
        "SELECT fi.id FROM fact_items fi JOIN facts f ON f.id = fi.fact_id "
        "WHERE f.vendor = 'Good Shop'"
    )["id"]
    update_fact_item(db, good, {"brand": "ZZBrand", "category": "Dairy"})
    rows = {
        r["vendor"]: r["brand"]
        for r in db.fetchall(
            "SELECT f.vendor, fi.brand FROM fact_items fi "
            "JOIN facts f ON f.id = fi.fact_id WHERE fi.name_normalized = "
            "(SELECT name_normalized FROM fact_items WHERE id = ?)",
            (good,),
        )
    }
    assert rows["Third Shop"] == "ZZBrand"
    assert rows.get("Bad Shop") != "ZZBrand"
