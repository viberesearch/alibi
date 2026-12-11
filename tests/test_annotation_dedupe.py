"""Joined facts carry one copy of an annotation (round 8, joins F2).

Annotation migration used to copy blindly: two facts joined by a correction,
or one document's annotations replayed onto every fact of its clouds, doubled
a location pin or a person tag. Synthetic data only.
"""

from __future__ import annotations

from typing import Any

from alibi.annotations.store import (
    add_annotation,
    collect_annotations_for_cleanup,
    facts_for_annotations,
    find_duplicate_annotations,
    get_annotations,
    migrate_annotations_to_fact,
)
from alibi.clouds.correction import move_bundle
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager

PIN_A = {"lat": 35.1, "lng": 33.1, "place_name": "Shop A"}
PIN_B = {"lat": 35.2, "lng": 33.2, "place_name": "Shop B"}


def _make_fact(
    db: DatabaseManager, fact_id: str, cloud_id: str, amount: float = 10.0
) -> None:
    with db.transaction() as cur:
        cur.execute(
            "INSERT OR IGNORE INTO clouds (id, status) VALUES (?, 'collapsed')",
            (cloud_id,),
        )
        cur.execute(
            "INSERT INTO facts (id, cloud_id, vendor, vendor_key, total_amount, "
            "currency, event_date, fact_type) "
            "VALUES (?, ?, 'Shop', 'VAT1', ?, 'EUR', '2026-01-15', 'purchase')",
            (fact_id, cloud_id, amount),
        )


def _pin(db, fact_id: str, meta: dict, value: str = "u") -> str:
    return add_annotation(db, "location", "fact", fact_id, "map_url", value, meta)


def _rows(db, fact_id: str) -> list[dict[str, Any]]:
    return get_annotations(db, target_type="fact", target_id=fact_id)


def test_same_pin_on_both_joined_facts_ends_as_one_row(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    _pin(db, "f-old", PIN_A, "https://maps.example/a")
    _pin(db, "f-new", PIN_A, "https://maps.example/a")
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    assert len(_rows(db, "f-new")) == 1
    assert _rows(db, "f-old") == []


def test_two_different_pins_keep_the_newest_one(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    newer = _pin(db, "f-new", PIN_B, "https://maps.example/b")
    with db.transaction() as cur:
        cur.execute(
            "UPDATE annotations SET created_at = '2026-01-01T10:00:00' WHERE id = ?",
            (newer,),
        )
    _pin(db, "f-old", PIN_A, "https://maps.example/a")  # written later: wins
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    rows = _rows(db, "f-new")
    assert len(rows) == 1
    assert rows[0]["metadata"]["place_name"] == "Shop A"


def test_older_pin_from_the_dissolved_fact_is_dropped(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    older = _pin(db, "f-old", PIN_A, "https://maps.example/a")
    with db.transaction() as cur:
        cur.execute(
            "UPDATE annotations SET created_at = '2026-01-01T10:00:00' WHERE id = ?",
            (older,),
        )
    _pin(db, "f-new", PIN_B, "https://maps.example/b")
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    rows = _rows(db, "f-new")
    assert [r["metadata"]["place_name"] for r in rows] == ["Shop B"]


def test_same_person_tag_twice_is_one_row_but_split_ratios_stay_two(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    for fid in ("f-old", "f-new"):
        add_annotation(db, "person", "fact", fid, "bought_for", "Maria")
    add_annotation(db, "split", "fact", "f-old", "share", "Maria", {"ratio": 0.5})
    add_annotation(db, "split", "fact", "f-new", "share", "Maria", {"ratio": 0.25})
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    kinds = sorted(
        (r["annotation_type"], str(r["metadata"])) for r in _rows(db, "f-new")
    )
    assert kinds == [
        ("person", "None"),
        ("split", "{'ratio': 0.25}"),
        ("split", "{'ratio': 0.5}"),
    ]


def test_migrating_twice_is_idempotent(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    _pin(db, "f-old", PIN_A)
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    assert v2_store.migrate_fact_annotations(db, "f-old", "f-new") == 0
    assert len(_rows(db, "f-new")) == 1


def test_saved_annotations_collapse_and_skip_what_the_fact_has(db) -> None:
    _make_fact(db, "f-new", "c2")
    add_annotation(db, "person", "fact", "f-new", "bought_for", "Maria")
    saved = [
        {
            "id": f"s{i}",
            "annotation_type": "person",
            "target_type": "fact",
            "key": "bought_for",
            "value": "Maria",
            "metadata": None,
        }
        for i in range(2)
    ] + [
        {
            "id": "s9",
            "annotation_type": "note",
            "target_type": "fact",
            "key": "note",
            "value": "gift",
            "metadata": {},
        }
    ]
    assert migrate_annotations_to_fact(db, saved, "f-new", []) == 1
    assert migrate_annotations_to_fact(db, saved, "f-new", []) == 0
    assert len(_rows(db, "f-new")) == 2


def test_item_annotation_matched_by_name_is_not_doubled(db) -> None:
    saved = [
        {
            "id": "a1",
            "annotation_type": "person",
            "target_type": "fact_item",
            "key": "bought_for",
            "value": "Maria",
            "metadata": {"item_name": "Milk 1L"},
        }
    ] * 2
    items = [{"id": "item-1", "name": "Milk 1L"}]
    assert migrate_annotations_to_fact(db, saved, "f-new", items) == 1
    assert len(get_annotations(db, target_type="fact_item", target_id="item-1")) == 1


def test_two_cloud_document_does_not_copy_one_pin_onto_the_other_fact(db) -> None:
    _make_fact(db, "f1", "c1", amount=10.0)
    _make_fact(db, "f2", "c2", amount=20.0)
    _pin(db, "f1", PIN_A)
    _pin(db, "f2", PIN_B)
    saved = collect_annotations_for_cleanup(db, ["f1", "f2"], [])
    # The same two clouds, facts rebuilt under new ids.
    facts = [
        {"id": "n1", "cloud_id": "c1", "total_amount": 10.0, "event_date": "x"},
        {"id": "n2", "cloud_id": "c2", "total_amount": 20.0, "event_date": "x"},
    ]
    own = facts_for_annotations(saved, facts)
    assert [a["metadata"]["place_name"] for a in own["n1"]] == ["Shop A"]
    assert [a["metadata"]["place_name"] for a in own["n2"]] == ["Shop B"]
    # Clouds rebuilt too: the total and date tell the facts apart.
    rebuilt = [
        {
            "id": "n1",
            "cloud_id": "x1",
            "total_amount": 10.0,
            "event_date": "2026-01-15",
        },
        {
            "id": "n2",
            "cloud_id": "x2",
            "total_amount": 20.0,
            "event_date": "2026-01-15",
        },
    ]
    own = facts_for_annotations(saved, rebuilt)
    assert [a["metadata"]["place_name"] for a in own["n2"]] == ["Shop B"]
    # Nothing tells them apart: every fact, as before (and then deduped).
    blind = [dict(f, total_amount=5.0) for f in rebuilt]
    assert all(len(v) == 2 for v in facts_for_annotations(saved, blind).values())


def test_correction_move_joins_two_facts_with_one_pin(db, tmp_path) -> None:
    """The user path: a slip moved into a receipt's cloud, both facts pinned."""
    from alibi.services.correction import set_fact_location
    from tests.test_tip_matching import _facts, _ingest, _receipt, _slip

    url = "https://www.google.com/maps/place/Shop/@34.7724,32.4218,17z"
    bill = _receipt("40.00", "12:00", vendor="Bill Shop")
    slip = _slip("40.00", "12:01")
    slip["vendor"] = "Unrelated Label"
    _ingest(db, tmp_path, "bill", bill)
    _ingest(db, tmp_path, "slip", slip)
    facts = _facts(db)
    assert len(facts) == 2
    for fact in facts:
        assert set_fact_location(db, fact["id"], url) is not None
    slip_bundle = db.fetchone(
        "SELECT id FROM bundles WHERE bundle_type = 'payment_record'"
    )["id"]
    bill_cloud = db.fetchone("SELECT cloud_id FROM facts WHERE vendor = 'Bill Shop'")[
        "cloud_id"
    ]
    assert move_bundle(db, slip_bundle, bill_cloud).success
    (fact,) = _facts(db)
    assert len(_rows(db, fact["id"])) == 1
    assert find_duplicate_annotations(db) == []


def test_audit_finds_duplicates_and_none_when_clean(db) -> None:
    _make_fact(db, "f1", "c1")
    _pin(db, "f1", PIN_A, "u")
    assert find_duplicate_annotations(db) == []
    _pin(db, "f1", PIN_A, "u")
    assert len(find_duplicate_annotations(db)) == 1


def test_owner_source_survives_when_the_successor_holds_an_auto_copy(db) -> None:
    _make_fact(db, "f-old", "c1")
    _make_fact(db, "f-new", "c2")
    add_annotation(db, "person", "fact", "f-old", "bought_for", "Maria", source="user")
    add_annotation(db, "person", "fact", "f-new", "bought_for", "Maria", source="auto")
    v2_store.migrate_fact_annotations(db, "f-old", "f-new")
    assert [r["source"] for r in _rows(db, "f-new")] == ["user"]


def test_reingest_keeps_the_owners_pin_over_the_folder_pin(db) -> None:
    """The re-ingest writes the folder pin first (newer stamp); the owner's
    corrected pin, replayed from the saved rows, still wins."""
    _make_fact(db, "f-old", "c1")
    add_annotation(
        db,
        "location",
        "fact",
        "f-old",
        "map_url",
        "https://maps.example/owner",
        PIN_A,
        source="user",
    )
    saved = collect_annotations_for_cleanup(db, ["f-old"], [])
    _make_fact(db, "f-new", "c2")
    add_annotation(
        db,
        "location",
        "fact",
        "f-new",
        "map_url",
        "https://maps.example/folder",
        PIN_B,
        source="user",
    )
    migrate_annotations_to_fact(db, saved, "f-new", [])
    rows = _rows(db, "f-new")
    assert [r["metadata"]["place_name"] for r in rows] == ["Shop A"]


def test_reingest_replay_keeps_the_newest_of_two_saved_pins(db) -> None:
    _make_fact(db, "f-new", "c2")
    saved = [
        {
            "id": "a1",
            "annotation_type": "location",
            "target_type": "fact",
            "key": "map_url",
            "value": "https://maps.example/a",
            "metadata": PIN_A,
            "source": "user",
            "created_at": "2026-01-01T10:00:00",
            "updated_at": "2026-01-02T10:00:00",
        },
        {
            "id": "a2",
            "annotation_type": "location",
            "target_type": "fact",
            "key": "map_url",
            "value": "https://maps.example/b",
            "metadata": PIN_B,
            "source": "user",
            "created_at": "2026-01-01T10:00:00",
            "updated_at": "2026-01-03T10:00:00",
        },
    ]
    migrate_annotations_to_fact(db, saved, "f-new", [])
    assert [r["metadata"]["place_name"] for r in _rows(db, "f-new")] == ["Shop B"]
