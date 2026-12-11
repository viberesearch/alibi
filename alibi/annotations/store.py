"""Annotation CRUD operations.

Stores and queries annotations in SQLite.
All write operations use db.transaction() for atomicity.

Annotations are the unified system for all user-facing metadata. They replace
the former tags and consumers modules. The schema is fully open-ended: any
annotation_type/key/value combination is valid.

Common annotation patterns::

    # Person allocation — who was this purchased for?
    add_annotation(db, "person", "fact", fact_id, "bought_for", "Maria")
    add_annotation(db, "person", "fact_item", item_id, "bought_for", "John")

    # Project tracking — which project does this expense belong to?
    add_annotation(db, "project", "fact", fact_id, "project", "Kitchen renovation")

    # Expense splitting — split a receipt between people
    add_annotation(db, "split", "fact_item", milk_id, "share", "Maria",
                   metadata={"ratio": 0.5})
    add_annotation(db, "split", "fact_item", milk_id, "share", "John",
                   metadata={"ratio": 0.5})

    # Notes — free-text metadata
    add_annotation(db, "note", "fact", fact_id, "note",
                   "Warranty claim submitted 2026-03-01")

    # Vendor-level metadata
    add_annotation(db, "preference", "vendor", vendor_key, "rating", "5")
    add_annotation(db, "category", "vendor", vendor_key, "category", "groceries")

    # Query all annotations for a fact
    get_annotations(db, target_type="fact", target_id=fact_id)

    # Query all person allocations across all facts
    get_annotations(db, annotation_type="person")

Available via all interfaces:
- API: POST /api/v1/facts/{id}/annotate, GET/PUT/DELETE annotations
- Telegram: /tag [fact_id] <key> <value>, /untag <annotation_id>
- MCP: mcp_annotate(target_type, target_id, annotation_type, key, value)
- CLI: through service layer (alibi.services.annotate)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any
from uuid import uuid4

from alibi.db.connection import DatabaseManager

logger = logging.getLogger(__name__)

# Valid target types for annotations
VALID_TARGET_TYPES = {"fact", "fact_item", "vendor", "identity"}


def add_annotation(
    db: DatabaseManager,
    annotation_type: str,
    target_type: str,
    target_id: str,
    key: str,
    value: str,
    metadata: dict[str, Any] | None = None,
    source: str = "user",
) -> str:
    """Add an annotation to an entity.

    Args:
        db: Database manager.
        annotation_type: Type of annotation (person, project, category, etc.).
        target_type: Entity type (fact, fact_item, vendor, identity).
        target_id: ID of the target entity.
        key: Annotation key (e.g., "bought_for", "project").
        value: Annotation value (e.g., "Maria", "Kitchen renovation").
        metadata: Optional structured data (split ratios, item lists, etc.).
        source: Origin of annotation (user, auto, inference).

    Returns:
        The annotation ID.
    """
    if target_type not in VALID_TARGET_TYPES:
        raise ValueError(
            f"Invalid target_type '{target_type}'. "
            f"Must be one of: {', '.join(sorted(VALID_TARGET_TYPES))}"
        )

    annotation_id = str(uuid4())
    now = datetime.now().isoformat()
    with db.transaction() as cursor:
        cursor.execute(
            "INSERT INTO annotations "
            "(id, annotation_type, target_type, target_id, key, value, "
            "metadata, source, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                annotation_id,
                annotation_type,
                target_type,
                target_id,
                key,
                value,
                json.dumps(metadata) if metadata else None,
                source,
                now,
            ),
        )
    logger.debug(
        f"Added {annotation_type} annotation on {target_type}/{target_id[:8]}: "
        f"{key}={value}"
    )
    return annotation_id


def get_annotations(
    db: DatabaseManager,
    target_type: str | None = None,
    target_id: str | None = None,
    annotation_type: str | None = None,
) -> list[dict[str, Any]]:
    """Query annotations with optional filtering.

    Args:
        db: Database manager.
        target_type: Filter by target type (fact, fact_item, etc.).
        target_id: Filter by target entity ID.
        annotation_type: Filter by annotation type (person, project, etc.).

    Returns:
        List of annotation dicts.
    """
    where: list[str] = []
    params: list[Any] = []

    if target_type:
        where.append("target_type = ?")
        params.append(target_type)
    if target_id:
        where.append("target_id = ?")
        params.append(target_id)
    if annotation_type:
        where.append("annotation_type = ?")
        params.append(annotation_type)

    where_clause = f"WHERE {' AND '.join(where)}" if where else ""

    rows = db.fetchall(
        f"SELECT * FROM annotations {where_clause} ORDER BY created_at",
        tuple(params),
    )

    result = []
    for row in rows:
        d = dict(row)
        if d.get("metadata") and isinstance(d["metadata"], str):
            d["metadata"] = json.loads(d["metadata"])
        result.append(d)
    return result


def update_annotation(
    db: DatabaseManager,
    annotation_id: str,
    value: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Update an annotation's value or metadata.

    Returns:
        True if a row was updated.
    """
    sets: list[str] = []
    params: list[Any] = []

    if value is not None:
        sets.append("value = ?")
        params.append(value)
    if metadata is not None:
        sets.append("metadata = ?")
        params.append(json.dumps(metadata))

    if not sets:
        return False

    sets.append("updated_at = ?")
    params.append(datetime.now().isoformat())
    params.append(annotation_id)

    with db.transaction() as cursor:
        cursor.execute(
            f"UPDATE annotations SET {', '.join(sets)} WHERE id = ?",
            params,
        )
        return cursor.rowcount > 0


def delete_annotation(db: DatabaseManager, annotation_id: str) -> bool:
    """Delete an annotation.

    Returns:
        True if a row was deleted.
    """
    with db.transaction() as cursor:
        cursor.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
        return cursor.rowcount > 0


# A fact carries one annotation of these types, whatever its key or value: a
# purchase happened in one place (``set_fact_location`` updates the one row).
SINGLE_VALUED_TYPES = frozenset({"location"})


def _canonical_metadata(metadata: Any) -> str:
    """Metadata as a comparable string ("" for none, a JSON string or a dict)."""
    if isinstance(metadata, str):
        text = metadata
        try:
            metadata = json.loads(text)
        except ValueError:
            return text.strip()
    if not metadata:
        return ""
    return json.dumps(metadata, sort_keys=True, default=str)


def dedupe_key(ann: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """What makes two annotations the same fact about one target: type, key,
    value and metadata (split ratios differ, so such rows are two)."""
    return (
        str(ann.get("target_type") or ""),
        str(ann.get("annotation_type") or ""),
        str(ann.get("key") or ""),
        str(ann.get("value") or ""),
        _canonical_metadata(ann.get("metadata")),
    )


def _stamp(ann: dict[str, Any]) -> str:
    """When the annotation was last written (ISO text, sorts as time)."""
    return str(ann.get("updated_at") or ann.get("created_at") or "")


def _plan_attach(
    existing: list[dict[str, Any]], ann: dict[str, Any], replay: bool = False
) -> tuple[str, str | None]:
    """What attaching ``ann`` to a target holding ``existing`` rows does.

    ``("skip", None)`` when the target has the same annotation, or a newer one
    of a single-valued type; ``("upgrade", id)`` when it has the same
    annotation but ``ann`` is the owner's (``source='user'``) and the row is
    not, so the owner's provenance is kept; ``("replace", id)`` when it
    replaces an older single-valued row; else ``("insert", None)``.

    ``replay`` marks annotations saved before a re-ingest: they are the
    owner's state, so they replace a single-valued row the re-ingest just
    wrote itself (the folder pin) whatever its stamp; among rows the replay
    attached, the newest stays.
    """
    key = dedupe_key(ann)
    for row in existing:
        if dedupe_key(row) == key:
            if ann.get("source") == "user" and row.get("source") != "user":
                return "upgrade", str(row["id"])
            return "skip", None
    if (
        ann.get("target_type") == "fact"
        and ann.get("annotation_type") in SINGLE_VALUED_TYPES
    ):
        for row in existing:
            if row.get("annotation_type") == ann["annotation_type"]:
                if (replay and not row.get("_replayed")) or _stamp(ann) > _stamp(row):
                    return "replace", str(row["id"])
                return "skip", None
    return "insert", None


def _rows_on(
    db: DatabaseManager, target_type: str, target_id: str
) -> list[dict[str, Any]]:
    """The annotations a target carries, metadata decoded."""
    return get_annotations(db, target_type=target_type, target_id=target_id)


def move_fact_annotations(
    db: DatabaseManager, old_fact_id: str, new_fact_id: str
) -> int:
    """Re-point a deleted fact's annotations to its successor without doubling.

    A row the successor already carries is dropped, not copied; of two
    single-valued rows (a location pin) the newest by write time stays and the
    other is logged. Joined facts that both carry the same pin end with one.
    Returns the number of rows now on the successor that came from the old fact.
    """
    if old_fact_id == new_fact_id:
        return 0
    old_rows = sorted(
        _rows_on(db, "fact", old_fact_id), key=lambda r: (_stamp(r), r["id"])
    )
    existing = _rows_on(db, "fact", new_fact_id)
    moved = 0
    with db.transaction() as cursor:
        for row in old_rows:
            action, replaced_id = _plan_attach(existing, row)
            if action == "upgrade":
                cursor.execute(
                    "UPDATE annotations SET source = 'user' WHERE id = ?",
                    (replaced_id,),
                )
                existing = [
                    {**r, "source": "user"} if r["id"] == replaced_id else r
                    for r in existing
                ]
                action = "skip"
            if action == "skip":
                cursor.execute("DELETE FROM annotations WHERE id = ?", (row["id"],))
                if row["annotation_type"] in SINGLE_VALUED_TYPES:
                    logger.info(
                        "Dropped %s annotation %s: the successor fact has a newer one",
                        row["annotation_type"],
                        str(row["id"])[:8],
                    )
                continue
            if action == "replace":
                cursor.execute("DELETE FROM annotations WHERE id = ?", (replaced_id,))
                existing = [r for r in existing if r["id"] != replaced_id]
                logger.info(
                    "Replaced %s annotation %s with the newer %s from the joined fact",
                    row["annotation_type"],
                    str(replaced_id)[:8],
                    str(row["id"])[:8],
                )
            cursor.execute(
                "UPDATE annotations SET target_id = ? WHERE id = ?",
                (new_fact_id, row["id"]),
            )
            existing.append({**row, "target_id": new_fact_id})
            moved += 1
    return moved


def find_duplicate_annotations(db: DatabaseManager) -> list[dict[str, Any]]:
    """Targets carrying the same annotation twice (audit; read-only).

    One dict per group: the dedupe fields, the target and how many rows.
    A healthy database returns an empty list.
    """
    rows = db.fetchall(
        "SELECT target_type, target_id, annotation_type, key, value, "
        "COALESCE(metadata, '') AS metadata, COUNT(*) AS rows "
        "FROM annotations GROUP BY target_type, target_id, annotation_type, "
        "key, value, COALESCE(metadata, '') HAVING COUNT(*) > 1"
    )
    return [dict(r) for r in rows]


def facts_for_annotations(
    saved: list[dict[str, Any]], facts: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Which saved annotations belong on which of a document's facts.

    ``collect_annotations_for_cleanup`` stamps each annotation with the cloud,
    total and date of the fact it came from. A document whose bundles sit in
    several clouds gets several facts; each takes only its own annotations:
    the fact of the same cloud, else (the cloud was rebuilt) the one with the
    same total and date, else (nothing tells them apart) every fact, as
    before. Returns ``fact_id -> annotations``.
    """
    out: dict[str, list[dict[str, Any]]] = {str(f["id"]): [] for f in facts}

    def sig(amount: Any, day: Any) -> tuple[str, str]:
        try:
            text = f"{float(amount):.2f}"
        except TypeError, ValueError:
            text = ""
        return text, str(day or "")

    for ann in saved:
        owners = [f for f in facts if f["cloud_id"] == ann.get("_source_cloud_id")]
        if not owners and ann.get("_source_cloud_id") is not None:
            wanted = sig(ann.get("_source_amount"), ann.get("_source_date"))
            owners = [
                f for f in facts if sig(f["total_amount"], f["event_date"]) == wanted
            ]
        for f in owners or facts:
            out[str(f["id"])].append(ann)
    return out


def _stamp_source(ann: dict[str, Any], fact_row: Any) -> None:
    """Note on a saved annotation which fact it came from (see
    ``facts_for_annotations``)."""
    if fact_row is not None:
        ann["_source_cloud_id"] = fact_row["cloud_id"]
        ann["_source_amount"] = fact_row["total_amount"]
        ann["_source_date"] = fact_row["event_date"]


def collect_annotations_for_cleanup(
    db: DatabaseManager,
    fact_ids: list[str],
    fact_item_ids: list[str],
) -> list[dict[str, Any]]:
    """Save annotations pointing to facts/fact_items about to be deleted.

    Collects all annotations whose targets are in the given ID lists,
    preserving their data so they can be re-attached after re-ingestion.

    Returns:
        List of annotation dicts (full row data).
    """
    saved: list[dict[str, Any]] = []

    for fid in fact_ids:
        rows = db.fetchall(
            "SELECT * FROM annotations WHERE target_type = 'fact' AND target_id = ?",
            (fid,),
        )
        source = db.fetchone(
            "SELECT cloud_id, total_amount, event_date FROM facts WHERE id = ?",
            (fid,),
        )
        for row in rows:
            d = dict(row)
            if d.get("metadata") and isinstance(d["metadata"], str):
                d["metadata"] = json.loads(d["metadata"])
            _stamp_source(d, source)
            saved.append(d)

    for iid in fact_item_ids:
        rows = db.fetchall(
            "SELECT * FROM annotations "
            "WHERE target_type = 'fact_item' AND target_id = ?",
            (iid,),
        )
        source = db.fetchone(
            "SELECT f.cloud_id, f.total_amount, f.event_date FROM fact_items fi "
            "JOIN facts f ON f.id = fi.fact_id WHERE fi.id = ?",
            (iid,),
        )
        for row in rows:
            d = dict(row)
            if d.get("metadata") and isinstance(d["metadata"], str):
                d["metadata"] = json.loads(d["metadata"])
            _stamp_source(d, source)
            saved.append(d)

    if saved:
        logger.info(
            f"Collected {len(saved)} annotation(s) from "
            f"{len(fact_ids)} fact(s), {len(fact_item_ids)} item(s)"
        )
    return saved


def migrate_annotations_to_fact(
    db: DatabaseManager,
    saved: list[dict[str, Any]],
    new_fact_id: str,
    new_items: list[dict[str, Any]],
) -> int:
    """Re-attach saved annotations to a new fact and its items.

    Fact-level annotations are moved to new_fact_id.
    Fact-item annotations are matched by item name (case-insensitive).

    Args:
        db: Database manager.
        saved: Annotations from collect_annotations_for_cleanup().
        new_fact_id: The newly created fact ID.
        new_items: List of dicts with at least 'id' and 'name' keys.

    Returns:
        Count of successfully migrated annotations.
    """
    if not saved:
        return 0

    # Build name -> new item ID mapping
    item_map: dict[str, str] = {}
    for item in new_items:
        name = (item.get("name") or "").strip().lower()
        if name:
            item_map[name] = item["id"]

    migrated = 0
    now = datetime.now().isoformat()
    # What each target carries (loaded once, kept current as rows are added),
    # so a saved annotation is attached only once and a pin never twice.
    carried: dict[tuple[str, str], list[dict[str, Any]]] = {}

    with db.transaction() as cursor:
        for ann in saved:
            new_id = str(uuid4())
            target_type = ann["target_type"]
            new_target_id: str | None = None

            if target_type == "fact":
                new_target_id = new_fact_id
            elif target_type == "fact_item":
                # Match by item name
                old_meta = ann.get("metadata") or {}
                item_name = (
                    old_meta.get("item_name", "").strip().lower()
                    if isinstance(old_meta, dict)
                    else ""
                )
                if item_name and item_name in item_map:
                    new_target_id = item_map[item_name]
                else:
                    # Try key as name hint
                    ann_value = (ann.get("value") or "").strip().lower()
                    for name, iid in item_map.items():
                        if ann_value and ann_value in name:
                            new_target_id = iid
                            break

            if new_target_id is None:
                logger.debug(
                    f"Could not migrate annotation {ann['id'][:8]} "
                    f"({target_type}): no matching target"
                )
                continue

            slot = (target_type, new_target_id)
            if slot not in carried:
                carried[slot] = _rows_on(db, target_type, new_target_id)
            action, replaced_id = _plan_attach(carried[slot], ann, replay=True)
            if action == "upgrade":
                cursor.execute(
                    "UPDATE annotations SET source = 'user' WHERE id = ?",
                    (replaced_id,),
                )
                carried[slot] = [
                    {**r, "source": "user"} if r["id"] == replaced_id else r
                    for r in carried[slot]
                ]
                continue
            if action == "skip":
                continue
            if action == "replace":
                cursor.execute("DELETE FROM annotations WHERE id = ?", (replaced_id,))
                carried[slot] = [r for r in carried[slot] if r["id"] != replaced_id]

            meta_json = json.dumps(ann["metadata"]) if ann.get("metadata") else None
            created = ann.get("created_at") or now
            cursor.execute(
                "INSERT INTO annotations "
                "(id, annotation_type, target_type, target_id, key, value, "
                "metadata, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    new_id,
                    ann["annotation_type"],
                    target_type,
                    new_target_id,
                    ann["key"],
                    ann["value"],
                    meta_json,
                    ann.get("source", "migrated"),
                    created,
                    ann.get("updated_at"),
                ),
            )
            carried[slot].append(
                {**ann, "id": new_id, "target_id": new_target_id, "_replayed": True}
            )
            migrated += 1

    if migrated:
        logger.info(f"Migrated {migrated}/{len(saved)} annotation(s) to new fact")
    return migrated


def cleanup_orphaned_annotations(db: DatabaseManager) -> int:
    """Delete annotations whose target entities no longer exist.

    Checks fact targets against facts table, fact_item against fact_items,
    identity against identities, and vendor against facts.vendor_key.

    Returns:
        Count of deleted orphaned annotations.
    """
    orphan_ids: list[str] = []

    # Fact annotations with non-existent target
    rows = db.fetchall(
        "SELECT a.id FROM annotations a "
        "LEFT JOIN facts f ON a.target_id = f.id "
        "WHERE a.target_type = 'fact' AND f.id IS NULL",
        (),
    )
    orphan_ids.extend(r["id"] for r in rows)

    # Fact-item annotations with non-existent target
    rows = db.fetchall(
        "SELECT a.id FROM annotations a "
        "LEFT JOIN fact_items fi ON a.target_id = fi.id "
        "WHERE a.target_type = 'fact_item' AND fi.id IS NULL",
        (),
    )
    orphan_ids.extend(r["id"] for r in rows)

    # Identity annotations with non-existent target
    rows = db.fetchall(
        "SELECT a.id FROM annotations a "
        "LEFT JOIN identities i ON a.target_id = i.id "
        "WHERE a.target_type = 'identity' AND i.id IS NULL",
        (),
    )
    orphan_ids.extend(r["id"] for r in rows)

    if not orphan_ids:
        return 0

    with db.transaction() as cursor:
        for aid in orphan_ids:
            cursor.execute("DELETE FROM annotations WHERE id = ?", (aid,))

    logger.info(f"Cleaned up {len(orphan_ids)} orphaned annotation(s)")
    return len(orphan_ids)
