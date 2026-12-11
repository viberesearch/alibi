"""Write confirmed item values back into the document's ``.alibi.yaml``.

A re-ingest rebuilds ``fact_items`` from the YAML, so a value that lives only in
the DB is lost with it. Two kinds of item fix are written back:

- values a person confirmed (``persist_confirmed``): the line gets the values
  and a ``confirmed`` list naming the fields, which the parser reads back as
  the ``user_confirmed`` stamp (``alibi/atoms/parser.py``);
- reconcile's line-total repairs (``persist_reconciled``): the line gets the
  repaired ``total_price`` / ``unit_price`` and ``reconciled_from`` with the
  values it replaced;
- lines a person removed (``persist_excluded``): the line gets
  ``excluded: true`` (and an optional ``excluded_reason``). The parser keeps the
  atom, so the other lines keep their ``line_index``, and collapse leaves the
  line out of the fact, so neither a re-ingest nor a re-collapse restores it;
- a fixed vendor, date, time or country of a fact (``persist_fact_fix``): the
  document's top-level value is changed and its atoms follow.

The YAML is edited as text, one line item's block at a time, so the owner's
comments and formatting stay; the result is parsed back and must equal the
intended data. A file without comments may be re-dumped whole when the text
edit cannot be made. The new file is written to a temporary file, the DB's
``yaml_hash`` and the item atoms are updated, and the file is then renamed
over the YAML in the same transaction, so the watcher and
``lt reingest --scan`` see no change to ingest.

Nothing is written when the YAML holds edits not yet ingested (its hash
differs from the DB's), or when the item's line cannot be found exactly once.
Those items are reported, never guessed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml

from alibi.atoms.parser import CONFIRMABLE_FIELDS, _parse_confirmed, _parse_item_atom
from alibi.db.connection import DatabaseManager
from alibi.enrichment.taxonomy import normalize_path

logger = logging.getLogger(__name__)

# Fields whose blank value is not worth confirming: an enrichment pass fills
# them. A blank brand or category can be confirmed ("this line has no brand").
_NEEDS_VALUE = ("category_path", "comparable_name")


class PatchError(ValueError):
    """The YAML text could not be edited in place."""


@dataclass
class PersistReport:
    """Outcome of one write-back: the ids written and those skipped, with why."""

    written: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    files: int = 0

    def extend(self, other: PersistReport) -> None:
        self.written.extend(other.written)
        self.skipped.extend(other.skipped)
        self.files += other.files


@dataclass
class _LineEdit:
    """What to set on one item's YAML line, and on its atom afterwards."""

    key: str  # reported id (fact item id or atom id)
    atom_id: str
    values: dict[str, Any]
    confirm: list[str] = field(default_factory=list)
    # The line's total in the YAML when it differs from the atom's (reconcile
    # has already changed the atom); used to find the line.
    match_total: Decimal | None = None
    # The fact item's own name and total, when a person edited them after
    # ingest: the YAML line may carry those instead of the atom's.
    item_name: str | None = None
    item_total: Decimal | None = None


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def persist_confirmed(
    db: DatabaseManager,
    fields_by_item: Mapping[str, Iterable[str]],
    *,
    dry_run: bool = False,
) -> PersistReport:
    """Write the DB values of confirmed fields into each item's YAML line.

    ``fields_by_item`` maps a fact item id to the fields a person confirmed
    (names from ``CONFIRMABLE_FIELDS``). The values are read from
    ``fact_items``. The fields join the line's ``confirmed`` list; fields
    confirmed earlier stay listed. ``category_path`` and ``comparable_name``
    are skipped while blank.
    """
    report = PersistReport()
    ids = list(fields_by_item)
    if not ids:
        return report
    rows = _fetch_items(db, ids)
    edits: list[_LineEdit] = []
    for item_id in ids:
        row = rows.get(item_id)
        if row is None:
            report.skipped.append((item_id, "item not found"))
            continue
        values: dict[str, Any] = {}
        for name in fields_by_item[item_id]:
            if name not in CONFIRMABLE_FIELDS:
                raise ValueError(f"not a confirmable field: {name!r}")
            value = row[name] if row[name] is not None else ""
            if name in _NEEDS_VALUE and not str(value).strip():
                continue
            if name == "category_path":
                # The parser drops a path outside the taxonomy, which would
                # lose the confirmation on the next ingest.
                path = normalize_path(value)
                if path is None:
                    report.skipped.append(
                        (item_id, "category_path not in the taxonomy")
                    )
                    continue
                value = path
            values[name] = value
        if not values:
            if not any(k == item_id for k, _r in report.skipped):
                report.skipped.append((item_id, "no value to confirm"))
            continue
        edits.append(
            _LineEdit(
                key=item_id,
                atom_id=row["atom_id"],
                values=values,
                confirm=list(values),
                item_name=row["name"],
                item_total=_num(row["total_price"]),
            )
        )
    report.extend(_apply_edits(db, edits, dry_run=dry_run))
    return report


def persist_reconciled(
    db: DatabaseManager,
    fixes: Iterable[tuple[str, Decimal | None, Decimal | None, Decimal, Decimal]],
    *,
    dry_run: bool = False,
) -> PersistReport:
    """Write reconcile's repaired line totals into the YAML.

    Each fix is ``(atom_id, old_total, old_unit, new_total, new_unit)``. The
    line gets the new ``total_price`` and ``unit_price`` (as reconcile stored
    them on the atom) and ``reconciled_from`` with the values replaced.
    """
    edits: list[_LineEdit] = []
    for atom_id, old_total, old_unit, new_total, new_unit in fixes:
        was = {
            k: float(v)
            for k, v in (("total_price", old_total), ("unit_price", old_unit))
            if v is not None
        }
        edits.append(
            _LineEdit(
                key=atom_id,
                atom_id=atom_id,
                values={
                    "total_price": float(new_total),
                    "unit_price": float(new_unit or new_total),
                    "reconciled_from": was,
                },
                match_total=old_total,
            )
        )
    return _apply_edits(db, edits, dry_run=dry_run)


def persist_excluded(
    db: DatabaseManager,
    item_ids: Iterable[str],
    *,
    reason: str | None = None,
    dry_run: bool = False,
) -> PersistReport:
    """Mark the YAML lines of fact items a person removed as ``excluded: true``.

    Call it before the ``fact_items`` rows are deleted. The item's atom is
    flagged in the same step, so even a line the YAML cannot take (no YAML, an
    edit not yet ingested, an ambiguous line) stays out of a re-collapse of the
    cloud; the item is then reported as skipped, because a re-ingest of that
    document would bring it back.
    """
    report = PersistReport()
    ids = list(dict.fromkeys(item_ids))
    if not ids:
        return report
    rows = _fetch_items(db, ids)
    edits: list[_LineEdit] = []
    values: dict[str, Any] = {"excluded": True}
    if reason:
        values["excluded_reason"] = reason
    for item_id in ids:
        row = rows.get(item_id)
        if row is None:
            report.skipped.append((item_id, "item not found"))
            continue
        edits.append(
            _LineEdit(
                key=item_id,
                atom_id=row["atom_id"],
                values=dict(values),
                item_name=row["name"],
                item_total=_num(row["total_price"]),
            )
        )
    # The same line on the other photos of the receipt: a re-collapse may pick
    # another photo of equal quality, which would bring the line back.
    chosen = {e.atom_id for e in edits}
    for edit in list(edits):
        for atom_id in _other_photo_atoms(db, edit.atom_id, chosen):
            chosen.add(atom_id)
            edits.append(
                _LineEdit(
                    key=atom_id,
                    atom_id=atom_id,
                    values=dict(values),
                    item_total=edit.item_total,
                )
            )
    written = _apply_edits(db, edits, dry_run=dry_run)
    report.extend(written)
    if not dry_run:
        flagged = {e.key: e for e in edits}
        for item_id, _why in written.skipped:
            found = flagged.get(item_id)
            if found is not None:
                _flag_atom(db, found.atom_id, values)
    return report


def _other_photo_atoms(db: DatabaseManager, atom_id: str, taken: set[str]) -> list[str]:
    """The same line (total, and name or a respelling) on each other bundle.

    One atom per other bundle, never one already ``taken``: a repeat inside one
    photo is a real second purchase and is not touched. A line with the exact
    name (casefolded) and total wins. Without one, the other photo may have read
    the line differently ("Cold Brew", "Cold Brew Sh0t"): its only line with the
    same total and a close name is taken, unless that line is the equal of
    another line of this photo (then it is that line, not this one).
    """
    row = db.fetchone(
        "SELECT a.data, b.id AS bundle_id, b.cloud_id FROM atoms a "
        "JOIN bundle_atoms ba ON ba.atom_id = a.id "
        "JOIN bundles b ON b.id = ba.bundle_id WHERE a.id = ?",
        (atom_id,),
    )
    if row is None or not row["cloud_id"]:
        return []
    data = _load(row["data"])
    name = str(data.get("name") or "").strip().casefold()
    total = _num(data.get("total_price"))
    rows = db.fetchall(
        "SELECT a.id, a.data, b.id AS bundle_id FROM bundles b "
        "JOIN bundle_atoms ba ON ba.bundle_id = b.id "
        "JOIN atoms a ON a.id = ba.atom_id "
        "WHERE b.cloud_id = ? AND a.atom_type = 'item' ORDER BY a.id",
        (row["cloud_id"],),
    )
    own_lines: set[tuple[str, Decimal | None]] = set()
    exact: dict[str, str] = {}
    fuzzy_names: dict[str, str] = {}
    fuzzy: dict[str, list[str]] = {}
    for other in rows:
        od = _load(other["data"])
        oname = str(od.get("name") or "").strip().casefold()
        otot = _num(od.get("total_price"))
        if other["bundle_id"] == row["bundle_id"]:
            if other["id"] != atom_id and not od.get("excluded"):
                own_lines.add((oname, otot))
            continue
        if other["id"] in taken or od.get("excluded") or otot != total:
            continue
        if oname == name:
            exact.setdefault(other["bundle_id"], other["id"])
        elif _close(name, oname):
            fuzzy.setdefault(other["bundle_id"], []).append(other["id"])
            fuzzy_names[other["id"]] = oname
    out: list[str] = []
    for bundle_id in dict.fromkeys(r["bundle_id"] for r in rows):
        if bundle_id in exact:
            out.append(exact[bundle_id])
            continue
        near = [
            i
            for i in fuzzy.get(bundle_id, [])
            if (fuzzy_names[i], total) not in own_lines
        ]
        if len(near) == 1:
            out.append(near[0])
    return out


def persist_excluded_atoms(
    db: DatabaseManager,
    atom_ids: Iterable[str],
    *,
    reason: str | None = None,
    dry_run: bool = False,
) -> PersistReport:
    """``persist_excluded`` for item atoms that have no fact item (any more).

    A line deleted from ``fact_items`` earlier, without a flag, is still an atom
    of its document; the re-collapse that would restore it can be told to leave
    it out by flagging the atom and its YAML line, keyed by the atom id.
    """
    report = PersistReport()
    values: dict[str, Any] = {"excluded": True}
    if reason:
        values["excluded_reason"] = reason
    edits: list[_LineEdit] = []
    for atom_id in dict.fromkeys(atom_ids):
        row = db.fetchone(
            "SELECT data FROM atoms WHERE id = ? AND atom_type = 'item'", (atom_id,)
        )
        if row is None:
            report.skipped.append((atom_id, "atom not found"))
            continue
        data = _load(row["data"])
        edits.append(
            _LineEdit(
                key=atom_id,
                atom_id=atom_id,
                values=dict(values),
                item_name=None,
                item_total=_num(data.get("total_price")),
            )
        )
    written = _apply_edits(db, edits, dry_run=dry_run)
    report.extend(written)
    if not dry_run:
        for atom_id, _why in written.skipped:
            _flag_atom(db, atom_id, values)
    return report


def _flag_atom(db: DatabaseManager, atom_id: str, values: Mapping[str, Any]) -> None:
    row = db.fetchone("SELECT data FROM atoms WHERE id = ?", (atom_id,))
    if row is None:
        return
    data = _load(row["data"])
    data.update(values)
    with db.transaction() as cur:
        cur.execute(
            "UPDATE atoms SET data = ? WHERE id = ?", (json.dumps(data), atom_id)
        )


# Fact fields persist_fact_fix can write, and the document key each is read from.
_FACT_FIX_KEYS = {
    "vendor": "vendor",
    "date": "date",
    "time": "time",
    "country": "country",
}


def persist_fact_fix(
    db: DatabaseManager,
    fact_id: str,
    field: str,
    value: str,
    *,
    dry_run: bool = False,
) -> PersistReport:
    """Write a fixed fact value (vendor, date, time or country) into the YAML.

    A fact is derived from its cloud's atoms, so a value that lives only on the
    ``facts`` row is lost on the next re-collapse or re-ingest. The document
    that carries the value is changed: its top-level key in the YAML and the
    matching atom, in one transaction with the new hash. Which document: the
    first of the cloud's documents (receipts before slips) whose patch alone
    makes a simulated collapse show ``value`` on the fact; else all patchable
    documents together (a cloud whose photos disagree on the vendor would lose
    its corroboration if one were renamed alone). Nothing is written when even
    that does not show the value; the report names the documents written, or
    why none could be.
    """
    from alibi.atoms.parser import parse_extraction

    report = PersistReport()
    key = _FACT_FIX_KEYS.get(field)
    if key is None:
        raise ValueError(f"not a fixable fact field: {field!r}")
    fact = db.fetchone("SELECT id, cloud_id FROM facts WHERE id = ?", (fact_id,))
    if fact is None or not fact["cloud_id"]:
        report.skipped.append((fact_id, "fact or cloud not found"))
        return report
    docs = db.fetchall(
        "SELECT DISTINCT d.id, d.yaml_path, d.yaml_hash, b.bundle_type "
        "FROM bundles b JOIN documents d ON d.id = b.document_id "
        "WHERE b.cloud_id = ?",
        (fact["cloud_id"],),
    )
    merchant = ("basket", "invoice")
    docs = sorted(docs, key=lambda d: (d["bundle_type"] not in merchant, d["id"]))
    reasons: list[str] = []
    patched: list[tuple[Any, Path, bytes, str, dict[str, dict[str, Any]]]] = []
    pending: dict[str, dict[str, Any]] = {}
    for doc in docs:
        got = _read_synced_yaml(doc)
        if isinstance(got, str):
            reasons.append(f"{doc['id'][:8]}: {got}")
            continue
        path, original, text, data = got
        try:
            new_text = set_top_scalars(text, {key: value})
            reparsed = yaml.safe_load(new_text)
        except (PatchError, yaml.YAMLError) as e:
            reasons.append(f"{doc['id'][:8]}: {e}")
            continue
        if reparsed != {**data, key: value}:
            reasons.append(f"{doc['id'][:8]}: top-level {key} cannot be set in place")
            continue
        updates = _fact_fix_atom_updates(
            db, doc["id"], field, reparsed, parse_extraction
        )
        if not updates:
            reasons.append(f"{doc['id'][:8]}: no atom carries {field}")
            continue
        patched.append((doc, path, original, new_text, updates))
    # The document whose patch alone makes the fact show the value is the one
    # that owns it; else the patchable documents together (the winning atom may
    # sit in one that cannot be patched, and then nothing is written).
    chosen = next(
        (
            [one]
            for one in patched
            if _collapse_shows(db, fact["cloud_id"], one[4], field, value)
        ),
        None,
    )
    if chosen is None:
        for one in patched:
            pending.update(one[4])
        if patched and _collapse_shows(db, fact["cloud_id"], pending, field, value):
            chosen = patched
        else:
            reasons.append("the fact would not show it")
    patched = chosen or []
    if not patched:
        report.skipped.append((fact_id, "; ".join(reasons) or "cloud has no document"))
        return report
    for doc, path, original, new_text, updates in patched:
        report.written.append(doc["id"])
        if dry_run:
            report.files += 1
        elif _write(db, doc, path, original, new_text.encode("utf-8"), updates):
            report.files += 1
        else:
            report.written.pop()
            report.skipped.append((doc["id"], "YAML write failed"))
    return report


def _fact_fix_atom_updates(
    db: DatabaseManager,
    document_id: str,
    field: str,
    raw: dict[str, Any],
    parse: Any,
) -> dict[str, dict[str, Any]]:
    """The document's atoms as the patched YAML would parse them, for ``field``."""
    parsed = parse(document_id, raw)
    atom_type = {"vendor": "vendor", "date": "datetime", "time": "datetime"}.get(
        field, ""
    )
    fresh: dict[str, Any] = {}
    for atom in parsed.atoms:
        if field == "country":
            if atom.data.get("country"):
                fresh = atom.data
                break
        elif atom.atom_type.value == atom_type:
            fresh = atom.data
            break
    out: dict[str, dict[str, Any]] = {}
    for row in db.fetchall(
        "SELECT id, atom_type, data FROM atoms WHERE document_id = ?", (document_id,)
    ):
        data = _load(row["data"])
        if field == "vendor" and row["atom_type"] == "vendor" and fresh.get("name"):
            data["name"] = fresh["name"]
        elif field in ("date", "time") and row["atom_type"] == "datetime":
            if not fresh.get("value"):
                continue
            data["value"] = fresh["value"]
        elif field == "country" and data.get("country") is not None:
            data["country"] = str(raw.get("country") or "")
        else:
            continue
        out[row["id"]] = data
    if field == "country" and not out:
        # No atom carries a country yet: the vendor atom takes it.
        for row in db.fetchall(
            "SELECT id, data FROM atoms WHERE document_id = ? "
            "AND atom_type = 'vendor'",
            (document_id,),
        ):
            data = _load(row["data"])
            data["country"] = str(raw.get("country") or "")
            out[row["id"]] = data
            break
    return out


def _collapse_shows(
    db: DatabaseManager,
    cloud_id: str,
    updates: Mapping[str, dict[str, Any]],
    field: str,
    value: str,
) -> bool:
    """True when collapsing the cloud with ``updates`` applied shows ``value``."""
    from alibi.clouds.collapse import try_collapse
    from alibi.db import v2_store
    from alibi.db.models import Cloud, CloudStatus

    bundles = v2_store.get_cloud_bundle_data(db, cloud_id)
    if not bundles:
        return False
    for bundle in bundles:
        for atom in bundle.get("atoms", []):
            if atom.get("id") in updates:
                atom["data"] = updates[atom["id"]]
    result = try_collapse(Cloud(id=cloud_id, status=CloudStatus.FORMING), bundles)
    fact = result.fact
    if not result.collapsed or fact is None:
        return False
    shown = {
        "vendor": fact.vendor,
        "date": fact.event_date.isoformat() if fact.event_date else None,
        "time": fact.event_time,
        "country": fact.country,
    }[field]
    if field == "time" and shown and len(str(shown)) > len(value):
        return str(shown).startswith(value)
    return str(shown or "") == str(value)


# ---------------------------------------------------------------------------
# Locating lines
# ---------------------------------------------------------------------------


def _fetch_items(db: DatabaseManager, ids: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        marks = ",".join("?" for _ in chunk)
        for row in db.fetchall(
            "SELECT id, atom_id, name, total_price, brand, category, "
            "comparable_name, category_path "
            f"FROM fact_items WHERE id IN ({marks})",  # nosec B608
            tuple(chunk),
        ):
            out[row["id"]] = row
    return out


def _items_key(data: dict[str, Any]) -> str:
    """The list the parser reads: ``line_items``, else ``items``."""
    return "line_items" if data.get("line_items") else "items"


def _locate(
    db: DatabaseManager,
    document_id: str,
    data: dict[str, Any],
    match_totals: Mapping[str, Decimal | None],
    edits: Mapping[str, _LineEdit] | None = None,
) -> dict[str, int | str]:
    """Map each atom id to its line index in the YAML, or to a skip reason.

    Atoms written since ``line_index`` existed carry it; the line must still
    look like the atom (same or close name, or same total). An older atom is
    matched by name (the parser's reading of each line): a name on exactly one
    line, else the one of those lines with the atom's total. A name is also
    tried as the fact item now spells it (``edits[atom_id].item_name``), since
    a person may have renamed the item after ingest. When several lines are
    identical (the same product bought twice), they are interchangeable, and
    each atom takes the first one not yet taken. A name no line has (respelled
    at ingest from history) falls back to the lines with the atom's total and
    quantity whose name is close (a modifier line such as "no sour cream" never
    counts). Of several such lines the atom's barcode, unit quantity, unit,
    unit price and tax rate pick the one that agrees; atoms that are
    indistinguishable (same lines, same values to write) take the lines in
    order, since the pairing changes nothing that is written. As a last step an
    atom whose name shares a word with exactly one still-unclaimed line of the
    same total and quantity takes it. Insertion order is not used: on prod it
    does not follow the YAML order. A line held by another item atom of the
    document (by its ``line_index`` or earlier in this call) is never given to
    a second atom.
    """
    edits = edits or {}
    lines = data.get(_items_key(data)) or []
    parsed: dict[int, dict[str, Any]] = {}
    for i, raw in enumerate(lines):
        if not isinstance(raw, dict):
            continue
        atom = _parse_item_atom(document_id, raw, "EUR", None, {})
        if atom is not None:
            parsed[i] = atom.data

    def key(d: dict[str, Any]) -> str:
        return str(d.get("name") or "").strip().casefold()

    def bare(i: int) -> dict[str, Any]:
        return {k: v for k, v in lines[i].items() if k not in _WRITTEN_KEYS}

    def total_of(aid: str, ad: dict[str, Any]) -> Decimal | None:
        hint = match_totals.get(aid)
        return _num(hint if hint is not None else ad.get("total_price"))

    def names_of(aid: str, ad: dict[str, Any]) -> list[str]:
        out = [key(ad)]
        edit = edits.get(aid)
        alt = str(edit.item_name or "").strip().casefold() if edit else ""
        if alt and alt not in out:
            out.append(alt)
        return [n for n in out if n]

    def totals_of(aid: str, ad: dict[str, Any]) -> list[Decimal]:
        out = [total_of(aid, ad)]
        edit = edits.get(aid)
        if edit is not None and edit.item_total is not None:
            out.append(edit.item_total)
        return [t for t in dict.fromkeys(out) if t is not None]

    atom_data: dict[str, dict[str, Any]] = {}
    taken: dict[int, str] = {}
    for row in db.fetchall(
        "SELECT id, data FROM atoms WHERE document_id = ? AND atom_type = 'item'",
        (document_id,),
    ):
        ad = _load(row["data"])
        atom_data[row["id"]] = ad
        idx = ad.get("line_index")
        if isinstance(idx, int):
            taken.setdefault(idx, row["id"])

    out: dict[str, int | str] = {}
    pending: list[str] = []
    for aid in sorted(match_totals):
        if aid not in atom_data:
            out[aid] = "atom not found"
            continue
        ad = atom_data[aid]
        idx = ad.get("line_index")
        if not isinstance(idx, int):
            pending.append(aid)
        elif idx not in parsed:
            out[aid] = "line_index outside the YAML list"
        elif not (
            _close(key(ad), key(parsed[idx]))
            or total_of(aid, ad) == _num(parsed[idx].get("total_price"))
        ):
            out[aid] = "line_index does not match the YAML line"
        else:
            out[aid] = idx

    def candidates(aid: str) -> list[int]:
        """Lines this atom may be: its name, a close name, then the item's name.

        The name the fact item has now (a person may have renamed it) is tried
        only when the atom's own name finds nothing.
        """
        ad = atom_data[aid]
        totals = totals_of(aid, ad)
        spellings = [[key(ad)]]
        alt = names_of(aid, ad)[1:]
        if alt:
            spellings.append(alt)
        for names in spellings:
            names = [n for n in names if n]
            hits = [i for i, pd in parsed.items() if key(pd) in names]
            if len(hits) > 1:
                hits = [i for i in hits if _num(parsed[i].get("total_price")) in totals]
            if hits:
                return hits
            if not totals:
                continue
            # Ingest may respell a name from history ("KAPPOTA-CARROTS A PER"
            # became "Carrots A per"): lines with the same total and quantity
            # whose name is close. A missing total is no evidence.
            hits = [
                i
                for i, pd in parsed.items()
                if _num(pd.get("total_price")) in totals
                and _num(pd.get("quantity")) == _num(ad.get("quantity"))
                and not _is_modifier(key(pd))
                and any(_close(n, key(pd)) for n in names)
            ]
            if hits:
                return hits
        return []

    claims: dict[int, list[str]] = {}
    several: dict[str, list[int]] = {}
    nameless: list[str] = []
    for aid in pending:
        hits = candidates(aid)
        if len(hits) > 1 and all(bare(i) == bare(hits[0]) for i in hits):
            free = [i for i in hits if i not in taken]
            if not free:
                out[aid] = "more items than identical lines"
                continue
            out[aid] = free[0]
            taken[free[0]] = aid
        elif len(hits) == 1 and hits[0] in taken:
            out[aid] = "line taken by another item"
        elif len(hits) == 1:
            claims.setdefault(hits[0], []).append(aid)
        elif hits:
            several[aid] = [i for i in hits if i not in taken]
        else:
            nameless.append(aid)

    # Several different lines fit: indistinguishable atoms (same candidate
    # lines, same values to write) take them in order; otherwise the atom's own
    # barcode, unit and price details pick the line that agrees.
    groups: dict[tuple[tuple[int, ...], str], list[str]] = {}
    for aid, free in several.items():
        edit = edits.get(aid)
        sig = repr((sorted(edit.values.items()), edit.confirm)) if edit else ""
        groups.setdefault((tuple(sorted(free)), sig), []).append(aid)
    for (free_lines, _sig), aids in groups.items():
        agree = {
            aid: [i for i in free_lines if _agrees(atom_data[aid], parsed[i])]
            for aid in aids
        }
        own = all(len(found) == 1 for found in agree.values())
        pairs: list[tuple[str, int]] = []
        if own and len({found[0] for found in agree.values()}) == len(aids):
            # Each atom's own details name a different line.
            pairs = [(aid, agree[aid][0]) for aid in aids]
        elif len(aids) > 1 and len(aids) == len(free_lines):
            # Indistinguishable: they take the lines in order.
            pairs = list(zip(sorted(aids), free_lines))
        for aid, i in pairs:
            claims.setdefault(i, []).append(aid)
        for aid in aids:
            if not pairs:
                out[aid] = "ambiguous line" if free_lines else "line not found"

    # A name nothing in the YAML resembles: the one still-unclaimed line with
    # the same total and quantity that shares a word with it, if no other atom
    # of the document is the better owner of that line.
    for aid in nameless:
        ad = atom_data[aid]
        totals = totals_of(aid, ad)
        words: set[str] = set()
        for n in names_of(aid, ad):
            words |= _words(n)
        weak = [
            i
            for i, pd in parsed.items()
            if totals
            and i not in taken
            and i not in claims
            and _num(pd.get("total_price")) in totals
            and _num(pd.get("quantity")) == _num(ad.get("quantity"))
            and not _is_modifier(key(pd))
            and words & _words(key(pd))
            and not _owned_by_other(aid, pd, atom_data)
        ]
        if len(weak) == 1:
            claims.setdefault(weak[0], []).append(aid)
        else:
            out[aid] = "ambiguous line" if weak else "line not found"

    # Two atoms claiming one line by name: neither can be told from the other
    # (one was respelled to the other's name), so neither is written.
    for i, aids in claims.items():
        for aid in aids:
            out[aid] = i if len(aids) == 1 else "ambiguous line"
    return out


def _close(a: str, b: str) -> bool:
    """Names close enough to be one line respelled, or one cut short."""
    if not a or not b:
        return False
    if a.startswith(b) or b.startswith(a):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.75


def same_product(a: str, b: str) -> bool:
    """Names of one product read twice: close, and no word of either one extra.

    Stricter than ``_close`` (no prefix match): "Organic Milk 1L" and "Organic
    Milk Chocolate" are close, but the second adds the word "chocolate", so a
    value confirmed for the first must not move to the second.
    """
    if not a or not b:
        return False
    if a == b:
        return True
    if SequenceMatcher(None, a, b).ratio() < 0.75:
        return False
    wa, wb = _words(a), _words(b)
    for word in wa ^ wb:
        rest = b.split() if word in wa else a.split()
        if not any(SequenceMatcher(None, word, r).ratio() >= 0.75 for r in rest):
            return False
    return True


# A line that only modifies the line before it ("no sour cream", "extra
# cheese"): it is no product, so a stamp never goes there.
_MODIFIER = re.compile(r"^(no|without|with|extra|add|sans|avec)\s", re.IGNORECASE)


def _is_modifier(name: str) -> bool:
    return bool(_MODIFIER.match(name.strip()))


_WORD = re.compile(r"[^\W\d_]{4,}")


def _words(name: str) -> set[str]:
    """The words of a name that carry meaning (four letters or more)."""
    return set(_WORD.findall(name.casefold()))


# What an item atom and its YAML line must not disagree on when two lines of
# one product are told apart: details a person never edits through a
# confirmation (unlike brand or category).
_DETAIL_KEYS = ("barcode", "unit_quantity", "unit_raw", "unit_price", "tax_rate")


def _agrees(atom: dict[str, Any], line: dict[str, Any]) -> bool:
    """False when atom and line both state a detail and the details differ."""
    for name in _DETAIL_KEYS:
        a, b = atom.get(name), line.get(name)
        if a in (None, "") or b in (None, ""):
            continue
        if name in ("barcode", "unit_raw"):
            if str(a).strip().casefold() != str(b).strip().casefold():
                return False
        elif _dec(a) != _dec(b):
            return False
    return True


def _dec(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value)).normalize()
    except Exception:
        return None


def _owned_by_other(
    aid: str, line: dict[str, Any], atoms: dict[str, dict[str, Any]]
) -> bool:
    """True when another atom of the document reads like this line."""
    name = str(line.get("name") or "").strip().casefold()
    for other, od in atoms.items():
        if other == aid:
            continue
        oname = str(od.get("name") or "").strip().casefold()
        if oname == name:
            return True
        if _num(od.get("total_price")) == _num(line.get("total_price")) and _close(
            oname, name
        ):
            return True
    return False


# Keys this module writes on a line; ignored when comparing duplicate lines.
_WRITTEN_KEYS = (
    "confirmed",
    "category_path",
    "comparable_name",
    "reconciled_from",
    "excluded",
    "excluded_reason",
)


def _num(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"))
    except Exception:
        return None


def _load(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw)
    except TypeError, ValueError:
        return {}
    return out if isinstance(out, dict) else {}


# ---------------------------------------------------------------------------
# Applying edits, one YAML file at a time
# ---------------------------------------------------------------------------


def _apply_edits(
    db: DatabaseManager, edits: list[_LineEdit], *, dry_run: bool
) -> PersistReport:
    report = PersistReport()
    if not edits:
        return report
    docs: dict[str, list[_LineEdit]] = {}
    doc_rows: dict[str, Any] = {}
    for edit in edits:
        row = db.fetchone(
            "SELECT d.id, d.yaml_path, d.yaml_hash FROM atoms a "
            "JOIN documents d ON d.id = a.document_id WHERE a.id = ?",
            (edit.atom_id,),
        )
        if row is None:
            report.skipped.append((edit.key, "no document for the atom"))
            continue
        docs.setdefault(row["id"], []).append(edit)
        doc_rows[row["id"]] = row
    for doc_id, doc_edits in docs.items():
        report.extend(_apply_to_document(db, doc_rows[doc_id], doc_edits, dry_run))
    return report


def _apply_to_document(
    db: DatabaseManager, doc: Any, edits: list[_LineEdit], dry_run: bool
) -> PersistReport:
    report = PersistReport()

    def skip_all(reason: str) -> PersistReport:
        report.skipped.extend((e.key, reason) for e in edits)
        return report

    if not doc["yaml_path"]:
        return skip_all("document has no YAML")
    path = Path(doc["yaml_path"])
    try:
        original = path.read_bytes()
    except OSError:
        return skip_all("YAML not found")
    if not doc["yaml_hash"]:
        return skip_all("no stored YAML hash")
    if hashlib.sha256(original).hexdigest() != doc["yaml_hash"]:
        return skip_all("YAML has edits not yet ingested")
    try:
        text = original.decode("utf-8")
        data = yaml.safe_load(text)
    except UnicodeDecodeError, yaml.YAMLError:
        return skip_all("YAML unreadable")
    if not isinstance(data, dict):
        return skip_all("YAML unreadable")

    where = _locate(
        db,
        doc["id"],
        data,
        {e.atom_id: e.match_total for e in edits},
        {e.atom_id: e for e in edits},
    )
    key = _items_key(data)
    patches: dict[int, dict[str, Any]] = {}
    placed: list[tuple[_LineEdit, int]] = []
    for edit in edits:
        idx = where.get(edit.atom_id, "line not found")
        if isinstance(idx, str):
            report.skipped.append((edit.key, idx))
            continue
        line = data[key][idx]
        sets = patches.setdefault(idx, {})
        sets.update(edit.values)
        if edit.confirm:
            listed = sets.get("confirmed", line.get("confirmed"))
            merged = [f for f in _as_list(listed) if f in CONFIRMABLE_FIELDS]
            merged += [f for f in edit.confirm if f not in merged]
            sets["confirmed"] = merged
        placed.append((edit, idx))
    if not placed:
        return report
    # Drop sets that change nothing, so a repeat confirm is a no-op.
    for idx in list(patches):
        line = data[key][idx]
        patches[idx] = {k: v for k, v in patches[idx].items() if line.get(k) != v}
        if not patches[idx]:
            del patches[idx]

    expected = _expected(text, key, patches)
    if patches:
        try:
            new_text = patch_line_items(text, key, patches, data)
        except PatchError as e:
            reason = f"YAML has comments and cannot be edited in place: {e}"
            new_text = ""
            if not _has_comments(text):
                new_text = _dump(expected, crlf="\r\n" in text)
                reason = "YAML could not be rewritten safely"
            if not new_text or not _verify(new_text, text, key, patches):
                report.skipped.extend((e2.key, reason) for e2, _i in placed)
                return report

    report.written.extend(e.key for e, _i in placed)
    if dry_run:
        report.files += 1 if patches else 0
        return report

    atom_updates = _atom_updates(db, placed, expected[key])
    if not patches:
        with db.transaction() as cur:
            for atom_id, adata in atom_updates.items():
                cur.execute(
                    "UPDATE atoms SET data = ? WHERE id = ?",
                    (json.dumps(adata), atom_id),
                )
        return report
    if not _write(db, doc, path, original, new_text.encode("utf-8"), atom_updates):
        report.written = [
            k for k in report.written if k not in {e.key for e, _ in placed}
        ]
        report.skipped.extend((e.key, "YAML write failed") for e, _i in placed)
        return report
    report.files += 1
    return report


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _atom_updates(
    db: DatabaseManager, placed: list[tuple[_LineEdit, int]], lines: list[Any]
) -> dict[str, dict[str, Any]]:
    """The item atoms as the parser would now read their lines.

    A re-collapse (reconcile, a fact correction) rebuilds the items from the
    atoms, so the atoms carry the line index and the confirmed values too.
    """
    out: dict[str, dict[str, Any]] = {}
    for edit, idx in placed:
        row = db.fetchone("SELECT data FROM atoms WHERE id = ?", (edit.atom_id,))
        if row is None:
            continue
        adata = out.get(edit.atom_id) or _load(row["data"])
        adata["line_index"] = idx
        for name in ("excluded", "excluded_reason"):
            if name in edit.values:
                adata[name] = edit.values[name]
        line = lines[idx]
        for name in ("brand", "category"):
            if name in edit.values:
                val = line.get(name)
                if val:
                    adata[name] = val.strip().title() if name == "category" else val
                else:
                    adata.pop(name, None)
        confirmed = _parse_confirmed(line, adata, str(adata.get("name") or ""))
        if confirmed:
            adata["confirmed"] = confirmed
        out[edit.atom_id] = adata
    return out


def _write(
    db: DatabaseManager,
    doc: Any,
    path: Path,
    original: bytes,
    new_bytes: bytes,
    atom_updates: dict[str, dict[str, Any]],
    in_tx: Callable[[Any], None] | None = None,
) -> bool:
    """Swap in the new YAML and record its hash and the atoms, together.

    ``in_tx`` runs more statements in the same transaction (given its cursor);
    if it raises, nothing is written and the YAML is left as it was.
    """
    target = path.resolve()  # a symlinked YAML keeps its link
    new_hash = hashlib.sha256(new_bytes).hexdigest()
    tmp: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        tmp = Path(tmp_name)
        with os.fdopen(fd, "wb") as f:
            f.write(new_bytes)
        shutil.copymode(target, tmp)
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ? WHERE yaml_path = ? AND yaml_hash = ?",
                (new_hash, doc["yaml_path"], doc["yaml_hash"]),
            )
            for atom_id, adata in atom_updates.items():
                cur.execute(
                    "UPDATE atoms SET data = ? WHERE id = ?",
                    (json.dumps(adata), atom_id),
                )
            if in_tx is not None:
                in_tx(cur)
            if target.read_bytes() != original:
                raise OSError("YAML changed while it was being written")
            os.replace(tmp, target)
            tmp = None
    except OSError as e:
        logger.warning("Cannot write confirmed values to %s: %s", path, e)
        return False
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    logger.info("Wrote item fixes to %s", path)
    try:
        from alibi.mycelium.yaml_versioning import get_yaml_versioner

        get_yaml_versioner().track(target)
    except Exception as ve:
        logger.debug("YAML git tracking skipped: %s", ve)
    return True


def _dump(data: dict[str, Any], *, crlf: bool) -> str:
    out = yaml.dump(
        data, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120
    )
    return out.replace("\n", "\r\n") if crlf else out


_COMMENT = re.compile(r"(^|\s)#")


def _has_comments(text: str) -> bool:
    """True when any line may hold a comment (conservative: ' #' in a value counts)."""
    return any(_COMMENT.search(line) for line in text.splitlines())


def _read_synced_yaml(
    doc: Any,
) -> tuple[Path, bytes, str, dict[str, Any]] | str:
    """The document's YAML as (path, bytes, text, data), or the reason it is unusable."""
    if not doc["yaml_path"]:
        return "document has no YAML"
    path = Path(doc["yaml_path"])
    try:
        original = path.read_bytes()
    except OSError:
        return "YAML not found"
    if not doc["yaml_hash"]:
        return "no stored YAML hash"
    if hashlib.sha256(original).hexdigest() != doc["yaml_hash"]:
        return "YAML has edits not yet ingested"
    try:
        text = original.decode("utf-8")
        data = yaml.safe_load(text)
    except UnicodeDecodeError, yaml.YAMLError:
        return "YAML unreadable"
    if not isinstance(data, dict):
        return "YAML unreadable"
    return path, original, text, data


def rewrite_line_items(
    db: DatabaseManager,
    document_id: str,
    new_items: list[dict[str, Any]],
    *,
    top: Mapping[str, str] | None = None,
    in_tx: Callable[[Any], None] | None = None,
) -> tuple[bool, str]:
    """Replace the document's whole line-item list in its YAML, as text.

    Only the list's block (and the single-line top-level scalars in ``top``)
    changes; comments and formatting elsewhere stay. The new file's hash is
    stored in the same transaction as ``in_tx``'s statements (a re-extraction
    swaps the item atoms there), so the DB, the YAML and the hash agree or
    nothing changes. Returns ``(True, "")`` or ``(False, reason)``; a document
    whose YAML holds edits not yet ingested is refused.
    """
    doc = db.fetchone(
        "SELECT id, yaml_path, yaml_hash FROM documents WHERE id = ?", (document_id,)
    )
    if doc is None:
        return False, "document not found"
    got = _read_synced_yaml(doc)
    if isinstance(got, str):
        return False, got
    path, original, text, data = got
    key = "items" if "items" in data and "line_items" not in data else "line_items"
    try:
        new_text = replace_block(text, key, new_items, top or {})
    except PatchError as e:
        return False, f"YAML could not be rewritten safely: {e}"
    expected = {**data, key: yaml.safe_load(yaml.safe_dump(new_items)) or []}
    expected.update(top or {})
    try:
        reparsed = yaml.safe_load(new_text)
    except yaml.YAMLError:
        return False, "YAML could not be rewritten safely: result unreadable"
    if reparsed != expected:
        return False, "YAML could not be rewritten safely: result differs"
    if not _write(db, doc, path, original, new_text.encode("utf-8"), {}, in_tx):
        return False, "YAML write failed"
    return True, ""


def replace_block(
    text: str, key: str, new_items: list[dict[str, Any]], top: Mapping[str, str]
) -> str:
    """``text`` with the top-level list ``key`` replaced by ``new_items``.

    Everything outside the list's own lines is kept byte for byte, except the
    single-line top-level scalars named in ``top`` (set in place, or added at
    the end). Raises PatchError when the list's block cannot be delimited.
    """
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    head = re.compile(rf"^{re.escape(key)}:\s*(\[\s*\]|#.*)?$")
    dumped = yaml.dump(
        {key: new_items},
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
        width=120,
    )
    block = (dumped if new_items else f"{key}: []\n").replace("\n", eol)
    start = next((i for i, ln in enumerate(lines) if head.match(_body(ln))), None)
    if start is None:
        if re.search(rf"^{re.escape(key)}:", text, re.MULTILINE):
            raise PatchError(f"top-level {key} is not a plain block list")
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += eol
        lines.append(block)
    else:
        last = start  # the block's last content line
        for i in range(start + 1, len(lines)):
            if _is_blank_or_comment(lines[i]):
                continue
            body = _body(lines[i])
            if body.startswith(" ") or re.match(r"^-(\s|$)", body):
                last = i
                continue
            break
        end = last + 1
        lines[start:end] = [block]
    return set_top_scalars("".join(lines), top or {})


def set_top_scalars(text: str, values: Mapping[str, Any]) -> str:
    """``text`` with each top-level single-line scalar in ``values`` set.

    An existing ``key: value`` line is replaced in place (a trailing comment
    is kept), a missing key is appended at the end. Nothing else changes. The
    caller verifies the result by parsing it back.
    """
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    for name, value in values.items():
        line = _render(name, value) + eol
        pat = re.compile(rf"^{re.escape(name)}:(?:[^\S\n]+|$)(?P<rest>.*)$")
        at = next((i for i, ln in enumerate(lines) if pat.match(_body(ln))), None)
        found = pat.match(_body(lines[at])) if at is not None else None
        if at is not None and found is not None:
            comment = ""
            rest = found.group("rest")
            m = _TRAILING_COMMENT.search(rest)
            if m and "'" not in rest and '"' not in rest:
                comment = m.group(0)
            lines[at] = _body(line) + comment + eol
        else:
            if lines and not lines[-1].endswith(("\n", "\r")):
                lines[-1] += eol
            lines.append(line)
    return "".join(lines)


# ---------------------------------------------------------------------------
# Text patch of line-item blocks
# ---------------------------------------------------------------------------

_KEY = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)[^\S\n]*:(?=\s|$)")
_TRAILING_COMMENT = re.compile(r"\s+#[^'\"]*$")


def _render(key: str, value: Any) -> str:
    """``key: value`` on one line; a list or mapping in flow style."""
    out = yaml.safe_dump(
        value,
        default_flow_style=True,
        allow_unicode=True,
        sort_keys=False,
        width=4096,
    )
    if out.endswith("\n...\n"):  # a bare scalar ends its document
        out = out[: -len("\n...\n")]
    out = out.rstrip("\n")
    if "\n" in out:
        raise PatchError(f"{key} does not fit on one line")
    return f"{key}: {out}"


def _body(line: str) -> str:
    return line.rstrip("\r\n")


def _eol(line: str) -> str:
    return line[len(_body(line)) :] or "\n"


def _is_blank_or_comment(line: str) -> bool:
    s = _body(line).strip()
    return not s or s.startswith("#")


def patch_line_items(
    text: str, key: str, patches: dict[int, dict[str, Any]], data: dict[str, Any]
) -> str:
    """Set ``patches[i]`` on item ``i`` of the top-level list ``key`` in ``text``.

    Only the lines of the patched items change: an existing key's line (and
    its continuation lines) is replaced, a new key is added after the item's
    last line. The result must parse to ``data`` with the patches applied.
    Raises PatchError otherwise.
    """
    lines = text.splitlines(keepends=True)
    head = re.compile(rf"^{re.escape(key)}:\s*(#.*)?$")
    try:
        start = next(i for i, ln in enumerate(lines) if head.match(_body(ln)))
    except StopIteration:
        raise PatchError(f"no top-level {key}:") from None

    # Entries of the block sequence under the key.
    indent: str | None = None
    entries: list[int] = []
    end = len(lines)
    for i in range(start + 1, len(lines)):
        body = _body(lines[i])
        if _is_blank_or_comment(lines[i]):
            continue
        if indent is None:
            m = re.match(r"^(\s*)-(\s|$)", body)
            if not m:
                raise PatchError(f"{key} is not a block sequence")
            indent = m.group(1)
        if re.match(rf"^{re.escape(indent)}-(\s|$)", body):
            entries.append(i)
            continue
        if len(body) - len(body.lstrip(" ")) <= len(indent):
            end = i
            break
    if indent is None:
        raise PatchError(f"{key} is empty")
    expected_items = data.get(key) or []
    if len(entries) != len(expected_items):
        raise PatchError("item count differs from the parsed YAML")

    item_col = len(indent) + 2
    out = list(lines)
    # Patch from the last item up, so earlier line numbers stay valid.
    for idx in sorted(patches, reverse=True):
        first = entries[idx]
        last_bound = entries[idx + 1] if idx + 1 < len(entries) else end
        span = list(range(first, last_bound))
        while len(span) > 1 and _is_blank_or_comment(out[span[-1]]):
            span.pop()
        key_lines: dict[str, int] = {}
        value_at: dict[int, int] = {}
        for i in span:
            body = _body(out[i])
            if i == first:
                if not body.startswith(indent + "- ") and body != indent + "-":
                    raise PatchError("item does not start with '- '")
                content = body[item_col:]
            elif body.startswith(" " * item_col) and len(body) > item_col:
                content = body[item_col:]
                if content[:1] == " ":
                    continue
            else:
                continue
            m = _KEY.match(content)
            if m:
                key_lines[m.group("key")] = i
                value_at[i] = item_col + m.end()
            elif i == first and content:
                raise PatchError("item is not a block mapping")
        ordered = sorted(key_lines.values())
        inserts: list[str] = []
        for field_name, value in patches[idx].items():
            rendered = _render(field_name, value)
            if field_name in key_lines:
                i = key_lines[field_name]
                nxt = [j for j in ordered if j > i]
                stop = nxt[0] if nxt else span[-1] + 1
                body = _body(out[i])
                prefix = body[:item_col]
                rest = body[value_at[i] :]
                comment = ""
                m = _TRAILING_COMMENT.search(rest)
                if m and "'" not in rest and '"' not in rest:
                    comment = m.group(0)
                out[i] = prefix + rendered + comment + _eol(out[i])
                for j in range(i + 1, stop):
                    if not _is_blank_or_comment(out[j]):
                        out[j] = ""  # continuation of the replaced value
            else:
                inserts.append(rendered)
        if inserts:
            at = span[-1]
            eol = "\r\n" if "\r\n" in text else "\n"
            if out[at] and not out[at].endswith(("\n", "\r")):
                out[at] = out[at] + eol
            out[at] = out[at] + "".join(" " * item_col + r + eol for r in inserts)
    new_text = "".join(out)
    if not _verify(new_text, text, key, patches):
        raise PatchError("patched YAML does not round-trip")
    return new_text


def _expected(
    text: str, key: str, patches: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """The original data with the patches applied, each item its own mapping.

    Loaded afresh and copied item by item, so a YAML alias shared by two
    items (``- &a {...}`` then ``- *a``) cannot carry a patch to both.
    """
    data = yaml.safe_load(text)
    items = [dict(x) if isinstance(x, dict) else x for x in data.get(key) or []]
    for idx, sets in patches.items():
        items[idx].update(copy.deepcopy(sets))
    return {**data, key: items}


def _verify(
    new_text: str, text: str, key: str, patches: dict[int, dict[str, Any]]
) -> bool:
    """True when ``new_text`` reads as ``text`` with exactly the patches applied."""
    try:
        parsed = yaml.safe_load(new_text)
    except yaml.YAMLError:
        return False
    return bool(parsed == _expected(text, key, patches))
