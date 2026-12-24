"""Merge-preserving re-extraction for under-extracted facts.

Re-runs Stage-3 LLM structuring on a document's CACHED OCR text
(``documents.raw_extraction['raw_text']`` -- NEVER re-OCR) to recover line
items the original local pass missed, then splices the richer items into the
EXISTING fact via :func:`alibi.clouds.correction.recollapse_cloud`.

Why this is safe (merge-preserving):

* ``recollapse_cloud`` regenerates the fact from the cloud's *existing* bundles
  -- it does NOT re-run cloud formation. So a reconciled ``vendor_key`` and any
  multi-document membership (a receipt collapsed with its payment slip) survive;
  the fact is never re-split into a new cloud.
* Only ITEM atoms are swapped. Vendor / amount / date atoms are left untouched,
  so the ``vendor_key`` derivation in collapse is identical by construction.

The plain ``lt reingest`` path cannot be used here: it calls
``cleanup_document`` + full cloud re-formation, which can scatter the bundle
into a new cloud and discard the manual reconciliation.

Dry-run (the default) still calls the structurer so the projected item delta is
real, but performs no DB or YAML mutation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

from alibi.atoms.parser import _parse_item_atom, _parse_vat_analysis
from alibi.clouds.correction import recollapse_cloud
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager
from alibi.db.models import Atom, BundleAtomRole
from alibi.enrichment.coverage import item_coverage_report
from alibi.extraction.yaml_cache import drop_owner_only_keys
from alibi.normalizers.currency import normalize_currency
from alibi.services import confirmed_fields

logger = logging.getLogger(__name__)

# Stage-3 structurer signature: (raw_text, doc_type) -> extraction dict.
# Injectable so tests can supply a deterministic stub instead of calling Gemini.
Structurer = Callable[[str, str], dict[str, Any]]

# Bundle types that carry line items (a payment slip never should).
_ITEM_BUNDLE_TYPES = ("basket", "invoice")


@dataclass
class DocReextract:
    """Per-document outcome inside a single fact re-extraction."""

    document_id: str
    bundle_id: str
    items_before: int = 0
    items_after: int = 0
    skipped: str | None = None
    # Confirmed lines of the replaced atoms: how many reappear on a new line
    # (with the stamp and the values), and the names of those that found none.
    confirmed_carried: int = 0
    confirmed_lost: list[str] = field(default_factory=list)
    applied: bool = False
    yaml_synced: bool = False


@dataclass
class ReextractResult:
    """Outcome of re-extracting one fact."""

    fact_id: str
    cloud_id: str | None = None
    vendor: str | None = None
    vendor_key_before: str | None = None
    vendor_key_after: str | None = None
    total: float = 0.0
    item_sum_before: float = 0.0
    item_sum_after: float = 0.0
    items_before: int = 0
    items_after: int = 0
    coverage_before: float = 0.0
    coverage_after: float = 0.0
    new_fact_id: str | None = None
    documents: list[DocReextract] = field(default_factory=list)
    would_change: bool = False
    applied: bool = False
    error: str | None = None
    # Documents whose item atoms changed but whose YAML was not rewritten
    # (--no-yaml-sync): the YAML is another reading until it is synced.
    unsynced: list[str] = field(default_factory=list)

    @property
    def vendor_key_preserved(self) -> bool:
        """True when the reconciled vendor_key is unchanged after re-collapse."""
        return self.vendor_key_before == self.vendor_key_after


def _default_structurer(raw_text: str, doc_type: str) -> dict[str, Any]:
    """Production structurer: Gemini Stage-3 over cached OCR text."""
    from alibi.extraction.gemini_structurer import structure_ocr_text_gemini

    return structure_ocr_text_gemini(raw_text, doc_type=doc_type)


def select_queue(
    db: DatabaseManager,
    queue: str = "partial",
    limit: int = 5,
    threshold_pct: float = 92.0,
) -> list[Any]:
    """Pick the worst under-extracted facts as a re-extraction work-list.

    ``queue``:
        * ``partial``  -- facts WITH some items but below threshold (items short).
        * ``item-less`` -- facts with a total but zero items.
        * ``all``      -- everything below threshold, worst first.

    Returns ItemCoverageRow objects, lowest coverage first.
    """
    report = item_coverage_report(db, threshold_pct=threshold_pct, worst_limit=10_000)
    rows = list(report.worst)
    q = queue.replace("_", "-").lower()
    if q == "partial":
        rows = [r for r in rows if r.n_items > 0]
    elif q in ("item-less", "itemless", "no-items"):
        rows = [r for r in rows if r.n_items == 0]
    # "all" -> keep every below-threshold row
    rows.sort(key=lambda r: r.coverage_pct)
    return rows[:limit]


def _fact_coverage(
    db: DatabaseManager, fact_id: str
) -> tuple[int, float, float, float]:
    """Return (n_items, item_sum, total, coverage_pct) for one fact."""
    row = db.fetchone(
        "SELECT f.total_amount AS total, COUNT(fi.id) AS n_items, "
        "COALESCE(SUM(fi.total_price), 0) AS item_sum "
        "FROM facts f LEFT JOIN fact_items fi ON fi.fact_id = f.id "
        "WHERE f.id = ? GROUP BY f.id",
        (fact_id,),
    )
    if not row:
        return 0, 0.0, 0.0, 0.0
    total = float(row["total"] or 0)
    item_sum = float(row["item_sum"] or 0)
    n_items = int(row["n_items"] or 0)
    cov = (item_sum / total * 100.0) if total else 0.0
    return n_items, round(item_sum, 2), round(total, 2), round(cov, 1)


def _item_bundles(db: DatabaseManager, cloud_id: str) -> list[Any]:
    """Item-bearing bundles (basket/invoice) in a cloud, with document ids."""
    placeholders = ",".join("?" for _ in _ITEM_BUNDLE_TYPES)
    return db.fetchall(
        f"SELECT b.id AS bundle_id, b.document_id, b.bundle_type "
        f"FROM bundles b WHERE b.cloud_id = ? "
        f"AND b.bundle_type IN ({placeholders})",
        (cloud_id, *_ITEM_BUNDLE_TYPES),
    )


def _doc_extraction(
    db: DatabaseManager, document_id: str
) -> tuple[dict[str, Any] | None, str | None]:
    """Load a document's cached extraction dict and its yaml_path."""
    row = db.fetchone(
        "SELECT raw_extraction, yaml_path FROM documents WHERE id = ?",
        (document_id,),
    )
    if not row or not row["raw_extraction"]:
        return None, None
    data = row["raw_extraction"]
    if isinstance(data, str):
        data = json.loads(data)
    return data, row["yaml_path"]


def _count_item_atoms(db: DatabaseManager, bundle_id: str) -> int:
    """Count BASKET_ITEM atoms linked to a bundle, not counting removed lines."""
    row = db.fetchone(
        "SELECT COUNT(*) AS n FROM bundle_atoms ba JOIN atoms a ON a.id = ba.atom_id "
        "WHERE ba.bundle_id = ? AND ba.role = ? "
        "AND COALESCE(json_extract(a.data, '$.excluded'), 0) != 1",
        (bundle_id, BundleAtomRole.BASKET_ITEM.value),
    )
    return int(row["n"]) if row else 0


def _build_item_atoms(
    document_id: str,
    line_items: list[dict[str, Any]],
    currency: str,
    language: str | None,
    raw_text: str,
) -> list[tuple[int, Atom]]:
    """Parse re-extracted line items into normalized ITEM atoms.

    Each atom comes with the index of its line in ``line_items`` and carries it
    as ``line_index``, so a value confirmed later is written to the right line
    of the YAML (``alibi/services/confirmed_fields.py``).
    """
    vat_mapping = _parse_vat_analysis(raw_text or "")
    atoms: list[tuple[int, Atom]] = []
    for index, raw_item in enumerate(line_items):
        if not isinstance(raw_item, dict):
            continue
        atom = _parse_item_atom(document_id, raw_item, currency, language, vat_mapping)
        if atom is not None:
            atom.data["line_index"] = index
            atoms.append((index, atom))
    return atoms


def _old_item_atoms(
    db: DatabaseManager, bundle_id: str
) -> list[tuple[str, dict[str, Any]]]:
    """The bundle's item atoms as (id, data), in YAML order where known."""
    rows = db.fetchall(
        "SELECT a.id, a.data FROM atoms a JOIN bundle_atoms ba ON a.id = ba.atom_id "
        "WHERE ba.bundle_id = ? AND ba.role = ?",
        (bundle_id, BundleAtomRole.BASKET_ITEM.value),
    )
    out = [(r["id"], json.loads(r["data"]) if r["data"] else {}) for r in rows]

    def position(entry: tuple[str, dict[str, Any]]) -> int:
        index = entry[1].get("line_index")
        return index if isinstance(index, int) else 10**9

    out.sort(key=position)
    return out


def _item_key(data: dict[str, Any]) -> tuple[str, Decimal | None]:
    total: Decimal | None
    try:
        total = Decimal(str(data.get("total_price"))).quantize(Decimal("0.01"))
    except Exception:
        total = None
    return str(data.get("name") or "").strip().casefold(), total


def _carry_confirmed(
    old_atoms: list[tuple[str, dict[str, Any]]],
    new_items: list[dict[str, Any]],
    built: list[tuple[int, Atom]],
    currency: str,
    language: str | None,
    raw_text: str,
) -> tuple[list[tuple[int, Atom]], int, list[str]]:
    """Give each confirmed or removed old line the new line that is the same item.

    A confirmed (or ``excluded``) line of the replaced atoms goes to the new
    line with the same casefolded name and total (the next free one when several
    are alike), else the only unclaimed line with the same total and the same
    product name (a respelling, not a longer or different name). The values the
    person confirmed and the ``confirmed`` list (or the ``excluded`` flag) are
    written onto that line of ``new_items``, so the YAML carries them, and the
    atom is parsed again from it. Returns the atoms, the number carried and the
    names that found no line.
    """
    wanted = [
        (_item_key(d), d)
        for _id, d in old_atoms
        if (isinstance(d.get("confirmed"), dict) and d["confirmed"])
        or d.get("excluded")
    ]
    if not wanted:
        return built, 0, []
    vat_mapping = _parse_vat_analysis(raw_text or "")
    free = {index: atom for index, atom in built}
    carried = 0
    lost: list[str] = []
    for (name, total), old_data in wanted:
        exact = [i for i, a in free.items() if _item_key(a.data) == (name, total)]
        close = [
            i
            for i, a in free.items()
            if total is not None
            and _item_key(a.data)[1] == total
            and confirmed_fields.same_product(name, _item_key(a.data)[0])
        ]
        pick = exact[0] if exact else close[0] if len(close) == 1 else None
        if pick is None:
            lost.append(name)
            continue
        raw = new_items[pick]
        confirmed = old_data.get("confirmed")
        if isinstance(confirmed, dict) and confirmed:
            for fname, value in confirmed.items():
                raw[fname] = value
            raw["confirmed"] = list(confirmed)
        if old_data.get("excluded"):
            raw["excluded"] = True
            if old_data.get("excluded_reason"):
                raw["excluded_reason"] = old_data["excluded_reason"]
        atom = _parse_item_atom(
            free[pick].document_id, raw, currency, language, vat_mapping
        )
        if atom is None:
            lost.append(name)
            continue
        atom.data["line_index"] = pick
        del free[pick]
        built = [(i, atom if i == pick else a) for i, a in built]
        carried += 1
    return built, carried, lost


def _swap_item_atoms(
    db: DatabaseManager,
    bundle_id: str,
    new_atoms: list[Atom],
    cur: Any | None = None,
) -> None:
    """Replace a bundle's ITEM atoms with ``new_atoms``.

    Runs in the caller's transaction when ``cur`` is given, else in its own.
    """
    old_ids = [aid for aid, _data in _old_item_atoms(db, bundle_id)]

    def swap(cursor: Any) -> None:
        for aid in old_ids:
            cursor.execute(
                "DELETE FROM bundle_atoms WHERE bundle_id = ? AND atom_id = ?",
                (bundle_id, aid),
            )
            cursor.execute("DELETE FROM atoms WHERE id = ?", (aid,))
        for atom in new_atoms:
            cursor.execute(
                "INSERT INTO atoms (id, document_id, atom_type, data, confidence) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    atom.id,
                    atom.document_id,
                    atom.atom_type.value,
                    json.dumps(atom.data),
                    float(atom.confidence),
                ),
            )
            cursor.execute(
                "INSERT OR IGNORE INTO bundle_atoms (bundle_id, atom_id, role) "
                "VALUES (?, ?, ?)",
                (bundle_id, atom.id, BundleAtomRole.BASKET_ITEM.value),
            )

    if cur is not None:
        swap(cur)
        return
    with db.transaction() as own:
        swap(own)


@dataclass
class _Plan:
    """One improving document: what replaces its item atoms and YAML list."""

    bundle_id: str
    document_id: str
    atoms: list[Atom]
    items: list[dict[str, Any]]
    extraction: dict[str, Any]
    yaml_path: str | None
    doc: DocReextract


def _apply_plan(db: DatabaseManager, plan: _Plan, sync_yaml: bool) -> str | None:
    """Swap one document's item atoms, its raw_extraction mirror and its YAML.

    Everything goes in one transaction with the new YAML's hash, so the DB, the
    file and the hash agree or nothing changes. Returns None, or why the
    document was left as it was.
    """
    mirror = dict(plan.extraction)
    mirror["line_items"] = plan.items
    mirror["_pipeline"] = _PIPELINE

    def write_db(cur: Any) -> None:
        _swap_item_atoms(db, plan.bundle_id, plan.atoms, cur)
        cur.execute(
            "UPDATE documents SET raw_extraction = ? WHERE id = ?",
            (json.dumps(mirror), plan.document_id),
        )

    try:
        if plan.yaml_path and sync_yaml:
            ok, why = confirmed_fields.rewrite_line_items(
                db,
                plan.document_id,
                plan.items,
                top={"_pipeline": _PIPELINE},
                in_tx=write_db,
            )
            if not ok:
                return f"YAML not synced ({why}); document left as it was"
            plan.doc.yaml_synced = True
        else:
            with db.transaction() as cur:
                write_db(cur)
    except Exception as e:
        logger.warning("reextract: document %s not changed: %s", plan.document_id, e)
        return f"error, document left as it was: {e}"
    return None


_PIPELINE = "reextract_merge_preserving"


def reextract_fact(
    db: DatabaseManager,
    fact_id: str,
    apply: bool = False,
    structurer: Structurer | None = None,
    sync_yaml: bool = True,
) -> ReextractResult:
    """Re-extract one fact's items from cached OCR, preserving its identity.

    Args:
        db: Database manager.
        fact_id: Target purchase fact.
        apply: When False (default) compute the projected delta without mutating.
        structurer: Stage-3 structurer (defaults to Gemini). Injectable for tests.
        sync_yaml: When applying, also write richer items back to the YAML SSOT.

    Returns:
        ReextractResult. On apply, ``new_fact_id`` holds the re-collapsed fact id
        and ``vendor_key_preserved`` must be True for a clean merge.
    """
    structure = structurer or _default_structurer

    fact = v2_store.get_fact_by_id(db, fact_id)
    if not fact:
        return ReextractResult(fact_id=fact_id, error="fact not found")
    if fact.get("fact_type") != "purchase":
        return ReextractResult(
            fact_id=fact_id, error="not a purchase fact (re-extract is items-only)"
        )

    cloud_id = fact.get("cloud_id")
    fact_currency = normalize_currency(fact.get("currency") or "EUR")
    n0, sum0, total, cov0 = _fact_coverage(db, fact_id)
    result = ReextractResult(
        fact_id=fact_id,
        cloud_id=cloud_id,
        vendor=fact.get("vendor"),
        vendor_key_before=fact.get("vendor_key"),
        total=total,
        item_sum_before=sum0,
        items_before=n0,
        coverage_before=cov0,
    )

    bundles = _item_bundles(db, cloud_id) if cloud_id else []
    if not bundles:
        result.error = "no item-bearing (basket/invoice) bundle in cloud"
        return result

    # Phase 1 -- gather per-document plans (calls the structurer, NO mutation).
    # A "plan" is an improving document whose re-extraction recovered strictly
    # more items than it currently has.
    plans: list[_Plan] = []
    for b in bundles:
        bundle_id = b["bundle_id"]
        document_id = b["document_id"]
        before = _count_item_atoms(db, bundle_id)
        doc_rec = DocReextract(
            document_id=document_id, bundle_id=bundle_id, items_before=before
        )
        result.documents.append(doc_rec)

        extraction, yaml_path = _doc_extraction(db, document_id)
        raw_text = (extraction or {}).get("raw_text") or ""
        if not raw_text:
            doc_rec.skipped = "no cached raw_text"
            continue

        doc_type = (extraction or {}).get("document_type") or "receipt"
        language = (extraction or {}).get("language")
        currency = normalize_currency(
            (extraction or {}).get("currency") or fact_currency
        )

        try:
            structured = structure(raw_text, doc_type)
        except Exception as e:  # one bad doc must not abort the whole fact
            doc_rec.skipped = f"structurer error: {e}"
            continue

        new_items = [
            dict(x) if isinstance(x, dict) else x
            for x in (structured.get("line_items") or [])
        ]
        drop_owner_only_keys(new_items)  # the model's own; the owner's come below
        built = _build_item_atoms(document_id, new_items, currency, language, raw_text)

        # What a person confirmed or removed on the old lines moves to the same
        # item among the new ones (the YAML carries it, so a re-ingest keeps it).
        built, carried, lost = _carry_confirmed(
            _old_item_atoms(db, bundle_id),
            new_items,
            built,
            currency,
            language,
            raw_text,
        )
        # A removed line the re-read still contains is not an item of the fact:
        # count what the fact would show, so a read that only repeats the old
        # lines (removed ones included) is no improvement.
        doc_rec.items_after = sum(1 for _i, a in built if not a.data.get("excluded"))

        # Only act when re-extraction recovered MORE items than we already have
        # (never regress a fact by overwriting good items with a worse pass).
        if doc_rec.items_after <= before:
            doc_rec.skipped = (
                f"no improvement ({doc_rec.items_after} <= {before} existing items)"
            )
            continue

        doc_rec.confirmed_carried, doc_rec.confirmed_lost = carried, lost
        confirmed_here = doc_rec.confirmed_carried + len(doc_rec.confirmed_lost)

        if not sync_yaml and confirmed_here:
            doc_rec.skipped = (
                f"{confirmed_here} confirmed or removed line(s): the YAML must be "
                "synced, not skipped (--no-yaml-sync refused)"
            )
            continue

        plans.append(
            _Plan(
                bundle_id,
                document_id,
                [a for _i, a in built],
                new_items,
                extraction or {},
                yaml_path,
                doc_rec,
            )
        )

    result.would_change = bool(plans)

    if not plans or not apply:
        # No mutation. Project the fact-level item count honestly: each improving
        # document contributes its EXTRA atoms (new minus current bundle atoms);
        # a fact whose bundle already holds the items (collapse-limited, not
        # extraction-limited) contributes 0 and is reported as no change.
        delta = sum(
            d.items_after - d.items_before
            for d in result.documents
            if d.skipped is None and d.items_after > d.items_before
        )
        result.items_after = result.items_before + delta
        result.vendor_key_after = result.vendor_key_before
        return result

    # Phase 2 -- apply. Delete the existing fact FIRST so its fact_items stop
    # referencing the old item atoms (FK), then swap atoms and re-collapse the
    # SAME cloud (preserves vendor_key + multi-doc membership, no re-formation).
    # Each document is swapped together with its YAML and hash; one that cannot
    # be synced is left as it was and reported, and the cloud is re-collapsed
    # either way, which restores the deleted fact.
    assert cloud_id is not None  # guaranteed: plans require item-bearing bundles
    v2_store.delete_fact(db, fact_id)
    for plan in plans:
        why = _apply_plan(db, plan, sync_yaml)
        if why:
            plan.doc.skipped = why
        else:
            plan.doc.applied = True
            if not plan.doc.yaml_synced and plan.yaml_path:
                result.unsynced.append(plan.document_id)

    new_fact_id = recollapse_cloud(db, cloud_id)
    result.new_fact_id = new_fact_id
    result.applied = any(d.applied for d in result.documents)
    if new_fact_id:
        # recollapse_cloud re-derives vendor_key from the vendor atom via
        # make_vendor_key -- it does NOT apply the canonical-identity override
        # the ingestion pipeline uses (fact.vendor_key = get_canonical_vendor_key).
        # We left the vendor atoms untouched, so the fact's identity is unchanged;
        # restore the ORIGINAL key so the reconciliation from fuzzy vendor-identity
        # clustering (PR #87) is preserved rather than reverted to the raw key.
        with db.transaction() as cur:
            cur.execute(
                "UPDATE facts SET vendor_key = ? WHERE id = ?",
                (result.vendor_key_before, new_fact_id),
            )
        n1, sum1, _t, cov1 = _fact_coverage(db, new_fact_id)
        new_fact = v2_store.get_fact_by_id(db, new_fact_id)
        result.vendor_key_after = (new_fact or {}).get("vendor_key")
        result.items_after = n1
        result.item_sum_after = sum1
        result.coverage_after = cov1
    return result


# ---------------------------------------------------------------------------
# Recollapse-only remediation (no Gemini) -- re-apply collapse logic to
# already-collapsed facts so a fixed collapse rule (e.g. bundle-aware item
# de-duplication) is reflected in existing data, preserving the vendor_key.
# ---------------------------------------------------------------------------


@dataclass
class RecollapseResult:
    """Outcome of recollapsing one fact (no re-extraction)."""

    fact_id: str
    cloud_id: str | None = None
    vendor: str | None = None
    vendor_key_before: str | None = None
    vendor_key_after: str | None = None
    items_before: int = 0
    items_after: int = 0
    coverage_before: float = 0.0
    coverage_after: float = 0.0
    new_fact_id: str | None = None
    applied: bool = False
    error: str | None = None

    @property
    def vendor_key_preserved(self) -> bool:
        return self.vendor_key_before == self.vendor_key_after


def select_recollapse_candidates(db: DatabaseManager, limit: int = 50) -> list[str]:
    """Fact ids whose bundles contain within-bundle duplicate item lines.

    These are exactly the facts the bundle-aware de-duplication fix changes:
    a single bundle holding several identical (name, total_price, quantity)
    item atoms used to collapse to one fact_item. Read-only.
    """
    rows = db.fetchall(
        "SELECT f.id AS fact_id, "
        "       json_extract(a.data,'$.name') AS name, "
        "       json_extract(a.data,'$.total_price') AS price, "
        "       json_extract(a.data,'$.quantity') AS qty, "
        "       ba.bundle_id AS bundle_id, COUNT(*) AS n "
        "FROM facts f "
        "JOIN bundles b ON b.cloud_id = f.cloud_id "
        "JOIN bundle_atoms ba ON ba.bundle_id = b.id AND ba.role = 'basket_item' "
        "JOIN atoms a ON a.id = ba.atom_id "
        "WHERE f.fact_type = 'purchase' "
        "GROUP BY f.id, ba.bundle_id, name, price, qty "
        "HAVING n > 1 AND name IS NOT NULL AND price IS NOT NULL"
    )
    seen: list[str] = []
    for r in rows:
        fid = r["fact_id"]
        if fid not in seen:
            seen.append(fid)
        if len(seen) >= limit:
            break
    return seen


def select_overcount_candidates(
    db: DatabaseManager, ratio: float = 1.15, limit: int = 50
) -> list[str]:
    """Fact ids whose items over-sum the total in a multi-basket cloud (Type A).

    Two photos of one receipt left two BASKET bundles whose line items were
    summed, so ``item_sum`` exceeds the printed total. The collapse fix drops
    the duplicate basket by a (vendor, total) signature; re-collapsing these
    facts applies it. Restricted to clouds with >= 2 item-bearing bundles --
    a single-bundle over-count is a phantom OCR price (a separate data clean
    that re-collapse cannot fix). Worst ratio first. Read-only.
    """
    rows = db.fetchall(
        "SELECT f.id AS fact_id "
        "FROM facts f JOIN fact_items fi ON fi.fact_id = f.id "
        "WHERE f.fact_type = 'purchase' AND f.total_amount > 0 "
        "AND (SELECT COUNT(*) FROM bundles b "
        "     WHERE b.cloud_id = f.cloud_id "
        "     AND b.bundle_type IN ('basket', 'invoice')) >= 2 "
        "GROUP BY f.id "
        "HAVING SUM(fi.total_price) > f.total_amount * ? "
        "ORDER BY SUM(fi.total_price) / f.total_amount DESC",
        (ratio,),
    )
    return [r["fact_id"] for r in rows[:limit]]


def _simulate_collapse_item_count(db: DatabaseManager, cloud_id: str) -> int | None:
    """Run try_collapse in-memory (no DB write) and return its item count."""
    from alibi.clouds.collapse import try_collapse
    from alibi.db.models import Cloud, CloudStatus

    bundle_data = v2_store.get_cloud_bundle_data(db, cloud_id)
    if not bundle_data:
        return None
    result = try_collapse(Cloud(id=cloud_id, status=CloudStatus.FORMING), bundle_data)
    if not result.collapsed:
        return None
    return len(result.items)


def recollapse_fact(
    db: DatabaseManager,
    fact_id: str,
    apply: bool = False,
    allow_reduce: bool = False,
) -> RecollapseResult:
    """Re-collapse a fact's cloud to pick up collapse-rule fixes, keep its key.

    Dry-run (default) simulates the collapse in-memory and reports the projected
    item count without mutating. On ``apply`` the fact is deleted and the cloud
    re-collapsed (recollapse_cloud), then the original vendor_key is restored --
    only the line items change, the vendor identity does not.

    ``allow_reduce`` controls the safety gate. By default a re-collapse that
    would yield FEWER items than the fact has is skipped (the additive
    remediation for within-bundle dedup, where losing items would be a
    regression). For the duplicate-photo over-count remediation a reduction is
    exactly the fix -- pass ``allow_reduce=True`` to apply it.
    """
    fact = v2_store.get_fact_by_id(db, fact_id)
    if not fact:
        return RecollapseResult(fact_id=fact_id, error="fact not found")
    if fact.get("fact_type") != "purchase":
        return RecollapseResult(fact_id=fact_id, error="not a purchase fact")

    cloud_id = fact.get("cloud_id")
    n0, _s0, _t0, cov0 = _fact_coverage(db, fact_id)
    result = RecollapseResult(
        fact_id=fact_id,
        cloud_id=cloud_id,
        vendor=fact.get("vendor"),
        vendor_key_before=fact.get("vendor_key"),
        items_before=n0,
        coverage_before=cov0,
    )
    if not cloud_id:
        result.error = "fact has no cloud"
        return result

    projected = _simulate_collapse_item_count(db, cloud_id)
    projected = projected if projected is not None else n0

    if not apply:
        result.items_after = projected
        result.vendor_key_after = result.vendor_key_before
        return result

    # Safety: the additive remediation skips reductions (losing items in a
    # recovery pass is not worth the risk). The duplicate-photo over-count
    # remediation opts into reductions, where dropping the doubled basket's
    # items IS the fix.
    if projected < n0 and not allow_reduce:
        result.items_after = n0
        result.vendor_key_after = result.vendor_key_before
        result.error = f"would reduce {n0}->{projected}, skipped"
        return result

    v2_store.delete_fact(db, fact_id)
    new_fact_id = recollapse_cloud(db, cloud_id)
    result.new_fact_id = new_fact_id
    result.applied = True
    if new_fact_id:
        with db.transaction() as cur:
            cur.execute(
                "UPDATE facts SET vendor_key = ? WHERE id = ?",
                (result.vendor_key_before, new_fact_id),
            )
        n1, _s1, _t1, cov1 = _fact_coverage(db, new_fact_id)
        new_fact = v2_store.get_fact_by_id(db, new_fact_id)
        result.vendor_key_after = (new_fact or {}).get("vendor_key")
        result.items_after = n1
        result.coverage_after = cov1
    return result


# ---------------------------------------------------------------------------
# Date-split remediation -- undo Type-B mis-merges where formation clustered
# same-vendor/same-amount bundles from DIFFERENT days into one cloud. Splits
# each distinct-date basket group into its own cloud, routing same-date payment
# slips along, preserving the canonical vendor_key on same-vendor groups.
# ---------------------------------------------------------------------------

from datetime import date as _date  # noqa: E402
from alibi.normalizers.vendors import normalize_vendor_slug as _slug  # noqa: E402

_SPLIT_BUNDLE_TYPES = ("basket", "invoice", "payment_record")


@dataclass
class SplitResult:
    cloud_id: str
    vendor: str | None = None
    vendor_key_before: str | None = None
    dates: list[str] = field(default_factory=list)
    new_clouds: int = 0
    new_fact_ids: list[str] = field(default_factory=list)
    applied: bool = False
    skipped: str | None = None
    error: str | None = None


def _cloud_bundle_dates(db: DatabaseManager, cloud_id: str) -> list[Any]:
    """All bundles in a cloud with their document date (YYYY-MM-DD)."""
    return db.fetchall(
        "SELECT b.id AS bundle_id, b.bundle_type, "
        "substr(COALESCE(json_extract(d.raw_extraction,'$.date'), "
        "json_extract(d.raw_extraction,'$.document_date')),1,10) AS dt "
        "FROM bundles b JOIN documents d ON d.id = b.document_id "
        "WHERE b.cloud_id = ?",
        (cloud_id,),
    )


def _safe_date_groups(
    basket_dates: list[str | None], grace_days: int
) -> tuple[list[str] | None, str | None]:
    """Distinct sorted dates if it is SAFE to split, else (None, reason).

    Conservative: refuses to split when two basket dates are within
    ``grace_days`` (consecutive-day ambiguity) or share a month-day across
    different years (a likely OCR year misread of one receipt).
    """
    parsed: list[_date] = []
    for ds in basket_dates:
        if not ds:
            return None, "a basket has no date"
        try:
            parsed.append(_date.fromisoformat(ds))
        except ValueError, TypeError:
            return None, f"unparseable date {ds!r}"
    distinct = sorted(set(parsed))
    if len(distinct) < 2:
        return None, "single date group"
    for i in range(len(distinct)):
        for j in range(i + 1, len(distinct)):
            d1, d2 = distinct[i], distinct[j]
            if abs((d2 - d1).days) <= grace_days:
                return None, f"dates {d1}/{d2} within {grace_days}d grace"
            if (d1.month, d1.day) == (d2.month, d2.day):
                return None, f"same month-day {d1}/{d2} (likely OCR year)"
    return [d.isoformat() for d in distinct], None


def select_date_split_candidates(
    db: DatabaseManager, grace_days: int = 3, limit: int = 50
) -> list[str]:
    """Cloud ids with >=2 baskets spanning safely-distinct dates (Type-B)."""
    rows = db.fetchall(
        "SELECT b.cloud_id AS cloud_id, "
        "substr(COALESCE(json_extract(d.raw_extraction,'$.date'), "
        "json_extract(d.raw_extraction,'$.document_date')),1,10) AS dt "
        "FROM bundles b JOIN documents d ON d.id = b.document_id "
        "WHERE b.bundle_type = 'basket'"
    )
    by_cloud: dict[str, list[str | None]] = {}
    for r in rows:
        by_cloud.setdefault(r["cloud_id"], []).append(r["dt"])
    out: list[str] = []
    for cid, dates in by_cloud.items():
        if len(dates) < 2:
            continue
        groups, _reason = _safe_date_groups(dates, grace_days)
        if groups is not None:
            out.append(cid)
        if len(out) >= limit:
            break
    return out


def split_cloud_by_date(
    db: DatabaseManager, cloud_id: str, apply: bool = False, grace_days: int = 3
) -> SplitResult:
    """Split a date-mis-merged cloud into one cloud per distinct basket date.

    The earliest date group stays in the original cloud; each later group's
    bundles (baskets + same-date slips) move to a new cloud (move_bundle
    re-collapses both). The canonical vendor_key is restored on each resulting
    fact whose vendor matches the original (a cross-vendor mis-merge lets the
    moved fact keep its own derived key).
    """
    from alibi.services.correction import move_bundle

    orig = v2_store.get_fact_for_cloud(db, cloud_id)
    result = SplitResult(
        cloud_id=cloud_id,
        vendor=(orig or {}).get("vendor"),
        vendor_key_before=(orig or {}).get("vendor_key"),
    )
    bundles = _cloud_bundle_dates(db, cloud_id)
    baskets = [b for b in bundles if b["bundle_type"] in ("basket", "invoice")]
    groups, reason = _safe_date_groups([b["dt"] for b in baskets], grace_days)
    if groups is None:
        result.skipped = reason
        return result
    result.dates = groups

    if not apply:
        return result

    orig_slug = _slug(result.vendor or "")
    orig_key = result.vendor_key_before

    def _restore_key_if_same_vendor(fid: str | None) -> None:
        if not fid or orig_key is None:
            return
        f = v2_store.get_fact_by_id(db, fid)
        if f and _slug(f.get("vendor") or "") == orig_slug:
            with db.transaction() as cur:
                cur.execute(
                    "UPDATE facts SET vendor_key = ? WHERE id = ?", (orig_key, fid)
                )

    # Earliest group anchors the original cloud; move the rest out.
    for grp_date in groups[1:]:
        movers = [
            b
            for b in bundles
            if b["dt"] == grp_date and b["bundle_type"] in _SPLIT_BUNDLE_TYPES
        ]
        target: str | None = None
        for mb in movers:
            res = move_bundle(db, mb["bundle_id"], target)
            if not res.success:
                result.error = f"move failed for {mb['bundle_id'][:8]}: {res.error}"
                return result
            target = res.target_cloud_id
        if target:
            result.new_clouds += 1
            nf = v2_store.get_fact_for_cloud(db, target)
            if nf:
                _restore_key_if_same_vendor(nf["id"])
                result.new_fact_ids.append(nf["id"])

    # The anchor cloud re-collapsed as bundles left; restore its canonical key.
    af = v2_store.get_fact_for_cloud(db, cloud_id)
    if af:
        _restore_key_if_same_vendor(af["id"])

    result.applied = True
    return result
