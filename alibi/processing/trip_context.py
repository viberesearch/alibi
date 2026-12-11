"""Trip context: infer a document's country from facts dated around it.

Some receipts carry no country signal at all -- a Russian-language restaurant
bill with no currency word, tax id or address could come from Russia,
Kazakhstan, Belarus, ... When the jurisdiction layer only had the writing
system (or a folder default) to go on, the purchases on neighbouring days are
a better guide: a person is normally in one country on a given day.

The rule is deliberately conservative: it needs at least ``min_facts`` dated
neighbours, one country holding at least ``min_share`` of them, and (when the
caller passes ``allowed``) that country must use the document's script.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alibi.normalizers.jurisdiction import (
    JURISDICTION_CURRENCY,
    WEAK_BASES,
    foreign_printed_currency,
    resolve_currency,
)

if TYPE_CHECKING:
    from alibi.db.connection import DatabaseManager

logger = logging.getLogger(__name__)

# Countries whose receipts are commonly printed in Cyrillic / Greek script.
_SCRIPT_COUNTRIES = {
    "cyrillic": frozenset({"RU", "KZ", "BY", "KG", "UZ", "TJ", "UA"}),
    "greek": frozenset({"CY", "GR"}),
}


def country_from_neighbours(
    db: DatabaseManager,
    event_date: date,
    *,
    window_days: int = 2,
    min_facts: int = 2,
    min_share: float = 0.75,
    allowed: frozenset[str] | None = None,
    exclude_fact_ids: Collection[str] = (),
) -> str | None:
    """Return the dominant fact country within +/- ``window_days``, or None.

    ``exclude_fact_ids`` removes facts from the evidence (the batch pass uses it
    to ignore facts whose own country is only a weak guess).
    """
    lo = (event_date - timedelta(days=window_days)).isoformat()
    hi = (event_date + timedelta(days=window_days)).isoformat()
    if exclude_fact_ids:
        rows = [
            r
            for r in db.fetchall(
                "SELECT id, country FROM facts WHERE event_date BETWEEN ? AND ? "
                "AND country IS NOT NULL AND country != ''",
                (lo, hi),
            )
            if r["id"] not in exclude_fact_ids
        ]
    else:
        rows = db.fetchall(
            "SELECT country FROM facts WHERE event_date BETWEEN ? AND ? "
            "AND country IS NOT NULL AND country != ''",
            (lo, hi),
        )
    counts = Counter(str(r["country"]) for r in rows)
    total = sum(counts.values())
    if total < min_facts:
        return None
    country, n = counts.most_common(1)[0]
    if n / total < min_share:
        return None
    if allowed is not None and country not in allowed:
        return None
    return country


# "Not applied" notices already logged by this process, so a weak document that
# the batch pass re-examines after every upload is reported once, not each time.
_LOGGED_NOT_APPLIED: set[tuple[str, str, str, str]] = set()


def apply_trip_context(
    db: DatabaseManager,
    extracted: dict[str, Any],
    *,
    exclude_fact_ids: Collection[str] = (),
    label: str | None = None,
) -> None:
    """Replace a script/folder-only country with the trip's country (in place).

    Sets ``country_basis: trip`` so later re-processing keeps the decision
    (see ``apply_jurisdiction``). Currency follows the new country unless a
    different currency is explicitly printed. A receipt or invoice that prints
    another currency, and none of the trip country's, is left alone: shops
    print their own currency, so it was issued elsewhere (an airport shop on a
    layover). A card slip may print the card's currency (conversion at the
    terminal) and still gets the trip country.

    ``label`` (the document's file name) names the document in log messages.
    """
    basis = extracted.get("country_basis")
    if basis is not None and basis not in WEAK_BASES:
        return
    raw_date = extracted.get("date")
    if not raw_date:
        return
    try:
        event_date = date.fromisoformat(str(raw_date)[:10])
    except ValueError:
        return

    current = extracted.get("country")
    allowed = None
    for countries in _SCRIPT_COUNTRIES.values():
        if current in countries:
            allowed = countries
            break
    try:
        trip = country_from_neighbours(
            db, event_date, allowed=allowed, exclude_fact_ids=exclude_fact_ids
        )
    except Exception:  # context lookup is advisory, never fatal
        logger.debug("Trip-context lookup failed", exc_info=True)
        return
    if not trip or trip not in JURISDICTION_CURRENCY:
        return
    issued_by_shop = extracted.get("document_type") in ("receipt", "invoice")
    printed = foreign_printed_currency(extracted, trip) if issued_by_shop else None
    name = label or "document"
    if printed:
        key = (name, trip, printed, str(event_date))
        level = logging.DEBUG if key in _LOGGED_NOT_APPLIED else logging.INFO
        _LOGGED_NOT_APPLIED.add(key)
        logger.log(
            level,
            "Trip context: %s not applied to %s, it prints %s (date %s)",
            trip,
            name,
            printed,
            event_date,
        )
        return
    if trip != current:
        logger.info(
            "Trip context: %s country %s -> %s (%s basis, date %s)",
            name,
            current,
            trip,
            basis,
            event_date,
        )
    extracted["country"] = trip
    extracted["country_basis"] = "trip"
    currency = resolve_currency(extracted, trip)
    if currency:
        extracted["currency"] = currency


# ---------------------------------------------------------------------------
# Batch pass
# ---------------------------------------------------------------------------

# Fields the YAML is authoritative for when deciding (and that the pass writes).
_COUNTRY_FIELDS = ("country", "country_basis", "currency")

_REASON_PENDING = (
    "YAML edited since last ingestion; re-ingest it with `lt reingest --scan`"
)
_REASON_NO_YAML = "no .alibi.yaml file"
_REASON_SIBLING = "same purchase as a skipped document"
_REASON_CURRENCY = (
    "a currency printed on the purchase differs from the trip country's; "
    "set country_basis: manual in the YAML and run `lt reingest --scan`"
)


@dataclass
class TripChange:
    """One document whose country evidence was upgraded to ``trip``."""

    document_id: str
    file_name: str
    country_before: str | None
    country_after: str | None
    currency_before: str | None
    currency_after: str | None
    fact_ids: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """True when the country or currency changed (not only the basis)."""
        return (
            self.country_before != self.country_after
            or self.currency_before != self.currency_after
        )


@dataclass
class TripSkip:
    """A document the pass would have looked at but left untouched."""

    document_id: str
    file_name: str
    reason: str


@dataclass
class TripContextReport:
    """Outcome of :func:`reapply_trip_context`."""

    examined: int = 0  # documents with a weak or missing basis and a date
    # Every document given basis ``trip``, including basis-only confirmations.
    changes: list[TripChange] = field(default_factory=list)
    skipped: list[TripSkip] = field(default_factory=list)

    @property
    def updated(self) -> int:
        """Documents whose country or currency changed."""
        return sum(1 for c in self.changes if c.changed)

    @property
    def confirmed(self) -> int:
        """Documents that kept country and currency and only got basis ``trip``."""
        return len(self.changes) - self.updated


@dataclass
class _Doc:
    id: str
    file_name: str
    view: dict[str, Any]  # DB extraction with the YAML's country fields on top
    decide: dict[str, Any]  # what the pass decides from (DB copy while pending)
    yaml_path: Path | None
    pending: bool  # the YAML differs from what was last ingested
    block: str | None  # why the document cannot be written, if it cannot
    weak: bool
    yaml_sha: str | None = None  # hash of the YAML bytes the pass read


def _load_dict(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


def _is_weak(extraction: dict[str, Any]) -> bool:
    """A script/folder guess, or no basis and no country at all.

    Documents ingested before ``country_basis`` existed have a country from
    VAT/address evidence and no basis; they are not weak.
    """
    basis = extraction.get("country_basis")
    if basis is None:
        return not extraction.get("country")
    return basis in WEAK_BASES


def _cur(value: Any) -> str:
    return str(value or "").strip().upper()


def _load_doc(row: Any) -> _Doc | None:
    import yaml

    raw = _load_dict(row["raw_extraction"])
    if raw is None:
        return None
    view = dict(raw)
    path = Path(row["yaml_path"]) if row["yaml_path"] else None
    pending = False
    block: str | None = None
    yaml_sha: str | None = None
    if path is None or not path.exists():
        block = _REASON_NO_YAML
    else:
        try:
            data = path.read_bytes()
            doc = yaml.safe_load(data.decode("utf-8"))
        except Exception:
            doc = None
        if not isinstance(doc, dict):
            block = "unreadable .alibi.yaml"
        else:
            view.update({k: doc[k] for k in _COUNTRY_FIELDS if k in doc})
            yaml_sha = hashlib.sha256(data).hexdigest()
            if yaml_sha != row["yaml_hash"]:
                pending, block = True, _REASON_PENDING
    # A pending edit is judged both ways: the owner may be fixing a weak guess.
    weak = _is_weak(view) or (pending and _is_weak(raw))
    return _Doc(
        id=row["id"],
        file_name=Path(str(row["file_path"])).name,
        view=view,
        decide=raw if pending else view,
        yaml_path=path,
        pending=pending,
        block=block,
        weak=weak,
        yaml_sha=yaml_sha,
    )


def _patch_yaml_text(text: str, values: dict[str, Any]) -> str:
    """Set top-level ``values`` in YAML ``text``, leaving every other line as is.

    Comments, key order and formatting survive (a load and re-dump would drop
    the owner's comments). Raises ValueError when a key cannot be replaced in
    place, e.g. a multi-line value.
    """
    import yaml

    old = yaml.safe_load(text) or {}
    if not isinstance(old, dict):
        raise ValueError("YAML is not a mapping")
    out = text
    for key, value in values.items():
        rendered = yaml.safe_dump(
            {key: value},
            default_flow_style=False,
            allow_unicode=True,
            width=120,
        ).rstrip("\n")
        # A quoted scalar may span lines (`currency: '` + blank line + `  '`,
        # a stored newline): take it whole, or the patch leaves its tail behind.
        pattern = re.compile(
            rf"^{re.escape(key)}:[^\S\n]*"
            r"""(?:'(?:[^']|'')*'|"(?:[^"\\]|\\.)*"|[^#\n]*?)"""
            r"(?P<comment>[^\S\n]+#[^\n]*)?$",
            re.MULTILINE,
        )
        if pattern.search(out):
            out = pattern.sub(
                lambda m: rendered + (m.group("comment") or ""), out, count=1
            )
        elif key in old:
            raise ValueError(f"cannot replace {key!r} in place")
        else:
            if out and not out.endswith("\n"):
                out += "\n"
            out += rendered + "\n"
    if yaml.safe_load(out) != {**old, **values}:
        raise ValueError("YAML patch did not round-trip")
    return out


def _patch_yaml_file(path: Path, original: bytes, values: dict[str, Any]) -> str:
    """Patch the .alibi.yaml read as ``original`` and return the new hash."""
    path.write_text(_patch_yaml_text(original.decode("utf-8"), values), "utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _track_yaml(path: Path) -> None:
    """Mark the YAML for git versioning, as ``write_yaml_cache`` does."""
    try:
        from alibi.mycelium.yaml_versioning import get_yaml_versioner

        get_yaml_versioner().track(path)
    except Exception as ve:
        logger.debug(f"YAML git tracking skipped: {ve}")


def _fact_currency(
    old: str, docs: list[str], before: dict[str, str], after: dict[str, str]
) -> str:
    """Decide one fact's currency from its documents.

    The fact follows the documents that carried its current currency. When
    those disagree (one re-derived, one printed), the fact keeps its currency,
    so a currency printed on a document is never overwritten.
    """
    carriers = {after[d] for d in docs if before[d] == old}
    if not carriers and not old:
        carriers = {after[d] for d in docs} - {""}
    return carriers.pop() if len(carriers) == 1 else old


_UNSET: Any = object()


def _update_db(
    db: DatabaseManager,
    group: list[tuple[_Doc, dict[str, Any], TripChange]],
    hashes: list[str],
    facts: dict[str, tuple[str | None, str | None]],
    *,
    fact_country: Any = _UNSET,
) -> tuple[list[str], list[str]]:
    """Write one group's documents, atoms and facts in a single transaction.

    The facts take ``fact_country`` (default: the first document's country).
    Returns the ids of facts whose currency changed and of all facts changed.
    """
    country = group[0][1]["country"] if fact_country is _UNSET else fact_country
    repriced: list[str] = []
    touched: list[str] = []
    with db.transaction() as cur:
        for (doc, candidate, change), new_hash in zip(group, hashes):
            cur.execute(
                "UPDATE documents SET raw_extraction = ?, yaml_hash = ? WHERE id = ?",
                (json.dumps(candidate), new_hash, doc.id),
            )
            recurrency = change.currency_before != change.currency_after
            for row in cur.execute(
                "SELECT id, atom_type, data FROM atoms WHERE document_id = ?",
                (doc.id,),
            ).fetchall():
                data = _load_dict(row["data"])
                if data is None:
                    continue
                before = dict(data)
                if row["atom_type"] == "vendor":
                    data["country"] = candidate.get("country")
                if recurrency and change.currency_after and "currency" in data:
                    data["currency"] = change.currency_after
                if data != before:
                    cur.execute(
                        "UPDATE atoms SET data = ? WHERE id = ?",
                        (json.dumps(data), row["id"]),
                    )
        for fact_id, (old_country, new_currency) in facts.items():
            row = cur.execute(
                "SELECT currency FROM facts WHERE id = ?", (fact_id,)
            ).fetchone()
            if row is None:
                continue
            if old_country != country:
                cur.execute(
                    "UPDATE facts SET country = ? WHERE id = ?", (country, fact_id)
                )
                touched.append(fact_id)
            if new_currency and _cur(row["currency"]) != new_currency:
                cur.execute(
                    "UPDATE facts SET currency = ?, eur_rate = NULL WHERE id = ?",
                    (new_currency, fact_id),
                )
                repriced.append(fact_id)
                if fact_id not in touched:
                    touched.append(fact_id)
    return repriced, touched


def _apply_group(
    db: DatabaseManager,
    group: list[tuple[_Doc, dict[str, Any], TripChange]],
    facts: dict[str, tuple[str | None, str | None]],
    *,
    fact_country: Any = _UNSET,
    source: str = "Trip context",
) -> tuple[list[TripChange], list[TripSkip]]:
    """Persist one purchase group: all of it, or none of it.

    The YAML files are patched first, then the DB in one transaction. If
    either step fails, the YAML files already written are restored from their
    original bytes and the group is reported as skipped.
    """
    originals: list[tuple[Path, bytes]] = []

    def give_up(reason: str) -> tuple[list[TripChange], list[TripSkip]]:
        for path, data in originals:
            try:
                path.write_bytes(data)
            except OSError:
                logger.error("%s: could not restore %s", source, path)
        return [], [
            TripSkip(c.document_id, c.file_name, reason)
            for _, _, c in group
            if c.changed
        ]

    hashes: list[str] = []
    try:
        for doc, candidate, _ in group:
            if doc.yaml_path is None:  # excluded by the caller (block is set)
                raise FileNotFoundError("no .alibi.yaml")
            original = doc.yaml_path.read_bytes()
            # An edit saved since the pass read the file (the pass now runs
            # after every upload) must not be patched over and stamped as
            # ingested: leave the purchase for the next pass.
            if hashlib.sha256(original).hexdigest() != doc.yaml_sha:
                return give_up(_REASON_PENDING)
            originals.append((doc.yaml_path, original))
            values = {k: candidate[k] for k in _COUNTRY_FIELDS if k in candidate}
            hashes.append(_patch_yaml_file(doc.yaml_path, original, values))
    except Exception:
        logger.warning(
            "%s: YAML write failed for %s; purchase left unchanged",
            source,
            originals[-1][0] if originals else group[0][0].file_name,
            exc_info=True,
        )
        return give_up("YAML write failed")
    try:
        repriced, touched = _update_db(
            db, group, hashes, facts, fact_country=fact_country
        )
    except Exception:
        logger.warning(
            "%s: DB update failed for %s; YAML restored",
            source,
            ", ".join(doc.file_name for doc, _, _ in group),
            exc_info=True,
        )
        return give_up("database update failed")

    for path, _ in originals:
        _track_yaml(path)

    from alibi.services.fx import stamp_fact_rate
    from alibi.services.item_stars import refresh_item_stars_for_fact

    for fact_id in repriced:
        try:
            stamp_fact_rate(db, fact_id)
        except Exception:  # an unresolved rate stays NULL, as at ingestion
            logger.debug("%s: EUR rate lookup failed", source, exc_info=True)
    for fact_id in touched:
        try:
            refresh_item_stars_for_fact(db, fact_id)
        except Exception:  # the next item_stars rebuild catches up
            logger.warning("%s: item_stars refresh failed for %s", source, fact_id)
    return [c for _, _, c in group], []


def _load_graph(
    db: DatabaseManager,
) -> tuple[dict[str, _Doc], dict[str, set[str]], dict[str, set[str]]]:
    """All documents with an extraction, and the document <-> fact links."""
    docs: dict[str, _Doc] = {}
    for row in db.fetchall(
        "SELECT id, file_path, yaml_path, yaml_hash, raw_extraction FROM documents "
        "WHERE raw_extraction IS NOT NULL"
    ):
        loaded = _load_doc(row)
        if loaded is not None:
            docs[loaded.id] = loaded

    doc_facts: dict[str, set[str]] = {}
    fact_docs: dict[str, set[str]] = {}
    for row in db.fetchall(
        "SELECT DISTINCT b.document_id AS document_id, f.id AS fact_id "
        "FROM bundles b JOIN cloud_bundles cb ON cb.bundle_id = b.id "
        "JOIN facts f ON f.cloud_id = cb.cloud_id"
    ):
        doc_facts.setdefault(row["document_id"], set()).add(row["fact_id"])
        fact_docs.setdefault(row["fact_id"], set()).add(row["document_id"])
    return docs, doc_facts, fact_docs


def reapply_trip_context(
    db: DatabaseManager, *, dry_run: bool = False
) -> TripContextReport:
    """Re-apply trip context to documents whose country basis is weak.

    ``apply_trip_context`` runs per document at ingestion, when only the facts
    stored so far can serve as neighbours, so the first documents of a batch
    find none. This pass runs once the batch is stored and sees all of them.

    Rules:
      * A document is weak when its ``country_basis`` is ``script`` or
        ``folder``, or it has neither a basis nor a country. ``fiscal_qr``,
        ``document``, ``manual``, ``trip`` and legacy documents (a country but
        no basis) never change. The basis is read from the .alibi.yaml.
      * A document whose .alibi.yaml was edited since ingestion, or that has no
        YAML file, is skipped, so neither a pending owner edit nor a later
        re-ingest is lost. It is reported only when the pass would otherwise
        have changed its country or currency.
      * Evidence is limited to facts that are not themselves a weak guess.
      * Documents and facts linked through a purchase change together: only
        when every document is weak and all get the same trip country. A fact
        that also rests on a strong document keeps its country and currency,
        and so do its documents.
      * Each fact's currency is decided once, from its documents (see
        ``_fact_currency``). If a document's currency would follow the trip
        country while one of its facts keeps another (printed) currency, the
        purchase is left unchanged and reported.
      * A group is written all or nothing: a failed YAML or DB write restores
        the group's YAML files, and the pass continues with the next group.

    Updates the document (DB mirror and .alibi.yaml with its hash), its atoms,
    its facts (country, currency, EUR rate) and ``item_stars``.
    """
    report = TripContextReport()
    docs, doc_facts, fact_docs = _load_graph(db)

    def unreliable(doc_id: str) -> bool:
        doc = docs.get(doc_id)
        return doc is not None and (doc.weak or doc.pending)

    weak_facts = {
        fact_id for fact_id, ids in fact_docs.items() if all(map(unreliable, ids))
    }

    def sort_key(doc_id: str) -> tuple[str, str]:
        return (str(docs[doc_id].view.get("date") or ""), docs[doc_id].file_name)

    def candidate_doc(doc_id: str) -> bool:
        doc = docs.get(doc_id)
        return doc is not None and doc.weak and bool(doc.view.get("date"))

    seen: set[str] = set()
    for start in sorted(filter(candidate_doc, docs), key=sort_key):
        if start in seen:
            continue
        # The purchase group: documents and facts linked through clouds.
        group_docs: set[str] = set()
        group_facts: set[str] = set()
        todo = [start]
        while todo:
            doc_id = todo.pop()
            if doc_id in group_docs:
                continue
            group_docs.add(doc_id)
            for fact_id in doc_facts.get(doc_id, ()):
                group_facts.add(fact_id)
                todo.extend(fact_docs[fact_id] - group_docs)
        seen |= group_docs
        ordered = sorted(
            group_docs, key=lambda d: sort_key(d) if d in docs else ("", d)
        )
        candidates = [d for d in ordered if candidate_doc(d)]
        report.examined += len(candidates)

        # A strong (or unknown) document anchors the whole purchase.
        if any(d not in docs or not docs[d].weak for d in group_docs):
            continue

        decided: dict[str, dict[str, Any]] = {}
        for doc_id in ordered:
            candidate = dict(docs[doc_id].decide)
            if candidate.get("date"):
                apply_trip_context(
                    db,
                    candidate,
                    exclude_fact_ids=weak_facts,
                    label=docs[doc_id].file_name,
                )
            if candidate.get("country_basis") != "trip":
                break
            decided[doc_id] = candidate
        if len(decided) < len(ordered):
            continue
        countries = {c["country"] for c in decided.values()}
        if len(countries) != 1:
            continue

        before = {d: _cur(docs[d].decide.get("currency")) for d in ordered}
        after = {d: _cur(decided[d].get("currency")) for d in ordered}
        facts: dict[str, tuple[str | None, str | None]] = {}
        for fact_id in sorted(group_facts):
            fact_row = db.fetchone(
                "SELECT country, currency FROM facts WHERE id = ?", (fact_id,)
            )
            old = _cur(fact_row["currency"]) if fact_row else ""
            new = _fact_currency(old, sorted(fact_docs[fact_id]), before, after)
            facts[fact_id] = (fact_row["country"] if fact_row else None, new or None)

        group: list[tuple[_Doc, dict[str, Any], TripChange]] = []
        for doc_id in ordered:
            doc, candidate = docs[doc_id], decided[doc_id]
            change = TripChange(
                document_id=doc_id,
                file_name=doc.file_name,
                country_before=doc.decide.get("country") or None,
                country_after=candidate.get("country") or None,
                currency_before=doc.decide.get("currency") or None,
                currency_after=candidate.get("currency") or None,
                fact_ids=sorted(doc_facts.get(doc_id, set())),
            )
            group.append((doc, candidate, change))
        # Skips are reported only for documents the pass would have changed.
        would_change = [c for _, _, c in group if c.changed]

        if any(docs[d].block for d in ordered):
            for c in would_change:
                reason = docs[c.document_id].block or _REASON_SIBLING
                report.skipped.append(TripSkip(c.document_id, c.file_name, reason))
            continue
        # A document whose currency would follow the trip country while a fact
        # keeps another (printed) currency: no consistent outcome, so the
        # whole purchase is left alone rather than paired as KZ + RUB.
        if any(
            after[d] != before[d]
            and any(_cur(facts[f][1]) != after[d] for f in doc_facts.get(d, ()))
            for d in ordered
        ):
            report.skipped.extend(
                TripSkip(c.document_id, c.file_name, _REASON_CURRENCY)
                for c in would_change
            )
            continue

        if dry_run:
            report.changes.extend(c for _, _, c in group)
            continue
        done, failed = _apply_group(db, group, facts)
        report.changes.extend(done)
        report.skipped.extend(failed)
    return report
