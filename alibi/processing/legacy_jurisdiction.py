"""Re-derive the country of documents ingested before ``country_basis`` existed.

Until 2026-11-10 a document's country was stored with no record of how it was
decided, and nothing ever re-read it. Rules have been fixed since (the product
word "TURKEY" is no longer Turkey, "Polska" on a milk label is no longer
Poland, more Cyprus places are known), so some stored countries are wrong, and
the rest rest on no stated evidence: the trip-context pass cannot tell them
from a guess.

``rederive_legacy_jurisdiction`` runs the current inference over every such
document (a YAML without ``country_basis``) and, per document:

* a strong result (``document`` / ``fiscal_qr``) is written with its basis. A
  changed country takes the currency of the new country; an unchanged one keeps
  its currency;
* a weak result (script only) is written only when it replaces a country
  from the table in ``_CLEARABLE``, or fills an empty one;
* no result at all clears a country from ``_CLEARABLE`` (Turkey: named by a
  word that occurs in product names, so with no other cue the stored value is a
  misread). Every other stored country is kept: the rules cannot see its
  evidence (a VAT number, a folder, a province code, an address in a country
  they do not model) and so cannot call it wrong.

Documents of one purchase change together (see ``trip_context``): the new
country must agree across the purchase, and a pending owner edit or a missing
YAML skips the document. Writes go through the same all-or-nothing group
writer as the trip-context pass (YAML, document mirror, atoms, facts, EUR rate,
``item_stars``). The pass is idempotent: a stamped document is no longer
legacy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from alibi.normalizers.jurisdiction import (
    STRONG_BASES,
    WEAK_BASES,
    infer_jurisdiction_with_basis,
    resolve_currency,
)
from alibi.processing.trip_context import (
    _REASON_CURRENCY,
    _REASON_SIBLING,
    TripChange,
    TripContextReport,
    TripSkip,
    _apply_group,
    _cur,
    _Doc,
    _fact_currency,
    _is_weak,
    _load_graph,
)

if TYPE_CHECKING:
    from alibi.db.connection import DatabaseManager

# The old Turkish rule matched the product word "TURKEY" (smoked turkey,
# turkey crepes): a stored TR with no Turkish cue now is that misread. Canada
# and Poland are not cleared: their stored values also come from evidence the
# rules do not see (province codes, a US-style address, a folder).
_CLEARABLE = frozenset({"TR"})

_REASON_DISAGREE = "documents of one purchase would get different countries"

LegacyJurisdictionReport = TripContextReport


def _rederive(decide: dict[str, Any]) -> dict[str, Any] | None:
    """The country fields the current rules give a legacy document, or None.

    ``None`` means: leave the document as it is. Otherwise a dict with
    ``country`` (None to clear it), ``country_basis`` and ``currency`` keys; a
    cleared country has no basis key and keeps its currency.
    """
    stored = _cur(decide.get("country")) or None
    stored_currency = _cur(decide.get("currency"))
    probe = {k: v for k, v in decide.items() if k not in ("country", "country_basis")}
    country, basis = infer_jurisdiction_with_basis(probe)

    if country and basis in STRONG_BASES:
        if stored == country and stored_currency:
            currency = stored_currency
        else:
            currency = resolve_currency(probe, country) or stored_currency
        return {"country": country, "country_basis": basis, "currency": currency}
    if country and basis in WEAK_BASES:
        if stored is None or (stored != country and stored in _CLEARABLE):
            currency = resolve_currency(probe, country) or stored_currency
            return {"country": country, "country_basis": basis, "currency": currency}
        return None
    if stored in _CLEARABLE:
        return {"country": None, "currency": stored_currency}
    return None


def rederive_legacy_jurisdiction(
    db: DatabaseManager, *, dry_run: bool = False
) -> LegacyJurisdictionReport:
    """Give documents without ``country_basis`` the country the rules now infer.

    Never touches a document with a basis (``fiscal_qr``, ``document``,
    ``manual``, ``trip``, ``script``, ``folder``). With ``dry_run=True`` the
    report is computed but nothing is written. Run it before
    ``reapply_trip_context``: a document that now has a basis is no longer an
    unexplained guess, and one with its country cleared becomes a candidate.
    """
    report = LegacyJurisdictionReport()
    docs, doc_facts, fact_docs = _load_graph(db)

    legacy = {
        d: doc for d, doc in docs.items() if doc.view.get("country_basis") is None
    }
    report.examined = len(legacy)
    decisions: dict[str, dict[str, Any]] = {}
    for doc_id, doc in legacy.items():
        new = _rederive(doc.decide)
        if new is not None:
            decisions[doc_id] = new

    seen: set[str] = set()
    for start in sorted(decisions, key=lambda d: (docs[d].file_name, d)):
        if start in seen:
            continue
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
            group_docs, key=lambda d: (docs[d].file_name if d in docs else "", d)
        )
        changed_ids = [d for d in ordered if d in decisions]

        candidates: dict[str, dict[str, Any]] = {}
        for doc_id in changed_ids:
            cand = dict(docs[doc_id].decide)
            new = decisions[doc_id]
            cand["country"] = new["country"]
            if "country_basis" in new:
                cand["country_basis"] = new["country_basis"]
            else:
                cand.pop("country_basis", None)
            if new["currency"]:
                cand["currency"] = new["currency"]
            candidates[doc_id] = cand

        changes = {
            d: _change(docs[d], candidates[d], doc_facts.get(d, set()))
            for d in changed_ids
        }
        visible = [c for c in changes.values() if c.changed]

        def skip(reason: str) -> None:
            for c in visible:
                report.skipped.append(TripSkip(c.document_id, c.file_name, reason))

        if any(d not in docs for d in group_docs):
            skip(_REASON_SIBLING)
            continue
        blocked = [d for d in changed_ids if docs[d].block]
        if blocked:
            for c in visible:
                reason = docs[c.document_id].block or _REASON_SIBLING
                report.skipped.append(TripSkip(c.document_id, c.file_name, reason))
            continue
        # The purchase's country: the changed documents' new ones and the
        # unchanged documents' stored ones (a weak guess is not evidence).
        countries = {
            (
                candidates[d]["country"]
                if d in candidates
                else docs[d].view.get("country")
            )
            for d in ordered
            if d in candidates or not _is_weak(docs[d].view)
        } - {None, ""}
        if len(countries) > 1:
            skip(_REASON_DISAGREE)
            continue
        country = countries.pop() if countries else None

        before = {d: _cur(docs[d].decide.get("currency")) for d in ordered}
        after = {
            d: _cur(candidates[d].get("currency")) if d in candidates else before[d]
            for d in ordered
        }
        facts: dict[str, tuple[str | None, str | None]] = {}
        for fact_id in sorted(group_facts):
            fact_row = db.fetchone(
                "SELECT country, currency FROM facts WHERE id = ?", (fact_id,)
            )
            old = _cur(fact_row["currency"]) if fact_row else ""
            new_cur = _fact_currency(old, sorted(fact_docs[fact_id]), before, after)
            facts[fact_id] = (
                fact_row["country"] if fact_row else None,
                new_cur or None,
            )
        if any(
            after[d] != before[d]
            and any(_cur(facts[f][1]) != after[d] for f in doc_facts.get(d, ()))
            for d in changed_ids
        ):
            skip(_REASON_CURRENCY)
            continue

        group = [(docs[d], candidates[d], changes[d]) for d in changed_ids]
        if dry_run:
            report.changes.extend(changes.values())
            continue
        done, failed = _apply_group(
            db,
            group,
            facts,
            fact_country=country,
            source="Legacy jurisdiction",
        )
        report.changes.extend(done)
        report.skipped.extend(failed)
    return report


def _change(doc: _Doc, candidate: dict[str, Any], fact_ids: set[str]) -> TripChange:
    return TripChange(
        document_id=doc.id,
        file_name=doc.file_name,
        country_before=doc.decide.get("country") or None,
        country_after=candidate.get("country") or None,
        currency_before=doc.decide.get("currency") or None,
        currency_after=candidate.get("currency") or None,
        fact_ids=sorted(fact_ids),
    )


__all__ = ["LegacyJurisdictionReport", "rederive_legacy_jurisdiction"]
