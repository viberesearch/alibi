"""Collapse a cloud into a fact and derive the fact's review status.

Every path that (re)builds a fact from a cloud goes through
:func:`collapse_cloud`: ingestion of a new document, ``recollapse_cloud``,
``move_bundle``, reconcile and re-extract. Before this module the
``needs_review`` flag was set once, at ingest, from the in-memory extraction of
the last document, so a later join or re-collapse silently rebuilt the fact as
``confirmed`` or ``partial`` and status depended on ingest order.

Status is now derived from what is stored: the extractions of every document in
the cloud (``documents.raw_extraction``), the fact's own items and the cloud's
bundles. A fact needs review when

* some document's two OCR readings disagreed on the total
  (``_ocr_total_disagree``); items cannot clear that;
* some document in the cloud was flagged at ingest (``_cv_needs_review``: its
  own items are over 10 percent off its printed total, fewer than declared, or
  the extraction looked wrong in another way) and
  the fact's items still fail the cross-validation: the sum is more than 50
  percent off the printed total, or the items cover far fewer of the OCR's
  amount lines than they should while their sum does not match the total, or
  the sum is more than 10 percent off. A flag on a receipt whose items add up
  to its total is dropped: sum agreement is stronger evidence than a stale
  flag. A document that was never flagged is judged the same way, by the
  fact's own items: they must come within 10 percent of a sum the printed
  figures allow (tax, discount, and the tax or service charge lines and
  discount lines the extraction left out of its fields);
* the cloud's date is missing, unparseable or implausible;
* a document was flagged and the fact has no items at all.

``lt facts recompute-status`` runs the same derivation over stored facts, so
existing facts can be re-evaluated without touching items or any other column.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from decimal import Decimal
from itertools import combinations
from typing import Any

from alibi.clouds.collapse import CollapseResult, try_collapse
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager
from alibi.db.models import BundleType, Cloud, CloudStatus, Fact, FactStatus
from alibi.extraction.item_verifier import ITEMS_MISMATCH_PCT

logger = logging.getLogger(__name__)

# A document flagged at ingest keeps its flag only when its items are further
# than this share of the printed total from it (the share at which ingest
# flags a document whose own items fall short: ``ITEMS_MISMATCH_PCT``).
STALE_FLAG_MISMATCH_PCT = ITEMS_MISMATCH_PCT

_DATE_FLAGS = ("_date_missing", "_date_unparseable", "_date_out_of_range")

DEFAULT_UNRELIABLE_REASON = "item names are unreliable"


def unreliable_items_reasons(documents: list[dict[str, Any]]) -> list[str]:
    """The reasons of the documents marked ``items_unreliable`` (YAML key).

    One entry per distinct reason; a document without a written reason gets
    ``DEFAULT_UNRELIABLE_REASON``. Empty when no document is marked.
    """
    reasons: list[str] = []
    for d in documents:
        if d.get("items_unreliable") is not True:
            continue
        reason = str(d.get("items_unreliable_reason") or "").strip()
        reason = reason or DEFAULT_UNRELIABLE_REASON
        if reason not in reasons:
            reasons.append(reason)
    return reasons


def cloud_documents(db: DatabaseManager, cloud_id: str) -> list[dict[str, Any]]:
    """The stored extraction of every document that has a bundle in the cloud."""
    rows = db.fetchall(
        "SELECT DISTINCT d.id AS id, d.raw_extraction AS raw "
        "FROM documents d JOIN bundles b ON b.document_id = d.id "
        "WHERE b.cloud_id = ?",
        (cloud_id,),
    )
    docs: list[dict[str, Any]] = []
    for row in rows:
        raw = row["raw"]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = None
        docs.append(raw if isinstance(raw, dict) else {})
    return docs


# Printed amounts on a tax or service-charge line (TPS, TVQ, HST, VAT, service,
# tip ...): a receipt prints them on top of its items, and an extraction that
# left its ``tax`` field empty still has them in the OCR text.
_SURCHARGE_LINE = re.compile(
    r"\b(?:TPS|TVQ|TVO|TVH|HST|GST|PST|QST|TAX|TAXE|VAT|FPA|SERVICE|SERV|TIP|"
    r"GRATUITY)\b|ФПА|ΦΠΑ|НДС|СЕРВИС|ЧАЕВЫЕ",
    re.IGNORECASE,
)
_PRINTED_AMOUNT = re.compile(r"(?<![\d.,])\d{1,6}[.,]\d{2}(?![\d])")
_SURCHARGE_TOLERANCE = Decimal("0.02")
_MAX_SURCHARGE_PARTS = 3


def _surcharge_amounts(raw_text: str) -> list[Decimal]:
    """The amounts printed on the tax and service-charge lines of an OCR text."""
    amounts: list[Decimal] = []
    for line in raw_text.splitlines():
        if not _SURCHARGE_LINE.search(line):
            continue
        for m in _PRINTED_AMOUNT.findall(line):
            amounts.append(Decimal(m.replace(",", ".")))
    return amounts


def _printed_surcharge_explains(raw_text: str, gap: Decimal) -> bool:
    """Whether ``gap`` is one printed tax/service amount, or a sum of up to
    three (TPS + TVQ). The amounts come only from lines that name a tax or a
    service charge, so an unrelated price equal to the gap does not count."""
    if gap <= 0 or not raw_text:
        return False
    amounts = _surcharge_amounts(raw_text)[:12]
    return any(
        abs(sum(c, Decimal("0")) - gap) <= _SURCHARGE_TOLERANCE
        for n in range(1, _MAX_SURCHARGE_PARTS + 1)
        for c in combinations(amounts, n)
    )


def _dropped_discount(document: dict[str, Any]) -> Decimal:
    """The discount and coupon lines of a document's own line items.

    Collapse keeps them out of the fact's items (they are not products), so the
    fact's items add up to the amount before them. The sum of their absolute
    values is a discount the document printed on its lines.
    """
    from alibi.clouds.collapse import is_non_product_name

    total = Decimal("0")
    for item in document.get("line_items") or []:
        try:
            price = Decimal(str(item.get("total_price")))
        except ArithmeticError, ValueError, TypeError:
            continue
        if price < 0 and is_non_product_name(item.get("name"), price):
            total += -price
    return total


def _items_suspect(
    documents: list[dict[str, Any]],
    total: Decimal,
    item_totals: list[Decimal | None],
) -> bool:
    """Whether the fact's items do not match the printed total.

    The fact's own items (what the owner sees and may have repaired) are
    judged, not a document's stored line items, which can predate a repair.
    Items far from every sum the documents' printed figures allow (more than
    ``STALE_FLAG_MISMATCH_PCT`` off) are suspect whether or not a document
    carries the ingest flag: a re-ingest from YAML rebuilds the extraction
    without it. A document flagged at ingest is also suspect when the items
    cover far fewer of the OCR's amount lines than they should and their sum
    does not match the total, and a flag on a fact with no priced item cannot
    be cleared. A flag whose items reconcile is dropped.
    """
    from alibi.extraction.item_verifier import cross_validate_receipt

    flagged = any(d.get("_cv_needs_review") for d in documents)
    if total < 0:
        # A refund: its items and total are all negative. Judge the amounts.
        total = -total
        item_totals = [None if t is None else -t for t in item_totals]

    texts = [d.get("raw_text") or "" for d in documents if d.get("line_items")]
    base: dict[str, Any] = {
        "total": total,
        "line_items": [{"total_price": t} for t in item_totals],
        "raw_text": max(texts, key=len) if texts else "",
    }
    items_sum = sum((t for t in item_totals if t is not None), Decimal("0"))
    # A document's printed tax and discount can explain a gap between the items
    # and the total (net-priced items, a bill-level discount): the flag goes
    # when the items reconcile under any one document's figures. The figures
    # come from the extraction's fields; when it left them empty, a discount
    # line the collapse dropped from the items and a tax or service charge the
    # OCR text prints on a line of its own count the same way.
    printed: list[dict[str, Any]] = []
    for d in documents:
        p = {k: d[k] for k in ("tax", "tax_amount", "discount") if d.get(k)}
        if not p.get("discount"):
            dropped = _dropped_discount(d)
            if dropped:
                p["discount"] = dropped
        if not (p.get("tax") or p.get("tax_amount")):
            raw = d.get("raw_text") or base["raw_text"]
            # Items may be priced before the discount or after it.
            for credit in (Decimal("0"), Decimal(str(p.get("discount") or 0))):
                gap = total - items_sum + credit
                if _printed_surcharge_explains(raw, gap):
                    p["tax"] = gap
                    break
        printed.append(p)
    results = [cross_validate_receipt({**base, **p}) for p in printed or [{}]]
    if all(
        r.mismatch_pct is not None and r.mismatch_pct > STALE_FLAG_MISMATCH_PCT
        for r in results
    ):
        return True
    if not flagged:
        return False
    if all(r.needs_review for r in results):
        return True
    # No priced item at all (mismatch unknown) cannot clear a flag.
    return all(r.mismatch_pct is None or r.items_incomplete for r in results)


def cloud_review_reasons(
    documents: list[dict[str, Any]],
    event_date: date | None,
    *,
    total: Decimal | None = None,
    item_totals: list[Decimal | None] | None = None,
) -> list[str]:
    """Why a fact built from these documents needs review (empty: it does not).

    ``documents`` are the stored extractions of the cloud's documents;
    ``total`` and ``item_totals`` are the fact's own total and item prices.
    """
    reasons: list[str] = unreliable_items_reasons(documents)

    if any(d.get("_ocr_total_disagree") for d in documents):
        # Two OCR readings disagree on the total: items that sum to the total
        # one reading gave say nothing about the other.
        reasons.append("OCR readings disagree on the total")
    elif item_totals and total:
        if _items_suspect(documents, total, item_totals):
            reasons.append("items do not match the printed total")
    elif not item_totals and any(
        d.get("_cv_needs_review") and not any(d.get(k) for k in _DATE_FLAGS)
        for d in documents
    ):
        reasons.append("flagged at extraction and carries no items")

    iso = event_date.isoformat() if event_date else None
    for d in documents:
        if event_date is None and (
            d.get("_date_missing") or d.get("_date_unparseable")
        ):
            reasons.append("date missing or unreadable")
            break
        if iso and d.get("_date_out_of_range") == iso:
            reasons.append("date outside the plausible range")
            break
    return reasons


def vendor_corroborated(db: DatabaseManager, bundles: list[dict[str, Any]]) -> bool:
    """Whether two or more bundles of a cloud share one registry identity.

    A trade name on the receipt and a legal name or card-terminal label on the
    slip name no common merchant, yet the owner (or a registration number) put
    them in one identity: cloud formation paired them for that reason. Bundles
    without an identity (a slip naming only the acquirer) neither count nor
    veto; two different identities do not corroborate.
    """
    if len(bundles) < 2:
        return False
    from alibi.clouds.formation import extract_bundle_summary
    from alibi.identities.matching import exact_vendor_identity_id

    ids: list[str] = []
    for b in bundles:
        try:
            summary = extract_bundle_summary(
                b["bundle_id"], BundleType(b["bundle_type"]), b.get("atoms", [])
            )
            found = exact_vendor_identity_id(
                db, summary.vendor_key, summary.vendor, summary.vendor_legal_name
            )
        except Exception as e:  # identity lookup must never block a collapse
            logger.debug("Vendor corroboration lookup skipped: %s", e)
            return False
        if found:
            ids.append(found)
    return len(ids) >= 2 and len(set(ids)) == 1


def collapse_cloud(
    db: DatabaseManager,
    cloud_id: str,
    *,
    bundles: list[dict[str, Any]] | None = None,
    identity_id: str | None = None,
    review: bool = True,
) -> CollapseResult:
    """Collapse a cloud and finish the fact: canonical vendor key and status.

    Does not store anything. ``identity_id`` is the vendor identity of the
    document being ingested; without it the identity is looked up from the
    fact's own vendor and registration (read-only). ``review=False`` leaves
    the document-derived review status out (see ``recomputed_status``).
    """
    if bundles is None:
        bundles = v2_store.get_cloud_bundle_data(db, cloud_id)
    from alibi.clouds.formation import cloud_registry_ids

    result = try_collapse(
        Cloud(id=cloud_id, status=CloudStatus.FORMING),
        bundles,
        cloud_registry_ids(db, bundles),
        vendor_corroborated=vendor_corroborated(db, bundles),
    )
    fact = result.fact
    if result.collapsed and fact is not None:
        from alibi.identities.matching import (
            apply_canonical_vendor_key,
            registered_vendor_identity_id,
        )

        identity = identity_id or registered_vendor_identity_id(
            db, fact.vendor, fact.vendor_key
        )
        if identity:
            apply_canonical_vendor_key(db, fact, identity)
        documents = cloud_documents(db, cloud_id)
        # Independent of ``review``: it is a property of the documents, not of
        # the derived status (``recomputed_status`` passes review=False).
        fact.items_unreliable = bool(unreliable_items_reasons(documents))
        if review and cloud_review_reasons(
            documents,
            fact.event_date,
            total=fact.total_amount,
            item_totals=[i.total_price for i in result.items],
        ):
            fact.status = FactStatus.NEEDS_REVIEW
    return result


def carry_eur_rate(
    db: DatabaseManager, fact: Fact, previous: dict[str, Any] | None
) -> None:
    """Give a rebuilt fact its EUR rate without a network call.

    The previous fact's rate is kept when currency and date are unchanged;
    otherwise the rate is resolved from the cache (``stamp_fact_rate`` with
    ``fetch=False``) and left NULL when unknown.
    """
    event_date = fact.event_date.isoformat() if fact.event_date else None
    if (
        previous
        and previous.get("eur_rate") is not None
        and previous.get("currency") == fact.currency
        and (str(previous["event_date"]) if previous.get("event_date") else None)
        == event_date
    ):
        with db.transaction() as cursor:
            cursor.execute(
                "UPDATE facts SET eur_rate = ? WHERE id = ?",
                (previous["eur_rate"], fact.id),
            )
        return
    try:
        from alibi.services.fx import stamp_fact_rate

        stamp_fact_rate(db, fact.id, fetch=False)
    except Exception as e:  # a missing rate must not undo a collapse
        logger.debug("EUR rate stamp skipped: %s", e)


def stored_fact_review_reasons(db: DatabaseManager, fact_id: str) -> list[str]:
    """Why a stored fact needs review, judged on its stored items (read-only).

    The fact's items, not a rebuild's: a repaired fact's items may no longer
    match its bundle atoms, and a re-collapse would regenerate the old ones.
    """
    row = db.fetchone(
        "SELECT cloud_id, event_date, total_amount FROM facts WHERE id = ?",
        (fact_id,),
    )
    if row is None:
        return []
    raw_date = row["event_date"]
    event_date = (
        raw_date
        if isinstance(raw_date, date)
        else date.fromisoformat(str(raw_date)[:10]) if raw_date else None
    )
    items = db.fetchall(
        "SELECT total_price FROM fact_items WHERE fact_id = ?", (fact_id,)
    )
    return cloud_review_reasons(
        cloud_documents(db, row["cloud_id"]),
        event_date,
        total=Decimal(str(row["total_amount"])) if row["total_amount"] else None,
        item_totals=[
            Decimal(str(r["total_price"])) if r["total_price"] is not None else None
            for r in items
        ],
    )


def recomputed_status(
    db: DatabaseManager, cloud_id: str, fact_id: str
) -> FactStatus | None:
    """The status a stored fact should have (None: its cloud does not collapse).

    Corroboration (confirmed versus partial) comes from an in-memory collapse
    of the cloud; needs_review from the fact's stored items and the cloud's
    documents. Nothing is stored.
    """
    bundles = v2_store.get_cloud_bundle_data(db, cloud_id)
    if not bundles:
        return None
    result = collapse_cloud(db, cloud_id, bundles=bundles, review=False)
    if not (result.collapsed and result.fact):
        return None
    if stored_fact_review_reasons(db, fact_id):
        return FactStatus.NEEDS_REVIEW
    return result.fact.status
