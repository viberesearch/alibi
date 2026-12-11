"""Service layer for fact review status.

A fact's status (``confirmed`` / ``partial`` / ``needs_review``) is derived from
its cloud: the bundles (how well the documents corroborate each other) and the
stored extractions (whether items cover the printed total, whether the date is
usable). See :mod:`alibi.clouds.review`. These functions expose that
derivation to the CLI and API without touching items or any other fact column.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from alibi.clouds.review import recomputed_status, stored_fact_review_reasons
from alibi.db.connection import DatabaseManager


@dataclass
class StatusChange:
    """One fact whose derived status differs from the stored one."""

    fact_id: str
    cloud_id: str
    vendor: str | None
    old: str
    new: str


@dataclass
class StatusReport:
    """Outcome of a status recompute."""

    checked: int = 0
    changes: list[StatusChange] = field(default_factory=list)
    unchanged: dict[str, int] = field(default_factory=dict)
    applied: bool = False


def review_reasons(db: DatabaseManager, fact_id: str) -> list[str]:
    """Why a stored fact needs review, from its items and cloud documents.

    Read-only. Empty when the documents give no reason. This is the document
    half of the status; the other half is how well the bundles corroborate each
    other (``confirmed`` versus ``partial``), see :func:`recompute_fact_status`.
    """
    return stored_fact_review_reasons(db, fact_id)


def recompute_fact_status(db: DatabaseManager, *, apply: bool = False) -> StatusReport:
    """Re-derive every fact's status; with ``apply`` update only the status column.

    The cloud is re-collapsed in memory (nothing is stored), so items, totals,
    vendor keys and annotations are never touched. Facts whose cloud no longer
    collapses are left as they are.
    """
    report = StatusReport()
    rows = db.fetchall("SELECT id, cloud_id, vendor, status FROM facts", ())
    for row in rows:
        report.checked += 1
        new = recomputed_status(db, row["cloud_id"], row["id"])
        if new is None or new.value == row["status"]:
            report.unchanged[row["status"]] = report.unchanged.get(row["status"], 0) + 1
            continue
        report.changes.append(
            StatusChange(
                fact_id=row["id"],
                cloud_id=row["cloud_id"],
                vendor=row["vendor"],
                old=row["status"],
                new=new.value,
            )
        )
    if apply and report.changes:
        with db.transaction() as cursor:
            for change in report.changes:
                cursor.execute(
                    "UPDATE facts SET status = ? WHERE id = ?",
                    (change.new, change.fact_id),
                )
        report.applied = True
    return report
