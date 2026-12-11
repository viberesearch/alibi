"""Write the values of today's user_confirmed rows into their .alibi.yaml files.

Rows confirmed before the YAML could carry a confirmation lose it on a
re-ingest. For every ``user_confirmed`` fact item this writes, through
``alibi.services.confirmed_fields.persist_confirmed``, ``category_path`` and
``comparable_name`` (when set) and ``brand`` (when not empty), and lists them
in the line's ``confirmed``. History cannot tell which of these fields a person
checked on older rows, so all of them are marked (owner, 2026-11-14).

Rows that cannot be written (YAML with edits not yet ingested, line not found
or ambiguous, comments in a file that cannot be edited in place) are listed,
never guessed. Without ``--apply`` nothing is written.

Usage:
    uv run python scripts/backfill_confirmed_yaml.py [--db PATH] [--apply] [--csv OUT]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from alibi.config import Config
from alibi.db.connection import DatabaseManager, get_db
from alibi.services.confirmed_fields import persist_confirmed


def confirmed_rows(db: DatabaseManager) -> dict[str, list[str]]:
    """Fields to write per user_confirmed fact item."""
    out: dict[str, list[str]] = {}
    for row in db.fetchall(
        "SELECT id, category_path, comparable_name, brand FROM fact_items "
        "WHERE enrichment_source = 'user_confirmed'"
    ):
        fields = [
            name
            for name in ("category_path", "comparable_name", "brand")
            if (row[name] or "").strip()
        ]
        if fields:
            out[row["id"]] = fields
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, help="database file (default: configured)")
    ap.add_argument("--apply", action="store_true", help="write the YAMLs")
    ap.add_argument("--csv", type=Path, help="write the rows not written here")
    args = ap.parse_args()

    if args.db:
        db = DatabaseManager(Config(db_path=args.db))
        db.initialize()
    else:
        db = get_db()
    todo = confirmed_rows(db)
    report = persist_confirmed(db, todo, dry_run=not args.apply)
    mode = "written" if args.apply else "would be written (dry run)"
    print(f"user_confirmed rows with a value: {len(todo)}")
    print(f"{len(report.written)} rows {mode}, in {report.files} file(s)")
    reasons = Counter(reason for _id, reason in report.skipped)
    for reason, n in reasons.most_common():
        print(f"  not written, {reason}: {n}")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "reason"])
            w.writerows(report.skipped)


if __name__ == "__main__":
    main()
