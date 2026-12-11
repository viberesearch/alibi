"""Re-hash documents whose stored perceptual hash ignored EXIF rotation.

``compute_perceptual_hash`` now hashes a picture as it is shown (EXIF rotation
applied). Camera originals stored before that change carry the hash of the
unrotated pixels: on prod (2026-11-10) 173 of 240 documents with a file. New
hashes of the same files, and of their optimized copies, no longer match them.

For each document whose image file exists and whose hash changes:
- ``documents.perceptual_hash`` gets the new hash;
- the YAML's ``_meta.perceptual_hash``, when it records the old hash, too;
- ``documents.yaml_hash`` follows the rewritten YAML only when it matched the
  YAML before, so a pending owner edit stays pending.

A document whose file no longer has its recorded file hash is skipped (the
file is now another picture). A YAML is changed only in place; one where the
hash cannot be replaced in place is left alone and reported. With
``--map-yaml``, a YAML outside the mapped store is never touched.
``--apply`` needs ``--map-yaml`` (a rehearsal on a copy) or ``--live`` (the
YAMLs at the paths the DB records), so a rehearsal never writes live YAMLs.
Each document is committed on its own, its DB row written (and locked)
before its YAML. A run interrupted between the two leaves a YAML that already
has the new hash; the next run brings ``yaml_hash`` in line with it. Stop
``lt daemon`` first so it does not take the rewritten YAMLs for owner edits.

Dry run by default. Rehearse ``--apply`` on a copy of the DB and YAML store:

    uv run python scripts/rehash_exif_perceptual_20261110.py \\
        --db /tmp/copy/alibi.db --map-yaml data/yaml_store=/tmp/copy/yaml_store --apply

then on prod, after a backup: ``--apply --live``.
"""

import argparse
import hashlib
import sqlite3
from pathlib import Path

from alibi.extraction.yaml_cache import read_yaml_meta, rewrite_yaml_meta_value
from alibi.matching.duplicates import (
    compute_file_hash,
    compute_perceptual_hash,
    is_image_file,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _was_in_sync(path: Path, old: str, new: str, yaml_hash: str | None) -> bool:
    """Whether the YAML, with ``new`` put back to ``old``, has ``yaml_hash``."""
    text = path.read_bytes()
    for written in (f"'{new}'", new):
        if text.count(written.encode()) == 1:
            before = text.replace(written.encode(), old.encode())
            if hashlib.sha256(before).hexdigest() == yaml_hash:
                return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", default="data/alibi.db")
    parser.add_argument(
        "--map-yaml",
        help="FROM=TO: read YAMLs under TO where the DB records FROM (a copy)",
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="with --apply: write the recorded YAMLs"
    )
    args = parser.parse_args()
    if args.apply and not (args.map_yaml or args.live):
        parser.error("--apply needs --map-yaml (a copy) or --live (the real YAMLs)")

    yaml_from, yaml_to = None, None
    if args.map_yaml:
        yaml_from, yaml_to = (
            str(Path(p).resolve()) for p in args.map_yaml.split("=", 1)
        )

    db = sqlite3.connect(args.db, timeout=10)
    db.row_factory = sqlite3.Row
    rows = db.execute(
        "SELECT id, file_path, file_hash, perceptual_hash, yaml_path, yaml_hash "
        "FROM documents"
    ).fetchall()
    counts = {
        "changed": 0,
        "yaml": 0,
        "yaml_hash": 0,
        "yaml_left": 0,
        "missing": 0,
        "file_changed": 0,
        "errors": 0,
    }
    for row in rows:
        source = Path(row["file_path"] or "")
        if not is_image_file(source) or not source.is_file():
            counts["missing"] += 1
            continue
        if compute_file_hash(source) != row["file_hash"]:
            print(f"skip {row['id'][:8]} {source.name}: file is not the one recorded")
            counts["file_changed"] += 1
            continue
        try:
            new = compute_perceptual_hash(source)
        except Exception as e:
            print(f"error {row['id'][:8]} {source.name}: {e}")
            counts["errors"] += 1
            continue
        old = row["perceptual_hash"]
        if new == old:
            continue
        yaml_path = Path(row["yaml_path"]) if row["yaml_path"] else None
        if yaml_path and yaml_from and yaml_to:
            if str(yaml_path).startswith(yaml_from + "/"):
                yaml_path = Path(yaml_to + str(yaml_path)[len(yaml_from) :])
            else:
                print(f"  YAML outside the mapped store, left alone: {yaml_path}")
                yaml_path = None
        yaml_meta = (read_yaml_meta(yaml_path) if yaml_path else None) or {}
        if (
            args.apply
            and old
            and yaml_path is not None
            and yaml_meta.get("perceptual_hash") == new
            and row["yaml_hash"] != _sha(yaml_path)
            and _was_in_sync(yaml_path, old, new, row["yaml_hash"])
        ):
            # An earlier run rewrote this YAML and was stopped before its commit.
            print(f"{row['id'][:8]} {source.name}: YAML already rewritten, catching up")
            db.execute(
                "UPDATE documents SET perceptual_hash = ?, yaml_hash = ? WHERE id = ?",
                (new, _sha(yaml_path), row["id"]),
            )
            db.commit()
            counts["changed"] += 1
            counts["yaml_hash"] += 1
            continue
        counts["changed"] += 1
        yaml_old = yaml_meta.get("perceptual_hash") == old and old is not None
        print(
            f"{row['id'][:8]} {source.name}: {old} -> {new}{' (+yaml)' if yaml_old else ''}"
        )
        if not args.apply:
            counts["yaml"] += yaml_old
            continue
        db.execute(
            "UPDATE documents SET perceptual_hash = ? WHERE id = ?", (new, row["id"])
        )
        if yaml_old and yaml_path is not None:
            in_sync = row["yaml_hash"] == _sha(yaml_path)
            if rewrite_yaml_meta_value(
                yaml_path, "perceptual_hash", old, new, in_place_only=True
            ):
                counts["yaml"] += 1
                if in_sync:
                    db.execute(
                        "UPDATE documents SET yaml_hash = ? WHERE id = ?",
                        (_sha(yaml_path), row["id"]),
                    )
                    counts["yaml_hash"] += 1
            else:
                print("  YAML not changed in place, left alone")
                counts["yaml_left"] += 1
        db.commit()
    db.close()
    print(("applied: " if args.apply else "dry run: ") + str(counts))


if __name__ == "__main__":
    main()
