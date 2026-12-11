"""Duplicate-photo detection: pairs whose photo hashes AND readings agree.

find_duplicate_photos reports a pair of documents only when their perceptual
hashes are close (or the files are identical) and the stored OCR readings
describe one receipt. A hash match alone is not evidence, and pairs are never
chained into groups.
"""

from __future__ import annotations

import json
import os

os.environ["ALIBI_TESTING"] = "1"

from alibi.clouds.dedup import find_duplicate_photos

# One synthetic receipt, read twice with different line noise, and another one.
_READING_A = (
    "CORNER SHOP\n12/11/2025 14:22:05\nMILK 1.20\nBREAD 0.90\nCHEESE 4.30\n"
    "TOTAL 6.40\nRECEIPT 4417002281\n"
)
_READING_A_AGAIN = (
    "CORNER SHOP\n12/11/2025 14:22:05\nMILK 1.20\nBREAD 0.90\nCHEESE 4.30\n"
    "TOTAL 6.40\nCARD\nRECEIPT 4417002281\n"
)
_READING_B = (
    "CORNER SHOP\n12/11/2025 18:05:41\nEGGS 3.10\nJUICE 2.20\nTOTAL 5.30\n"
    "RECEIPT 4417002399\n"
)
_ANCHORS_A = {"total": 6.4, "date": "2025-11-12", "time": "14:22:05"}
_ANCHORS_B = {"total": 5.3, "date": "2025-11-12", "time": "18:05:41"}


def _seed_document(
    db,
    doc_id: str,
    phash: str,
    *,
    reading: str | None = None,
    anchors: dict | None = None,
    file_hash: str | None = None,
    cloud_id: str | None = None,
    with_fact: bool = False,
) -> None:
    raw = json.dumps({"raw_text": reading, **(anchors or {})}) if reading else None
    conn = db.get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO documents "
        "(id, file_path, file_hash, perceptual_hash, raw_extraction) "
        "VALUES (?, ?, ?, ?, ?)",
        (doc_id, f"/inbox/{doc_id}.jpg", file_hash or f"fh-{doc_id}", phash, raw),
    )
    if cloud_id:
        conn.execute(
            "INSERT OR IGNORE INTO clouds (id, status) VALUES (?, 'collapsed')",
            (cloud_id,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO bundles "
            "(id, document_id, bundle_type, cloud_id) VALUES (?, ?, 'basket', ?)",
            (f"bundle-{doc_id}", doc_id, cloud_id),
        )
        if with_fact:
            conn.execute(
                "INSERT OR IGNORE INTO facts "
                "(id, cloud_id, fact_type, vendor, total_amount, currency) "
                "VALUES (?, ?, 'purchase', 'Shop', 10.0, 'EUR')",
                (f"fact-{cloud_id}", cloud_id),
            )
    conn.commit()


# Two 64-bit hex dHashes 2 bits apart (near-duplicate), plus a far one.
_PHASH_A = "ffffffffffffffff"
_PHASH_A_NEAR = "fffffffffffffff3"  # differs in 2 low bits
_PHASH_FAR = "0000000000000000"  # 64 bits away


class TestFindDuplicatePhotos:
    def test_no_pairs_when_hashes_far(self, db):
        _seed_document(db, "d1", _PHASH_A, reading=_READING_A, anchors=_ANCHORS_A)
        _seed_document(
            db, "d2", _PHASH_FAR, reading=_READING_A_AGAIN, anchors=_ANCHORS_A
        )
        assert find_duplicate_photos(db) == []

    def test_close_hashes_of_different_receipts_are_not_a_pair(self, db):
        # The dHash collision that made 2,387 of 2,402 prod "matches" wrong.
        _seed_document(db, "d1", _PHASH_A, reading=_READING_A, anchors=_ANCHORS_A)
        _seed_document(db, "d2", _PHASH_A_NEAR, reading=_READING_B, anchors=_ANCHORS_B)
        assert find_duplicate_photos(db) == []

    def test_close_hashes_without_a_stored_reading_are_not_a_pair(self, db):
        _seed_document(db, "d1", _PHASH_A)
        _seed_document(db, "d2", _PHASH_A_NEAR)
        assert find_duplicate_photos(db) == []

    def test_two_photos_whose_readings_agree_are_one_pair(self, db):
        _seed_document(db, "d1", _PHASH_A, reading=_READING_A, anchors=_ANCHORS_A)
        _seed_document(
            db, "d2", _PHASH_A_NEAR, reading=_READING_A_AGAIN, anchors=_ANCHORS_A
        )
        groups = find_duplicate_photos(db)
        assert len(groups) == 1
        assert {d.document_id for d in groups[0].documents} == {"d1", "d2"}
        assert "readings agree" in groups[0].evidence

    def test_identical_files_pair_without_a_reading(self, db):
        _seed_document(db, "d1", _PHASH_FAR, file_hash="same")
        _seed_document(db, "d2", _PHASH_A, file_hash="same")
        groups = find_duplicate_photos(db)
        assert len(groups) == 1
        assert groups[0].evidence == "same file"

    def test_distance_threshold_respected(self, db):
        _seed_document(db, "d1", _PHASH_A, reading=_READING_A, anchors=_ANCHORS_A)
        _seed_document(
            db, "d2", _PHASH_A_NEAR, reading=_READING_A_AGAIN, anchors=_ANCHORS_A
        )  # 2 bits apart
        assert find_duplicate_photos(db, max_distance=1) == []
        assert len(find_duplicate_photos(db, max_distance=2)) == 1

    def test_no_transitive_grouping(self, db):
        # a~b and b~c by hash, but only a and b describe one receipt: one pair,
        # not a three-document group.
        _seed_document(
            db, "a", "ffffffffffffffff", reading=_READING_A, anchors=_ANCHORS_A
        )
        _seed_document(
            db, "b", "fffffffffffffff8", reading=_READING_A_AGAIN, anchors=_ANCHORS_A
        )
        _seed_document(
            db, "c", "ffffffffffffffc0", reading=_READING_B, anchors=_ANCHORS_B
        )
        groups = find_duplicate_photos(db, max_distance=4)
        assert len(groups) == 1
        assert {d.document_id for d in groups[0].documents} == {"a", "b"}

    def test_multi_cloud_pair_is_actionable_and_sorted_first(self, db):
        _seed_document(
            db,
            "b1",
            "aaaaaaaaaaaaaaaa",
            reading=_READING_B,
            anchors=_ANCHORS_B,
            cloud_id="cb",
        )
        _seed_document(
            db,
            "b2",
            "aaaaaaaaaaaaaaa8",
            reading=_READING_B,
            anchors=_ANCHORS_B,
            cloud_id="cb",
        )  # benign: one cloud
        _seed_document(
            db,
            "a1",
            _PHASH_A,
            reading=_READING_A,
            anchors=_ANCHORS_A,
            cloud_id="c1",
            with_fact=True,
        )
        _seed_document(
            db,
            "a2",
            _PHASH_A_NEAR,
            reading=_READING_A_AGAIN,
            anchors=_ANCHORS_A,
            cloud_id="c2",
            with_fact=True,
        )
        groups = find_duplicate_photos(db, max_distance=4)
        assert len(groups) == 2
        assert not groups[0].collapsed_together
        assert groups[0].distinct_clouds == {"c1", "c2"}
        assert {d.fact_id for d in groups[0].documents} == {"fact-c1", "fact-c2"}
        assert groups[1].collapsed_together
