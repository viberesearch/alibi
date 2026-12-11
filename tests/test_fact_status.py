"""Fact status is derived from the cloud, not remembered from the last ingest.

Covers the collapse corroboration rules (duplicate photos, acquirer-named
slips, shared registry identity, tips), the review status derived from the
cloud's stored documents, the canonical vendor key and EUR rate on a plain
re-collapse, and ``recompute_fact_status``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from alibi.clouds.collapse import try_collapse
from alibi.clouds.correction import recollapse_cloud
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager
from alibi.db.models import (
    Atom,
    AtomType,
    Bundle,
    BundleAtom,
    BundleAtomRole,
    BundleType,
    Cloud,
    CloudBundle,
    CloudMatchType,
    CloudStatus,
    Document,
    FactStatus,
)
from alibi.services.facts import recompute_fact_status, review_reasons

# ---------------------------------------------------------------------------
# Pure collapse: confidence of multi-bundle clouds
# ---------------------------------------------------------------------------


def _bundle(
    bid: str,
    name: str,
    *,
    total: str = "20.00",
    when: str = "2026-03-05 12:00:00",
    btype: str = "basket",
    legal: str | None = None,
    tip: str | None = None,
) -> dict[str, Any]:
    atoms: list[dict[str, Any]] = [
        {"atom_type": "vendor", "data": {"name": name, "legal_name": legal}},
        {
            "atom_type": "amount",
            "data": {"value": total, "currency": "EUR", "semantic_type": "total"},
        },
        {"atom_type": "datetime", "data": {"value": when}},
    ]
    if tip:
        atoms.append(
            {
                "atom_type": "item",
                "data": {"name": "Tip", "total_price": tip, "tip": True},
            }
        )
    return {"bundle_id": bid, "bundle_type": btype, "atoms": atoms}


def _collapse(bundles: list[dict[str, Any]], **kwargs: Any) -> Any:
    return try_collapse(Cloud(id="c", status=CloudStatus.FORMING), bundles, **kwargs)


class TestCollapseCorroboration:
    def test_duplicate_photos_30_seconds_apart_are_confirmed(self) -> None:
        result = _collapse(
            [
                _bundle("a", "Corner Shop", when="2026-03-05 12:00:00"),
                _bundle("b", "Corner Shop", when="2026-03-05 12:00:30"),
            ]
        )
        assert result.fact.status is FactStatus.CONFIRMED

    def test_same_pair_with_different_totals_does_not_collapse(self) -> None:
        result = _collapse(
            [
                _bundle("a", "Corner Shop", total="20.00"),
                _bundle("b", "Corner Shop", total="31.00"),
            ]
        )
        assert result.collapsed is False

    def test_duplicate_baskets_of_unrelated_vendors_do_not_collapse(self) -> None:
        result = _collapse(
            [_bundle("a", "Alpha Bakery"), _bundle("b", "Beta Hardware")]
        )
        assert result.collapsed is False

    def test_duplicate_photos_with_another_minute_stay_partial(self) -> None:
        result = _collapse(
            [
                _bundle("a", "Corner Shop", when="2026-03-05 12:00:00"),
                _bundle("b", "Corner Shop", when="2026-03-05 12:07:00"),
            ]
        )
        assert result.fact.status is FactStatus.PARTIAL

    def test_acquirer_slip_three_minutes_after_the_receipt_is_confirmed(self) -> None:
        result = _collapse(
            [
                _bundle("r", "Corner Shop", when="2026-03-05 12:00:00"),
                _bundle(
                    "s",
                    "JCC PAYMENT SYSTEMS",
                    when="2026-03-05 12:03:00",
                    btype="payment_record",
                ),
            ]
        )
        assert result.fact.status is FactStatus.CONFIRMED

    def test_acquirer_slip_forty_minutes_later_stays_partial(self) -> None:
        result = _collapse(
            [
                _bundle("r", "Corner Shop", when="2026-03-05 12:00:00"),
                _bundle(
                    "s",
                    "JCC PAYMENT SYSTEMS",
                    when="2026-03-05 12:40:00",
                    btype="payment_record",
                ),
            ]
        )
        assert result.fact.status is FactStatus.PARTIAL

    def test_acquirer_slip_with_another_amount_is_not_corroborated(self) -> None:
        result = _collapse(
            [
                _bundle("r", "Corner Shop", total="20.00"),
                _bundle(
                    "s",
                    "JCC PAYMENT SYSTEMS",
                    total="25.00",
                    when="2026-03-05 12:02:00",
                    btype="payment_record",
                ),
            ]
        )
        assert result.collapsed is False

    def test_trade_and_legal_name_need_the_identity_flag(self) -> None:
        bundles = [
            _bundle("r", "NOMAD Bar"),
            _bundle(
                "s",
                "S & A Hospitality Ltd",
                when="2026-03-05 18:30:00",
                btype="payment_record",
            ),
        ]
        assert _collapse(bundles).fact.status is FactStatus.PARTIAL
        corroborated = _collapse(bundles, vendor_corroborated=True)
        assert corroborated.fact.status is FactStatus.CONFIRMED

    def test_receipt_and_slip_with_other_totals_and_no_tip_stay_partial(self) -> None:
        result = _collapse(
            [
                _bundle("r", "Corner Shop", total="20.00"),
                _bundle("s", "Corner Shop", total="22.50", btype="payment_record"),
            ]
        )
        assert result.fact.status is FactStatus.PARTIAL

    def test_slip_paying_receipt_plus_tip_is_confirmed(self) -> None:
        result = _collapse(
            [
                _bundle("r", "Corner Shop", total="20.00"),
                _bundle(
                    "s",
                    "Corner Shop Ltd",
                    total="22.00",
                    btype="payment_record",
                    tip="2.00",
                ),
            ]
        )
        assert result.fact.status is FactStatus.CONFIRMED


# ---------------------------------------------------------------------------
# DB-backed: review status survives re-collapse; canonical key; EUR rate
# ---------------------------------------------------------------------------


def _store(
    db: DatabaseManager,
    cloud_id: str | None,
    *,
    vendor: str = "Corner Shop",
    vat: str | None = None,
    total: float = 20.0,
    prices: tuple[float, ...] = (12.0, 8.0),
    extraction: dict[str, Any] | None = None,
    btype: BundleType = BundleType.BASKET,
    currency: str = "EUR",
    when: str = "2026-03-05 12:00:00",
) -> tuple[str, str]:
    """Store one document with bundle and atoms in a cloud; (cloud, bundle) ids."""
    doc_id = str(uuid4())
    raw = {"total": total, "line_items": [{"total_price": p} for p in prices]}
    raw.update(extraction or {})
    v2_store.store_document(
        db,
        Document(
            id=doc_id,
            file_path=f"/inbox/{doc_id}.jpg",
            file_hash=doc_id,
            raw_extraction=raw,
        ),
    )
    vendor_data: dict[str, Any] = {"name": vendor}
    if vat:
        vendor_data["vat_number"] = vat
    atoms = [
        Atom(
            id=str(uuid4()),
            document_id=doc_id,
            atom_type=AtomType.VENDOR,
            data=vendor_data,
        ),
        Atom(
            id=str(uuid4()),
            document_id=doc_id,
            atom_type=AtomType.AMOUNT,
            data={"value": total, "currency": currency, "semantic_type": "total"},
        ),
        Atom(
            id=str(uuid4()),
            document_id=doc_id,
            atom_type=AtomType.DATETIME,
            data={"value": when},
        ),
    ] + [
        Atom(
            id=str(uuid4()),
            document_id=doc_id,
            atom_type=AtomType.ITEM,
            data={"name": f"item {i}", "quantity": 1, "total_price": p},
        )
        for i, p in enumerate(prices)
    ]
    v2_store.store_atoms(db, atoms)
    bundle_id = str(uuid4())
    roles = {
        AtomType.VENDOR: BundleAtomRole.VENDOR_INFO,
        AtomType.AMOUNT: BundleAtomRole.TOTAL,
        AtomType.DATETIME: BundleAtomRole.EVENT_TIME,
    }
    v2_store.store_bundle(
        db,
        Bundle(id=bundle_id, document_id=doc_id, bundle_type=btype),
        [
            BundleAtom(
                bundle_id=bundle_id,
                atom_id=a.id,
                role=roles.get(a.atom_type, BundleAtomRole.BASKET_ITEM),
            )
            for a in atoms
        ],
    )
    link = lambda cid: CloudBundle(  # noqa: E731
        cloud_id=cid,
        bundle_id=bundle_id,
        match_type=CloudMatchType.EXACT_AMOUNT,
        match_confidence=Decimal("1.0"),
    )
    if cloud_id is None:
        cloud_id = str(uuid4())
        v2_store.store_cloud(
            db, Cloud(id=cloud_id, status=CloudStatus.FORMING), link(cloud_id)
        )
    else:
        v2_store.add_cloud_bundle(db, link(cloud_id))
        v2_store.move_bundle_to_cloud(db, bundle_id, cloud_id)
    return cloud_id, bundle_id


def _status(db: DatabaseManager, cloud_id: str) -> str:
    return v2_store.get_fact_for_cloud(db, cloud_id)["status"]


FLAGGED = {"_cv_needs_review": True}


class TestReviewStatusSurvivesRecollapse:
    def test_flagged_document_with_items_far_from_total_stays_needs_review(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=100.0, prices=(10.0, 5.0), extraction=FLAGGED)
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"

    def test_flag_clears_when_the_items_add_up(self, db: DatabaseManager) -> None:
        cloud, _ = _store(db, None, total=20.0, prices=(12.0, 8.0), extraction=FLAGGED)
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_unflagged_document_with_items_far_from_total_needs_review(
        self, db: DatabaseManager
    ) -> None:
        # A re-ingest from YAML rebuilds the extraction without the flag; the
        # fact's own items are the evidence.
        cloud, _ = _store(db, None, total=100.0, prices=(10.0, 5.0))
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"
        fact_id = v2_store.get_fact_for_cloud(db, cloud)["id"]
        assert review_reasons(db, fact_id) == ["items do not match the printed total"]

    def test_unflagged_items_within_ten_percent_are_not_flagged(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=100.0, prices=(50.0, 41.0))
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_unflagged_items_just_over_ten_percent_need_review(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=100.0, prices=(50.0, 39.0))
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"

    def test_net_priced_items_matching_printed_tax_are_not_flagged(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(
            db, None, total=119.0, prices=(60.0, 40.0), extraction={"tax": 19.0}
        )
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_items_matching_total_plus_printed_discount_are_not_flagged(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(
            db, None, total=80.0, prices=(60.0, 40.0), extraction={"discount": 20.0}
        )
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_tip_item_closing_the_gap_counts_as_an_item(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=77.55, prices=(50.5, 20.0, 7.05))
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_fact_without_items_is_unaffected_by_the_sum_rule(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=100.0, prices=())
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "confirmed"

    def test_unflagged_items_far_from_total_are_caught_on_recompute(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=142.8, prices=(6.8,))
        recollapse_cloud(db, cloud)
        fact_id = v2_store.get_fact_for_cloud(db, cloud)["id"]
        with db.transaction() as cursor:
            cursor.execute(
                "UPDATE facts SET status = 'confirmed' WHERE id = ?", (fact_id,)
            )
        report = recompute_fact_status(db, apply=True)
        assert [(c.old, c.new) for c in report.changes] == [
            ("confirmed", "needs_review")
        ]

    def test_date_flag_without_a_date_keeps_needs_review(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(
            db, None, when="", extraction={**FLAGGED, "_date_missing": True}
        )
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"

    def test_only_the_slip_carries_the_flag(self, db: DatabaseManager) -> None:
        cloud, _ = _store(db, None)
        _store(
            db,
            cloud,
            btype=BundleType.PAYMENT_RECORD,
            prices=(),
            extraction=FLAGGED,
        )
        recollapse_cloud(db, cloud)
        # The basket's items add up to the total, so the slip's flag is stale.
        assert _status(db, cloud) == "confirmed"

    def test_one_flagged_and_one_clean_photo_follow_the_kept_items(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, prices=(3.0,), extraction=FLAGGED)
        _store(db, cloud, prices=(12.0, 8.0))
        recollapse_cloud(db, cloud)
        # select_item_atoms keeps the photo whose items sum to the total.
        assert _status(db, cloud) == "confirmed"

    def test_status_does_not_depend_on_ingest_order(self, db: DatabaseManager) -> None:
        results = []
        for order in ("flagged-first", "clean-first"):
            first = FLAGGED if order == "flagged-first" else None
            second = None if order == "flagged-first" else FLAGGED
            cloud, _ = _store(
                db, None, total=100.0, prices=(10.0, 5.0), extraction=first
            )
            recollapse_cloud(db, cloud)
            _store(
                db,
                cloud,
                btype=BundleType.PAYMENT_RECORD,
                total=100.0,
                prices=(),
                extraction=second,
            )
            recollapse_cloud(db, cloud)
            results.append(_status(db, cloud))
        assert results[0] == results[1]


class TestCanonicalVendorKeyAndRate:
    def _identity(self, db: DatabaseManager, name: str, vat: str) -> str:
        from alibi.identities.matching import ensure_vendor_identity

        found = ensure_vendor_identity(
            db, vendor_name=name, vendor_key=vat, vat_number=vat, source="extraction"
        )
        assert found
        return found

    def test_recollapse_keeps_the_identitys_key_over_a_misread(
        self, db: DatabaseManager
    ) -> None:
        identity = self._identity(db, "Papas Hypermarket", "10355430K")
        # Ingest of the misread photo joined the identity by name + OCR-variant
        # VAT and recorded the variant as a member.
        assert self._identity(db, "Papas Hypermarket", "103055400K") == identity
        cloud, _ = _store(db, None, vendor="Papas Hypermarket", vat="103055400K")
        recollapse_cloud(db, cloud)
        assert v2_store.get_fact_for_cloud(db, cloud)["vendor_key"] == "10355430K"

    def test_another_companys_key_is_not_replaced(self, db: DatabaseManager) -> None:
        self._identity(db, "Papas Hypermarket", "10355430K")
        cloud, _ = _store(db, None, vendor="Papas Hypermarket", vat="12999999P")
        recollapse_cloud(db, cloud)
        assert v2_store.get_fact_for_cloud(db, cloud)["vendor_key"] == "12999999P"

    def test_recollapse_keeps_the_eur_rate_when_currency_and_date_match(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, currency="USD")
        recollapse_cloud(db, cloud)
        fact = v2_store.get_fact_for_cloud(db, cloud)
        db.execute("UPDATE facts SET eur_rate = 0.91 WHERE id = ?", (fact["id"],))
        db.get_connection().commit()
        recollapse_cloud(db, cloud)
        assert v2_store.get_fact_for_cloud(db, cloud)["eur_rate"] == pytest.approx(0.91)

    def test_changed_currency_restamps_instead_of_carrying(
        self, db: DatabaseManager
    ) -> None:
        cloud, bundle = _store(db, None, currency="USD")
        recollapse_cloud(db, cloud)
        fact = v2_store.get_fact_for_cloud(db, cloud)
        db.execute("UPDATE facts SET eur_rate = 0.91 WHERE id = ?", (fact["id"],))
        db.execute(
            "UPDATE atoms SET data = json_set(data, '$.currency', 'EUR') "
            "WHERE atom_type = 'amount'"
        )
        db.get_connection().commit()
        recollapse_cloud(db, cloud)
        assert v2_store.get_fact_for_cloud(db, cloud)["eur_rate"] == pytest.approx(1.0)


class TestRecomputeStatus:
    def test_recompute_rewrites_only_the_status(self, db: DatabaseManager) -> None:
        # A fact stored as needs_review by an old ingest whose items add up.
        cloud, _ = _store(db, None, total=20.0, prices=(12.0, 8.0), extraction=FLAGGED)
        recollapse_cloud(db, cloud)
        fact = v2_store.get_fact_for_cloud(db, cloud)
        db.execute(
            "UPDATE facts SET status = 'needs_review' WHERE id = ?", (fact["id"],)
        )
        db.get_connection().commit()
        before = dict(v2_store.get_fact_for_cloud(db, cloud))
        items_before = db.fetchall(
            "SELECT id, total_price FROM fact_items WHERE fact_id = ?", (fact["id"],)
        )

        dry = recompute_fact_status(db)
        assert [(c.old, c.new) for c in dry.changes] == [("needs_review", "confirmed")]
        assert _status(db, cloud) == "needs_review"  # dry run writes nothing

        recompute_fact_status(db, apply=True)
        after = dict(v2_store.get_fact_for_cloud(db, cloud))
        assert after.pop("status") == "confirmed"
        before.pop("status")
        assert after == before
        assert (
            db.fetchall(
                "SELECT id, total_price FROM fact_items WHERE fact_id = ?",
                (fact["id"],),
            )
            == items_before
        )

    def test_recompute_restores_a_lost_flag_judged_on_stored_items(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(db, None, total=100.0, prices=(10.0, 5.0), extraction=FLAGGED)
        recollapse_cloud(db, cloud)
        db.execute("UPDATE facts SET status = 'confirmed'")
        db.get_connection().commit()
        fact = v2_store.get_fact_for_cloud(db, cloud)
        assert review_reasons(db, fact["id"])
        recompute_fact_status(db, apply=True)
        assert _status(db, cloud) == "needs_review"


class TestOcrTotalDisagreement:
    """The two OCR readings disagreeing on the total is not a stale flag."""

    def test_cross_check_disagreement_persists_its_cause(self) -> None:
        from alibi.extraction.vision import apply_total_cross_check

        extracted: dict[str, Any] = {
            "total": "20.00",
            "line_items": [{"total_price": 12}, {"total_price": 8}],
        }
        apply_total_cross_check(
            extracted,
            "SHOP LTD\nMILK 1.00\nBREAD 2.00\nTOTAL 47.00\nCASH 50.00\n"
            "CHANGE 3.00\n12/03/2026 10:10",
            "receipt",
        )
        assert extracted["_cv_needs_review"] is True
        assert extracted["_ocr_total_disagree"] is True

    def test_items_adding_up_do_not_clear_a_total_disagreement(
        self, db: DatabaseManager
    ) -> None:
        cloud, _ = _store(
            db,
            None,
            total=20.0,
            prices=(12.0, 8.0),
            extraction={**FLAGGED, "_ocr_total_disagree": True},
        )
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"
        fact = v2_store.get_fact_for_cloud(db, cloud)
        assert review_reasons(db, fact["id"]) == ["OCR readings disagree on the total"]


class TestUnrelatedMerchantsAreNotCorroborated:
    def test_acquirer_slip_with_two_unrelated_receipts_is_not_confirmed(self) -> None:
        result = _collapse(
            [
                _bundle("a", "Alpha Bakery"),
                _bundle("b", "Beta Hardware"),
                _bundle(
                    "s",
                    "JCC PAYMENT SYSTEMS",
                    btype="payment_record",
                    when="2026-03-05 12:03:00",
                ),
            ]
        )
        assert not (result.collapsed and result.fact.status is FactStatus.CONFIRMED)


class TestDedupAttachKeepsOwnerWork:
    def test_owner_confirmed_items_survive_an_attach_merge(
        self, db: DatabaseManager
    ) -> None:
        from alibi.clouds.dedup import dedup_pass

        c1, _ = _store(db, None, prices=(12.0, 5.0, 3.0), total=20.0)
        c2, _ = _store(db, None, prices=(12.0, 5.0, 3.0), total=20.0)
        recollapse_cloud(db, c1)
        recollapse_cloud(db, c2)
        fact_id = v2_store.get_fact_for_cloud(db, c2)["id"]
        db.execute(
            "UPDATE fact_items SET enrichment_source = 'user_confirmed', "
            "category = 'dairy' WHERE fact_id = ?",
            (fact_id,),
        )
        db.get_connection().commit()

        report = dedup_pass(db, apply=True)

        assert len(report.resolved) == 1
        assert report.resolved[0].keeper.fact_id == fact_id
        row = db.fetchone(
            "SELECT COUNT(*) AS n FROM fact_items "
            "WHERE enrichment_source = 'user_confirmed'"
        )
        assert row["n"] == 3

    def test_both_twins_with_confirmed_items_go_to_review(
        self, db: DatabaseManager
    ) -> None:
        from alibi.clouds.dedup import dedup_pass

        for _ in range(2):
            cloud, _ = _store(db, None, prices=(12.0, 5.0, 3.0), total=20.0)
            recollapse_cloud(db, cloud)
        db.execute("UPDATE fact_items SET enrichment_source = 'user_confirmed'")
        db.get_connection().commit()

        report = dedup_pass(db, apply=True)

        assert not report.resolved and len(report.review) == 1
        assert db.fetchone("SELECT COUNT(*) AS n FROM facts")["n"] == 2

    def test_keeper_status_is_rederived_after_the_attach(
        self, db: DatabaseManager
    ) -> None:
        from alibi.clouds.dedup import dedup_pass

        keeper_cloud, _ = _store(db, None, prices=(12.0, 8.0), total=20.0)
        twin_cloud, _ = _store(
            db,
            None,
            prices=(),
            total=20.0,
            extraction={**FLAGGED, "_ocr_total_disagree": True},
        )
        recollapse_cloud(db, keeper_cloud)
        recollapse_cloud(db, twin_cloud)
        assert _status(db, keeper_cloud) == "confirmed"

        report = dedup_pass(db, apply=True)

        assert len(report.resolved) == 1
        assert _status(db, keeper_cloud) == "needs_review"


class TestIngestFlagsItemsThatFallShort:
    """A document whose own items do not reach its total is flagged at ingest,
    so a later re-collapse derives needs_review without the in-memory parse."""

    @staticmethod
    def _ingest(db, tmp_path, name, total, prices):
        from unittest.mock import patch

        from alibi.db.models import DocumentType
        from alibi.processing.pipeline import ProcessingPipeline

        img = tmp_path / name
        img.write_bytes(b"\xff\xd8\xff\xe0" + name.encode() + b"\xff\xd9")
        extraction = {
            "document_type": "receipt",
            "vendor": "Corner Shop",
            "date": "2026-03-05",
            "time": "12:00",
            "total": total,
            "currency": "EUR",
            "line_items": [
                {
                    "name": f"item {i}",
                    "quantity": 1,
                    "unit_price": p,
                    "total_price": p,
                }
                for i, p in enumerate(prices)
            ],
        }
        pipeline = ProcessingPipeline(db=db)
        with (
            patch.object(pipeline, "_detect_document_type") as detect,
            patch.object(pipeline, "_extract_document") as extract,
        ):
            detect.return_value = DocumentType.RECEIPT
            extract.return_value = extraction
            result = pipeline.process_file(img)
        assert result.success
        row = db.fetchone("SELECT id, cloud_id FROM facts ORDER BY created_at DESC")
        return row["cloud_id"]

    @staticmethod
    def _raw(db):
        import json

        row = db.fetchone("SELECT raw_extraction AS raw FROM documents")
        return json.loads(row["raw"])

    def test_items_20_percent_short_persist_the_flag_and_the_status(
        self, db, tmp_path
    ) -> None:
        cloud = self._ingest(db, tmp_path, "a.jpg", "100.00", [50.0, 30.0])
        assert self._raw(db).get("_cv_needs_review") is True
        assert _status(db, cloud) == "needs_review"
        recollapse_cloud(db, cloud)
        assert _status(db, cloud) == "needs_review"

    def test_items_that_reconcile_are_not_flagged(self, db, tmp_path) -> None:
        cloud = self._ingest(db, tmp_path, "b.jpg", "100.00", [60.0, 40.0])
        assert not self._raw(db).get("_cv_needs_review")
        assert _status(db, cloud) != "needs_review"

    def test_flag_drops_once_the_fact_items_reconcile(self, db, tmp_path) -> None:
        cloud = self._ingest(db, tmp_path, "c.jpg", "100.00", [50.0, 30.0])
        fact = v2_store.get_fact_for_cloud(db, cloud)
        item = db.fetchone(
            "SELECT id FROM fact_items WHERE fact_id = ? ORDER BY total_price",
            (fact["id"],),
        )
        db.execute(
            "UPDATE fact_items SET total_price = 50.0 WHERE id = ?", (item["id"],)
        )
        recompute_fact_status(db, apply=True)
        assert _status(db, cloud) != "needs_review"

    def test_net_priced_invoice_with_printed_tax_is_not_flagged(
        self, db, tmp_path
    ) -> None:
        import json
        from unittest.mock import patch

        from alibi.db.models import DocumentType
        from alibi.processing.pipeline import ProcessingPipeline

        img = tmp_path / "net.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0net\xff\xd9")
        extraction = {
            "document_type": "invoice",
            "issuer": "Acme Ltd",
            "vendor": "Acme Ltd",
            "issue_date": "2026-03-05",
            "date": "2026-03-05",
            "time": "12:00",
            "subtotal": "100.00",
            "tax": "19.00",
            "amount": "119.00",
            "total": "119.00",
            "currency": "EUR",
            "line_items": [
                {
                    "name": "item a",
                    "quantity": 1,
                    "unit_price": 60.0,
                    "total_price": 60.0,
                },
                {
                    "name": "item b",
                    "quantity": 1,
                    "unit_price": 40.0,
                    "total_price": 40.0,
                },
            ],
        }
        pipeline = ProcessingPipeline(db=db)
        with (
            patch.object(pipeline, "_detect_document_type") as detect,
            patch.object(pipeline, "_extract_document") as extract,
        ):
            detect.return_value = DocumentType.INVOICE
            extract.return_value = extraction
            assert pipeline.process_file(img).success
        raw = json.loads(
            db.fetchone("SELECT raw_extraction AS raw FROM documents")["raw"]
        )
        assert not raw.get("_cv_needs_review")
        row = db.fetchone("SELECT status FROM facts")
        assert row["status"] != "needs_review"

    def test_flag_drops_when_the_documents_printed_discount_explains_the_gap(
        self,
    ) -> None:
        from decimal import Decimal

        from alibi.clouds.review import cloud_review_reasons

        flagged = {"_cv_needs_review": True, "discount": "20.00"}
        items = [Decimal("60.00"), Decimal("40.00")]
        assert not cloud_review_reasons(
            [flagged], None, total=Decimal("80.00"), item_totals=items
        )
        assert cloud_review_reasons(
            [{"_cv_needs_review": True}],
            None,
            total=Decimal("80.00"),
            item_totals=items,
        )


class TestPrintedFiguresExplainTheItemGap:
    """An unflagged document is judged by its fact's items, but a tax or service
    charge printed on top of the items, a discount line collapse leaves out of
    the items, and a refund's signs are not a mismatch."""

    @staticmethod
    def _reasons(total: str, prices: list[str], **doc: Any) -> list[str]:
        from alibi.clouds.review import cloud_review_reasons

        return cloud_review_reasons(
            [doc],
            None,
            total=Decimal(total),
            item_totals=[Decimal(p) for p in prices],
        )

    def test_quebec_tps_and_tvq_in_the_ocr_text_close_the_gap(self) -> None:
        raw = "SOUS-TOTAL $101.00\nTPS $5.05\nTVQ $10.07\nTOTAL $116.12\n"
        assert not self._reasons("116.12", ["5.00", "96.00"], raw_text=raw)

    def test_ocr_variant_of_tvq_still_counts(self) -> None:
        raw = "SOUS-TOTAL $101.00\nTPS $5.05\nTVO $10.07\nTOTAL $116.12\n"
        assert not self._reasons("116.12", ["101.00"], raw_text=raw)

    def test_service_charge_line_closes_the_gap(self) -> None:
        raw = "Service charge 12.5% 12.50\nTOTAL 112.50"
        assert not self._reasons("112.50", ["100.00"], raw_text=raw)

    def test_tax_printed_with_items_priced_after_a_discount(self) -> None:
        raw = "Trans Discount $13.19\nSubtotal $43.80\nGST 13.00% $5.69\nTotal $49.49"
        assert not self._reasons(
            "49.49", ["35.00", "8.80"], raw_text=raw, discount="13.19"
        )

    def test_a_price_that_is_not_on_a_tax_line_does_not_close_the_gap(self) -> None:
        # 19.00 is the price of a product the items lack, not a tax.
        raw = "Water 5.00\nSteak 19.00\nTOTAL 119.00\nVAT 3.00"
        assert self._reasons("119.00", ["100.00"], raw_text=raw) == [
            "items do not match the printed total"
        ]

    def test_a_tax_line_that_is_not_the_gap_does_not_hide_missing_items(self) -> None:
        raw = "TAX 5.00\nTOTAL 200.00"
        assert self._reasons("200.00", ["100.00"], raw_text=raw)

    def test_discount_line_left_out_of_the_items_is_credited(self) -> None:
        lines = [
            {"name": "Cheese", "total_price": 40.0},
            {"name": "Wine", "total_price": 60.0},
            {"name": "Discount", "total_price": -15.0},
        ]
        assert not self._reasons("85.00", ["40.00", "60.00"], line_items=lines)

    def test_negative_line_that_is_a_product_is_not_a_discount(self) -> None:
        lines = [{"name": "Deposit return glass", "total_price": -15.0}]
        assert self._reasons("85.00", ["40.00", "60.00"], line_items=lines)

    def test_refund_with_items_far_from_the_total_needs_review(self) -> None:
        assert self._reasons("-100.00", ["-10.00"])

    def test_consistent_refund_is_not_flagged(self) -> None:
        assert not self._reasons("-30.00", ["-30.00"])


def test_a_flag_clears_when_one_documents_figures_reconcile() -> None:
    """Round 9 (SOUVENIRS DU LYS): a bill whose items plus its printed tax make
    the total stays clear when its card slip, printing no tax, joins it."""
    from alibi.clouds.review import _items_suspect

    bill = {
        "_cv_needs_review": True,
        "tax": 2.25,
        "line_items": [{"total_price": 99.95}],
        "raw_text": (
            "SAMPLE SOUVENIRS\n27/04/2026 6:56PM 0001\n5 @ $19.99\n"
            "NON-taxable $99.95\nNON-taxable $5.99\nSOUVENIR T12 $14.99\n"
            "MDSE ST $120.93\nTPS $0.75\nTVQ $1.50\n***TOTAL $123.18\n"
            "CASH $21.00\nCHARGE1 $102.18"
        ),
    }
    slip = {"raw_text": "SALE\nVISA\nAMOUNT $102.18\nAPPROVED"}
    items = [Decimal("99.95"), Decimal("5.99"), Decimal("14.99")]
    assert not _items_suspect([bill, slip], Decimal("123.18"), items)
    assert _items_suspect([bill, slip], Decimal("150.00"), items)
