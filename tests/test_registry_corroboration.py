"""Vendor corroboration at collapse from registry identity or a shared
registration (round 8, identity O2/O5). Synthetic receipts only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alibi.clouds.collapse import try_collapse
from alibi.clouds.correction import move_bundle, recollapse_cloud
from alibi.clouds.formation import cloud_registry_ids
from alibi.db import v2_store
from alibi.db.connection import DatabaseManager
from alibi.db.models import Cloud, CloudStatus, FactStatus
from alibi.extraction.yaml_cache import write_yaml_cache
from alibi.identities import matching, store
from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash
from alibi.services.identity import link_vendor_label

COMPANY_VAT = "10200300A"


def _bundle(
    btype: str,
    bid: str,
    vendor: str,
    vat: str | None = None,
    total: str = "12.40",
    legal: str | None = None,
    when: str = "2026-06-08 10:00:00",
) -> dict[str, Any]:
    vendor_data: dict[str, Any] = {"name": vendor}
    if vat:
        vendor_data["vat_number"] = vat
    if legal:
        vendor_data["legal_name"] = legal
    return {
        "bundle_id": bid,
        "bundle_type": btype,
        "atoms": [
            {"atom_type": "vendor", "data": vendor_data},
            {
                "atom_type": "amount",
                "data": {"value": total, "currency": "EUR", "semantic_type": "total"},
            },
            {"atom_type": "datetime", "data": {"value": when}},
        ],
    }


def _collapse(bundles: list[dict[str, Any]], ids: dict | None = None) -> Any:
    return try_collapse(Cloud(id="c", status=CloudStatus.FORMING), bundles, ids)


LABEL = ("payment_record", "s", "NOMAD CAFE LABEL")
COMPANY = ("basket", "r", "S & A Hospitality Ltd", COMPANY_VAT)


class TestRegistryCorroboration:
    def test_equal_registry_ids_confirm_a_label_slip(self) -> None:
        bundles = [_bundle(*COMPANY), _bundle(*LABEL)]
        assert _collapse(bundles, {"r": "id1", "s": "id1"}).fact.status == (
            FactStatus.CONFIRMED
        )

    def test_without_registry_ids_it_stays_partial(self) -> None:
        bundles = [_bundle(*COMPANY), _bundle(*LABEL)]
        assert _collapse(bundles).fact.status == FactStatus.PARTIAL

    def test_different_one_missing_or_third_missing_stay_partial(self) -> None:
        bundles = [_bundle(*COMPANY), _bundle(*LABEL)]
        for ids in (
            {"r": "id1", "s": "id2"},
            {"r": "id1", "s": None},
            {"r": "id1"},
        ):
            assert _collapse(bundles, ids).fact.status == FactStatus.PARTIAL
        three = bundles + [_bundle("payment_record", "s2", "OTHER LABEL")]
        res = _collapse(three, {"r": "id1", "s": "id1", "s2": None})
        assert res.fact.status == FactStatus.PARTIAL

    def test_registry_never_replaces_the_amount(self) -> None:
        bundles = [_bundle(*COMPANY), _bundle(*LABEL, total="19.99")]
        res = _collapse(bundles, {"r": "id1", "s": "id1"})
        assert not res.collapsed or res.fact.status != FactStatus.CONFIRMED

    def test_same_registration_under_latin_and_greek_names_confirms(self) -> None:
        bundles = [
            _bundle("basket", "r", "YPERAGORA", "60024172V"),
            _bundle("payment_record", "s", "ΥΠΕΡΑΓΟΡΑ ΕΠΕ", "CY60024172V"),
        ]
        assert _collapse(bundles).fact.status == FactStatus.CONFIRMED

    def test_acquirer_registration_is_no_merchants(self) -> None:
        # 45 minutes apart: no time evidence, only the shared registration.
        bundles = [
            _bundle("basket", "r", "Shop One", "10111111A"),
            _bundle(
                "payment_record",
                "s",
                "JCC PAYMENT SYSTEMS",
                "10111111A",
                when="2026-06-08 10:45:00",
            ),
        ]
        assert _collapse(bundles).fact.status == FactStatus.PARTIAL

    def test_two_duplicate_baskets_of_one_registry_id_stay_partial(self) -> None:
        # Different minutes: not two readings of one receipt, only one id.
        bundles = [
            _bundle("basket", "a", "Name One"),
            _bundle("basket", "b", "Other", when="2026-06-08 10:07:00"),
        ]
        res = _collapse(bundles, {"a": "id1", "b": "id1"})
        assert res.fact.status == FactStatus.PARTIAL


# ---------------------------------------------------------------------------
# Database level: owner label link, collapse, recollapse, correction
# ---------------------------------------------------------------------------


def _ingest(db: DatabaseManager, tmp_path: Path, name: str, data: dict) -> None:
    src = tmp_path / "inbox" / f"{name}.jpg"
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(b"synthetic-" + name.encode())
    write_yaml_cache(src, data, data["document_type"], file_hash=compute_file_hash(src))
    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error


def _receipt(vendor: str, vat: str | None, total: str, time: str) -> dict:
    data = {
        "document_type": "receipt",
        "vendor": vendor,
        "date": "2026-06-08",
        "time": time,
        "total": total,
        "currency": "EUR",
        "payment_method": "visa",
        "line_items": [{"name": "Coffee", "quantity": 1, "total_price": total}],
    }
    if vat:
        data["vendor_vat"] = vat
    return data


def _slip(vendor: str, total: str, time: str) -> dict:
    return {
        "document_type": "payment_confirmation",
        "vendor": vendor,
        "date": "2026-06-08",
        "time": time,
        "total": total,
        "currency": "EUR",
        "payment_method": "card",
    }


def _facts(db: DatabaseManager) -> list[dict[str, Any]]:
    return [dict(r) for r in db.fetchall("SELECT * FROM facts")]


def _linked_company(db: DatabaseManager, tmp_path: Path) -> str:
    _ingest(
        db,
        tmp_path,
        "co",
        _receipt("S & A Hospitality Ltd", COMPANY_VAT, "3.00", "08:00:00"),
    )
    company = matching.exact_vendor_identity_id(db, COMPANY_VAT)
    assert company
    link_vendor_label(db, company, "NOMAD CAFE LABEL")
    return company


def test_label_slip_of_a_linked_company_collapses_confirmed(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _linked_company(db, tmp_path)
    _ingest(
        db,
        tmp_path,
        "bill",
        _receipt("S & A Hospitality Ltd", COMPANY_VAT, "12.40", "10:00:00"),
    )
    _ingest(db, tmp_path, "slip", _slip("NOMAD CAFE LABEL", "12.40", "10:01:00"))
    paired = [f for f in _facts(db) if f["total_amount"] == 12.4]
    assert len(paired) == 1
    assert paired[0]["status"] == "confirmed"
    assert paired[0]["vendor_key"] == COMPANY_VAT
    # The same cloud re-collapsed later (reconcile, reextract) stays confirmed.
    fid = recollapse_cloud(db, paired[0]["cloud_id"])
    assert fid is not None
    assert v2_store.get_fact_by_id(db, fid)["status"] == "confirmed"


def test_historical_name_member_does_not_corroborate(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A name the system learned by itself is no owner decision."""
    _ingest(
        db,
        tmp_path,
        "co",
        _receipt("S & A Hospitality Ltd", COMPANY_VAT, "12.40", "10:00:00"),
    )
    company = matching.exact_vendor_identity_id(db, COMPANY_VAT)
    assert company
    store.add_member(db, company, "name", "MINI MARKET", source="historical")
    cloud = db.fetchone("SELECT cloud_id FROM facts")["cloud_id"]
    bundles = v2_store.get_cloud_bundle_data(db, cloud)
    bundles.append(_bundle("payment_record", "slip", "MINI MARKET", total="12.40"))
    ids = cloud_registry_ids(db, bundles)
    assert ids["slip"] is None
    assert _collapse(bundles, ids).fact.status == FactStatus.PARTIAL


def test_moving_a_label_slip_into_the_merchants_cloud_stays_confirmed(
    db: DatabaseManager, tmp_path: Path
) -> None:
    # The slip arrives while the label is still unknown: its own fact.
    _ingest(db, tmp_path, "slip", _slip("NOMAD CAFE LABEL", "12.40", "10:01:00"))
    _ingest(
        db,
        tmp_path,
        "bill",
        _receipt("S & A Hospitality Ltd", COMPANY_VAT, "12.40", "10:00:00"),
    )
    assert len(_facts(db)) == 2
    company = matching.exact_vendor_identity_id(db, COMPANY_VAT)
    assert company
    link_vendor_label(db, company, "NOMAD CAFE LABEL")
    slip_bundle = db.fetchone(
        "SELECT b.id, b.cloud_id FROM bundles b JOIN documents d "
        "ON d.id = b.document_id WHERE b.bundle_type = 'payment_record'"
    )
    bill_cloud = db.fetchone(
        "SELECT cloud_id FROM facts WHERE vendor_key = ?", (COMPANY_VAT,)
    )["cloud_id"]

    res = move_bundle(db, slip_bundle["id"], bill_cloud)
    assert res.success and res.target_fact_id
    fact = v2_store.get_fact_by_id(db, res.target_fact_id)
    assert fact["status"] == "confirmed"
    # The correction record scores the label slip against its receipt as the
    # same vendor (it was 0 without registry evidence).
    row = db.fetchone("SELECT vendor_similarity FROM cloud_correction_history")
    assert row["vendor_similarity"] == 1.0


def test_unlinked_different_names_record_no_vendor_similarity(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest(db, tmp_path, "slip", _slip("SOME OTHER LABEL", "12.40", "10:01:00"))
    _ingest(
        db,
        tmp_path,
        "bill",
        _receipt("S & A Hospitality Ltd", COMPANY_VAT, "12.40", "10:00:00"),
    )
    slip_bundle = db.fetchone(
        "SELECT id FROM bundles WHERE bundle_type = 'payment_record'"
    )
    bill_cloud = db.fetchone(
        "SELECT cloud_id FROM facts WHERE vendor_key = ?", (COMPANY_VAT,)
    )["cloud_id"]
    assert move_bundle(db, slip_bundle["id"], bill_cloud).success
    row = db.fetchone("SELECT vendor_similarity FROM cloud_correction_history")
    assert row["vendor_similarity"] == 0.0
