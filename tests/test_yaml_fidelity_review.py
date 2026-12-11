"""Regression tests for the review of the YAML-fidelity change (round 8).

Synthetic receipts only. Each test reproduces one defect found in review:
cleanup-duplicates flagging the copy that stays, a deleted line coming back
through a photo that spells it differently, a re-extraction that repeats the old
lines counting as an improvement, and a confirmed value moving to a longer
product name.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from alibi.clouds.correction import recollapse_cloud
from alibi.db.connection import DatabaseManager
from alibi.services import confirmed_fields as cf
from alibi.services import correction as svc
from alibi.services import reextract as rx
from tests.test_confirmed_fields import (
    BREAD,
    MILK,
    _confirm_path,
    _ingest,
    _item,
    _receipt,
)
from tests.test_yaml_fidelity import (
    EGGS,
    EXTRA,
    _fact,
    _ingest_with_text,
    _names,
    _structurer,
)


def _single_cloud(db: DatabaseManager) -> str:
    clouds = {r["cloud_id"] for r in db.fetchall("SELECT cloud_id FROM facts")}
    assert len(clouds) == 1, clouds
    return next(iter(clouds))


def _rebuild(db: DatabaseManager, cloud: str) -> list[str]:
    conn = db.get_connection()
    conn.execute("DELETE FROM fact_items")
    conn.execute("DELETE FROM facts")
    conn.commit()
    recollapse_cloud(db, cloud)
    return _names(db)


def _flagged(db: DatabaseManager) -> list[str]:
    return [
        r["data"]
        for r in db.fetchall(
            "SELECT data FROM atoms WHERE json_extract(data, '$.excluded') = 1"
        )
    ]


def test_cleanup_duplicates_keeps_the_line_through_a_recollapse(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Dropping the second copy of a line must not flag the copy that stays."""
    from alibi.commands import maintenance

    _ingest(db, tmp_path, "a", _receipt([MILK, BREAD], total="5.30"))
    _ingest(db, tmp_path, "b", _receipt([MILK, BREAD], total="5.30"))
    cloud = _single_cloud(db)
    fact = db.fetchone("SELECT id FROM facts")
    bread = db.fetchone("SELECT * FROM fact_items WHERE name LIKE '%Bread%'")
    twin = db.fetchone(
        "SELECT a.id FROM atoms a JOIN bundle_atoms ba ON ba.atom_id = a.id "
        "JOIN bundles b ON b.id = ba.bundle_id WHERE b.cloud_id = ? "
        "AND a.atom_type = 'item' AND a.id != ? "
        "AND json_extract(a.data, '$.name') = 'Rye Bread'",
        (cloud, bread["atom_id"]),
    )
    assert twin is not None
    # The state before collapse dropped cross-document copies: both are in.
    conn = db.get_connection()
    conn.execute(
        "INSERT INTO fact_items (id, fact_id, atom_id, name, total_price, quantity) "
        "VALUES ('dup', ?, ?, ?, ?, 1)",
        (fact["id"], twin["id"], bread["name"], bread["total_price"]),
    )
    conn.commit()

    with patch("alibi.commands.maintenance.get_db", return_value=db):
        res = CliRunner().invoke(maintenance.db_cleanup_duplicates, ["--execute"])
    assert res.exit_code == 0, res.output
    assert _names(db).count("Rye Bread") == 1
    assert _rebuild(db, cloud).count("Rye Bread") == 1
    assert _flagged(db) == []


@pytest.mark.parametrize("first_has_variant", [False, True])
@pytest.mark.parametrize(
    "variant", ["Cold Brew", "Cold Brew Sh0t", "ColdBrew Shot", "COLD BREW SHOT "]
)
def test_deleted_line_stays_deleted_when_another_photo_spells_it_differently(
    db: DatabaseManager, tmp_path: Path, variant: str, first_has_variant: bool
) -> None:
    items = [MILK, BREAD, EXTRA]
    other = [MILK, BREAD, {**EXTRA, "name": variant}]
    first, second = (other, items) if first_has_variant else (items, other)
    _ingest(db, tmp_path, "a", _receipt(first, total="7.30"))
    _ingest(db, tmp_path, "b", _receipt(second, total="7.30"))
    cloud = _single_cloud(db)
    row = db.fetchone("SELECT id FROM fact_items WHERE name LIKE 'Cold%'")
    svc.delete_fact_item(db, row["id"])
    names = _rebuild(db, cloud)
    assert not any(n.lower().replace(" ", "").startswith("coldbrew") for n in names)
    assert {"Organic Milk", "Rye Bread"} <= set(names)


def test_deleted_line_does_not_flag_a_line_the_deleting_photo_also_has(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A same-priced close line that this photo has as well is that line."""
    pair = [{**EXTRA, "name": "Cold Brew Shot"}, {**EXTRA, "name": "Cold Brew Large"}]
    _ingest(db, tmp_path, "a", _receipt([MILK] + pair, total="6.00"))
    _ingest(db, tmp_path, "b", _receipt([MILK] + pair[::-1], total="6.00"))
    _single_cloud(db)
    row = db.fetchone("SELECT id FROM fact_items WHERE name = 'Cold Brew Shot'")
    svc.delete_fact_item(db, row["id"])
    flagged = _flagged(db)
    assert len(flagged) == 2
    assert all("Cold Brew Shot" in d for d in flagged)


def test_other_photo_with_two_close_lines_flags_neither(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """Two candidates with the same total and a close name: no way to tell."""
    _ingest(db, tmp_path, "a", _receipt([MILK, EXTRA], total="4.10"))
    _ingest(
        db,
        tmp_path,
        "b",
        _receipt(
            [
                MILK,
                {**EXTRA, "name": "Cold Brew"},
                {**EXTRA, "name": "Cold Brew Sho"},
            ],
            total="4.10",
        ),
    )
    row = db.fetchone("SELECT atom_id FROM fact_items WHERE name = 'Cold Brew Shot'")
    if row is None:
        pytest.skip("photos were not collapsed into one fact")
    assert cf._other_photo_atoms(db, row["atom_id"], {row["atom_id"]}) == []


def test_reextract_that_repeats_the_old_lines_is_no_improvement(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest_with_text(db, tmp_path, [MILK, BREAD, EGGS])
    with db.transaction() as cur:
        cur.execute(
            "UPDATE fact_items SET category = 'dairy-by-llm', "
            "enrichment_source = 'llm' WHERE name LIKE '%Milk%'"
        )
    svc.delete_fact_item(db, _item(db, "Eggs")["id"])
    res = rx.reextract_fact(
        db,
        _fact(db)["id"],
        apply=True,
        structurer=_structurer([MILK, BREAD, EGGS]),
    )
    assert res.would_change is False and res.applied is False
    row = db.fetchone(
        "SELECT category, enrichment_source FROM fact_items WHERE name LIKE '%Milk%'"
    )
    assert (row["category"], row["enrichment_source"]) == ("dairy-by-llm", "llm")


def test_reextract_that_finds_a_new_line_next_to_a_removed_one_applies(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest_with_text(db, tmp_path, [MILK, EGGS])
    svc.delete_fact_item(db, _item(db, "Eggs")["id"])
    res = rx.reextract_fact(
        db,
        _fact(db)["id"],
        apply=True,
        structurer=_structurer([MILK, EGGS, BREAD]),
    )
    assert res.applied is True
    assert _names(db) == ["Organic Milk", "Rye Bread"]


def test_confirmed_value_does_not_move_to_a_longer_product_name(
    db: DatabaseManager, tmp_path: Path
) -> None:
    _ingest_with_text(db, tmp_path, [MILK])
    milk = _item(db, "Milk")
    _confirm_path(db, milk["id"], "food > dairy > milk", "milk")
    cf.persist_confirmed(db, {milk["id"]: ["category_path"]})
    choc = {"name": "Organic Milk Chocolate", "quantity": 1, "total_price": "2.10"}
    res = rx.reextract_fact(
        db,
        _fact(db)["id"],
        apply=True,
        structurer=_structurer([choc, BREAD, EGGS]),
    )
    doc = res.documents[0]
    row = db.fetchone(
        "SELECT enrichment_source FROM fact_items WHERE name LIKE '%Chocolate%'"
    )
    assert row["enrichment_source"] != "user_confirmed"
    assert doc.confirmed_carried == 0
    assert doc.confirmed_lost


def test_same_product_accepts_respellings_and_rejects_extra_words() -> None:
    assert cf.same_product("cold brew shot", "cold brew sh0t")
    assert cf.same_product("organic milk 1l", "organic milk 1 l")
    assert not cf.same_product("organic milk 1l", "organic milk chocolate")
    assert not cf.same_product("latte large", "latte small")
    assert not cf.same_product("", "latte")
