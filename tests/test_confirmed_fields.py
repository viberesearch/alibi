"""Confirmed item values and reconcile repairs survive a re-ingest from the YAML.

Synthetic receipts only. Each round trip ingests a real ``.alibi.yaml`` from
the (test-isolated) YAML store, changes an item through a service, and
re-ingests the YAML: the values and the ``user_confirmed`` stamp must be back.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.atoms.parser import parse_extraction
from alibi.db.connection import DatabaseManager
from alibi.extraction.yaml_cache import OWNER_ONLY_DOCUMENT_KEYS, write_yaml_cache
from alibi.processing.pipeline import ProcessingPipeline, compute_file_hash
from alibi.services import confirmed_fields as cf
from alibi.services.ingestion import check_yaml_changed

MILK = {
    "name": "Organic Milk 1L",
    "quantity": 1,
    "total_price": "2.10",
    "brand": "Farm Fresh",
    "name_en": "Organic Milk 1L",
}
BREAD = {"name": "Rye Bread", "quantity": 1, "total_price": "3.20"}


def _receipt(
    items: list[dict[str, Any]],
    total: str = "5.30",
    vendor: str = "Test Shop",
    date: str = "2026-09-07",
) -> dict[str, Any]:
    return {
        "document_type": "receipt",
        "vendor": vendor,
        "date": date,
        "total": total,
        "currency": "EUR",
        "line_items": items,
    }


def _ingest(db: DatabaseManager, tmp_path: Path, name: str, data: dict) -> Path:
    """Write ``data`` as the YAML of a new source file and ingest it."""
    src = tmp_path / "inbox" / f"{name}.jpg"
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(b"synthetic-" + name.encode())
    # The owner marks a document in its YAML; an extraction cannot carry the mark.
    marks = {k: data[k] for k in OWNER_ONLY_DOCUMENT_KEYS if k in data}
    path = write_yaml_cache(src, data, "receipt", file_hash=compute_file_hash(src))
    if marks:
        assert path is not None
        stored = yaml.safe_load(path.read_text())
        path.write_text(yaml.safe_dump({**stored, **marks}, sort_keys=False))
    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error
    return src


def _reingest(db: DatabaseManager, src: Path) -> None:
    result = ProcessingPipeline(db).ingest_from_yaml(db, src)
    assert result.success, result.error


def _yaml_of(db: DatabaseManager, src: Path) -> Path:
    row = db.fetchone(
        "SELECT yaml_path FROM documents WHERE file_path = ?", (str(src.resolve()),)
    )
    return Path(row["yaml_path"])


def _item(db: DatabaseManager, name_like: str) -> dict[str, Any]:
    rows = db.fetchall(
        "SELECT * FROM fact_items WHERE name LIKE ?", (f"%{name_like}%",)
    )
    assert len(rows) == 1, [dict(r) for r in rows]
    return dict(rows[0])


# ---------------------------------------------------------------------------
# Parser and collapse
# ---------------------------------------------------------------------------


class TestParse:
    def test_confirmed_line_reaches_the_atom(self) -> None:
        line = {
            **MILK,
            "category_path": "Food > Dairy > Milk",
            "comparable_name": "milk",
            "confirmed": ["category_path", "comparable_name", "brand"],
        }
        atoms = parse_extraction("d1", _receipt([BREAD, line])).atoms
        items = [a.data for a in atoms if a.atom_type.value == "item"]
        assert [i["line_index"] for i in items] == [0, 1]
        assert "confirmed" not in items[0]
        assert items[1]["confirmed"] == {
            "category_path": "food > dairy > milk",
            "comparable_name": "milk",
            "brand": "Farm Fresh",
        }

    def test_bad_path_and_unknown_field_are_dropped(self, caplog: Any) -> None:
        line = {
            **MILK,
            "category_path": "food > nonsense",
            "confirmed": ["category_path", "colour", "brand"],
        }
        atoms = parse_extraction("d1", _receipt([line])).atoms
        item = next(a.data for a in atoms if a.atom_type.value == "item")
        assert item["confirmed"] == {"brand": "Farm Fresh"}
        assert "not in the taxonomy" in caplog.text
        assert "unknown confirmed field" in caplog.text

    def test_yaml_values_and_stamp_on_ingest(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(
            db, tmp_path, "r1", _receipt([MILK, {**BREAD, "name_en": "Bread"}])
        )
        path = _yaml_of(db, src)  # the owner adds the keys by hand
        path.write_text(
            path.read_text().replace(
                "  brand: Farm Fresh\n",
                "  brand: Farm Fresh\n  category_path: food > dairy > milk\n"
                "  comparable_name: milk\n"
                "  confirmed: [category_path, comparable_name, brand]\n",
            )
        )
        _reingest(db, src)
        milk = _item(db, "Milk")
        assert (milk["category_path"], milk["comparable_name"], milk["brand"]) == (
            "food > dairy > milk",
            "milk",
            "Farm Fresh",
        )
        assert milk["enrichment_source"] == "user_confirmed"
        assert milk["enrichment_confidence"] == 1.0
        # A line without `confirmed` is stored as before: no comparable_name
        # from name_en, no path, no stamp.
        bread = _item(db, "Bread")
        assert bread["comparable_name"] is None
        assert bread["category_path"] is None
        assert bread["enrichment_source"] is None


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _confirm_path(db: DatabaseManager, item_id: str, path: str, name: str) -> None:
    with db.transaction() as cur:
        cur.execute(
            "UPDATE fact_items SET category_path = ?, comparable_name = ?, "
            "enrichment_source = 'user_confirmed', enrichment_confidence = 1.0 "
            "WHERE id = ?",
            (path, name, item_id),
        )


class TestWriter:
    def test_edit_in_place_keeps_comments_and_other_lines(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        yaml_path = _yaml_of(db, src)
        text = yaml_path.read_text().replace(
            "- name: Rye Bread", "# owner note\n- name: Rye Bread  # baked today"
        )
        yaml_path.write_text(text)
        _reingest(db, src)  # the hand edit is ingested first
        before = yaml_path.read_text()
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")

        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})

        assert report.written == [bread["id"]] and report.files == 1
        after = yaml_path.read_text()
        assert "# owner note\n- name: Rye Bread  # baked today\n" in after
        added = [ln for ln in after.splitlines() if ln not in before.splitlines()]
        assert added == [
            "  category_path: food > bakery",
            "  confirmed: [category_path]",
        ]
        assert check_yaml_changed(db, src) is False

    def test_round_trip_restores_value_and_stamp(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")
        cf.persist_confirmed(db, {bread["id"]: ["category_path", "comparable_name"]})

        _reingest(db, src)

        again = _item(db, "Bread")
        assert again["id"] != bread["id"]  # rebuilt from the YAML
        assert (again["category_path"], again["comparable_name"]) == (
            "food > bakery",
            "rye bread",
        )
        assert again["enrichment_source"] == "user_confirmed"

    def test_repeat_confirm_does_not_touch_the_file(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")
        cf.persist_confirmed(db, {bread["id"]: ["category_path"]})
        once = _yaml_of(db, src).read_bytes()
        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})
        assert report.written == [bread["id"]] and report.files == 0
        assert _yaml_of(db, src).read_bytes() == once

    def test_pending_owner_edit_is_not_overwritten(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        yaml_path = _yaml_of(db, src)
        yaml_path.write_text(yaml_path.read_text().replace("3.20", "3.30"))
        edited = yaml_path.read_bytes()
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")

        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})

        assert report.skipped == [(bread["id"], "YAML has edits not yet ingested")]
        assert yaml_path.read_bytes() == edited
        assert check_yaml_changed(db, src) is True  # still pending for ingest

    def test_crlf_and_symlink_are_kept(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        yaml_path = _yaml_of(db, src)
        real = tmp_path / "elsewhere.alibi.yaml"
        real.write_bytes(yaml_path.read_bytes().replace(b"\n", b"\r\n"))
        yaml_path.unlink()
        yaml_path.symlink_to(real)
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ?",
                (hashlib.sha256(real.read_bytes()).hexdigest(),),
            )
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")

        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})

        assert report.written == [bread["id"]]
        assert yaml_path.is_symlink()
        data = real.read_bytes()
        assert b"  category_path: food > bakery\r\n" in data
        assert b"\n" not in data.replace(b"\r\n", b"")
        assert check_yaml_changed(db, src) is False

    def _drop_line_index(self, db: DatabaseManager) -> None:
        """Make the atoms look like ones written before line_index existed."""
        for row in db.fetchall("SELECT id, data FROM atoms WHERE atom_type = 'item'"):
            data = json.loads(row["data"])
            data.pop("line_index", None)
            with db.transaction() as cur:
                cur.execute(
                    "UPDATE atoms SET data = ? WHERE id = ?",
                    (json.dumps(data), row["id"]),
                )

    def test_older_atoms_are_matched_by_name(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        self._drop_line_index(db)
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")
        assert cf.persist_confirmed(db, {bread["id"]: ["category_path"]}).written
        _reingest(db, src)
        assert _item(db, "Bread")["category_path"] == "food > bakery"
        assert _item(db, "Milk")["category_path"] is None

    def test_respelled_older_name_matches_by_total(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        carrots = {
            "name": "KAPPOTA-CARROTS A PER",
            "quantity": 1,
            "total_price": "1.02",
        }
        beans = {"name": "BEANS GREEN PER", "quantity": 1, "total_price": "1.02"}
        _ingest(db, tmp_path, "r1", _receipt([carrots, BREAD], total="4.22"))
        self._drop_line_index(db)
        item = _item(db, "CARROTS")
        with db.transaction() as cur:  # as a history respelling leaves it
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Carrots A per') "
                "WHERE id = ?",
                (item["atom_id"],),
            )
        _confirm_path(db, item["id"], "food > produce > vegetables", "carrots")
        assert cf.persist_confirmed(db, {item["id"]: ["category_path"]}).written

        # A different product at the same price is not taken for it.
        _ingest(
            db, tmp_path, "r2", _receipt([beans], "1.02", "Farm Stall", "2026-09-10")
        )
        self._drop_line_index(db)
        bean = _item(db, "BEANS")
        with db.transaction() as cur:
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Carrots A per') "
                "WHERE id = ?",
                (bean["atom_id"],),
            )
            cur.execute(  # collapse names the item as its atom is named
                "UPDATE fact_items SET name = 'Carrots A per' WHERE id = ?",
                (bean["id"],),
            )
        _confirm_path(db, bean["id"], "food > produce > vegetables", "carrots")
        report = cf.persist_confirmed(db, {bean["id"]: ["category_path"]})
        assert report.skipped == [(bean["id"], "line not found")]

    def test_identical_older_lines_take_one_line_each(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([BREAD, BREAD], total="6.40"))
        self._drop_line_index(db)
        ids = [r["id"] for r in db.fetchall("SELECT id FROM fact_items")]
        assert len(ids) == 2
        for item_id in ids:
            _confirm_path(db, item_id, "food > bakery", "rye bread")

        report = cf.persist_confirmed(db, {i: ["category_path"] for i in ids})

        assert sorted(report.written) == sorted(ids)
        assert _yaml_of(db, src).read_text().count("confirmed: [category_path]") == 2

    def test_same_name_and_price_on_different_lines_is_not_written(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        other = {**BREAD, "brand": "Baker Bros"}
        src = _ingest(db, tmp_path, "r1", _receipt([BREAD, other], total="6.40"))
        self._drop_line_index(db)
        before = _yaml_of(db, src).read_bytes()
        item_id = db.fetchone("SELECT id FROM fact_items LIMIT 1")["id"]
        _confirm_path(db, item_id, "food > bakery", "rye bread")

        report = cf.persist_confirmed(db, {item_id: ["category_path"]})

        assert report.skipped == [(item_id, "ambiguous line")]
        assert _yaml_of(db, src).read_bytes() == before

    def test_flow_style_item_with_comments_is_skipped(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK]))
        yaml_path = _yaml_of(db, src)
        text = yaml_path.read_text()
        head = text[: text.index("line_items:")]
        yaml_path.write_text(
            head + "line_items:\n- {name: Organic Milk 1L, quantity: 1, "
            "total_price: '2.10'}  # typed by hand\n"
        )
        _reingest(db, src)
        before = yaml_path.read_bytes()
        milk = _item(db, "Milk")
        _confirm_path(db, milk["id"], "food > dairy > milk", "milk")

        report = cf.persist_confirmed(db, {milk["id"]: ["category_path"]})

        assert report.skipped and "comments" in report.skipped[0][1]
        assert yaml_path.read_bytes() == before


class TestWrongLineGuards:
    """Found by the adversarial review: a value must never land on another line."""

    _drop = TestWriter._drop_line_index

    def _items(self, path: Path) -> list[dict[str, Any]]:
        return yaml.safe_load(path.read_text())["line_items"]

    def test_twins_confirmed_in_separate_calls(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([BREAD, BREAD], total="6.40"))
        self._drop(db)
        first, second = [r["id"] for r in db.fetchall("SELECT id FROM fact_items")]
        _confirm_path(db, first, "food > bakery", "rye bread")
        _confirm_path(db, second, "food > bakery", "dark rye")
        cf.persist_confirmed(db, {first: ["comparable_name"]})
        cf.persist_confirmed(db, {second: ["comparable_name"]})
        names = sorted(i.get("comparable_name") for i in self._items(_yaml_of(db, src)))
        assert names == ["dark rye", "rye bread"]

    def test_two_atoms_claiming_one_line_are_refused(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        choc = {"name": "MILK CHOCOLATE 1L", "quantity": 1, "total_price": "2.00"}
        milk = {"name": "MILK", "quantity": 1, "total_price": "2.00"}
        src = _ingest(db, tmp_path, "r1", _receipt([choc, milk], total="4.00"))
        self._drop(db)
        a = _item(db, "CHOCOLATE")
        b = dict(db.fetchone("SELECT * FROM fact_items WHERE name = 'MILK'"))
        with db.transaction() as cur:  # history respelled the first to "Milk"
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Milk') WHERE id = ?",
                (a["atom_id"],),
            )
        _confirm_path(db, a["id"], "food > snacks", "chocolate milk")
        _confirm_path(db, b["id"], "food > dairy > milk", "milk")
        before = _yaml_of(db, src).read_bytes()
        report = cf.persist_confirmed(
            db, {a["id"]: ["category_path"], b["id"]: ["category_path"]}
        )
        assert sorted(r for _i, r in report.skipped) == ["ambiguous line"] * 2
        assert _yaml_of(db, src).read_bytes() == before

    def test_stale_line_index_is_refused(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        path = _yaml_of(db, src)
        data = yaml.safe_load(path.read_text())
        data["line_items"].reverse()  # another tool reordered and re-hashed
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        with db.transaction() as cur:
            cur.execute(
                "UPDATE documents SET yaml_hash = ?",
                (hashlib.sha256(path.read_bytes()).hexdigest(),),
            )
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "food > bakery", "rye bread")
        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})
        assert report.skipped == [
            (bread["id"], "line_index does not match the YAML line")
        ]

    def test_path_outside_taxonomy_is_refused(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        bread = _item(db, "Bread")
        _confirm_path(db, bread["id"], "bakery", "rye bread")
        report = cf.persist_confirmed(db, {bread["id"]: ["category_path"]})
        assert report.skipped == [(bread["id"], "category_path not in the taxonomy")]

    def test_shared_alias_confirms_one_item_only(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        src = _ingest(db, tmp_path, "r1", _receipt([BREAD, BREAD], total="6.40"))
        path = _yaml_of(db, src)
        head = path.read_text()[: path.read_text().index("line_items:")]
        path.write_text(
            head + "line_items:\n- &a {name: Rye Bread, quantity: 1, "
            "total_price: '3.20'}\n- *a\n"
        )
        _reingest(db, src)
        item_id = db.fetchone("SELECT id FROM fact_items LIMIT 1")["id"]
        _confirm_path(db, item_id, "food > bakery", "rye bread")
        assert cf.persist_confirmed(db, {item_id: ["category_path"]}).written
        _reingest(db, src)
        stamps = sorted(
            str(r["enrichment_source"])
            for r in db.fetchall("SELECT enrichment_source FROM fact_items")
        )
        assert stamps == ["None", "user_confirmed"]


class TestLocatorOnOlderAtoms:
    """Round 8: lines the first locator could not find (R6.2)."""

    _drop = TestWriter._drop_line_index

    def _confirm_all(self, db: DatabaseManager) -> dict[str, dict[str, Any]]:
        rows = {r["id"]: dict(r) for r in db.fetchall("SELECT * FROM fact_items")}
        for item_id in rows:
            _confirm_path(db, item_id, "food > bakery", "bread")
        return rows

    def _lines(self, db: DatabaseManager, src: Path) -> list[dict[str, Any]]:
        return yaml.safe_load(_yaml_of(db, src).read_text())["line_items"]

    def test_close_name_is_tried_before_counting_candidates(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        """Two lines share total and quantity; only one has a close name."""
        rye = {"name": "Rye Bread Loaf", "quantity": 1, "total_price": "2.10"}
        tea = {"name": "Jasmine Tea", "quantity": 1, "total_price": "2.10"}
        src = _ingest(db, tmp_path, "r1", _receipt([tea, rye], total="4.20"))
        self._drop(db)
        item = _item(db, "Rye")
        with db.transaction() as cur:  # history respelled it
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Rye Bread') "
                "WHERE id = ?",
                (item["atom_id"],),
            )
        _confirm_path(db, item["id"], "food > bakery", "rye bread")
        report = cf.persist_confirmed(db, {item["id"]: ["category_path"]})
        assert report.written == [item["id"]]
        lines = self._lines(db, src)
        assert "confirmed" not in lines[0]
        assert lines[1]["confirmed"] == ["category_path"]

    def test_barcode_tells_two_lines_of_one_name_apart(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        a = {**BREAD, "barcode": "2100000000011"}
        b = {**BREAD, "barcode": "2100000000028"}
        src = _ingest(db, tmp_path, "r1", _receipt([a, b], total="6.40"))
        self._drop(db)
        rows = {
            r["barcode"]: r["id"]
            for r in db.fetchall("SELECT id, barcode FROM fact_items")
        }
        # Only the second product is confirmed.
        _confirm_path(db, rows["2100000000028"], "food > bakery", "dark rye")
        report = cf.persist_confirmed(db, {rows["2100000000028"]: ["comparable_name"]})
        assert report.written == [rows["2100000000028"]]
        lines = self._lines(db, src)
        assert "comparable_name" not in lines[0]
        assert lines[1]["comparable_name"] == "dark rye"

    def test_indistinguishable_atoms_take_the_lines_in_order(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        a = {**BREAD, "name": "Rye Bread 500G", "unit_quantity": 500}
        b = {**BREAD, "name": "Rye Bread 500G"}
        src = _ingest(db, tmp_path, "r1", _receipt([a, b], total="6.40"))
        self._drop(db)
        ids = list(self._confirm_all(db))
        with db.transaction() as cur:  # both atoms were respelled alike
            cur.execute("UPDATE atoms SET data = json_set(data, '$.name', 'Rye Bread')")
            cur.execute("UPDATE atoms SET data = json_remove(data, '$.unit_quantity')")
        report = cf.persist_confirmed(db, {i: ["category_path"] for i in ids})
        assert sorted(report.written) == sorted(ids) and not report.skipped
        assert all(ln["confirmed"] == ["category_path"] for ln in self._lines(db, src))

    def test_fact_item_renamed_after_ingest_is_found_by_its_new_name(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        line = {"name": "11359558 - B2Y", "quantity": 1, "total_price": "98.00"}
        src = _ingest(db, tmp_path, "r1", _receipt([line, BREAD], total="101.20"))
        self._drop(db)
        item = _item(db, "B2Y")
        with db.transaction() as cur:  # atom reads differently from the item
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Product 85', "
                "'$.total_price', '85.0') WHERE id = ?",
                (item["atom_id"],),
            )
        _confirm_path(db, item["id"], "food > bakery", "shoes")
        report = cf.persist_confirmed(db, {item["id"]: ["category_path"]})
        assert report.written == [item["id"]]
        assert self._lines(db, src)[0]["confirmed"] == ["category_path"]

    def test_two_different_products_with_one_prefix_stay_unwritten(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        one = {"name": "MILK FRESH", "quantity": 1, "total_price": "2.10"}
        two = {"name": "MILK FRESH LIGHT", "quantity": 1, "total_price": "2.10"}
        src = _ingest(db, tmp_path, "r1", _receipt([one, two], total="4.20"))
        self._drop(db)
        item = dict(db.fetchone("SELECT * FROM fact_items ORDER BY name LIMIT 1"))
        with db.transaction() as cur:
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Milk') WHERE id = ?",
                (item["atom_id"],),
            )
        _confirm_path(db, item["id"], "food > dairy > milk", "milk")
        before = _yaml_of(db, src).read_bytes()
        report = cf.persist_confirmed(db, {item["id"]: ["category_path"]})
        assert report.skipped == [(item["id"], "ambiguous line")]
        assert _yaml_of(db, src).read_bytes() == before

    def test_modifier_line_and_missing_total_never_take_a_stamp(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        cream = {"name": "no sour cream", "quantity": 1}
        src = _ingest(db, tmp_path, "r1", _receipt([cream, BREAD], total="3.20"))
        self._drop(db)
        sour = _item(db, "Bread")
        with db.transaction() as cur:  # an item with no price at all
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'Sour Cream', "
                "'$.quantity', '1') WHERE id = ?",
                (sour["atom_id"],),
            )
            cur.execute(
                "UPDATE atoms SET data = json_remove(data, '$.total_price') "
                "WHERE id = ?",
                (sour["atom_id"],),
            )
            cur.execute(
                "UPDATE fact_items SET name = 'Sour Cream' WHERE id = ?", (sour["id"],)
            )
        _confirm_path(db, sour["id"], "food > dairy", "sour cream")
        before = _yaml_of(db, src).read_bytes()
        report = cf.persist_confirmed(db, {sour["id"]: ["category_path"]})
        assert [r for _i, r in report.skipped] == ["line not found"]
        assert _yaml_of(db, src).read_bytes() == before

    def test_bilingual_line_is_taken_by_elimination(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        """A respelled name no line resembles, sharing a word with one line
        of the same total, while the other such line belongs to another atom."""
        carrots = {"name": "KAPOTA/CARROTS", "quantity": 1, "total_price": "1.89"}
        apples = {
            "name": "MHA PRASINA 1KG/GREEN AP",
            "quantity": 1,
            "total_price": "1.89",
        }
        src = _ingest(db, tmp_path, "r1", _receipt([carrots, apples], total="3.78"))
        self._drop(db)
        item = _item(db, "KAPOTA")
        with db.transaction() as cur:
            cur.execute(
                "UPDATE atoms SET data = json_set(data, '$.name', 'CARROTS/CARROTS') "
                "WHERE id = ?",
                (item["atom_id"],),
            )
            cur.execute(
                "UPDATE fact_items SET name = 'CARROTS/CARROTS' WHERE id = ?",
                (item["id"],),
            )
        _confirm_path(db, item["id"], "food > produce > vegetables", "carrots")
        report = cf.persist_confirmed(db, {item["id"]: ["category_path"]})
        assert report.written == [item["id"]]
        lines = self._lines(db, src)
        assert lines[0]["confirmed"] == ["category_path"]
        assert "confirmed" not in lines[1]


def test_reconcile_repairs_the_misread_line_of_two(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.reconcile import reconcile_fact

    bad = {
        "name": "Apples",
        "quantity": 4,
        "unit_price": "5.10",
        "total_price": "20.40",
    }
    good = {
        "name": "Apples",
        "quantity": 1,
        "unit_price": "5.10",
        "total_price": "5.10",
    }
    milk = {"name": "Milk", "quantity": 1, "total_price": "3.00"}
    src = _ingest(db, tmp_path, "r1", _receipt([milk, bad, good], total="13.20"))
    TestWriter()._drop_line_index(db)
    fact_id = db.fetchone("SELECT id FROM facts")["id"]
    result = reconcile_fact(db, fact_id, apply=True)
    assert result.applied and result.yaml_skipped == []
    lines = yaml.safe_load(_yaml_of(db, src).read_text())["line_items"]
    assert "reconciled_from" in lines[1] and float(lines[1]["total_price"]) == 5.1
    assert "reconciled_from" not in lines[2] and lines[2]["total_price"] == "5.10"


# ---------------------------------------------------------------------------
# Confirm paths
# ---------------------------------------------------------------------------


class TestConfirmPaths:
    def test_confirm_enrichment(self, db: DatabaseManager, tmp_path: Path) -> None:
        from alibi.services.enrichment_review import confirm_enrichment

        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        bread = _item(db, "Bread")
        assert confirm_enrichment(
            db, bread["id"], brand="Baker Bros", category="Bakery"
        )
        assert check_yaml_changed(db, src) is False
        _reingest(db, src)
        again = _item(db, "Bread")
        assert (again["brand"], again["category"]) == ("Baker Bros", "Bakery")
        assert again["enrichment_source"] == "user_confirmed"

    def test_coherence_fix_and_its_sibling(
        self, db: DatabaseManager, tmp_path: Path
    ) -> None:
        from alibi.enrichment.coherence_audit import (
            CoherenceFinding,
            apply_coherence_fixes,
        )

        src1 = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        src2 = _ingest(
            db,
            tmp_path,
            "r2",
            _receipt(
                [{**BREAD, "total_price": "3.40"}],
                "3.40",
                "Corner Bakery",
                "2026-09-09",
            ),
        )
        first = db.fetchone(
            "SELECT fi.id FROM fact_items fi WHERE fi.name LIKE '%Bread%' "
            "AND fi.total_price = 3.2"
        )["id"]
        finding = CoherenceFinding(
            item_id=first,
            name="Rye Bread",
            vendor=None,
            comparable_name=None,
            category_path=None,
            reason=None,
            suggested_comparable_name="rye bread",
            suggested_category_path="food > bakery",
            approved=True,
        )
        result = apply_coherence_fixes(db, [finding])
        assert result.propagated_rows == 1
        assert len(result.yaml.written) == 2 and result.yaml.files == 2
        _reingest(db, src1)
        _reingest(db, src2)
        rows = db.fetchall(
            "SELECT category_path, comparable_name, enrichment_source "
            "FROM fact_items WHERE name LIKE '%Bread%'"
        )
        assert [tuple(r) for r in rows] == [
            ("food > bakery", "rye bread", "user_confirmed")
        ] * 2

    def test_snapshot_edit(self, db: DatabaseManager, tmp_path: Path) -> None:
        from alibi.services.snapshot import apply_changes

        src = _ingest(db, tmp_path, "r1", _receipt([MILK, BREAD]))
        bread = _item(db, "Bread")
        with db.transaction() as cur:  # the edit TablePlus made
            cur.execute(
                "UPDATE fact_items SET brand = 'Baker Bros' WHERE id = ?",
                (bread["id"],),
            )
        apply_changes(
            db,
            [
                {
                    "item_id": bread["id"],
                    "field": "brand",
                    "old_value": None,
                    "new_value": "Baker Bros",
                }
            ],
        )
        _reingest(db, src)
        again = _item(db, "Bread")
        assert again["brand"] == "Baker Bros"
        assert again["enrichment_source"] == "user_confirmed"


def test_reconcile_repair_survives_reingest(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.reconcile import reconcile_fact

    # Apples read as 4 x 5.10 = 20.40; the printed line total is 5.10.
    apples = {
        "name": "Apples",
        "quantity": 4,
        "unit_price": "5.10",
        "total_price": "20.40",
    }
    milk = {"name": "Milk", "quantity": 1, "total_price": "3.00"}
    src = _ingest(db, tmp_path, "r1", _receipt([milk, apples], total="8.10"))
    fact_id = db.fetchone("SELECT id FROM facts")["id"]

    result = reconcile_fact(db, fact_id, apply=True)

    assert result.applied and result.yaml_skipped == []
    assert check_yaml_changed(db, src) is False
    text = _yaml_of(db, src).read_text()
    assert "reconciled_from: {total_price: 20.4, unit_price: 5.1}" in text
    _reingest(db, src)
    assert _item(db, "Apples")["total_price"] == pytest.approx(5.10)
    fact_id = db.fetchone("SELECT id FROM facts")["id"]
    assert reconcile_fact(db, fact_id, apply=False).n_fixes == 0


def test_extraction_output_cannot_confirm_itself(
    db: DatabaseManager, tmp_path: Path
) -> None:
    """A `confirmed` key in model output is dropped before the YAML is written."""
    data = _receipt(
        [
            {
                **MILK,
                "category_path": "food > dairy > milk",
                "confirmed": ["category_path"],
            }
        ]
    )
    src = tmp_path / "r1.jpg"
    src.write_bytes(b"synthetic")
    path = write_yaml_cache(src, data, "receipt", file_hash=compute_file_hash(src))
    assert path is not None and "confirmed" not in path.read_text()
    assert "confirmed" not in data["line_items"][0]  # the in-memory copy too
    alt = {
        **_receipt([]),
        "line_items": [],
        "items": [{**MILK, "confirmed": ["brand"]}],
    }
    src2 = tmp_path / "r2.jpg"
    src2.write_bytes(b"synthetic-2")
    write_yaml_cache(src2, alt, "receipt", file_hash=compute_file_hash(src2))
    assert "confirmed" not in alt["items"][0]


@pytest.mark.parametrize(
    ("own", "confirmed", "expected"),
    [
        (None, ["category_path"], "Cheese"),
        ("Non_Item", ["category_path"], "Cheese"),  # an older machine guess
        ("Dairy", ["category_path", "category"], "Dairy"),  # confirmed as well
    ],
)
def test_the_category_follows_a_confirmed_path(
    db: DatabaseManager,
    tmp_path: Path,
    own: str | None,
    confirmed: list[str],
    expected: str,
) -> None:
    src = _ingest(db, tmp_path, "r", _receipt([dict(MILK), dict(BREAD)]))
    path = _yaml_of(db, src)
    stored = yaml.safe_load(path.read_text())
    stored["line_items"][0].update(
        category=own, category_path="food > dairy > cheese", confirmed=confirmed
    )
    path.write_text(yaml.safe_dump(stored, sort_keys=False))
    _reingest(db, src)
    assert _item(db, "Milk")["category"] == expected


def test_setting_a_path_sets_the_category_of_that_item_only(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.correction import update_fact_item

    for name, day in (("a", "2026-09-07"), ("b", "2026-09-08")):
        _ingest(db, tmp_path, name, _receipt([dict(MILK), dict(BREAD)], date=day))
    rows = db.fetchall("SELECT id FROM fact_items WHERE name LIKE '%Milk%' ORDER BY id")
    db.get_connection().execute("UPDATE fact_items SET category = 'Non_Item'")
    db.get_connection().commit()
    first, second = (r["id"] for r in rows)
    assert update_fact_item(db, first, {"category_path": "food > dairy > milk"})
    got = {r["id"]: r["category"] for r in db.fetchall("SELECT * FROM fact_items")}
    assert (got[first], got[second]) == ("Milk", "Non_Item")


def test_setting_a_path_keeps_a_confirmed_category(
    db: DatabaseManager, tmp_path: Path
) -> None:
    from alibi.services.correction import update_fact_item
    from alibi.services.enrichment_review import confirm_enrichment

    _ingest(db, tmp_path, "r", _receipt([dict(MILK), dict(BREAD)]))
    item_id = _item(db, "Milk")["id"]
    assert confirm_enrichment(db, item_id, category="Plant Drinks")
    assert update_fact_item(db, item_id, {"category_path": "food > dairy > milk"})
    assert _item(db, "Milk")["category"] == "Plant Drinks"
