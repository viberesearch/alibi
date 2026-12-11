"""DatabaseManager.atomic(): one commit or none for a block of store calls."""

from typing import Any

import pytest


def _names(db: Any) -> list[str]:
    return [r["name"] for r in db.fetchall("SELECT name FROM users ORDER BY name")]


def _add(db: Any, name: str) -> None:
    db.execute("INSERT INTO users (id, name) VALUES (?, ?)", (name, name))
    db.get_connection().commit()  # as the store functions do


def test_atomic_rolls_back_direct_commits_and_transactions(db: Any) -> None:
    before = _names(db)
    with pytest.raises(RuntimeError):
        with db.atomic():
            _add(db, "a")
            with db.transaction() as cur:
                cur.execute("INSERT INTO users (id, name) VALUES ('b', 'b')")
            raise RuntimeError("crash mid-rebuild")
    assert _names(db) == before


def test_atomic_commits_at_the_end(db: Any) -> None:
    before = _names(db)
    with db.atomic():
        _add(db, "a")
        with pytest.raises(ValueError):
            with db.transaction() as cur:
                cur.execute("INSERT INTO users (id, name) VALUES ('b', 'b')")
                raise ValueError("inner failure undoes only its block")
        _add(db, "c")
    assert _names(db) == sorted(before + ["a", "c"])
    db.get_connection().rollback()  # nothing is left uncommitted
    assert _names(db) == sorted(before + ["a", "c"])


def test_transaction_outside_atomic_commits(db: Any) -> None:
    with db.transaction() as cur:
        cur.execute("INSERT INTO users (id, name) VALUES ('t', 't')")
    db.get_connection().rollback()
    assert "t" in _names(db)


def test_atomic_holds_the_write_lock_from_the_start(db: Any) -> None:
    """A block that reads first must not fail when another connection commits
    before its first write (a deferred transaction cannot upgrade then)."""
    import sqlite3

    other = sqlite3.connect(str(db.db_path), timeout=0.2)
    with db.atomic():
        db.fetchall("SELECT * FROM users")
        with pytest.raises(sqlite3.OperationalError):  # waits for the block
            other.execute("INSERT INTO users (id, name) VALUES ('o', 'o')")
        _add(db, "a")
    other.execute("INSERT INTO users (id, name) VALUES ('o', 'o')")
    other.commit()
    other.close()
    assert {"a", "o"} <= set(_names(db))


def test_atomic_inside_transaction_is_refused(db: Any) -> None:
    before = _names(db)
    with pytest.raises(RuntimeError):
        with db.transaction() as cur:
            cur.execute("INSERT INTO users (id, name) VALUES ('t', 't')")
            with db.atomic():
                _add(db, "a")
    assert _names(db) == before
    assert not db.get_connection().in_transaction
