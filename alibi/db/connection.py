"""Database connection management for Alibi."""

import itertools
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Generator, Optional

from alibi.config import Config, get_config

logger = logging.getLogger(__name__)

_savepoint_ids = itertools.count(1)

# ---------------------------------------------------------------------------
# Register explicit adapters/converters to replace the deprecated defaults
# removed in Python 3.12.  This silences the DeprecationWarning triggered by
# sqlite3.PARSE_DECLTYPES.
# ---------------------------------------------------------------------------


def _adapt_date(val: date) -> str:
    return val.isoformat()


def _adapt_datetime(val: datetime) -> str:
    return val.isoformat()


def _convert_date(val: bytes) -> date:
    return date.fromisoformat(val.decode())


def _convert_datetime(val: bytes) -> datetime:
    return datetime.fromisoformat(val.decode())


sqlite3.register_adapter(date, _adapt_date)
sqlite3.register_adapter(datetime, _adapt_datetime)
sqlite3.register_converter("date", _convert_date)
sqlite3.register_converter("datetime", _convert_datetime)
sqlite3.register_converter("timestamp", _convert_datetime)


class _Connection(sqlite3.Connection):
    """A connection whose commits wait while an ``atomic()`` block is open.

    Store functions commit on their own (``db.get_connection().commit()``).
    Inside ``DatabaseManager.atomic()`` those commits are deferred, so the
    block's work is committed or rolled back as one.
    """

    hold_commits = 0
    open_transactions = 0  # transaction() blocks outside atomic()

    def commit(self) -> None:
        if self.hold_commits:
            return
        super().commit()


class DatabaseManager:
    """Manages SQLite database connections and initialization."""

    def __init__(self, config: Optional[Config] = None) -> None:
        """Initialize database manager with configuration."""
        self.config = config or get_config()
        self._connection: Optional[sqlite3.Connection] = None
        self._migration_checked = False

    @property
    def db_path(self) -> Path:
        """Get the database file path."""
        return self.config.get_absolute_db_path()

    def _get_schema_sql(self) -> str:
        """Load the schema SQL from file."""
        schema_path = Path(__file__).parent / "schema.sql"
        return schema_path.read_text()

    def initialize(self) -> None:
        """Initialize the database with schema and seed default data."""
        # Ensure parent directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = self.get_connection()
        conn.executescript(self._get_schema_sql())

        # Seed default user and space (required by processing pipeline)
        conn.execute(
            "INSERT OR IGNORE INTO users (id, name) VALUES ('system', 'System')"
        )
        conn.execute(
            "INSERT OR IGNORE INTO spaces (id, name, type, owner_id) "
            "VALUES ('default', 'Default', 'private', 'system')"
        )
        conn.commit()

    def get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        if self._connection is None:
            self._connection = sqlite3.connect(
                str(self.db_path),
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
                check_same_thread=False,
                factory=_Connection,
            )
            # Enable foreign keys and WAL mode for concurrent reads
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA journal_mode = WAL")
            # Wait (don't fail instantly) when another connection holds the write
            # lock. WAL lets readers and a writer coexist, but two writers still
            # serialize -- e.g. the API request singleton and the in-process
            # enrichment scheduler's own connection. Without a busy timeout the
            # loser raises "database is locked" immediately; 5s lets it wait.
            self._connection.execute("PRAGMA busy_timeout = 5000")
            # Use Row factory for dict-like access
            self._connection.row_factory = sqlite3.Row
            # Bring an existing-but-stale database up to head on first open, so a
            # plain `lt ...` command never runs against a schema older than the
            # code (which otherwise fails on a missing column).
            self._maybe_auto_migrate()
        return self._connection

    def _maybe_auto_migrate(self) -> None:
        """Apply any pending migrations to an existing database, once.

        Runs at most once per manager. Skips a fresh/uninitialised database
        (those are built from ``schema.sql`` by :meth:`initialize`, already at
        head) and a database already at head. Before mutating, it takes a
        one-shot online backup so a failed or unwanted migration is recoverable.
        Set ``ALIBI_AUTO_MIGRATE=0`` to opt out (e.g. to migrate manually).
        """
        if self._migration_checked:
            return
        self._migration_checked = True
        if os.environ.get("ALIBI_AUTO_MIGRATE", "1") == "0":
            return
        if not self.is_initialized():
            return  # fresh DB — initialize() builds it from schema.sql at head

        from alibi.db.migrate import (
            auto_migrate,
            get_current_version,
            get_pending_migrations,
        )

        conn = self._connection
        assert conn is not None  # set by get_connection before this runs
        if not get_pending_migrations(conn):
            return

        from_version = get_current_version(conn)
        self._backup_before_migrate(from_version)
        applied = auto_migrate(conn)
        logger.info(
            "Auto-migrated database from v%d (+%d migration(s)) to head",
            from_version,
            applied,
        )

    def _backup_before_migrate(self, from_version: int) -> None:
        """Take a one-shot online backup before the first auto-migration."""
        backup_path = self.db_path.with_name(
            self.db_path.name + f".bak_premigrate_v{from_version}"
        )
        if backup_path.exists():
            return  # already have a pre-migration snapshot at this version
        conn = self._connection
        assert conn is not None
        dest = sqlite3.connect(str(backup_path))
        try:
            conn.backup(dest)  # consistent snapshot, WAL-safe
        finally:
            dest.close()
        logger.info(
            "Backed up database to %s before migrating from v%d",
            backup_path,
            from_version,
        )

    def close(self) -> None:
        """Close the database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Cursor, None, None]:
        """Context manager for database transactions.

        Inside ``atomic()`` the block is a savepoint: a failure undoes only
        this block, and its work is committed with the enclosing one.
        """
        conn = self.get_connection()
        if getattr(conn, "hold_commits", 0):
            with self._savepoint(conn, "tx"):
                cursor = conn.cursor()
                try:
                    yield cursor
                finally:
                    cursor.close()
            return
        cursor = conn.cursor()
        if isinstance(conn, _Connection):
            conn.open_transactions += 1
        try:
            yield cursor
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
            if isinstance(conn, _Connection):
                conn.open_transactions -= 1

    @contextmanager
    def atomic(self) -> Generator[None, None, None]:
        """Commit everything done in the block at its end, or nothing.

        Commits made inside the block, by ``transaction()`` or directly on the
        connection, are deferred to the end of the outermost block; an
        exception rolls the block back. Blocks nest. Keep the block short: it
        holds the database's write lock, and other threads sharing this
        connection commit and roll back with it.
        """
        conn = self.get_connection()
        if not isinstance(conn, _Connection):
            raise RuntimeError("atomic() needs a connection from get_connection()")
        if conn.hold_commits:
            conn.hold_commits += 1
            try:
                with self._savepoint(conn, "atomic"):
                    yield
            finally:
                conn.hold_commits -= 1
            return
        if conn.open_transactions:
            # Committing first would commit that transaction's work early.
            raise RuntimeError("atomic() cannot start inside transaction()")
        conn.commit()  # earlier work is not part of this block
        # Take the write lock now: a block that reads first and writes later
        # cannot upgrade its lock once another connection has committed.
        conn.execute("BEGIN IMMEDIATE")
        conn.hold_commits = 1
        try:
            yield
        except BaseException:
            conn.hold_commits = 0
            conn.rollback()
            raise
        conn.hold_commits = 0
        try:
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @staticmethod
    @contextmanager
    def _savepoint(conn: sqlite3.Connection, kind: str) -> Generator[None, None, None]:
        name = f"{kind}_{next(_savepoint_ids)}"
        conn.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            try:
                conn.execute(f"ROLLBACK TO {name}")
                conn.execute(f"RELEASE {name}")
            except sqlite3.Error as e:  # SQLite already rolled back
                logger.warning(f"Rollback to savepoint {name} failed: {e}")
            raise
        conn.execute(f"RELEASE {name}")

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        """Execute a SQL statement."""
        conn = self.get_connection()
        return conn.execute(sql, params)

    def executemany(
        self, sql: str, params_list: list[tuple[Any, ...]]
    ) -> sqlite3.Cursor:
        """Execute a SQL statement with multiple parameter sets."""
        conn = self.get_connection()
        return conn.executemany(sql, params_list)

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        """Execute a query and fetch one result."""
        cursor = self.execute(sql, params)
        result: Optional[sqlite3.Row] = cursor.fetchone()
        return result

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        """Execute a query and fetch all results."""
        cursor = self.execute(sql, params)
        return cursor.fetchall()

    def get_schema_version(self) -> int:
        """Get the current schema version."""
        try:
            row = self.fetchone("SELECT MAX(version) FROM schema_version")
            if row and row[0]:
                return int(row[0])
            return 0
        except sqlite3.OperationalError:
            # Table doesn't exist yet
            return 0

    def is_initialized(self) -> bool:
        """Check if the database has been initialized."""
        if not self.db_path.exists():
            return False
        try:
            version = self.get_schema_version()
            return version > 0
        except Exception:
            return False

    def get_table_count(self, table_name: str) -> int:
        """Get the count of rows in a table."""
        row = self.fetchone(f"SELECT COUNT(*) FROM {table_name}")  # noqa: S608
        return int(row[0]) if row else 0

    def get_stats(self) -> dict[str, int]:
        """Get database statistics."""
        tables = [
            "documents",
            "atoms",
            "bundles",
            "clouds",
            "facts",
            "fact_items",
        ]
        stats = {}
        for table in tables:
            try:
                stats[table] = self.get_table_count(table)
            except sqlite3.OperationalError:
                stats[table] = 0
        return stats


# Global database manager instance
_db_manager: Optional[DatabaseManager] = None


def get_db() -> DatabaseManager:
    """Get the global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def reset_db() -> None:
    """Reset the global database manager (for testing)."""
    global _db_manager
    if _db_manager is not None:
        _db_manager.close()
        _db_manager = None
