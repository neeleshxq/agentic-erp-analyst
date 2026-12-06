from contextlib import contextmanager
from pathlib import Path
import re
import threading

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "analytics.duckdb"

# Tables created by the action layer. They are hidden from the schema the LLM sees.
INTERNAL_TABLES = {"proposals", "audit_log", "review_flags", "email_drafts"}

# DuckDB cannot open the same file with two different configurations at the same
# time inside one process, so every connection is opened/closed under this lock.
_LOCK = threading.RLock()


def safe_table_name(filename: str) -> str:
    name = Path(filename).stem.lower()
    return re.sub(r"[^a-z0-9_]+", "_", name).strip("_")


def get_connection(read_only: bool = False, locked_down: bool = False):
    """Open a DuckDB connection.

    read_only   -> cannot modify the database file.
    locked_down -> additionally blocks file/network access from SQL
                   (read_csv, COPY ... TO, etc.). Used for anything LLM-generated.
    """
    path = str(DB_PATH)
    if not locked_down:
        return duckdb.connect(path, read_only=read_only)
    try:
        return duckdb.connect(path, read_only=read_only, config={"enable_external_access": False})
    except Exception:
        con = duckdb.connect(path, read_only=read_only)
        try:
            con.execute("SET enable_external_access=false")
        except Exception:
            pass
        return con


@contextmanager
def connect(read_only: bool = False, locked_down: bool = False):
    """Thread-safe connection context manager (always closes the connection)."""
    with _LOCK:
        con = get_connection(read_only=read_only, locked_down=locked_down)
        try:
            yield con
        finally:
            con.close()


def init_action_tables(con=None):
    """Create the tables used by the action layer (idempotent)."""
    statements = [
        """CREATE TABLE IF NOT EXISTS proposals (
               id INTEGER, kind VARCHAR, summary VARCHAR, payload VARCHAR,
               status VARCHAR, source VARCHAR, created_at TIMESTAMP,
               decided_at TIMESTAMP, result VARCHAR)""",
        """CREATE TABLE IF NOT EXISTS audit_log (
               id INTEGER, ts TIMESTAMP, actor VARCHAR, action VARCHAR,
               details VARCHAR, proposal_id INTEGER)""",
        """CREATE TABLE IF NOT EXISTS review_flags (
               id INTEGER, table_name VARCHAR, record_id VARCHAR, reason VARCHAR,
               proposal_id INTEGER, created_at TIMESTAMP, status VARCHAR)""",
        """CREATE TABLE IF NOT EXISTS email_drafts (
               id INTEGER, vendor_id VARCHAR, subject VARCHAR, body VARCHAR,
               proposal_id INTEGER, created_at TIMESTAMP)""",
    ]
    if con is None:
        with connect() as own:
            for stmt in statements:
                own.execute(stmt)
    else:
        for stmt in statements:
            con.execute(stmt)


def load_csvs(con=None, only_missing: bool = False):
    """Load every CSV in data/ into a DuckDB table named after the file."""
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

    def _load(c):
        existing = {row[0] for row in c.execute("SHOW TABLES").fetchall()}
        loaded = []
        for file in csv_files:
            table = safe_table_name(file.name)
            if only_missing and table in existing:
                continue
            c.execute(
                f"CREATE OR REPLACE TABLE {table} AS "
                "SELECT * FROM read_csv_auto(?, header=true, sample_size=-1)",
                [str(file)],
            )
            loaded.append(table)
        init_action_tables(c)
        return loaded

    if con is not None:
        return _load(con)
    with connect() as own:
        return _load(own)


def ensure_database():
    """Make sure the DuckDB file exists and contains every table from data/*.csv."""
    if not DB_PATH.exists():
        return load_csvs()
    with connect() as con:
        existing = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    wanted = {safe_table_name(f.name) for f in DATA_DIR.glob("*.csv")}
    if wanted - existing:
        return load_csvs(only_missing=True)
    with connect() as con:
        init_action_tables(con)
    return []


def list_tables(con=None, include_internal: bool = False):
    def _list(c):
        names = [row[0] for row in c.execute("SHOW TABLES").fetchall()]
        return names if include_internal else [n for n in names if n not in INTERNAL_TABLES]

    if con is not None:
        return _list(con)
    with connect(read_only=True) as own:
        return _list(own)


def execute_query(sql: str):
    """Run a (validated) read-only query and return a DataFrame."""
    with connect(read_only=True, locked_down=True) as con:
        return con.execute(sql).df()
