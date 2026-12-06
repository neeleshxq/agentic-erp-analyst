import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """A throw-away DuckDB built from freshly generated ERP CSVs."""
    import build_erp
    from src import database

    data_dir = tmp_path / "data"
    build_erp.build_erp_csvs(data_dir=data_dir)
    monkeypatch.setattr(database, "DATA_DIR", data_dir)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.duckdb")
    database.load_csvs()
    return database
