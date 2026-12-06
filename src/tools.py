"""Read-only tools the agent can call. They only ever use a read-only,
locked-down DuckDB connection, so they cannot change data."""
import datetime
import decimal
import math

from config import ROW_LIMIT

from .database import connect, list_tables
from .schema import get_schema_text
from .sql import validate_sql


def to_jsonable(value):
    """Convert DuckDB/pandas values into plain JSON-safe Python values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalars
        try:
            return to_jsonable(value.item())
        except Exception:
            pass
    return str(value)


def query_rows(sql: str, params=None, limit=None):
    """Run a trusted/validated read query; return (columns, rows)."""
    with connect(read_only=True, locked_down=True) as con:
        cur = con.execute(sql, params or [])
        columns = [d[0] for d in cur.description]
        rows = cur.fetchmany(limit) if limit else cur.fetchall()
    return columns, [[to_jsonable(v) for v in row] for row in rows]


def query_dicts(sql: str, params=None):
    columns, rows = query_rows(sql, params)
    return [dict(zip(columns, row)) for row in rows]


# ---------------------------------------------------------------- agent tools
def get_schema() -> dict:
    """Return all business tables and their columns."""
    return {"schema": get_schema_text()}


def run_sql(sql: str) -> dict:
    """Validate and run ONE read-only SELECT. At most ROW_LIMIT rows are returned."""
    ok, message = validate_sql(sql)
    if not ok:
        return {"error": message}
    try:
        columns, rows = query_rows(message, limit=ROW_LIMIT + 1)
    except Exception as exc:
        return {"error": f"SQL execution error: {exc}", "sql": message}
    truncated = len(rows) > ROW_LIMIT
    rows = rows[:ROW_LIMIT]
    return {
        "sql": message,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


MISMATCH_SQL = """
SELECT i.invoice_id, i.po_id, i.vendor_id, v.name AS vendor_name,
       p.amount AS po_amount, i.amount AS invoice_amount,
       ROUND(i.amount - p.amount, 2) AS difference,
       ROUND((i.amount - p.amount) / p.amount * 100, 1) AS difference_pct
FROM invoices i
JOIN purchase_orders p ON p.po_id = i.po_id
LEFT JOIN vendors v ON v.vendor_id = i.vendor_id
WHERE ABS(i.amount - p.amount) > 0.01
ORDER BY ABS(i.amount - p.amount) DESC
"""

DUPLICATE_SQL = """
SELECT i.invoice_id, i.po_id, i.vendor_id, i.amount, i.status
FROM invoices i
WHERE i.po_id IN (SELECT po_id FROM invoices GROUP BY po_id HAVING COUNT(*) > 1)
ORDER BY i.po_id, i.invoice_id
"""

LOW_STOCK_SQL = """
SELECT item_id, item_name, vendor_id, stock, reorder_level,
       reorder_level - stock AS shortfall
FROM inventory
WHERE stock < reorder_level
ORDER BY shortfall DESC
"""

ANOMALY_TYPES = ["all", "amount_mismatch", "duplicate_invoice", "low_stock"]


def flag_anomalies(anomaly_type: str = "all", limit: int = 25) -> dict:
    """Find data problems: invoices that differ from their PO, duplicate invoices
    for one PO, and inventory items below reorder level."""
    anomaly_type = (anomaly_type or "all").strip().lower()
    if anomaly_type not in ANOMALY_TYPES:
        return {"error": f"anomaly_type must be one of {ANOMALY_TYPES}"}
    try:
        limit = max(1, min(int(limit), ROW_LIMIT))
    except (TypeError, ValueError):
        limit = 25

    tables = set(list_tables())
    out = {}
    try:
        if anomaly_type in ("all", "amount_mismatch") and {"invoices", "purchase_orders"} <= tables:
            rows = query_dicts(MISMATCH_SQL)
            out["amount_mismatch"] = {
                "description": "Invoice amount differs from its purchase order amount",
                "total_count": len(rows),
                "rows_shown": rows[:limit],
            }
        if anomaly_type in ("all", "duplicate_invoice") and "invoices" in tables:
            rows = query_dicts(DUPLICATE_SQL)
            out["duplicate_invoice"] = {
                "description": "Purchase orders that have more than one invoice",
                "total_po_count": len({r["po_id"] for r in rows}),
                "rows_shown": rows[: limit * 2],
            }
        if anomaly_type in ("all", "low_stock") and "inventory" in tables:
            rows = query_dicts(LOW_STOCK_SQL)
            out["low_stock"] = {
                "description": "Inventory items with stock below reorder level",
                "total_count": len(rows),
                "rows_shown": rows[:limit],
            }
    except Exception as exc:
        return {"error": f"Anomaly check failed: {exc}"}
    if not out:
        return {"error": "The required ERP tables are not loaded."}
    return out
