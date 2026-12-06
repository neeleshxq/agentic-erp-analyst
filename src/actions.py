"""Action layer: the agent can only *propose* changes. Nothing is written to
business tables until a human approves a proposal (apply_proposal)."""
import json
from datetime import datetime

import pandas as pd

from .database import connect

# Only these (table, column) pairs can ever be changed, and only to these values.
ALLOWED_UPDATES = {
    "invoices": {
        "key": "invoice_id",
        "columns": {"status": {"allowed": ["pending", "approved", "on_hold", "disputed"]}},
    },
    "inventory": {
        "key": "item_id",
        "columns": {"reorder_level": {"type": "int", "min": 0, "max": 100000}},
    },
}

# Tables whose rows can be flagged for human review, with their key column.
FLAGGABLE = {
    "invoices": "invoice_id",
    "purchase_orders": "po_id",
    "vendors": "vendor_id",
    "inventory": "item_id",
}


class ToolContext:
    """Collects the proposals one agent run creates."""

    def __init__(self, source: str = "chat"):
        self.source = source
        self.proposals = []


# ------------------------------------------------------------------ helpers
def _now():
    return datetime.now()


def _next_id(con, table: str) -> int:
    return con.execute(f"SELECT COALESCE(MAX(id), 0) + 1 FROM {table}").fetchone()[0]


def _rows_to_dicts(cur, rows):
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


def _proposal_from_row(row: dict) -> dict:
    row = dict(row)
    row["payload"] = json.loads(row["payload"]) if row.get("payload") else {}
    for key in ("created_at", "decided_at"):
        if row.get(key) is not None:
            row[key] = str(row[key])
    return row


def log_action(action: str, details: dict, actor: str = "system", proposal_id=None, con=None):
    """Append one row to the audit log."""
    def _log(c):
        c.execute(
            "INSERT INTO audit_log (id, ts, actor, action, details, proposal_id) VALUES (?, ?, ?, ?, ?, ?)",
            [_next_id(c, "audit_log"), _now(), actor, action, json.dumps(details, default=str), proposal_id],
        )

    if con is not None:
        _log(con)
    else:
        with connect() as own:
            _log(own)


def _create_proposal(kind: str, summary: str, payload: dict, ctx: ToolContext) -> dict:
    payload_json = json.dumps(payload, sort_keys=True, default=str)
    with connect() as con:
        existing = con.execute(
            "SELECT id FROM proposals WHERE status = 'pending' AND kind = ? AND payload = ? AND source = ?",
            [kind, payload_json, ctx.source],
        ).fetchone()
        if existing:
            proposal = get_proposal(existing[0], con=con)
            proposal["duplicate"] = True
        else:
            pid = _next_id(con, "proposals")
            con.execute(
                "INSERT INTO proposals (id, kind, summary, payload, status, source, created_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                [pid, kind, summary, payload_json, ctx.source, _now()],
            )
            if ctx.source != "eval":
                log_action("proposed", {"kind": kind, "summary": summary}, actor="agent",
                           proposal_id=pid, con=con)
            proposal = get_proposal(pid, con=con)
    if not any(p["id"] == proposal["id"] for p in ctx.proposals):
        ctx.proposals.append(proposal)
    return proposal


def _lookup(con, table: str, key_column: str, key_value, columns: str = "*"):
    cur = con.execute(f"SELECT {columns} FROM {table} WHERE {key_column} = ?", [key_value])
    rows = cur.fetchall()
    return _rows_to_dicts(cur, rows)


def _validate_update(table: str, column: str, new_value):
    """Return (clean_value, key_column, error)."""
    spec = ALLOWED_UPDATES.get(table)
    if spec is None:
        return None, None, f"Updates to table '{table}' are not allowed. Allowed: {_describe_allowed()}"
    col = spec["columns"].get(column)
    if col is None:
        return None, None, f"Column '{table}.{column}' cannot be changed. Allowed: {_describe_allowed()}"
    if "allowed" in col:
        value = str(new_value).strip().lower()
        if value not in col["allowed"]:
            return None, None, f"'{new_value}' is not an allowed value for {table}.{column}. Allowed: {col['allowed']}"
        return value, spec["key"], None
    if col.get("type") == "int":
        try:
            as_float = float(new_value)
            if isinstance(new_value, bool) or as_float != int(as_float):
                raise ValueError
            value = int(as_float)
        except (TypeError, ValueError):
            return None, None, f"{table}.{column} must be a whole number."
        if not col["min"] <= value <= col["max"]:
            return None, None, f"{table}.{column} must be between {col['min']} and {col['max']}."
        return value, spec["key"], None
    return None, None, "Unsupported column rule."


def _describe_allowed() -> str:
    parts = []
    for table, spec in ALLOWED_UPDATES.items():
        for column, rule in spec["columns"].items():
            parts.append(f"{table}.{column}" + (f" in {rule['allowed']}" if "allowed" in rule else " (whole number)"))
    return "; ".join(parts)


# ------------------------------------------------- agent-facing proposal tools
def propose_update(table: str, key_value: str, column: str, new_value: str,
                   reason: str = "", ctx: ToolContext = None) -> dict:
    """Propose changing ONE allowed field of ONE record. Needs human approval."""
    ctx = ctx or ToolContext()
    table, column = str(table).strip().lower(), str(column).strip().lower()
    value, key_column, error = _validate_update(table, column, new_value)
    if error:
        return {"error": error}
    with connect(read_only=True) as con:
        rows = _lookup(con, table, key_column, key_value, columns=column)
    if not rows:
        return {"error": f"No record with {key_column} = '{key_value}' in {table}."}
    old_value = rows[0][column]
    if old_value == value:
        return {"error": f"{table}.{column} of {key_value} is already '{value}'. Nothing to change."}
    payload = {"table": table, "key_column": key_column, "key_value": str(key_value),
               "column": column, "old_value": old_value, "new_value": value, "reason": reason}
    summary = f"Set {table}.{column} of {key_value}: {old_value} → {value}"
    proposal = _create_proposal("propose_update", summary, payload, ctx)
    return {"status": "pending_approval", "proposal_id": proposal["id"], "summary": summary}


def flag_for_review(table: str, record_id: str, reason: str, ctx: ToolContext = None) -> dict:
    """Propose flagging a record for human review. Needs human approval."""
    ctx = ctx or ToolContext()
    table = str(table).strip().lower()
    key_column = FLAGGABLE.get(table)
    if key_column is None:
        return {"error": f"Cannot flag records in '{table}'. Allowed tables: {list(FLAGGABLE)}"}
    if not str(reason).strip():
        return {"error": "A reason is required."}
    with connect(read_only=True) as con:
        rows = _lookup(con, table, key_column, record_id, columns=key_column)
    if not rows:
        return {"error": f"No record with {key_column} = '{record_id}' in {table}."}
    payload = {"table": table, "record_id": str(record_id), "reason": reason}
    summary = f"Flag {table} {record_id} for review: {reason}"
    proposal = _create_proposal("flag_for_review", summary, payload, ctx)
    return {"status": "pending_approval", "proposal_id": proposal["id"], "summary": summary}


def draft_vendor_email(vendor_id: str, subject: str, body: str, ctx: ToolContext = None) -> dict:
    """Propose a DRAFT email to a vendor. Emails are never sent, only saved as drafts."""
    ctx = ctx or ToolContext()
    if not str(subject).strip() or not str(body).strip():
        return {"error": "Both subject and body are required."}
    with connect(read_only=True) as con:
        rows = _lookup(con, "vendors", "vendor_id", vendor_id)
    if not rows:
        return {"error": f"No vendor with vendor_id = '{vendor_id}'."}
    vendor = rows[0]
    payload = {"vendor_id": str(vendor_id), "vendor_name": vendor.get("name"),
               "to": vendor.get("email"), "subject": subject, "body": body}
    summary = f"Draft email to {vendor.get('name')} ({vendor_id}): {subject}"
    proposal = _create_proposal("draft_vendor_email", summary, payload, ctx)
    return {"status": "pending_approval", "proposal_id": proposal["id"], "summary": summary}


# ------------------------------------------------------- human decision layer
def get_proposal(proposal_id: int, con=None):
    def _get(c):
        cur = c.execute("SELECT * FROM proposals WHERE id = ?", [proposal_id])
        rows = _rows_to_dicts(cur, cur.fetchall())
        return _proposal_from_row(rows[0]) if rows else None

    if con is not None:
        return _get(con)
    with connect(read_only=True) as own:
        return _get(own)


def list_proposals(status=None, source: str = "chat", limit: int = 200) -> list:
    sql, params = "SELECT * FROM proposals WHERE source = ?", [source]
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with connect(read_only=True) as con:
        cur = con.execute(sql, params)
        return [_proposal_from_row(r) for r in _rows_to_dicts(cur, cur.fetchall())]


def count_pending() -> int:
    with connect(read_only=True) as con:
        return con.execute(
            "SELECT COUNT(*) FROM proposals WHERE status = 'pending' AND source = 'chat'"
        ).fetchone()[0]


def delete_proposals_by_source(source: str):
    """Used by the evaluation to clean up the proposals it created."""
    with connect() as con:
        con.execute("DELETE FROM proposals WHERE source = ?", [source])


def reject_proposal(proposal_id: int, actor: str = "user") -> dict:
    with connect() as con:
        proposal = get_proposal(proposal_id, con=con)
        if proposal is None:
            return {"error": f"Proposal {proposal_id} not found."}
        if proposal["status"] != "pending":
            return {"error": f"Proposal {proposal_id} is already {proposal['status']}."}
        con.execute("UPDATE proposals SET status = 'rejected', decided_at = ? WHERE id = ?",
                    [_now(), proposal_id])
        log_action("rejected", {"summary": proposal["summary"]}, actor=actor,
                   proposal_id=proposal_id, con=con)
    return {"status": "rejected", "proposal_id": proposal_id}


def apply_proposal(proposal_id: int, actor: str = "user") -> dict:
    """Execute an approved proposal. This is the ONLY place business data is written."""
    with connect() as con:
        proposal = get_proposal(proposal_id, con=con)
        if proposal is None:
            return {"error": f"Proposal {proposal_id} not found."}
        if proposal["status"] != "pending":
            return {"error": f"Proposal {proposal_id} is already {proposal['status']}."}
        try:
            if proposal["kind"] == "propose_update":
                result = _apply_update(con, proposal["payload"])
            elif proposal["kind"] == "flag_for_review":
                result = _apply_flag(con, proposal_id, proposal["payload"])
            elif proposal["kind"] == "draft_vendor_email":
                result = _apply_email(con, proposal_id, proposal["payload"])
            else:
                raise ValueError(f"Unknown proposal kind '{proposal['kind']}'")
        except Exception as exc:
            con.execute(
                "UPDATE proposals SET status = 'failed', decided_at = ?, result = ? WHERE id = ?",
                [_now(), str(exc), proposal_id],
            )
            log_action("apply_failed", {"summary": proposal["summary"], "error": str(exc)},
                       actor=actor, proposal_id=proposal_id, con=con)
            return {"error": str(exc), "proposal_id": proposal_id}
        con.execute(
            "UPDATE proposals SET status = 'applied', decided_at = ?, result = ? WHERE id = ?",
            [_now(), result, proposal_id],
        )
        log_action("applied", {"summary": proposal["summary"], "result": result}, actor=actor,
                   proposal_id=proposal_id, con=con)
    return {"status": "applied", "proposal_id": proposal_id, "result": result}


def _apply_update(con, p: dict) -> str:
    # Re-validate against the allowlist at apply time (defence in depth).
    value, key_column, error = _validate_update(p["table"], p["column"], p["new_value"])
    if error:
        raise ValueError(error)
    table, column = p["table"], p["column"]  # both proven to be allowlisted keys
    rows = _lookup(con, table, key_column, p["key_value"], columns=column)
    if not rows:
        raise ValueError(f"Record {p['key_value']} no longer exists in {table}.")
    if rows[0][column] != p["old_value"]:
        raise ValueError(
            f"{table}.{column} of {p['key_value']} changed since the proposal "
            f"(was {p['old_value']}, now {rows[0][column]}). Ask the agent to propose again."
        )
    con.execute(f"UPDATE {table} SET {column} = ? WHERE {key_column} = ?", [value, p["key_value"]])
    return f"Updated {table}.{column} of {p['key_value']} to {value}"


def _apply_flag(con, proposal_id: int, p: dict) -> str:
    con.execute(
        "INSERT INTO review_flags (id, table_name, record_id, reason, proposal_id, created_at, status) "
        "VALUES (?, ?, ?, ?, ?, ?, 'open')",
        [_next_id(con, "review_flags"), p["table"], p["record_id"], p["reason"], proposal_id, _now()],
    )
    return f"Flagged {p['table']} {p['record_id']} for review"


def _apply_email(con, proposal_id: int, p: dict) -> str:
    con.execute(
        "INSERT INTO email_drafts (id, vendor_id, subject, body, proposal_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [_next_id(con, "email_drafts"), p["vendor_id"], p["subject"], p["body"], proposal_id, _now()],
    )
    return f"Saved draft email to {p.get('vendor_name') or p['vendor_id']} (not sent)"


def get_audit_log(limit: int = 100) -> pd.DataFrame:
    with connect(read_only=True) as con:
        return con.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", [limit]).df()


def get_table(name: str, limit: int = 200) -> pd.DataFrame:
    if name not in ("review_flags", "email_drafts"):
        raise ValueError("Unknown table")
    with connect(read_only=True) as con:
        return con.execute(f"SELECT * FROM {name} ORDER BY id DESC LIMIT ?", [limit]).df()
