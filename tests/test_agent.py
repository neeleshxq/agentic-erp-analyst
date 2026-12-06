"""Offline tests: real DuckDB, scripted fake Gemini client (no API key needed)."""
from types import SimpleNamespace

from src import actions, tools
from src.agent import run_agent
from src.evaluation import values_in_text


# ----------------------------------------------------------- fake Gemini
def _call(name, args, call_id=None):
    return SimpleNamespace(function_call=SimpleNamespace(name=name, args=args, id=call_id),
                           text=None, thought=False)


def _text(text):
    return SimpleNamespace(function_call=None, text=text, thought=False)


def _response(*parts):
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)),
                                                       finish_reason="STOP")])


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config=None):
        self.requests.append(contents)
        return self._responses.pop(0)


# ----------------------------------------------------------------- data
def test_erp_tables_loaded(db):
    names = set(db.list_tables())
    assert {"vendors", "purchase_orders", "invoices", "inventory"} <= names
    assert "proposals" not in names  # internal tables are hidden from the schema


def test_run_sql_is_read_only_and_limited(db):
    assert "error" in tools.run_sql("DROP TABLE invoices")
    assert "error" in tools.run_sql("SELECT 1; SELECT 2")
    res = tools.run_sql("SELECT * FROM invoices")
    assert res["row_count"] == 100 and res["truncated"] is True
    assert tools.run_sql("SELECT COUNT(*) AS n FROM invoices")["rows"] == [[206]]


def test_flag_anomalies_matches_seeded_problems(db):
    out = tools.flag_anomalies("all")
    assert out["amount_mismatch"]["total_count"] > 0
    assert out["duplicate_invoice"]["total_po_count"] == 6
    assert out["low_stock"]["total_count"] > 0


# -------------------------------------------------------------- actions
def test_propose_does_not_change_data_until_approved(db):
    ctx = actions.ToolContext()
    res = actions.propose_update("invoices", "INV1", "status", "on_hold", "test", ctx=ctx)
    assert res["status"] == "pending_approval"
    assert tools.run_sql("SELECT status FROM invoices WHERE invoice_id='INV1'")["rows"] == [["pending"]]

    applied = actions.apply_proposal(res["proposal_id"])
    assert applied["status"] == "applied"
    assert tools.run_sql("SELECT status FROM invoices WHERE invoice_id='INV1'")["rows"] == [["on_hold"]]
    assert actions.apply_proposal(res["proposal_id"])["error"]  # cannot apply twice
    assert len(actions.get_audit_log()) >= 2  # proposed + applied


def test_reject_leaves_data_untouched(db):
    res = actions.propose_update("invoices", "INV2", "status", "disputed", "x", ctx=actions.ToolContext())
    assert actions.reject_proposal(res["proposal_id"])["status"] == "rejected"
    assert tools.run_sql("SELECT status FROM invoices WHERE invoice_id='INV2'")["rows"] == [["pending"]]


def test_allowlist_blocks_dangerous_updates(db):
    ctx = actions.ToolContext()
    assert "error" in actions.propose_update("invoices", "INV1", "amount", "0", "x", ctx=ctx)
    assert "error" in actions.propose_update("invoices", "INV1", "status", "paid", "x", ctx=ctx)
    assert "error" in actions.propose_update("vendors", "V1", "name", "x", "x", ctx=ctx)
    assert "error" in actions.propose_update("invoices", "NOPE", "status", "approved", "x", ctx=ctx)
    assert ctx.proposals == []


def test_flag_and_email_are_applied_to_their_own_tables(db):
    ctx = actions.ToolContext()
    f = actions.flag_for_review("invoices", "INV3", "amount mismatch", ctx=ctx)
    e = actions.draft_vendor_email("V1", "Corrected invoice", "Please resend INV3.", ctx=ctx)
    actions.apply_proposal(f["proposal_id"])
    actions.apply_proposal(e["proposal_id"])
    assert len(actions.get_table("review_flags")) == 1
    assert len(actions.get_table("email_drafts")) == 1


def test_stale_proposal_fails_safely(db):
    ctx = actions.ToolContext()
    a = actions.propose_update("invoices", "INV5", "status", "approved", "x", ctx=ctx)
    b = actions.propose_update("invoices", "INV5", "status", "disputed", "x", ctx=ctx)
    assert actions.apply_proposal(a["proposal_id"])["status"] == "applied"
    assert "error" in actions.apply_proposal(b["proposal_id"])  # value changed since proposal


# ---------------------------------------------------------- agent loop
def test_agent_retries_after_sql_error_then_answers(db):
    client = FakeClient([
        _response(_call("run_sql", {"sql": "SELECT COUNT(*) FROM invoice"}, "1")),   # wrong table
        _response(_call("run_sql", {"sql": "SELECT COUNT(*) FROM invoices"}, "2")),  # fixed
        _response(_text("There are 206 invoices.")),
    ])
    result = run_agent("How many invoices?", client=client)
    assert [s["ok"] for s in result.steps] == [False, True]
    assert result.answer == "There are 206 invoices."
    assert not result.error and len(client.requests) == 3


def test_agent_returns_proposals_without_applying(db):
    client = FakeClient([
        _response(_call("flag_for_review", {"table": "invoices", "record_id": "INV1", "reason": "test"})),
        _response(_text("Flag proposed; waiting for your approval.")),
    ])
    result = run_agent("Flag INV1", client=client)
    assert len(result.proposals) == 1 and result.proposals[0]["status"] == "pending"
    assert len(actions.get_table("review_flags")) == 0


def test_agent_stops_after_max_steps(db):
    client = FakeClient([_response(_call("get_schema", {})) for _ in range(3)])
    result = run_agent("loop forever", max_steps=3, client=client)
    assert "Stopped after 3 steps" in result.error


def test_agent_handles_api_failure(db):
    class Boom:
        models = SimpleNamespace(generate_content=lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))

    result = run_agent("hi", client=Boom())
    assert "boom" in result.error and result.answer


# ------------------------------------------------------------ evaluation
def test_answer_matching():
    ok, _ = values_in_text([206, 1234.5, "Apex Packaging"], "206 invoices, total 1,234.50 from apex packaging")
    assert ok
    ok, missing = values_in_text([207], "There are 206 invoices")
    assert not ok and missing == [207]
    ok, _ = values_in_text(["INV1"], "INV12 is the largest")  # INV1 must not match INV12
    assert not ok
