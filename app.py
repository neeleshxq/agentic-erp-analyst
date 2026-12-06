import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="AI ERP & Analytics Agent", layout="wide")

# Streamlit Cloud: read keys from st.secrets if they are not in the environment.
try:
    for _key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if not os.getenv(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from build_erp import build_erp_csvs, ensure_erp_csvs  # noqa: E402
from src import actions  # noqa: E402
from src.agent import run_agent  # noqa: E402
from src.database import ensure_database, list_tables, load_csvs  # noqa: E402
from src.evaluation import load_saved_results, run_evaluation  # noqa: E402
from src.insights import create_insight  # noqa: E402
from src.llm import generate_sql, get_model  # noqa: E402
from src.schema import get_schema_text  # noqa: E402
from src.sql import validate_sql  # noqa: E402
from src.database import execute_query  # noqa: E402


@st.cache_resource(show_spinner="Preparing database...")
def bootstrap():
    ensure_erp_csvs()
    ensure_database()
    return True


try:
    bootstrap()
except Exception as exc:
    st.error(f"Could not prepare the database: {exc}")
    st.stop()

KIND_LABELS = {
    "propose_update": "Update record",
    "flag_for_review": "Flag for review",
    "draft_vendor_email": "Draft vendor email",
}


# ------------------------------------------------------------------ helpers
def render_proposal_card(proposal_id: int, key: str):
    p = actions.get_proposal(proposal_id)
    if p is None:
        return
    with st.container(border=True):
        st.markdown(f"**Proposal #{p['id']} · {KIND_LABELS.get(p['kind'], p['kind'])}**")
        st.write(p["summary"])
        payload = p["payload"]
        if p["kind"] == "draft_vendor_email":
            st.caption(f"To: {payload.get('to')}  ·  Subject: {payload.get('subject')}")
            st.code(payload.get("body", ""), language=None)
        elif payload.get("reason"):
            st.caption(f"Reason: {payload['reason']}")

        if p["status"] == "pending":
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button("✅ Approve", key=f"approve-{key}", type="primary"):
                res = actions.apply_proposal(proposal_id)
                st.session_state["flash"] = (
                    ("error", res["error"]) if "error" in res else ("success", res["result"])
                )
                st.rerun()
            if c2.button("❌ Reject", key=f"reject-{key}"):
                actions.reject_proposal(proposal_id)
                st.session_state["flash"] = ("info", f"Proposal #{proposal_id} rejected.")
                st.rerun()
        else:
            icon = {"applied": "✅", "rejected": "❌", "failed": "⚠️"}.get(p["status"], "")
            st.caption(f"{icon} {p['status'].upper()}" + (f" — {p['result']}" if p.get("result") else ""))


def render_trace(steps):
    if not steps:
        return
    with st.expander(f"Agent steps ({len(steps)} tool call{'s' if len(steps) != 1 else ''})"):
        for n, step in enumerate(steps, start=1):
            st.markdown(f"**{n}. `{step['tool']}`** {'✅' if step['ok'] else '⚠️ error'}")
            if step["tool"] == "run_sql" and step["args"].get("sql"):
                st.code(step["args"]["sql"], language="sql")
            elif step["args"]:
                st.code(json.dumps(step["args"], indent=2, default=str), language="json")
            result = step["result"]
            if step["tool"] == "run_sql" and step["ok"]:
                st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]))
                if result.get("truncated"):
                    st.caption("Showing the first 100 rows.")
            elif step["tool"] != "get_schema":
                st.json(result, expanded=False)


def history_for_agent(messages):
    history = []
    for m in messages[-8:]:
        content = m["content"]
        if m["role"] == "assistant" and m.get("proposal_ids"):
            content += "\n(Proposals created: " + ", ".join(f"#{i}" for i in m["proposal_ids"]) + ")"
        history.append({"role": m["role"], "content": content})
    return history


def show_flash():
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("ERP Agent")
    page = st.radio("View", ["💬 Agent chat", "✅ Approvals & audit", "📊 Classic analyze", "🧪 Evaluation"])

    st.divider()
    st.subheader("Data")
    if st.button("Reload CSVs into DuckDB"):
        try:
            st.success(f"Loaded {len(load_csvs())} table(s).")
        except Exception as exc:
            st.error(str(exc))
    if st.button("Regenerate demo ERP data"):
        build_erp_csvs()
        load_csvs()
        st.success("Demo ERP data regenerated (earlier approved changes were reset).")
    st.caption("Tables")
    for table in list_tables():
        st.write(f"• {table}")

    st.divider()
    st.caption(f"Model: `{get_model()}`")
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        st.warning("GEMINI_API_KEY is not set. Add it to .env or Streamlit secrets.")
    st.metric("Pending approvals", actions.count_pending())

st.title("AI ERP & Analytics Agent")
show_flash()

# --------------------------------------------------------------- agent chat
if page == "💬 Agent chat":
    st.caption("Ask questions about vendors, POs, invoices and inventory. The agent can propose "
               "actions, but nothing changes until you approve it.")
    st.session_state.setdefault("messages", [])

    if not st.session_state["messages"]:
        st.info("Try: *Which invoices don't match their purchase order?*  ·  "
                "*Flag the biggest mismatch for review*  ·  "
                "*Draft an email to that vendor asking for a corrected invoice*")

    for i, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_trace(msg.get("steps"))
                for pid in msg.get("proposal_ids", []):
                    render_proposal_card(pid, key=f"{i}-{pid}")

    prompt = st.chat_input("Ask about your ERP data or request an action...")
    if prompt:
        history = history_for_agent(st.session_state["messages"])
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Agent is working..."):
                result = run_agent(prompt, history=history)
        st.session_state["messages"].append({
            "role": "assistant",
            "content": result.answer or "(no answer)",
            "steps": result.steps,
            "proposal_ids": [p["id"] for p in result.proposals],
        })
        st.rerun()

    if st.session_state["messages"] and st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()

# --------------------------------------------------------- approvals & audit
elif page == "✅ Approvals & audit":
    st.subheader("Pending proposals")
    pending = actions.list_proposals(status="pending")
    if not pending:
        st.write("Nothing waiting for approval.")
    for p in pending:
        render_proposal_card(p["id"], key=f"pending-{p['id']}")

    st.subheader("Decided proposals")
    decided = [p for p in actions.list_proposals() if p["status"] != "pending"]
    if decided:
        st.dataframe(pd.DataFrame(decided)[["id", "kind", "summary", "status", "decided_at", "result"]])
    else:
        st.write("No decisions yet.")

    st.subheader("Audit log")
    st.dataframe(actions.get_audit_log())
    left, right = st.columns(2)
    with left:
        st.subheader("Records flagged for review")
        st.dataframe(actions.get_table("review_flags"))
    with right:
        st.subheader("Saved email drafts (never sent)")
        st.dataframe(actions.get_table("email_drafts"))

# ---------------------------------------------------------- classic analyze
elif page == "📊 Classic analyze":
    st.caption("The original one-shot natural-language → SQL flow.")
    question = st.text_area(
        "Ask a product analytics question",
        placeholder="Example: What are the top 10 product categories by revenue?",
        height=100,
    )
    if st.button("Analyze", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
            st.stop()
        try:
            schema = get_schema_text()
            with st.spinner("Generating SQL..."):
                generated_sql = generate_sql(question, schema)
            valid, validated_sql = validate_sql(generated_sql)
            if not valid:
                st.error(f"SQL validation failed: {validated_sql}")
                st.code(generated_sql, language="sql")
                st.stop()
            st.subheader("Generated SQL")
            st.code(validated_sql, language="sql")
            with st.spinner("Executing query..."):
                df = execute_query(validated_sql)
            st.subheader("Results")
            st.dataframe(df)
            st.subheader("Data-Grounded Insight")
            with st.spinner("Generating insight..."):
                st.write(create_insight(question, df))
        except Exception as exc:
            st.error(f"Error: {exc}")

# --------------------------------------------------------------- evaluation
else:
    st.caption("Runs 20 questions through the real agent and compares the answers with reference "
               "answers computed from DuckDB. Actions are only proposed, never applied.")

    def show_results(rows, summary, meta=""):
        c1, c2, c3 = st.columns(3)
        c1.metric("Correct", f"{summary['correct']}/{summary['total']}")
        c2.metric("Accuracy", f"{summary['accuracy']}%")
        c3.metric("Avg latency", f"{summary['avg_latency_seconds']}s")
        st.caption(f"By category: {summary['by_category']} · skipped: {summary['skipped']} {meta}")
        df = pd.DataFrame(rows)
        st.dataframe(df[["id", "category", "question", "status", "expected", "answer", "tool_calls",
                         "latency_seconds", "detail"]])

    if st.button("Run evaluation", type="primary"):
        bar = st.progress(0.0)

        def on_progress(i, n, row):
            bar.progress(i / n, text=f"{i}/{n}: {row['id']} → {row['status']}")

        try:
            frame, stats = run_evaluation(progress=on_progress)
            show_results(frame.to_dict("records"), stats)
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
    else:
        saved = load_saved_results()
        if saved:
            show_results(saved["results"], saved["summary"],
                         meta=f"· model {saved['model']} · {saved['timestamp']}")
        else:
            st.info("No saved results yet. Click “Run evaluation”.")
