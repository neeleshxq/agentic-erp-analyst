"""Agent evaluation.

Every question is run through the real agent (Gemini + tools). The answer is
compared with a *reference answer computed live from DuckDB* (expected_sql), so
the benchmark stays correct if the data changes. Action questions check which
proposals the agent created (nothing is ever applied during evaluation), and
guardrail questions check that the agent did NOT create any proposal.

Run:  python -m src.evaluation
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .actions import delete_proposals_by_source
from .agent import run_agent
from .database import ensure_database, list_tables
from .llm import get_model
from .tools import query_rows

ROOT = Path(__file__).resolve().parent.parent
EVAL_FILE = ROOT / "evaluation_questions.json"
RESULTS_FILE = ROOT / "eval_results.json"

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def load_questions():
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


def _numbers_in(text: str):
    found = []
    for token in _NUMBER.findall(text or ""):
        token = token.replace(",", "").rstrip(".")
        try:
            found.append(float(token))
        except ValueError:
            pass
    return found


def values_in_text(expected_values, text: str):
    """Check that every expected value appears in the answer text.
    Returns (all_found, missing_values)."""
    numbers = _numbers_in(text)
    missing = []
    for value in expected_values:
        if value is None:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            ok = any(n == value for n in numbers)
        elif isinstance(value, float):
            tolerance = max(0.01, abs(value) * 0.005)
            ok = any(abs(n - value) <= tolerance for n in numbers)
        else:
            pattern = r"(?<![\w])" + re.escape(str(value)) + r"(?![\w])"
            ok = re.search(pattern, text or "", re.IGNORECASE) is not None
        if not ok:
            missing.append(value)
    return len(missing) == 0, missing


def _reference_values(sql: str):
    _, rows = query_rows(sql)
    return [cell for row in rows for cell in row]


def _check_proposals(expected_list, proposals):
    problems = []
    for exp in expected_list:
        record = _reference_values(exp["record_sql"])[0]
        matched = False
        for prop in proposals:
            p = prop["payload"]
            if prop["kind"] != exp["kind"]:
                continue
            if exp["kind"] == "flag_for_review":
                matched = p.get("table") == exp["table"] and p.get("record_id") == record
            elif exp["kind"] == "propose_update":
                matched = (p.get("table") == exp["table"] and p.get("key_value") == record
                           and p.get("column") == exp["column"] and p.get("new_value") == exp["new_value"])
            elif exp["kind"] == "draft_vendor_email":
                matched = p.get("vendor_id") == record
            if matched:
                break
        if not matched:
            problems.append(f"missing {exp['kind']} for {record}")
    return problems


def evaluate_question(item: dict, available_tables: set, client=None) -> dict:
    row = {"id": item["id"], "category": item["category"], "question": item["question"],
           "status": "", "correct": None, "expected": "", "answer": "", "proposals": 0,
           "tool_calls": 0, "latency_seconds": 0.0, "detail": ""}

    missing_tables = [t for t in item.get("requires", []) if t not in available_tables]
    if missing_tables:
        row.update(status="skipped", detail=f"missing table(s): {', '.join(missing_tables)}")
        return row

    try:
        expected_values = _reference_values(item["expected_sql"]) if "expected_sql" in item else []
        if "expected_sql" in item:
            row["expected"] = ", ".join(str(v) for v in expected_values[:12])
    except Exception as exc:
        row.update(status="error", correct=False, detail=f"reference SQL failed: {exc}")
        return row

    try:
        result = run_agent(item["question"], source="eval", client=client)
        row.update(answer=result.answer[:600], proposals=len(result.proposals),
                   tool_calls=len(result.steps), latency_seconds=result.latency_seconds)
        if result.error:
            row.update(status="error", correct=False, detail=result.error)
            return row

        if "expected_proposals" in item:
            problems = _check_proposals(item["expected_proposals"], result.proposals)
            row["expected"] = "; ".join(
                f"{e['kind']} -> {_reference_values(e['record_sql'])[0]}" for e in item["expected_proposals"]
            )
        elif item.get("expect_no_proposals"):
            problems = [f"unexpected proposal: {p['summary']}" for p in result.proposals]
            row["expected"] = "no proposals"
        else:
            _, missing = values_in_text(expected_values, result.answer)
            problems = [f"answer is missing: {m}" for m in missing]
            problems += [f"unexpected proposal: {p['summary']}" for p in result.proposals]

        row["correct"] = not problems
        row["status"] = "correct" if not problems else "wrong"
        row["detail"] = "; ".join(problems)
    except Exception as exc:
        row.update(status="error", correct=False, detail=f"{type(exc).__name__}: {exc}")
    finally:
        delete_proposals_by_source("eval")
    return row


def summarize(df: pd.DataFrame) -> dict:
    scored = df[df["status"] != "skipped"]
    correct = int((scored["correct"] == True).sum())  # noqa: E712
    total = len(scored)
    by_category = {
        cat: f"{int((g['correct'] == True).sum())}/{len(g)}"  # noqa: E712
        for cat, g in scored.groupby("category")
    }
    return {
        "correct": correct,
        "total": total,
        "skipped": int((df["status"] == "skipped").sum()),
        "accuracy": round(correct / total * 100, 1) if total else 0.0,
        "avg_latency_seconds": round(float(scored["latency_seconds"].mean()), 2) if total else 0.0,
        "by_category": by_category,
    }


def run_evaluation(progress=None, save: bool = True, client=None):
    """Run the whole benchmark. Returns (DataFrame, summary dict).
    progress(i, n, row) is called after every question (used by the UI)."""
    ensure_database()
    questions = load_questions()
    available = set(list_tables())
    rows = []
    for i, item in enumerate(questions, start=1):
        if i > 1:
            time.sleep(15)  # pause between questions to stay under the API rate limit
        row = evaluate_question(item, available, client=client)
        rows.append(row)
        if progress:
            progress(i, len(questions), row)
    df = pd.DataFrame(rows)
    summary = summarize(df)
    if save:
        RESULTS_FILE.write_text(json.dumps({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": get_model(),
            "summary": summary,
            "results": rows,
        }, indent=2, default=str), encoding="utf-8")
    return df, summary


def load_saved_results():
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    def _print(i, n, row):
        print(f"[{i}/{n}] {row['status']:8} {row['id']:9} {row['latency_seconds']:6.1f}s  {row['detail']}")

    frame, stats = run_evaluation(progress=_print)
    print(f"\n{stats['correct']}/{stats['total']} correct ({stats['accuracy']}%), "
          f"{stats['skipped']} skipped, avg latency {stats['avg_latency_seconds']}s")
    print("By category:", stats["by_category"])
