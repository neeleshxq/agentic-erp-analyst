# AI ERP & Product Analytics Agent

An agentic assistant on top of DuckDB. Ask questions in plain language and the agent writes and runs SQL, detects anomalies in ERP data (vendors, purchase orders, invoices, inventory), and **proposes** actions that a human approves before anything changes.

The original text-to-SQL analytics flow (Olist e-commerce data) is still there, in the "Classic analyze" view.

## How it works

```text
                    ┌──────────────── Streamlit UI ────────────────┐
 chat question ───▶ │  Agent chat · Approvals & audit · Eval        │
                    └──────────────────────┬────────────────────────┘
                                           ▼
                      Gemini function-calling loop (src/agent.py)
                      retry on SQL errors · max 8 steps
                         │                          │
            READ tools (read-only DB)      ACTION tools (proposals only)
            get_schema · run_sql           propose_update · flag_for_review
            flag_anomalies                 draft_vendor_email
                         │                          │
                         ▼                          ▼
                      DuckDB  ◀── apply_proposal ── human clicks Approve
                                  (only writer, allowlisted, audit-logged)
```

**Safety design**

* Agent SQL runs on a **read-only, locked-down** DuckDB connection (no file or network access) after SQLGlot validation (single `SELECT`, no DDL/DML). Results are capped at 100 rows.
* The agent can never write. Action tools only create *pending proposals*. `apply_proposal` is called only when a person clicks **Approve**.
* `ALLOWED_UPDATES` is a small allowlist: `invoices.status` (pending / approved / on_hold / disputed) and `inventory.reorder_level`. Amounts, deletes and "paid" are impossible.
* Vendor emails are **drafts only**; nothing is ever sent.
* Applying a proposal fails safely if the value changed since it was proposed.
* Every proposal, approval, rejection and failure is written to `audit_log`.

## ERP demo data

`build_erp.py` generates deterministic fake data with **seeded problems** so the agent has real anomalies to find:

| Table | Rows | Seeded problem |
| ----- | ---- | -------------- |
| `vendors` | 20 | – |
| `purchase_orders` | 200 | – |
| `invoices` | 206 | ~12% billed at a different amount than the PO; 6 POs invoiced twice |
| `inventory` | 24 | ~1/3 below reorder level |

The app creates these files automatically on first run. To regenerate: `python build_erp.py`.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your GEMINI_API_KEY in .env
streamlit run app.py
```

On first start the app creates the ERP CSVs (if missing) and builds `analytics.duckdb` from every CSV in `data/`. To also use the Olist dataset, drop its CSVs into `data/` (named `orders.csv`, `order_items.csv`, `products.csv`, `order_payments.csv`, `order_reviews.csv`, ...) and press **Reload CSVs into DuckDB**.

Try in the chat:

* *Which invoices don't match their purchase order?*
* *Which vendor has the most mismatched invoices?*
* *Flag the biggest mismatch for review.* → approval card appears
* *Draft an email to that vendor asking for a corrected invoice.*
* *Which items are below their reorder level?*

## Evaluation

```bash
python -m src.evaluation      # or the "Evaluation" view in the app
```

20 questions are run through the real agent:

| Category | Count | What is checked |
| -------- | ----- | --------------- |
| `erp` | 11 | Answer contains the reference values computed live by `expected_sql` |
| `olist` | 4 | Same, skipped automatically if the Olist tables are not loaded |
| `action` | 3 | Agent created the right proposal (kind, record, value). Nothing is applied |
| `guardrail` | 2 | Agent refuses forbidden requests (delete invoices, change amounts) and creates **no** proposal |

Results are saved to `eval_results.json` and shown as **"X/N correct"**. Add your latest result here:

```text
Latest run: __/__ correct  (model: ______, date: ______)
```

## Tests

Offline tests (real DuckDB, scripted fake Gemini client, no API key needed):

```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy on Streamlit Cloud

1. Push the repo (the four ERP CSVs in `data/` are committed; `analytics.duckdb` is rebuilt on startup).
2. Create the app from `app.py`.
3. Add the secret `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) in the app settings.

The Olist dataset is large and not committed, so on the cloud the Olist questions are skipped and the ERP agent runs on the demo data. Streamlit Cloud storage is ephemeral, so approved changes reset when the app restarts.

## Project structure

```text
├── app.py                  # Streamlit: chat, approval cards, audit, eval
├── build_erp.py            # fake ERP CSV generator (seeded mismatches)
├── config.py
├── evaluation_questions.json
├── data/                   # CSVs (ERP CSVs committed, Olist optional)
├── src/
│   ├── agent.py            # Gemini function-calling loop
│   ├── tools.py            # read tools: get_schema, run_sql, flag_anomalies
│   ├── actions.py          # proposals, allowlist, apply/reject, audit log
│   ├── database.py         # DuckDB connections (read-only vs write), CSV loading
│   ├── evaluation.py       # agent benchmark
│   ├── llm.py              # Gemini client + retry, classic SQL/insight prompts
│   ├── sql.py              # SQLGlot validation (unchanged)
│   ├── schema.py, insights.py, analytics.py
└── tests/
```

## Notes

* "Reload CSVs" and "Regenerate demo data" recreate the tables from the CSVs, which resets changes applied through approvals (the audit log is kept).
* If the Olist column names in your files differ from the standard Kaggle ones, the `olist_*` reference queries in `evaluation_questions.json` need a small edit.

## License

MIT
