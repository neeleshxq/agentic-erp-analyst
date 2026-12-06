import os
import time

from google import genai
from google.genai import types

_client = None


def get_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_client():
    """Create the Gemini client lazily so the app can start (and show a clear
    message) even when the API key is not configured yet."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Add it to .env (local) or Streamlit secrets (cloud)."
            )
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),  # 60 s, so it can never hang forever
        )
    return _client


def generate_content(contents, config=None, client=None):
    """generate_content with a small retry for rate-limit / overload errors."""
    client = client or get_client()
    delay = 2
    for attempt in range(4):
        try:
            print(f"[llm] calling {get_model()} (attempt {attempt + 1})...", flush=True)
            return client.models.generate_content(model=get_model(), contents=contents, config=config)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if attempt < 3 and code in (429, 500, 502, 503, 504):
                time.sleep(delay)
                delay *= 2
                continue
            raise


def generate_sql(question: str, schema_text: str) -> str:
    prompt = f"""
You are a careful product analytics SQL generator.

SQL dialect: DuckDB

DATABASE SCHEMA:
{schema_text}

USER QUESTION:
{question}

Rules:
- Return exactly one read-only SELECT query.
- Use only tables and columns present in the schema.
- Do not invent tables, columns, values, or relationships.
- Use DuckDB-compatible SQL.
- Prefer explicit joins and readable aliases.
- For revenue from Olist order_items, use price unless the question specifically asks about another monetary field.
- Return SQL only. No markdown or explanation.
"""
    response = generate_content(prompt)
    return response.text.strip()


def generate_insight(question: str, result_text: str) -> str:
    prompt = f"""
You are a product analytics assistant.

Question:
{question}

Actual query result:
{result_text}

Write a concise business insight based ONLY on the supplied result.
Do not invent numbers or facts.
Mention a trend, comparison, or notable result only when directly supported by the data.
If the result is insufficient, say so.
"""
    response = generate_content(prompt)
    return response.text.strip()
