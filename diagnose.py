"""Run:  python diagnose.py   -> shows exactly where the agent gets stuck."""
import sys, time
sys.path.insert(0, ".")
from src.llm import get_model, generate_content
from src.agent import run_agent

print("Model:", get_model())
t = time.time()
try:
    r = generate_content("Say OK")
    print("1) Gemini reachable:", r.text.strip(), f"({time.time()-t:.1f}s)")
except Exception as e:
    print("1) Gemini call FAILED:", type(e).__name__, e)
    sys.exit(1)

t = time.time()
res = run_agent("Which invoices don't match their purchase order?")
print("2) Agent finished in", f"{time.time()-t:.1f}s")
print("   steps:", [s["tool"] for s in res.steps])
print("   error:", res.error or "none")
print("   answer:", res.answer[:300])
