import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
ROW_LIMIT = 100  # max rows the agent's run_sql tool returns
