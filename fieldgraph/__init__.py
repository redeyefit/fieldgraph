"""fieldgraph: a construction field-note triage pipeline built on LangGraph."""
from __future__ import annotations

try:
    # Load a local .env if present so ANTHROPIC_API_KEY / LangSmith vars are available.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional at runtime
    pass
