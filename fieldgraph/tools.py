"""Tools the agents can call.

`lookup_code_section` is a tiny stand-in for a real building-code retriever. In
FieldVision this is a RAG index; here it is a dict so the demo runs with no external
services. Swapping in a real retriever is a one-function change.
"""
from __future__ import annotations

from langchain_core.tools import tool

# Ordered most-specific first is not enough on its own, so matches are ranked by key
# length below; that keeps "honeycomb" from being shadowed by "concrete".
_CODE_KB = {
    "honeycomb": ("ACI 301 5.3", "Surface defects and repair of formed concrete."),
    "rebar": ("ACI 318 / IBC 1901", "Concrete reinforcement placement and cover requirements."),
    "concrete": ("ACI 318 / IBC 1905", "Concrete quality, placement, and acceptance."),
    "clearance": ("NEC 110.26", "Minimum working clearances around electrical equipment."),
    "electrical": ("NEC 110.26", "Working space and clearances in front of electrical equipment."),
    "guardrail": ("IBC 1015", "Guards and minimum guard heights at open-sided walking surfaces."),
    "egress": ("IBC 1006", "Means of egress and exit access requirements."),
}


@tool
def lookup_code_section(query: str) -> str:
    """Look up the building-code section relevant to a construction question.

    Pass a short phrase describing the issue (e.g. 'electrical panel clearance' or
    'concrete honeycombing'). Returns a code reference and a one-line summary.
    """
    q = query.lower()
    matches = [(key, val) for key, val in _CODE_KB.items() if key in q]
    if matches:
        # Prefer the most specific match (longest matching key).
        _, (ref, summary) = max(matches, key=lambda kv: len(kv[0]))
        return f"{ref}: {summary}"
    return "No specific code section found; route to the design team for an RFI."
