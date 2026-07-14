"""Wire the agents into a LangGraph StateGraph with conditional routing.

Flow:

    START -> classify -> extract -> (route)
                                      |-- active hazard   -> escalate    --\
                                      |-- RFI / QUALITY    -> code_lookup --+-> synthesize -> END
                                      |-- otherwise ---------------------- /

Escalation is driven by the model's `active_hazard` assessment, not by the category
label, so a resolved safety note (e.g. "guardrail installed") is not falsely escalated.
The route is a plain function over typed state, so the branching logic is testable
without invoking a model.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import agents
from .state import FieldNoteState


def route_after_extract(state: FieldNoteState) -> str:
    cls = state["classification"]
    if cls.active_hazard:
        return "escalate"
    if cls.category in ("RFI", "QUALITY"):
        return "code_lookup"
    return "synthesize"


def build_graph():
    g = StateGraph(FieldNoteState)
    g.add_node("classify", agents.classify)
    g.add_node("extract", agents.extract)
    g.add_node("code_lookup", agents.code_lookup)
    g.add_node("escalate", agents.escalate)
    g.add_node("synthesize", agents.synthesize)

    g.add_edge(START, "classify")
    g.add_edge("classify", "extract")
    g.add_conditional_edges(
        "extract",
        route_after_extract,
        {"escalate": "escalate", "code_lookup": "code_lookup", "synthesize": "synthesize"},
    )
    g.add_edge("escalate", "synthesize")
    g.add_edge("code_lookup", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


# Compiled once at import. LangSmith tracing is automatic when LANGSMITH_TRACING=true.
graph = build_graph()
