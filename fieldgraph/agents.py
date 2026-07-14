"""The agents (graph nodes). Each node is a small, single-responsibility step.

Design notes:
- `classify` and `extract` use structured output (Pydantic) so downstream nodes get
  typed data, not free text.
- `code_lookup` demonstrates tool use: the model decides when to call a building-code
  retrieval tool, we execute it, and attach the references.
- `escalate` is deterministic (no model call) because a safety flag should never depend
  on a sampled token.
- `synthesize` writes the customer-facing daily-report entry.
"""
from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

from .state import Classification, Extraction, FieldNoteState

MODEL = os.environ.get("FIELDGRAPH_MODEL", "claude-sonnet-4-6")


def _llm(temperature: float = 0.0) -> ChatAnthropic:
    return ChatAnthropic(model=MODEL, temperature=temperature)


# --- tool -------------------------------------------------------------------

# A tiny stand-in for a real building-code retriever. In FieldVision this is a
# RAG index; here it is a dict so the demo runs with no external services.
_CODE_KB = {
    "electrical": ("NEC 110.26", "Working space and clearances in front of electrical equipment."),
    "clearance": ("NEC 110.26", "Minimum working clearances around electrical equipment."),
    "rebar": ("ACI 318 / IBC 1901", "Concrete reinforcement placement and cover requirements."),
    "concrete": ("ACI 318 / IBC 1905", "Concrete quality, placement, and acceptance."),
    "honeycomb": ("ACI 301 5.3", "Surface defects and repair of formed concrete."),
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
    for key, (ref, summary) in _CODE_KB.items():
        if key in q:
            return f"{ref}: {summary}"
    return "No specific code section found; route to the design team for an RFI."


# --- nodes ------------------------------------------------------------------

CLASSIFY_SYS = (
    "You are a construction field-report triage agent. Read a raw jobsite note and "
    "classify it into exactly one category: SAFETY (hazards or safety conditions), "
    "RFI (a question needing a design answer), DELAY (schedule slippage), "
    "PROGRESS (work completed or on track), or QUALITY (workmanship or spec issues). "
    "Choose the single most important category if several apply."
)

EXTRACT_SYS = (
    "You extract structured facts from a construction field note. Identify the trade, "
    "the on-site location, a severity (low, medium, high) reflecting risk to safety, "
    "schedule, or quality, and the key entities (materials, parties, spec sections)."
)

CODE_SYS = (
    "You are a construction quality and compliance agent. If the note raises a code or "
    "spec question, call lookup_code_section with a short phrase describing the issue. "
    "Only call the tool when a code reference would genuinely help."
)

SYNTH_SYS = (
    "You write the daily-report entry a project manager would sign off on. Be concise, "
    "factual, and specific. Two to four sentences. State what happened, the impact, and "
    "the next action. Do not invent facts beyond the note and structured context."
)


def classify(state: FieldNoteState) -> dict:
    llm = _llm().with_structured_output(Classification)
    result: Classification = llm.invoke(
        [{"role": "system", "content": CLASSIFY_SYS}, {"role": "user", "content": state["note"]}]
    )
    return {"classification": result, "trace": f"classify -> {result.category}"}


def extract(state: FieldNoteState) -> dict:
    llm = _llm().with_structured_output(Extraction)
    result: Extraction = llm.invoke(
        [{"role": "system", "content": EXTRACT_SYS}, {"role": "user", "content": state["note"]}]
    )
    return {"extraction": result, "trace": f"extract -> {result.trade or 'n/a'} / {result.severity}"}


def code_lookup(state: FieldNoteState) -> dict:
    llm = _llm().bind_tools([lookup_code_section])
    entities = ", ".join(state["extraction"].entities) if state.get("extraction") else ""
    prompt = f"Note: {state['note']}\nEntities: {entities}"
    ai = llm.invoke([{"role": "system", "content": CODE_SYS}, {"role": "user", "content": prompt}])
    refs: list[str] = []
    for call in getattr(ai, "tool_calls", []) or []:
        refs.append(lookup_code_section.invoke(call["args"]))
    return {"code_refs": refs, "trace": f"code_lookup -> {len(refs)} ref(s)"}


def escalate(state: FieldNoteState) -> dict:
    return {"escalated": True, "trace": "escalate -> SAFETY flagged for immediate PM review"}


def synthesize(state: FieldNoteState) -> dict:
    llm = _llm(temperature=0.2)
    context = [f"Category: {state['classification'].category}"]
    ex = state.get("extraction")
    if ex:
        context.append(f"Trade: {ex.trade or 'n/a'} | Location: {ex.location or 'n/a'} | Severity: {ex.severity}")
    if state.get("escalated"):
        context.append("SAFETY ESCALATION: flag for immediate PM review.")
    if state.get("code_refs"):
        context.append("Code references: " + " | ".join(state["code_refs"]))
    user = f"Raw note:\n{state['note']}\n\nStructured context:\n" + "\n".join(context)
    ai = llm.invoke([{"role": "system", "content": SYNTH_SYS}, {"role": "user", "content": user}])
    return {"report_entry": ai.content, "trace": "synthesize -> report entry written"}
