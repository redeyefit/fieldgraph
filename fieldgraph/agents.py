"""The graph nodes. Each is a small, single-responsibility step.

Design notes:
- `classify` and `extract` use structured output (Pydantic) so downstream nodes get
  typed data, not free text, and so routing is a plain function over that data.
- `code_lookup` is a genuine tool-use loop: the model may call a building-code
  retriever, and we feed the tool result back so it can observe it and write a
  grounded compliance note (call -> observe -> respond), rather than firing a tool
  and ignoring the response.
- `escalate` is deterministic (no model call): a safety flag should never depend on a
  sampled token. The decision to escalate comes from the model's `active_hazard`
  assessment; the flag itself is code.
- `synthesize` writes the customer-facing daily-report entry.
"""
from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic

from .state import Classification, Extraction, FieldNoteState
from .tools import lookup_code_section

MODEL = os.environ.get("FIELDGRAPH_MODEL", "claude-sonnet-4-6")


def _llm(temperature: float = 0.0) -> ChatAnthropic:
    return ChatAnthropic(model=MODEL, temperature=temperature)


CLASSIFY_SYS = (
    "You are a construction field-report triage agent. Read a raw jobsite note and "
    "classify it into exactly one category: SAFETY (hazards or safety conditions), "
    "RFI (a question needing a design answer), DELAY (schedule slippage), "
    "PROGRESS (work completed or on track), or QUALITY (workmanship or spec issues). "
    "Choose the single most important category. Separately, decide active_hazard: set it "
    "True only for an unresolved hazard that needs action now, and False for resolved or "
    "preventive safety work."
)

EXTRACT_SYS = (
    "You extract structured facts from a construction field note. Identify the trade, "
    "the on-site location, a severity (low, medium, high) reflecting risk to safety, "
    "schedule, or quality, and the key entities (materials, parties, spec sections)."
)

CODE_SYS = (
    "You are a construction quality and compliance agent. If the note raises a code or "
    "spec question, call lookup_code_section with a short phrase describing the issue, "
    "then use the returned reference to write a one-sentence compliance note. If no code "
    "reference is relevant, say so in one sentence and do not call the tool."
)

SYNTH_SYS = (
    "You write the daily-report entry a project manager would sign off on. Be concise, "
    "factual, and specific. Two to four sentences. State what happened, the impact, and "
    "the next action. Do not invent facts beyond the note and the structured context."
)


def classify(state: FieldNoteState) -> dict:
    llm = _llm().with_structured_output(Classification)
    result: Classification = llm.invoke(
        [{"role": "system", "content": CLASSIFY_SYS}, {"role": "user", "content": state["note"]}]
    )
    hazard = " (active hazard)" if result.active_hazard else ""
    return {"classification": result, "trace": [f"classify -> {result.category}{hazard}"]}


def extract(state: FieldNoteState) -> dict:
    llm = _llm().with_structured_output(Extraction)
    result: Extraction = llm.invoke(
        [{"role": "system", "content": EXTRACT_SYS}, {"role": "user", "content": state["note"]}]
    )
    return {"extraction": result, "trace": [f"extract -> {result.trade or 'n/a'} / {result.severity}"]}


def code_lookup(state: FieldNoteState) -> dict:
    """A bounded tool-use loop: call the code retriever, observe, repeat if needed, write a note."""
    llm = _llm().bind_tools([lookup_code_section])
    entities = ", ".join(state["extraction"].entities) if state.get("extraction") else ""
    messages: list = [
        {"role": "system", "content": CODE_SYS},
        {"role": "user", "content": f"Note: {state['note']}\nEntities: {entities}"},
    ]

    refs: list[str] = []
    ai = llm.invoke(messages)
    messages.append(ai)

    # Loop until the model stops calling tools (bounded so it can never spin).
    for _ in range(3):
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            tool_message = lookup_code_section.invoke(call)  # returns a ToolMessage
            refs.append(tool_message.content)
            messages.append(tool_message)
        ai = llm.invoke(messages)
        messages.append(ai)

    return {"code_refs": refs, "code_note": ai.content, "trace": [f"code_lookup -> {len(refs)} ref(s)"]}


def escalate(state: FieldNoteState) -> dict:
    return {"escalated": True, "trace": ["escalate -> active hazard flagged for immediate PM review"]}


def synthesize(state: FieldNoteState) -> dict:
    llm = _llm(temperature=0.2)
    context = [f"Category: {state['classification'].category}"]
    ex = state.get("extraction")
    if ex:
        context.append(f"Trade: {ex.trade or 'n/a'} | Location: {ex.location or 'n/a'} | Severity: {ex.severity}")
    if state.get("escalated"):
        context.append("SAFETY ESCALATION: active hazard, flag for immediate PM review.")
    if state.get("code_note"):
        context.append(f"Compliance note: {state['code_note']}")
    if state.get("code_refs"):
        context.append("Code references: " + " | ".join(state["code_refs"]))
    user = f"Raw note:\n{state['note']}\n\nStructured context:\n" + "\n".join(context)
    ai = llm.invoke([{"role": "system", "content": SYNTH_SYS}, {"role": "user", "content": user}])
    return {"report_entry": ai.content, "trace": ["synthesize -> report entry written"]}
