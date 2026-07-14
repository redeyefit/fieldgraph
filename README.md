# fieldgraph

A construction field-note triage pipeline built on **LangGraph**. It takes a raw jobsite
note, classifies it, extracts structured facts, routes it down the right path (safety
escalation, or a tool-using agent that pulls a building-code reference), and writes the
daily-report entry a project manager would sign off on. Every run is traceable and there
is a **LangSmith** eval harness with an LLM-as-judge grounding check.

I shipped this pattern once already, as a live iOS app called [FieldVision](https://getfieldvision.ai)
(a Claude-powered RAG report generator for the field). `fieldgraph` is that idea rebuilt on
LangGraph, so the orchestration, routing, and evaluation are explicit and testable.

## What it shows

- **Stateful LangGraph pipeline** with single-responsibility nodes and typed state.
- **Structured output drives control flow**: `classify` returns a Pydantic object, and a
  plain routing function branches on it, so the graph never asks the LLM to pick the next
  node. That is how you keep a pipeline reliable.
- **A real tool-use loop**: `code_lookup` calls a building-code retriever, feeds the result
  back to the model, and has it write a grounded compliance note (call, observe, respond).
- **Deterministic safety escalation**: routing to the escalate node is a code branch over
  the model's `active_hazard` assessment, so it is auditable and a resolved safety note is
  not falsely escalated.
- **Evals that measure quality**: routing accuracy plus an **LLM-as-judge grounding** check
  that flags a report entry inventing facts the note does not support.

## The graph

```
START -> classify -> extract -> (route)
                                  |-- active hazard   -> escalate    --\
                                  |-- RFI / QUALITY    -> code_lookup --+-> synthesize -> END
                                  |-- otherwise ---------------------- /
```

A field note is classified into one of SAFETY, RFI, DELAY, PROGRESS, or QUALITY, with a
separate `active_hazard` flag. Active hazards are escalated (deterministically). Non-hazard
code or spec questions get a building-code reference from a tool. Everything converges on a
synthesis step that writes the report entry.

## Quickstart

```bash
pip install -e .
cp .env.example .env   # add your ANTHROPIC_API_KEY

python -m fieldgraph "Open trench on the north side left unbarricaded overnight, fall hazard by the sidewalk."
```

Example output:

```
CATEGORY : SAFETY  (An unbarricaded open trench next to a public walkway is an active fall hazard.)
EXTRACTED: trade='civil' location='north side' severity=high
SAFETY   : active hazard, escalated for immediate PM review

REPORT ENTRY:
An open trench on the north side was left unbarricaded overnight, creating a fall hazard
adjacent to the public sidewalk. Flagged for immediate PM review; barricade and signage to
be installed and the condition documented before work resumes.

TRACE    : classify -> SAFETY (active hazard) -> extract -> civil / high -> escalate ... -> synthesize ...
```

## Evals

```bash
python evals/eval.py
```

Two evaluators run over the labeled set in `evals/dataset.jsonl`:

- `category_accuracy` — did the note route to the correct category?
- `report_is_grounded` — an **LLM-as-judge** check that the report entry invents no facts
  the note does not support. Grounding is the hard part of an LLM pipeline, so it is graded
  by a model, not a heuristic.

With no `LANGSMITH_API_KEY`, both run locally and print scores. With one set, the dataset is
re-synced from `dataset.jsonl` (the file stays the source of truth) and a tracked experiment
runs in LangSmith. The ambiguous cases (a code-clearance note that reads as SAFETY or QUALITY)
are the interesting ones to watch.

## Layout

```
fieldgraph/
  state.py     typed state + Pydantic schemas
  tools.py     the building-code retriever tool
  agents.py    the nodes and the tool-use loop
  graph.py     StateGraph wiring + the routing function
  __main__.py  run one note from the CLI
evals/
  dataset.jsonl  labeled field notes
  eval.py        routing + grounding evaluators (LangSmith, with a local fallback)
```

## Notes

- Runs on Claude via `langchain-anthropic`; set `FIELDGRAPH_MODEL` (and `FIELDGRAPH_JUDGE_MODEL`)
  to change models.
- The building-code retriever is a small dict so the demo runs with no external services. In
  FieldVision this is a real RAG index; swapping it in is a one-function change in `tools.py`.
- Scope kept deliberately tight: no streaming or persistence here, though LangGraph supports
  both (`astream_events`, checkpointers) and they are the natural next additions.

---

Built by Steven Fernandez. I spent about 7 years as a construction PM before building AI for the
field: [FieldVision](https://getfieldvision.ai) (live on the App Store) and
[MyndAIX](https://github.com/redeyefit/myndaix-runtime), a multi-agent runtime.
