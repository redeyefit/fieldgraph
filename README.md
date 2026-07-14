# fieldgraph

A construction field-note triage pipeline built on **LangGraph**. It takes a raw jobsite
note, classifies it, extracts structured facts, routes it down the right path (safety
escalation or a building-code tool lookup), and writes the daily-report entry a project
manager would sign off on. Every run is traceable and there is a **LangSmith** eval harness.

I shipped this pattern once already, as a live iOS app called [FieldVision](https://getfieldvision.ai)
(a Claude-powered RAG report generator for the field). `fieldgraph` is that idea rebuilt on
LangGraph, so the orchestration, routing, and evaluation are explicit and testable.

## What it shows

- **Multi-agent graph** with single-responsibility nodes (classify, extract, code-lookup, escalate, synthesize).
- **Conditional routing** on typed state, so the branch logic is unit-testable without a model call.
- **Structured output** (Pydantic) between nodes, so downstream steps get typed data, not free text.
- **Tool use**: the model decides when to call a building-code retriever; safety flags are deterministic, never sampled.
- **Evals**: a labeled dataset and a LangSmith experiment measuring routing accuracy and report grounding.

## The graph

```
START -> classify -> extract -> (route by category)
                                  |-- SAFETY          -> escalate    --\
                                  |-- RFI / QUALITY    -> code_lookup --+-> synthesize -> END
                                  |-- DELAY / PROGRESS ---------------- /
```

A field note is classified into one of SAFETY, RFI, DELAY, PROGRESS, or QUALITY. Safety notes
are escalated deterministically. Code and spec questions get a building-code reference from a
tool. Everything converges on a synthesis step that writes the report entry.

## Quickstart

```bash
pip install -e .
cp .env.example .env   # add your ANTHROPIC_API_KEY

python -m fieldgraph "Open trench on the north side left unbarricaded overnight, fall hazard by the sidewalk."
```

Example output:

```
CATEGORY : SAFETY  (Describes an unguarded fall hazard next to a public walkway.)
EXTRACTED: trade='sitework' location='north side' severity=high
SAFETY   : escalated for immediate PM review

REPORT ENTRY:
An open trench on the north side of the site was left unbarricaded overnight, creating a
fall hazard adjacent to the public sidewalk. Flagged for immediate PM review; barricade and
signage to be installed first thing and the condition documented before work resumes.

TRACE    : classify -> SAFETY -> extract -> sitework / high -> escalate -> SAFETY flagged ... -> synthesize -> report entry written
```

## Evals

```bash
python evals/eval.py
```

- With no `LANGSMITH_API_KEY`, it runs locally and prints routing accuracy over the labeled set in `evals/dataset.jsonl`.
- With `LANGSMITH_API_KEY` set, it creates the dataset on first run and executes a tracked experiment (`category_accuracy` + `report_is_grounded`) you can inspect in LangSmith.

Add labeled notes to `evals/dataset.jsonl` to grow the suite. The ambiguous cases (a code-clearance
note that could read as SAFETY or QUALITY) are the interesting ones to watch.

## Layout

```
fieldgraph/
  state.py     typed state + Pydantic schemas
  agents.py    the nodes (agents) and the building-code tool
  graph.py     StateGraph wiring + the routing function
  __main__.py  run one note from the CLI
evals/
  dataset.jsonl  labeled field notes
  eval.py        LangSmith experiment with a local fallback
```

## Notes

- Runs on Claude via `langchain-anthropic`; set `FIELDGRAPH_MODEL` to change the model.
- The building-code retriever is a small dict so the demo runs with no external services. In
  FieldVision this is a real RAG index; swapping it in is a one-function change in `agents.py`.

---

Built by Steven Fernandez. I spent about 7 years as a construction PM before building AI for the
field: [FieldVision](https://getfieldvision.ai) (live on the App Store) and
[MyndAIX](https://github.com/redeyefit/myndaix-runtime), a multi-agent runtime.
