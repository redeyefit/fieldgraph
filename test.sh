#!/usr/bin/env bash
# Smoke test for fieldgraph. Structural checks only (no API key, no model calls),
# so it runs anywhere in seconds. End-to-end model runs need ANTHROPIC_API_KEY.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

cd "$(dirname "$0")"

# Prefer the project venv if present, else the ambient python3.
PY="python3"
[ -x ".venv/bin/python" ] && PY=".venv/bin/python"
echo "Using interpreter: $PY"

echo "[1/3] Byte-compiling all modules..."
"$PY" -m py_compile fieldgraph/*.py evals/eval.py
echo "      OK"

echo "[2/3] Graph compiles + routing + tool behave..."
"$PY" - <<'PYEOF'
from fieldgraph.graph import graph, route_after_extract
from fieldgraph.state import Classification
from fieldgraph.tools import lookup_code_section

# Graph builds against the real LangGraph API.
nodes = {n for n in graph.get_graph().nodes if n not in ("__start__", "__end__")}
assert nodes == {"classify", "extract", "code_lookup", "escalate", "synthesize"}, nodes

def route(category, hazard):
    cls = Classification(category=category, active_hazard=hazard, rationale="t")
    return route_after_extract({"classification": cls})

# Active hazards escalate regardless of category.
assert route("SAFETY", True) == "escalate"
assert route("QUALITY", True) == "escalate"
# Resolved safety work is NOT escalated (the bug the review caught).
assert route("SAFETY", False) == "synthesize"
# Non-hazard code/spec questions get a code lookup.
assert route("RFI", False) == "code_lookup"
assert route("QUALITY", False) == "code_lookup"
# Everything else synthesizes directly.
assert route("DELAY", False) == "synthesize"
assert route("PROGRESS", False) == "synthesize"

# Tool: specific match wins over broad ("honeycomb" not shadowed by "concrete"),
# and unknown topics degrade to an RFI hint.
assert "ACI 301" in lookup_code_section.invoke({"query": "concrete honeycombing on the slab"})
assert "NEC 110.26" in lookup_code_section.invoke({"query": "electrical panel clearance"})
assert "RFI" in lookup_code_section.invoke({"query": "something with no known code"})
print("      OK")
PYEOF

echo "[3/3] Dataset is well-formed (labels are valid categories)..."
"$PY" - <<'PYEOF'
import json, pathlib, typing
from fieldgraph.state import Category
valid = set(typing.get_args(Category))
rows = [json.loads(l) for l in pathlib.Path("evals/dataset.jsonl").read_text().splitlines() if l.strip()]
assert rows, "dataset is empty"
for r in rows:
    assert r["inputs"]["note"], "empty note"
    assert r["outputs"]["category"] in valid, r["outputs"]["category"]
print(f"      OK ({len(rows)} labeled examples)")
PYEOF

echo ""
echo "PASS: structural smoke test green."
echo "Note: end-to-end model runs (python -m fieldgraph, evals/eval.py) require ANTHROPIC_API_KEY."
