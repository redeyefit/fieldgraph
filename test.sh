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

echo "[2/3] Graph compiles + routing is correct for every category..."
"$PY" - <<'PYEOF'
from fieldgraph.graph import graph, route_after_extract
from fieldgraph.state import Classification, _append
from fieldgraph.agents import lookup_code_section

# Graph builds against the real LangGraph API.
nodes = {n for n in graph.get_graph().nodes if n not in ("__start__", "__end__")}
assert nodes == {"classify", "extract", "code_lookup", "escalate", "synthesize"}, nodes

# Routing: every category lands on the intended next node.
expected = {
    "SAFETY": "escalate",
    "RFI": "code_lookup",
    "QUALITY": "code_lookup",
    "DELAY": "synthesize",
    "PROGRESS": "synthesize",
}
for cat, want in expected.items():
    got = route_after_extract({"classification": Classification(category=cat, rationale="t")})
    assert got == want, f"{cat}: got {got}, want {want}"

# Trace reducer appends (does not overwrite).
assert _append(["a"], "b") == ["a", "b"]
assert _append(None, ["x", "y"]) == ["x", "y"]

# Tool returns a code ref on a known topic and degrades gracefully otherwise.
assert "NEC 110.26" in lookup_code_section.invoke({"query": "electrical panel clearance"})
assert "RFI" in lookup_code_section.invoke({"query": "something with no known code"})
print("      OK")
PYEOF

echo "[3/3] Dataset is well-formed (labels are valid categories)..."
"$PY" - <<'PYEOF'
import json, pathlib
from fieldgraph.state import Category
import typing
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
