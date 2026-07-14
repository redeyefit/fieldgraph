"""Run a single field note through the graph.

    python -m fieldgraph "Open trench on the north side left unbarricaded overnight."

If no note is passed on the command line, reads one from stdin.
"""
from __future__ import annotations

import sys

from .graph import graph


def main() -> None:
    note = " ".join(sys.argv[1:]).strip() or sys.stdin.read().strip()
    if not note:
        print("Usage: python -m fieldgraph \"<field note>\"", file=sys.stderr)
        raise SystemExit(2)

    result = graph.invoke({"note": note})

    cls = result["classification"]
    ex = result.get("extraction")
    print(f"\nCATEGORY : {cls.category}  ({cls.rationale})")
    if ex:
        print(f"EXTRACTED: trade={ex.trade!r} location={ex.location!r} severity={ex.severity}")
        if ex.entities:
            print(f"ENTITIES : {', '.join(ex.entities)}")
    if result.get("escalated"):
        print("SAFETY   : active hazard, escalated for immediate PM review")
    if result.get("code_refs"):
        print("CODE     : " + " | ".join(result["code_refs"]))
    if result.get("code_note"):
        print(f"COMPLIANCE: {result['code_note']}")
    print(f"\nREPORT ENTRY:\n{result.get('report_entry', '')}\n")
    print("TRACE    : " + " -> ".join(result.get("trace", [])))


if __name__ == "__main__":
    main()
