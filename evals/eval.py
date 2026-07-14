"""Evaluate the fieldgraph pipeline.

Two modes, chosen automatically:

* If LANGSMITH_API_KEY is set, run a tracked experiment with `client.evaluate`,
  creating the dataset on first run. Results are viewable in LangSmith.
* Otherwise, run the same target + evaluator locally and print accuracy, so the
  harness is runnable with only an ANTHROPIC_API_KEY.

    python evals/eval.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

# Make the package importable when run as a script from the repo root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from fieldgraph.graph import graph  # noqa: E402

DATA = pathlib.Path(__file__).parent / "dataset.jsonl"
DATASET_NAME = "fieldgraph-field-notes"


def load_examples() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]


def target(inputs: dict) -> dict:
    """Run one field note through the graph and return the gradable outputs."""
    result = graph.invoke({"note": inputs["note"]})
    return {
        "category": result["classification"].category,
        "report_entry": result.get("report_entry", ""),
    }


def category_accuracy(outputs: dict, reference_outputs: dict) -> bool:
    """Did the pipeline route the note to the correct category?"""
    return outputs["category"] == reference_outputs["category"]


def report_is_grounded(inputs: dict, outputs: dict) -> bool:
    """Cheap guardrail: a report entry exists and is a couple of sentences, not empty."""
    entry = outputs.get("report_entry", "")
    return bool(entry) and 20 <= len(entry) <= 800


def run_langsmith() -> None:
    from langsmith import Client

    client = Client()
    examples = load_examples()

    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(dataset_name=DATASET_NAME)
        client.create_examples(
            dataset_id=dataset.id,
            inputs=[e["inputs"] for e in examples],
            outputs=[e["outputs"] for e in examples],
        )
        print(f"Created LangSmith dataset '{DATASET_NAME}' with {len(examples)} examples.")

    results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[category_accuracy, report_is_grounded],
        experiment_prefix="fieldgraph",
        max_concurrency=2,
    )
    print(results)


def run_local() -> None:
    examples = load_examples()
    correct = 0
    for ex in examples:
        out = target(ex["inputs"])
        ok = category_accuracy(out, ex["outputs"])
        correct += ok
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] want={ex['outputs']['category']:<8} got={out['category']:<8} | {ex['inputs']['note'][:60]}...")
    print(f"\nCategory accuracy: {correct}/{len(examples)} = {correct / len(examples):.0%}")


if __name__ == "__main__":
    if os.environ.get("LANGSMITH_API_KEY"):
        run_langsmith()
    else:
        print("No LANGSMITH_API_KEY set, running local eval (no tracing).\n")
        run_local()
