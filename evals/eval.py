"""Evaluate the fieldgraph pipeline.

Two evaluators:
* `category_accuracy` — did the pipeline route the note to the correct category?
* `report_is_grounded` — an LLM-as-judge check that the report entry invents no facts
  that are not supported by the raw note. Grounding is the hard part of an LLM pipeline,
  so it is graded by a model, not by a string-length heuristic.

Two modes, chosen automatically:
* With LANGSMITH_API_KEY set, run a tracked experiment with `client.evaluate`; the
  dataset is re-synced from dataset.jsonl each run so the file stays the source of truth.
* Otherwise, run the same target + evaluators locally and print both scores, so the
  harness is runnable with only an ANTHROPIC_API_KEY.

    python evals/eval.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

# Make the package importable when run as a script from the repo root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from fieldgraph.graph import graph  # noqa: E402

DATA = pathlib.Path(__file__).parent / "dataset.jsonl"
DATASET_NAME = "fieldgraph-field-notes"
# A small, cheap model is plenty for grading; override if you like.
JUDGE_MODEL = os.environ.get("FIELDGRAPH_JUDGE_MODEL", "claude-haiku-4-5-20251001")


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


class _Grade(BaseModel):
    is_grounded: bool = Field(
        description="True if the report does not fabricate or contradict facts about what was observed."
    )
    reason: str = Field(description="One short sentence: cite any fabricated/contradicted fact, or confirm grounding.")


_GROUNDING_RUBRIC = (
    "You grade whether a construction daily-report entry is GROUNDED in the raw field note.\n"
    "Grounded means the report does not fabricate or contradict facts about what was observed: "
    "the location, trade, parties, quantities, and the event itself must match the note.\n"
    "It is EXPECTED and acceptable for the report to add a professional severity assessment, "
    "standard recommended next actions, and to cite a relevant building-code section. Do not "
    "penalize those.\n"
    "Return is_grounded=False ONLY if the report states something about the observed condition "
    "that the note does not support or that contradicts it (e.g. wrong location, invented "
    "injuries, fabricated measurements or dates)."
)


def grade_grounding(inputs: dict, outputs: dict) -> _Grade:
    """LLM-as-judge grade for whether the report stays grounded in the raw note."""
    entry = outputs.get("report_entry", "")
    if not entry:
        return _Grade(is_grounded=False, reason="empty report entry")
    judge = ChatAnthropic(model=JUDGE_MODEL, temperature=0).with_structured_output(_Grade)
    return judge.invoke(
        f"{_GROUNDING_RUBRIC}\n\nRAW NOTE:\n{inputs['note']}\n\nREPORT ENTRY:\n{entry}\n\n"
        "Is the report entry grounded in the note?"
    )


def report_is_grounded(inputs: dict, outputs: dict) -> bool:
    """Boolean wrapper for LangSmith evaluators."""
    return grade_grounding(inputs, outputs).is_grounded


def run_langsmith() -> None:
    from langsmith import Client

    client = Client()
    examples = load_examples()

    # Re-sync the dataset from the file each run so dataset.jsonl stays the source of truth.
    if client.has_dataset(dataset_name=DATASET_NAME):
        client.delete_dataset(dataset_name=DATASET_NAME)
    dataset = client.create_dataset(dataset_name=DATASET_NAME)
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
    )
    print(f"Synced LangSmith dataset '{DATASET_NAME}' with {len(examples)} examples.")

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
    correct = grounded = 0
    for ex in examples:
        out = target(ex["inputs"])
        cat_ok = category_accuracy(out, ex["outputs"])
        grade = grade_grounding(ex["inputs"], out)
        correct += cat_ok
        grounded += grade.is_grounded
        print(
            f"[cat {'PASS' if cat_ok else 'FAIL'} | grounded {'PASS' if grade.is_grounded else 'FAIL'}] "
            f"want={ex['outputs']['category']:<8} got={out['category']:<8} | {ex['inputs']['note'][:48]}..."
        )
        if not grade.is_grounded:
            print(f"        grounding: {grade.reason}")
    n = len(examples)
    print(f"\nCategory accuracy: {correct}/{n} = {correct / n:.0%}")
    print(f"Grounding pass:    {grounded}/{n} = {grounded / n:.0%}")


if __name__ == "__main__":
    if os.environ.get("LANGSMITH_API_KEY"):
        run_langsmith()
    else:
        print("No LANGSMITH_API_KEY set, running local eval (no tracing).\n")
        run_local()
