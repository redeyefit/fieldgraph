"""Typed state and structured-output schemas for the fieldgraph pipeline."""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

Category = Literal["SAFETY", "RFI", "DELAY", "PROGRESS", "QUALITY"]


class Classification(BaseModel):
    """The category a raw field note belongs to."""

    category: Category = Field(description="The single best category for the field note.")
    rationale: str = Field(description="One short sentence explaining the choice.")


class Extraction(BaseModel):
    """Structured facts pulled out of a field note."""

    trade: Optional[str] = Field(
        default=None, description="Primary trade involved, e.g. electrical, framing, concrete."
    )
    location: Optional[str] = Field(
        default=None, description="Where on site, e.g. 'level 2 west wing' or 'garage slab'."
    )
    severity: Literal["low", "medium", "high"] = Field(
        description="How much this item threatens safety, schedule, or quality."
    )
    entities: list[str] = Field(
        default_factory=list,
        description="Key nouns: equipment, parties, spec sections, materials.",
    )


def _append(existing: Optional[list[str]], new) -> list[str]:
    """Reducer that appends step logs so every node contributes to one trace."""
    existing = existing or []
    if isinstance(new, str):
        return existing + [new]
    return existing + list(new)


class FieldNoteState(TypedDict, total=False):
    """Graph state. `note` is the input; `report_entry` is the output."""

    note: str
    classification: Classification
    extraction: Extraction
    code_refs: list[str]
    escalated: bool
    report_entry: str
    trace: Annotated[list[str], _append]
