"""Typed state and structured-output schemas for the fieldgraph pipeline."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import NotRequired, Required, TypedDict

Category = Literal["SAFETY", "RFI", "DELAY", "PROGRESS", "QUALITY"]


class Classification(BaseModel):
    """The category a raw field note belongs to, plus a hazard assessment."""

    category: Category = Field(description="The single best category for the field note.")
    active_hazard: bool = Field(
        description=(
            "True only if the note describes an UNRESOLVED safety hazard that needs action "
            "now. Resolved or preventive safety work (e.g. 'guardrail installed') is False."
        )
    )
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


class FieldNoteState(TypedDict, total=False):
    """Graph state. `note` is the input; `report_entry` is the output.

    `trace` uses list concatenation as its reducer, so every node appends its own step.
    """

    note: Required[str]
    classification: NotRequired[Classification]
    extraction: NotRequired[Extraction]
    code_refs: NotRequired[list[str]]
    code_note: NotRequired[str]
    escalated: NotRequired[bool]
    report_entry: NotRequired[str]
    trace: Annotated[list[str], operator.add]
