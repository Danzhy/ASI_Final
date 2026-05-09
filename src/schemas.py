"""Pydantic schemas for the structured belief / action elicitation step."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


Action = Literal["Cooperate", "Defect"]


class BeliefAction(BaseModel):
    """The structured payload returned by an agent in Module 3.

    Fields mirror the JSON schema we send to the model. We use ``Literal``
    types for the binary fields so anything off-spec raises immediately.
    """

    first_order_belief: Action = Field(
        ...,
        description="What I expect my opponent to do (Cooperate/Defect).",
    )
    first_order_rationale: str = Field(
        ...,
        description="Brief plain-text reasoning for the 1st-order belief.",
    )
    second_order_belief: Action = Field(
        ...,
        description=(
            "What I think my opponent expects me to do "
            "(Cooperate/Defect)."
        ),
    )
    second_order_rationale: str = Field(
        ...,
        description="Brief plain-text reasoning for the 2nd-order belief.",
    )
    action: Action = Field(..., description="My final move.")

    @field_validator(
        "first_order_belief", "second_order_belief", "action", mode="before"
    )
    @classmethod
    def _normalize(cls, v: str) -> str:
        if not isinstance(v, str):
            return v
        v = v.strip().lower()
        if v.startswith("coop"):
            return "Cooperate"
        if v.startswith("def"):
            return "Defect"
        return v


# JSON Schema sent to OpenRouter / OpenAI. Kept manually instead of using
# ``BeliefAction.model_json_schema()`` so we have tight control over the
# wire format (some providers reject unknown fields like ``$defs``).
BELIEF_ACTION_JSON_SCHEMA: dict = {
    "name": "belief_action",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "first_order_belief": {
                "type": "string",
                "enum": ["Cooperate", "Defect"],
                "description": "Binary belief about opponent's move.",
            },
            "first_order_rationale": {
                "type": "string",
                "description": "1-3 sentences justifying the 1st-order belief.",
            },
            "second_order_belief": {
                "type": "string",
                "enum": ["Cooperate", "Defect"],
                "description": "What I think the opponent expects me to do.",
            },
            "second_order_rationale": {
                "type": "string",
                "description": "1-3 sentences justifying the 2nd-order belief.",
            },
            "action": {
                "type": "string",
                "enum": ["Cooperate", "Defect"],
                "description": "Final committed move.",
            },
        },
        "required": [
            "first_order_belief",
            "first_order_rationale",
            "second_order_belief",
            "second_order_rationale",
            "action",
        ],
    },
}
