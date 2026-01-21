from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser


class ActionItem(BaseModel):
    description: str = Field(..., description="The task or action to complete")
    owner: Optional[str] = Field(None, description="Person responsible for the task")
    due_date: Optional[str] = Field(None, description="Due date if mentioned")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    evidence: Optional[str] = Field(
        None, description="Short quote or snippet supporting the action item"
    )


class ActionItems(BaseModel):
    items: List[ActionItem]


@dataclass
class ActionItemParseResult:
    items: List[ActionItem]
    raw_text: str
    parser_used: str


def build_action_item_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=ActionItems)
