"""Dynamic Communication Protocol Schemas.

Defines per-phase structured message formats. Each protocol specifies
required fields that agents must include in their outputs, along with
validation rules and transformation logic.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Protocol identifiers
# ---------------------------------------------------------------------------

class ProtocolType(str, Enum):
    EXPLORE_HEAVY = "explore-heavy"
    ANALYSIS_FOCUSED = "analysis-focused"
    CRITIQUE_HEAVY = "critique-heavy"
    MERGE_FOCUSED = "merge-focused"
    VALIDATION_STRICT = "validation-strict"


# ---------------------------------------------------------------------------
# Base message
# ---------------------------------------------------------------------------

class BaseMessage(BaseModel):
    """Common fields shared by all protocol messages."""
    message_id: str = ""
    sender_agent_id: str = ""
    sender_role: str = ""
    phase: str = ""
    group: str = ""
    iteration: int = 0
    timestamp: float = 0.0
    confidence: float = 0.0
    raw_content: str = ""


# ---------------------------------------------------------------------------
# Phase-specific message schemas
# ---------------------------------------------------------------------------

class ResearchMessage(BaseMessage):
    """Protocol: explore-heavy — used in Research and Deep Research phases."""
    findings: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    key_insights: list[str] = Field(default_factory=list)
    coverage_areas: list[str] = Field(default_factory=list)


class AnalysisMessage(BaseMessage):
    """Protocol: analysis-focused — used in Analysis phase."""
    analysis_points: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    fact_check_results: list[dict[str, Any]] = Field(default_factory=list)


class DebateMessage(BaseMessage):
    """Protocol: critique-heavy — used in Debate and Counter-Debate phases."""
    position: str = ""
    evidence: list[str] = Field(default_factory=list)
    counterarguments: list[str] = Field(default_factory=list)
    rebuttals: list[str] = Field(default_factory=list)
    concessions: list[str] = Field(default_factory=list)
    strength_score: float = 0.0


class SynthesisMessage(BaseMessage):
    """Protocol: merge-focused — used in Synthesis phase."""
    merged_content: str = ""
    conflicts_resolved: list[str] = Field(default_factory=list)
    consensus_level: float = 0.0
    remaining_disagreements: list[str] = Field(default_factory=list)
    integrated_sources: list[str] = Field(default_factory=list)


class ReviewMessage(BaseMessage):
    """Protocol: validation-strict — used in Review phase."""
    quality_score: float = 0.0
    issues: list[dict[str, str]] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    factual_errors: list[str] = Field(default_factory=list)
    completeness_score: float = 0.0
    passed: bool = False


# ---------------------------------------------------------------------------
# Protocol registry
# ---------------------------------------------------------------------------

PROTOCOL_REGISTRY: dict[str, type[BaseMessage]] = {
    ProtocolType.EXPLORE_HEAVY: ResearchMessage,
    ProtocolType.ANALYSIS_FOCUSED: AnalysisMessage,
    ProtocolType.CRITIQUE_HEAVY: DebateMessage,
    ProtocolType.MERGE_FOCUSED: SynthesisMessage,
    ProtocolType.VALIDATION_STRICT: ReviewMessage,
}


def get_protocol_fields(protocol_name: str) -> list[str]:
    """Return the required fields for a protocol (excluding base fields)."""
    schema_cls = PROTOCOL_REGISTRY.get(protocol_name)
    if schema_cls is None:
        return []
    base_fields = set(BaseMessage.model_fields.keys())
    return [f for f in schema_cls.model_fields.keys() if f not in base_fields]


def get_protocol_schema(protocol_name: str) -> type[BaseMessage] | None:
    """Return the Pydantic model class for a protocol."""
    return PROTOCOL_REGISTRY.get(protocol_name)
