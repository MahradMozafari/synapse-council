"""Multi-Layered Blackboard State Schema.

Defines the 4-tier state hierarchy used by LangGraph:
  L0 - Global Blackboard (system-wide)
  L1 - Phase Blackboards (per processing phase)
  L2 - Group Blackboards (per agent team)
  L3 - Abstraction Memories (compressed summaries, anti context-pollution)

All state objects use Annotated fields with custom reducers so that
concurrent writes from parallel agents are merged deterministically.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class PhaseType(str, Enum):
    RESEARCH = "research"
    DEEP_RESEARCH = "deep_research"
    ANALYSIS = "analysis"
    DEBATE = "debate"
    COUNTER_DEBATE = "counter_debate"
    SYNTHESIS = "synthesis"
    REVIEW = "review"


class GroupType(str, Enum):
    RESEARCH_TEAM = "research_team"
    DEBATE_GROUP = "debate_group"
    PLANNING_TEAM = "planning_team"
    SYNTHESIS_TEAM = "synthesis_team"
    REVIEW_PANEL = "review_panel"


# ---------------------------------------------------------------------------
# Reducers — used with Annotated[..., reducer] in LangGraph state
# ---------------------------------------------------------------------------

def append_reducer(existing: list, new: list) -> list:
    """Append-only reducer: new items are appended to existing list."""
    return existing + new


def merge_dict_reducer(existing: dict, new: dict) -> dict:
    """Shallow-merge reducer for dicts. New keys override old."""
    merged = {**existing}
    merged.update(new)
    return merged


def max_reducer(existing: float, new: float) -> float:
    """Keep the higher value (used for confidence tracking)."""
    return max(existing, new)


def latest_reducer(existing: Any, new: Any) -> Any:
    """Always take the latest value."""
    return new


def counter_reducer(existing: int, new: int) -> int:
    """Additive counter reducer."""
    return existing + new


# ---------------------------------------------------------------------------
# Blackboard Entry (generic item stored on any blackboard)
# ---------------------------------------------------------------------------

class BlackboardEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_agent: str = ""
    source_phase: str = ""
    timestamp: float = Field(default_factory=time.time)
    content_type: str = "text"
    content: Any = None
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# L3 — Abstraction Memory (compressed summaries)
# ---------------------------------------------------------------------------

class AbstractionMemory(BaseModel):
    """Compressed summary for a specific domain.
    Prevents context pollution by keeping only essential distilled knowledge.
    """
    domain: str
    summary: str = ""
    key_points: list[str] = Field(default_factory=list)
    token_count: int = 0
    version: int = 0
    last_updated: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# L2 — Group Blackboard
# ---------------------------------------------------------------------------

class GroupBlackboard(BaseModel):
    """Per-team shared state. Only accessible by members of this group."""
    group_type: GroupType
    entries: list[BlackboardEntry] = Field(default_factory=list)
    shared_conclusions: list[str] = Field(default_factory=list)
    internal_confidence: float = 0.0
    member_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# L1 — Phase Blackboard
# ---------------------------------------------------------------------------

class PhaseBlackboard(BaseModel):
    """Per-phase state. Isolated to a specific processing phase."""
    phase_type: PhaseType
    entries: list[BlackboardEntry] = Field(default_factory=list)
    phase_summary: str = ""
    quality_score: float = 0.0
    iteration: int = 0
    is_complete: bool = False
    group_blackboards: dict[str, GroupBlackboard] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# L0 — Global Blackboard (top-level LangGraph state)
# ---------------------------------------------------------------------------

class RouterDecision(BaseModel):
    """Output of Meta-Router prompt analysis."""
    complexity: str = "medium"
    selected_phases: list[str] = Field(default_factory=list)
    roles: list[dict[str, Any]] = Field(default_factory=list)
    group_allocations: dict[str, list[str]] = Field(default_factory=dict)
    thread_config: dict[str, Any] = Field(default_factory=dict)
    estimated_rounds: int = 3


class GlobalBlackboardState(TypedDict, total=False):
    """Root state for the LangGraph StateGraph.

    Uses Annotated fields with reducers for safe concurrent updates.
    """

    # --- Input ---
    prompt: str
    router_decision: dict

    # --- Phase tracking ---
    current_phase: str
    completed_phases: Annotated[list[str], append_reducer]
    phase_index: int

    # --- Phase blackboards (keyed by phase name) ---
    phase_blackboards: Annotated[dict[str, Any], merge_dict_reducer]

    # --- Abstraction memories (keyed by domain name) ---
    abstraction_memories: Annotated[dict[str, Any], merge_dict_reducer]

    # --- Active threads ---
    active_threads: Annotated[dict[str, Any], merge_dict_reducer]
    thread_refresh_log: Annotated[list[dict], append_reducer]

    # --- Quality & confidence ---
    overall_confidence: float
    quality_scores: Annotated[dict[str, float], merge_dict_reducer]

    # --- Token budget ---
    total_tokens_used: Annotated[int, counter_reducer]
    token_budget_remaining: int

    # --- Output ---
    final_output: str
    execution_log: Annotated[list[str], append_reducer]
    error_log: Annotated[list[str], append_reducer]
