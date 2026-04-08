"""Integration tests for the full Hybrid Intelligence Council pipeline.

Tests the end-to-end flow with mocked LLM calls to verify that:
- Meta-Router analyzes prompts and creates agents
- Phases execute in correct order with proper task builders
- Blackboard state propagates across phases
- Abstraction memories compress correctly
- Thread refresh triggers under configured conditions
- Token budget enforcement halts execution when exhausted
- CouncilOrchestrator produces SessionResult correctly
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.factory import AgentFactory
from src.blackboard.manager import BlackboardManager
from src.graphs.root_graph import (
    PHASE_TASK_BUILDERS,
    _build_finalize_node,
    _build_phase_dispatcher_node,
    _merge_state,
)
from src.meta_router.router import (
    ComplexityAnalysis,
    Phaseplan,
    RoleDefinition,
    RouterDecision,
    ThreadRefreshMonitor,
)
from src.protocols.router import ProtocolRouter
from src.utils.config import load_config
from src.utils.llm_provider import LLMProviderManager, LLMThread
from src.utils.orchestrator import QualityTracker, SessionResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_llm_response(content: str, total_tokens: int = 100) -> MagicMock:
    """Create a mock LLM response with content and usage metadata."""
    response = MagicMock()
    response.content = content
    response.usage_metadata = {"total_tokens": total_tokens}
    return response


def _mock_thread(provider: str = "gpt4o", model: str = "gpt-4o") -> LLMThread:
    """Create a mock LLMThread with an async invoke method."""
    thread = LLMThread(
        provider_name=provider,
        model_name=model,
    )
    instance = AsyncMock()
    instance.ainvoke = AsyncMock(return_value=_mock_llm_response(
        json.dumps({
            "findings": ["finding 1"],
            "sources": ["source 1"],
            "gaps": ["gap 1"],
            "key_insights": ["insight 1"],
            "coverage_areas": ["area 1"],
            "confidence": 0.8,
        }),
        total_tokens=150,
    ))
    thread.instance = instance
    return thread


def _make_decision() -> RouterDecision:
    """Create a minimal RouterDecision for testing."""
    return RouterDecision(
        complexity=ComplexityAnalysis(
            complexity_level="medium",
            reasoning="Test prompt",
            domain="testing",
            key_aspects=["aspect_1", "aspect_2"],
        ),
        roles=[
            RoleDefinition(
                role_id="researcher",
                role_name="Lead Researcher",
                description="Explores topics",
                assigned_model="gpt4o",
                capabilities_required=["reasoning"],
                phase_assignments=["research", "analysis"],
                group_membership=["research_team"],
            ),
            RoleDefinition(
                role_id="synthesizer",
                role_name="Synthesizer",
                description="Merges findings",
                assigned_model="gpt4o",
                capabilities_required=["summarization"],
                phase_assignments=["synthesis", "review"],
                group_membership=["synthesis_team", "review_panel"],
            ),
        ],
        phase_plan=[
            Phaseplan(
                phase_name="research",
                phase_type="research",
                protocol="explore-heavy",
                groups=["research_team"],
                max_rounds=1,
                quality_threshold=0.5,
            ),
            Phaseplan(
                phase_name="synthesis",
                phase_type="synthesis",
                protocol="merge-focused",
                groups=["synthesis_team"],
                max_rounds=1,
                quality_threshold=0.5,
            ),
        ],
        group_allocations={
            "research_team": ["researcher"],
            "synthesis_team": ["synthesizer"],
        },
        token_budget=50_000,
        refresh_policy={"enabled": False},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMergeState:
    """Test the state merging helper."""

    def test_list_append(self):
        base = {"items": ["a", "b"]}
        patch = {"items": ["c"]}
        result = _merge_state(base, patch)
        assert result["items"] == ["a", "b", "c"]

    def test_dict_merge(self):
        base = {"data": {"x": 1, "y": 2}}
        patch = {"data": {"y": 3, "z": 4}}
        result = _merge_state(base, patch)
        assert result["data"] == {"x": 1, "y": 3, "z": 4}

    def test_token_counter_addition(self):
        base = {"total_tokens_used": 100}
        patch = {"total_tokens_used": 50}
        result = _merge_state(base, patch)
        assert result["total_tokens_used"] == 150

    def test_scalar_override(self):
        base = {"current_phase": "research"}
        patch = {"current_phase": "synthesis"}
        result = _merge_state(base, patch)
        assert result["current_phase"] == "synthesis"

    def test_new_key(self):
        base = {"a": 1}
        patch = {"b": 2}
        result = _merge_state(base, patch)
        assert result == {"a": 1, "b": 2}


class TestPhaseTaskBuilderRegistry:
    """Verify all expected phase types have task builders registered."""

    def test_research_registered(self):
        assert "research" in PHASE_TASK_BUILDERS
        assert "deep_research" in PHASE_TASK_BUILDERS

    def test_analysis_registered(self):
        assert "analysis" in PHASE_TASK_BUILDERS

    def test_debate_registered(self):
        assert "debate" in PHASE_TASK_BUILDERS
        assert "counter_debate" in PHASE_TASK_BUILDERS

    def test_synthesis_registered(self):
        assert "synthesis" in PHASE_TASK_BUILDERS

    def test_review_registered(self):
        assert "review" in PHASE_TASK_BUILDERS


class TestPhaseDispatcherIntegration:
    """Test the phase dispatcher node with mocked agents."""

    @pytest.fixture
    def components(self):
        """Set up factory, protocol router, and blackboard manager with mocked LLM."""
        load_config("config/settings.yaml")
        llm_manager = MagicMock(spec=LLMProviderManager)
        llm_manager.spawn_thread = MagicMock(side_effect=lambda **kw: _mock_thread())
        llm_manager.spawn_thread = MagicMock(
            side_effect=lambda provider_name, thread_id=None, **kw: _mock_thread(provider_name)
        )
        llm_manager.refresh_thread = MagicMock(
            side_effect=lambda tid, **kw: _mock_thread()
        )

        factory = AgentFactory(llm_manager)
        protocol_router = ProtocolRouter()
        bb = BlackboardManager()

        decision = _make_decision()
        factory.create_agents_from_decision(decision)

        return factory, protocol_router, bb, decision

    @pytest.mark.asyncio
    async def test_research_phase_executes(self, components):
        factory, protocol_router, bb, decision = components

        state: dict[str, Any] = {
            "prompt": "What is quantum computing?",
            "router_decision": decision.model_dump(),
            "current_phase": "research",
            "completed_phases": [],
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
            "token_budget_remaining": 50000,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.0,
            "phase_index": 0,
        }

        dispatcher = _build_phase_dispatcher_node(factory, protocol_router, bb)
        result = await dispatcher(state)

        assert "research" in result.get("completed_phases", [])
        assert "research" in result.get("phase_blackboards", {})
        assert "research_abstraction" in result.get("abstraction_memories", {})

    @pytest.mark.asyncio
    async def test_synthesis_phase_uses_correct_builder(self, components):
        factory, protocol_router, bb, decision = components

        state: dict[str, Any] = {
            "prompt": "Explain AI safety",
            "router_decision": decision.model_dump(),
            "current_phase": "synthesis",
            "completed_phases": ["research"],
            "phase_blackboards": {
                "research": {"phase_summary": "AI research findings", "entries": []},
            },
            "abstraction_memories": {
                "research_abstraction": {"summary": "Research summary about AI safety"},
            },
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 500,
            "token_budget_remaining": 40000,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.7,
            "phase_index": 1,
        }

        dispatcher = _build_phase_dispatcher_node(factory, protocol_router, bb)
        result = await dispatcher(state)

        assert "synthesis" in result.get("completed_phases", [])

    @pytest.mark.asyncio
    async def test_empty_budget_stops_phase(self, components):
        factory, protocol_router, bb, decision = components

        state: dict[str, Any] = {
            "prompt": "Budget test",
            "router_decision": decision.model_dump(),
            "current_phase": "research",
            "completed_phases": [],
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
            "token_budget_remaining": 0,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.0,
            "phase_index": 0,
        }

        dispatcher = _build_phase_dispatcher_node(factory, protocol_router, bb)
        result = await dispatcher(state)

        log_entries = result.get("execution_log", [])
        assert any("budget exhausted" in entry.lower() for entry in log_entries)


class TestThreadRefreshIntegration:
    """Test thread refresh integration within the phase dispatcher."""

    @pytest.mark.asyncio
    async def test_refresh_triggers_on_low_confidence(self):
        load_config("config/settings.yaml")
        llm_manager = MagicMock(spec=LLMProviderManager)

        low_conf_response = _mock_llm_response(
            json.dumps({
                "findings": ["low confidence finding"],
                "confidence": 0.2,
            }),
            total_tokens=50,
        )

        llm_manager.spawn_thread = MagicMock(
            side_effect=lambda provider_name, thread_id=None, **kw: LLMThread(
                thread_id=thread_id or "test",
                provider_name=provider_name,
                model_name="gpt-4o",
                instance=AsyncMock(ainvoke=AsyncMock(return_value=low_conf_response)),
            )
        )
        llm_manager.refresh_thread = MagicMock(
            side_effect=lambda tid, **kw: LLMThread(
                thread_id=tid,
                provider_name="gpt4o",
                model_name="gpt-4o",
                instance=AsyncMock(ainvoke=AsyncMock(return_value=low_conf_response)),
            )
        )

        factory = AgentFactory(llm_manager)
        protocol_router = ProtocolRouter()
        bb = BlackboardManager()
        refresh_monitor = ThreadRefreshMonitor({
            "enabled": True,
            "confidence_threshold": 0.4,
            "repetition_threshold": 0.92,
            "max_rounds_before_refresh": 5,
            "cooldown_rounds": 1,
        })

        decision = RouterDecision(
            roles=[
                RoleDefinition(
                    role_id="researcher",
                    role_name="Researcher",
                    description="Tests",
                    assigned_model="gpt4o",
                    phase_assignments=["research"],
                    group_membership=["research_team"],
                ),
            ],
            phase_plan=[
                Phaseplan(
                    phase_name="research",
                    phase_type="research",
                    protocol="explore-heavy",
                    groups=["research_team"],
                    max_rounds=2,
                    quality_threshold=0.9,
                ),
            ],
            token_budget=100_000,
        )
        factory.create_agents_from_decision(decision)

        state: dict[str, Any] = {
            "prompt": "Test refresh",
            "router_decision": decision.model_dump(),
            "current_phase": "research",
            "completed_phases": [],
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
            "token_budget_remaining": 100000,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.0,
            "phase_index": 0,
        }

        dispatcher = _build_phase_dispatcher_node(
            factory, protocol_router, bb, refresh_monitor
        )
        result = await dispatcher(state)

        refresh_logs = result.get("thread_refresh_log", [])
        assert len(refresh_logs) >= 1
        reason = refresh_logs[0].get("reason", "")
        assert "Confidence" in reason or "Repetition" in reason


class TestFinalizeNode:
    """Test the finalize node produces correct output."""

    def test_finalize_uses_synthesis(self):
        bb = BlackboardManager()
        finalize = _build_finalize_node(bb)

        state: dict[str, Any] = {
            "phase_blackboards": {
                "research": {"phase_summary": "Research findings"},
                "synthesis": {"phase_summary": "Final synthesized answer about AI"},
            },
            "completed_phases": ["research", "synthesis"],
        }

        result = finalize(state)
        assert "Final synthesized answer about AI" in result["final_output"]

    def test_finalize_falls_back_to_last_phase(self):
        bb = BlackboardManager()
        finalize = _build_finalize_node(bb)

        state: dict[str, Any] = {
            "phase_blackboards": {
                "research": {"phase_summary": "Research only output"},
            },
            "completed_phases": ["research"],
        }

        result = finalize(state)
        assert "Research only output" in result["final_output"]

    def test_finalize_no_phases(self):
        bb = BlackboardManager()
        finalize = _build_finalize_node(bb)

        state: dict[str, Any] = {
            "phase_blackboards": {},
            "completed_phases": [],
        }

        result = finalize(state)
        assert "Unable to generate" in result["final_output"]


class TestSessionResultModel:
    """Test SessionResult.to_dict serialization."""

    def test_to_dict(self):
        result = SessionResult(
            session_id="s1",
            final_output="Output text",
            state={},
            elapsed_seconds=5.5,
            total_tokens=1000,
            phases_completed=["research"],
            quality_scores={"research": 0.8},
            errors=[],
        )
        d = result.to_dict()
        assert d["session_id"] == "s1"
        assert d["is_success"] is True
        assert d["total_tokens"] == 1000


class TestQualityTrackerIntegration:
    """Test QualityTracker summary method."""

    def test_summary(self):
        tracker = QualityTracker()
        tracker.record_phase_score("research", 0.7)
        tracker.record_phase_score("research", 0.85)
        tracker.record_agent_score("agent1", 0.9)

        summary = tracker.summary()
        assert summary["overall_quality"] > 0
        assert "research" in summary["phase_scores"]
        assert summary["phase_scores"]["research"]["latest"] == 0.85
        assert "agent1" in summary["agent_averages"]


class TestGroupBlackboardAllocation:
    """Test that group blackboards are allocated during phase dispatch."""

    @pytest.mark.asyncio
    async def test_group_bb_initialized(self):
        load_config("config/settings.yaml")
        llm_manager = MagicMock(spec=LLMProviderManager)
        llm_manager.spawn_thread = MagicMock(
            side_effect=lambda provider_name, thread_id=None, **kw: _mock_thread(provider_name)
        )
        llm_manager.refresh_thread = MagicMock(
            side_effect=lambda tid, **kw: _mock_thread()
        )

        factory = AgentFactory(llm_manager)
        protocol_router = ProtocolRouter()
        bb = BlackboardManager()

        decision = _make_decision()
        factory.create_agents_from_decision(decision)

        state: dict[str, Any] = {
            "prompt": "Group test",
            "router_decision": decision.model_dump(),
            "current_phase": "research",
            "completed_phases": [],
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
            "token_budget_remaining": 50000,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.0,
            "phase_index": 0,
        }

        dispatcher = _build_phase_dispatcher_node(factory, protocol_router, bb)
        result = await dispatcher(state)

        research_bb = result.get("phase_blackboards", {}).get("research", {})
        group_bbs = research_bb.get("group_blackboards", {})
        assert "research_team" in group_bbs
