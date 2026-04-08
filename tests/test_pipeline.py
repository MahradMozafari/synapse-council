"""Unit tests for the processing pipeline phase builders."""

from __future__ import annotations


from src.blackboard.state_schema import PhaseType
from src.pipeline.research_phase import research_task_builder
from src.pipeline.analysis_phase import analysis_task_builder
from src.pipeline.debate_phase import debate_task_builder
from src.pipeline.synthesis_phase import synthesis_task_builder
from src.pipeline.review_phase import review_task_builder


class TestTaskBuilders:
    """Test that task builder functions produce correct prompts."""

    def _base_state(self) -> dict:
        return {
            "prompt": "What is the future of artificial intelligence?",
            "router_decision": {
                "complexity": {
                    "key_aspects": ["machine learning", "ethics", "AGI"],
                },
            },
            "phase_blackboards": {},
            "abstraction_memories": {},
        }

    def test_research_task_builder(self):
        state = self._base_state()
        task = research_task_builder(state, "research")
        assert "RESEARCH TASK" in task
        assert "future of artificial intelligence" in task
        assert "machine learning" in task

    def test_research_task_with_no_aspects(self):
        state = self._base_state()
        state["router_decision"]["complexity"]["key_aspects"] = []
        task = research_task_builder(state, "research")
        assert "Identify the key aspects yourself" in task

    def test_analysis_task_builder(self):
        state = self._base_state()
        state["abstraction_memories"]["research_abstraction"] = {
            "summary": "Key research findings about AI development",
        }
        task = analysis_task_builder(state, "analysis")
        assert "ANALYSIS TASK" in task
        assert "Key research findings" in task

    def test_debate_task_builder(self):
        state = self._base_state()
        state["abstraction_memories"]["research_abstraction"] = {
            "summary": "Research summary here",
        }
        state["abstraction_memories"]["analysis_abstraction"] = {
            "summary": "Analysis summary here",
        }
        task = debate_task_builder(state, "debate")
        assert "DEBATE TASK" in task
        assert "Research summary here" in task
        assert "Analysis summary here" in task

    def test_debate_task_with_prior_entries(self):
        state = self._base_state()
        state["phase_blackboards"]["debate"] = {
            "entries": [
                {"source_agent": "agent_1", "content": "I argue that AI will..."},
                {"source_agent": "agent_2", "content": "However, we must consider..."},
            ]
        }
        task = debate_task_builder(state, "debate")
        assert "Prior arguments" in task
        assert "agent_1" in task

    def test_synthesis_task_builder(self):
        state = self._base_state()
        state["abstraction_memories"] = {
            "research_abstraction": {"summary": "Research findings"},
            "debate_abstraction": {"summary": "Debate conclusions"},
        }
        task = synthesis_task_builder(state, "synthesis")
        assert "SYNTHESIS TASK" in task
        assert "Research findings" in task
        assert "Debate conclusions" in task

    def test_review_task_builder(self):
        state = self._base_state()
        state["abstraction_memories"]["synthesis_abstraction"] = {
            "summary": "Synthesized answer about AI",
        }
        state["phase_blackboards"]["synthesis"] = {
            "phase_summary": "Final synthesized content goes here",
        }
        task = review_task_builder(state, "review")
        assert "REVIEW TASK" in task
        assert "Final synthesized content" in task
        assert "Synthesized answer about AI" in task


class TestPhaseTypes:
    """Test that phase types cover all expected phases."""

    def test_all_phase_types_exist(self):
        expected = [
            "research", "deep_research", "analysis",
            "debate", "counter_debate", "synthesis", "review",
        ]
        for phase_name in expected:
            pt = PhaseType(phase_name)
            assert pt.value == phase_name
