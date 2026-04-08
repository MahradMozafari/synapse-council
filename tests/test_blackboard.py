"""Unit tests for the multi-layered Blackboard system."""

from __future__ import annotations

import pytest

from src.blackboard.manager import BlackboardManager
from src.blackboard.state_schema import (
    BlackboardEntry,
    GroupType,
    PhaseType,
    append_reducer,
    counter_reducer,
    merge_dict_reducer,
)


class TestReducers:
    """Test LangGraph state reducers."""

    def test_append_reducer(self):
        assert append_reducer(["a", "b"], ["c"]) == ["a", "b", "c"]
        assert append_reducer([], ["x"]) == ["x"]
        assert append_reducer(["a"], []) == ["a"]

    def test_merge_dict_reducer(self):
        existing = {"a": 1, "b": 2}
        new = {"b": 3, "c": 4}
        result = merge_dict_reducer(existing, new)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_counter_reducer(self):
        assert counter_reducer(10, 5) == 15
        assert counter_reducer(0, 100) == 100


class TestBlackboardManager:
    """Test BlackboardManager CRUD operations."""

    def _empty_state(self) -> dict:
        return {
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "completed_phases": [],
            "execution_log": [],
            "error_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
        }

    def test_init_phase_blackboard(self):
        bb = BlackboardManager()
        updates = bb.init_phase_blackboard(PhaseType.RESEARCH)
        assert "phase_blackboards" in updates
        assert "research" in updates["phase_blackboards"]

    def test_write_to_phase(self):
        bb = BlackboardManager()
        state = self._empty_state()
        state["phase_blackboards"]["research"] = {"entries": []}

        entry = BlackboardEntry(
            source_agent="agent_1",
            source_phase="research",
            content="Some finding",
            confidence=0.85,
        )
        updates = bb.write_to_phase(state, "research", entry)
        phase_data = updates["phase_blackboards"]["research"]
        assert len(phase_data["entries"]) == 1

    def test_init_group_blackboard(self):
        bb = BlackboardManager()
        updates = bb.init_group_blackboard(
            "research",
            GroupType.RESEARCH_TEAM,
            ["agent_1", "agent_2"],
        )
        group_data = updates["phase_blackboards"]["research"]["group_blackboards"]["research_team"]
        assert group_data["member_ids"] == ["agent_1", "agent_2"]

    def test_write_to_group_enforces_membership(self):
        bb = BlackboardManager()
        state = self._empty_state()
        state["phase_blackboards"]["debate"] = {
            "group_blackboards": {
                "debate_group": {
                    "entries": [],
                    "member_ids": ["agent_1"],
                }
            }
        }

        entry = BlackboardEntry(content="test")

        # Authorized agent should succeed
        updates = bb.write_to_group(state, "debate", "debate_group", entry, "agent_1")
        assert len(updates["phase_blackboards"]["debate"]["group_blackboards"]["debate_group"]["entries"]) == 1

        # Unauthorized agent should fail
        with pytest.raises(PermissionError):
            bb.write_to_group(state, "debate", "debate_group", entry, "agent_2")

    def test_write_abstraction_memory(self):
        bb = BlackboardManager()
        updates = bb.write_abstraction_memory(
            domain="research_abstraction",
            summary="Key research findings",
            key_points=["point 1", "point 2"],
            token_count=50,
        )
        mem = updates["abstraction_memories"]["research_abstraction"]
        assert mem["summary"] == "Key research findings"
        assert len(mem["key_points"]) == 2

    def test_read_abstraction_memory(self):
        bb = BlackboardManager()
        state = self._empty_state()
        state["abstraction_memories"]["test_domain"] = {
            "domain": "test_domain",
            "summary": "Test summary",
            "key_points": [],
            "token_count": 10,
            "version": 0,
            "last_updated": 0.0,
        }
        mem = bb.read_abstraction_memory(state, "test_domain")
        assert mem is not None
        assert mem.summary == "Test summary"

    def test_mark_phase_complete(self):
        bb = BlackboardManager()
        updates = bb.mark_phase_complete("research")
        assert "research" in updates["completed_phases"]
        assert updates["phase_blackboards"]["research"]["is_complete"] is True

    def test_register_thread(self):
        bb = BlackboardManager()
        updates = bb.register_thread("thread_1", "gpt4o", "researcher")
        assert "thread_1" in updates["active_threads"]
        assert updates["active_threads"]["thread_1"]["provider"] == "gpt4o"

    def test_log_thread_refresh(self):
        bb = BlackboardManager()
        updates = bb.log_thread_refresh("thread_1", "confidence drop")
        assert len(updates["thread_refresh_log"]) == 1
        assert updates["thread_refresh_log"][0]["reason"] == "confidence drop"
