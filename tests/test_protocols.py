"""Unit tests for communication protocol schemas and routing."""

from __future__ import annotations


from src.agents.base_agent import AgentOutput
from src.protocols.router import ProtocolRouter
from src.protocols.schemas import (
    DebateMessage,
    ProtocolType,
    ResearchMessage,
    ReviewMessage,
    SynthesisMessage,
    get_protocol_fields,
    get_protocol_schema,
)


class TestProtocolSchemas:
    """Test protocol field extraction and schema registry."""

    def test_research_protocol_fields(self):
        fields = get_protocol_fields(ProtocolType.EXPLORE_HEAVY)
        assert "findings" in fields
        assert "sources" in fields
        assert "gaps" in fields
        assert "message_id" not in fields  # base field excluded

    def test_debate_protocol_fields(self):
        fields = get_protocol_fields(ProtocolType.CRITIQUE_HEAVY)
        assert "position" in fields
        assert "counterarguments" in fields
        assert "rebuttals" in fields

    def test_synthesis_protocol_fields(self):
        fields = get_protocol_fields(ProtocolType.MERGE_FOCUSED)
        assert "merged_content" in fields
        assert "consensus_level" in fields

    def test_review_protocol_fields(self):
        fields = get_protocol_fields(ProtocolType.VALIDATION_STRICT)
        assert "quality_score" in fields
        assert "passed" in fields

    def test_get_protocol_schema(self):
        assert get_protocol_schema(ProtocolType.EXPLORE_HEAVY) is ResearchMessage
        assert get_protocol_schema(ProtocolType.CRITIQUE_HEAVY) is DebateMessage
        assert get_protocol_schema(ProtocolType.MERGE_FOCUSED) is SynthesisMessage
        assert get_protocol_schema(ProtocolType.VALIDATION_STRICT) is ReviewMessage

    def test_unknown_protocol_returns_empty(self):
        assert get_protocol_fields("unknown") == []
        assert get_protocol_schema("unknown") is None


class TestProtocolRouter:
    """Test the protocol router's phase mapping and validation."""

    def setup_method(self):
        self.router = ProtocolRouter()

    def test_phase_protocol_mapping(self):
        assert self.router.get_protocol_for_phase("research") == ProtocolType.EXPLORE_HEAVY
        assert self.router.get_protocol_for_phase("debate") == ProtocolType.CRITIQUE_HEAVY
        assert self.router.get_protocol_for_phase("synthesis") == ProtocolType.MERGE_FOCUSED
        assert self.router.get_protocol_for_phase("review") == ProtocolType.VALIDATION_STRICT

    def test_validate_output_valid(self):
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="research",
            content="test",
            structured_data={
                "findings": ["f1"],
                "sources": ["s1"],
                "gaps": ["g1"],
                "key_insights": ["k1"],
                "coverage_areas": ["c1"],
            },
            confidence=0.8,
        )
        is_valid, missing = self.router.validate_output(output, "research")
        assert is_valid
        assert missing == []

    def test_validate_output_missing_fields(self):
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="debate",
            content="test",
            structured_data={"position": "pro"},
            confidence=0.7,
        )
        is_valid, missing = self.router.validate_output(output, "debate")
        assert not is_valid
        assert "counterarguments" in missing

    def test_transform_to_message(self):
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="research",
            content="raw text",
            structured_data={"findings": ["discovery"]},
            confidence=0.9,
        )
        msg = self.router.transform_to_message(output, "research", "research_team", 1)
        assert isinstance(msg, ResearchMessage)
        assert msg.sender_agent_id == "a1"
        assert msg.confidence == 0.9
        assert msg.findings == ["discovery"]
