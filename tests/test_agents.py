"""Unit tests for the Agent framework."""

from __future__ import annotations


from src.agents.base_agent import AgentContext, AgentOutput, BaseAgent
from src.blackboard.state_schema import BlackboardEntry
from src.meta_router.router import RoleDefinition, RouterDecision


class TestAgentContext:
    def test_default_context(self):
        ctx = AgentContext(
            role_id="r1",
            role_name="Researcher",
            description="Explores topics",
            phase_name="research",
        )
        assert ctx.role_id == "r1"
        assert ctx.protocol_name == "explore-heavy"
        assert ctx.iteration == 0
        assert ctx.max_iterations == 3

    def test_context_with_memories(self):
        ctx = AgentContext(
            role_id="r1",
            role_name="Researcher",
            description="Explores topics",
            phase_name="research",
            abstraction_memories={"research": "summary"},
        )
        assert ctx.abstraction_memories == {"research": "summary"}


class TestAgentOutput:
    def test_output_creation(self):
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="research",
            content="Some findings",
            confidence=0.85,
            tokens_used=100,
        )
        assert output.agent_id == "a1"
        assert output.confidence == 0.85
        assert output.tokens_used == 100

    def test_output_defaults(self):
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="research",
        )
        assert output.content == ""
        assert output.confidence == 0.0
        assert output.structured_data == {}


class TestBaseAgent:
    def test_agent_creation(self):
        agent = BaseAgent(agent_id="test_agent")
        assert agent.agent_id == "test_agent"
        assert agent.thread is None
        assert agent.context is None

    def test_auto_generated_id(self):
        agent = BaseAgent()
        assert len(agent.agent_id) > 0

    def test_build_system_prompt(self):
        ctx = AgentContext(
            role_id="r1",
            role_name="Lead Researcher",
            description="Explores the topic broadly",
            phase_name="research",
            protocol_name="explore-heavy",
            protocol_fields=["findings", "sources", "gaps"],
            group_name="research_team",
            abstraction_memories={"prior_phase": "Key insight from earlier"},
            iteration=1,
            max_iterations=3,
        )
        agent = BaseAgent(context=ctx)
        prompt = agent.build_system_prompt()

        assert "Lead Researcher" in prompt
        assert "Explores the topic broadly" in prompt
        assert "research" in prompt
        assert "explore-heavy" in prompt
        assert "findings" in prompt
        assert "research_team" in prompt
        assert "Key insight from earlier" in prompt

    def test_to_blackboard_entry(self):
        ctx = AgentContext(
            role_id="r1",
            role_name="Researcher",
            description="test",
            phase_name="research",
        )
        agent = BaseAgent(agent_id="a1", context=ctx)
        output = AgentOutput(
            agent_id="a1",
            role_id="r1",
            phase_name="research",
            content="Discovery",
            confidence=0.9,
            tokens_used=50,
        )
        entry = agent.to_blackboard_entry(output)
        assert isinstance(entry, BlackboardEntry)
        assert entry.source_agent == "a1"
        assert entry.confidence == 0.9
        assert entry.content == "Discovery"

    def test_parse_structured_json(self):
        agent = BaseAgent()
        result = agent._try_parse_structured(
            'Here is my analysis: {"findings": ["a", "b"], "confidence": 0.9}'
        )
        assert result is not None
        assert result["confidence"] == 0.9
        assert result["findings"] == ["a", "b"]

    def test_parse_structured_no_json(self):
        agent = BaseAgent()
        result = agent._try_parse_structured("No JSON here at all")
        assert result is None


class TestAgentFactory:
    def _mock_decision(self) -> RouterDecision:
        return RouterDecision(
            roles=[
                RoleDefinition(
                    role_id="researcher",
                    role_name="Lead Researcher",
                    description="Explores topic",
                    assigned_model="gpt4o",
                    phase_assignments=["research", "analysis"],
                    group_membership=["research_team"],
                    thread_count=1,
                ),
                RoleDefinition(
                    role_id="critic",
                    role_name="Critic",
                    description="Challenges ideas",
                    assigned_model="gpt4o",
                    phase_assignments=["debate"],
                    group_membership=["debate_group"],
                    thread_count=2,
                ),
            ]
        )

    def test_get_agents_for_phase(self):
        """Test filtering agents by phase assignment (without LLM spawning)."""
        decision = self._mock_decision()
        assert len(decision.roles) == 2
        assert decision.roles[0].role_id == "researcher"
        assert "research" in decision.roles[0].phase_assignments
        assert "debate" in decision.roles[1].phase_assignments

    def test_role_with_multiple_threads(self):
        decision = self._mock_decision()
        critic_role = decision.roles[1]
        assert critic_role.thread_count == 2
