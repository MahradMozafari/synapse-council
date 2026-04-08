"""Agent Factory — Dynamic creation of agents from Meta-Router decisions.

The factory takes a RouterDecision and produces fully configured agents,
each with its own LLMThread, context, and role-specific system prompt.
Supports multi-threading (multiple agents from the same model).
"""

from __future__ import annotations


from src.agents.base_agent import AgentContext, BaseAgent
from src.blackboard.state_schema import GlobalBlackboardState
from src.meta_router.router import RoleDefinition, RouterDecision
from src.utils.llm_provider import LLMProviderManager


class AgentFactory:
    """Creates and manages agents for a council session.

    Lifecycle:
    1. `create_agents_from_decision()` — bulk creation from RouterDecision.
    2. `get_agents_for_phase()` — retrieve agents assigned to a specific phase.
    3. `refresh_agent_thread()` — kill and re-spawn an agent's LLM thread.
    """

    def __init__(self, llm_manager: LLMProviderManager):
        self._llm_manager = llm_manager
        self._agents: dict[str, BaseAgent] = {}
        self._role_map: dict[str, RoleDefinition] = {}

    def create_agents_from_decision(
        self,
        decision: RouterDecision,
    ) -> list[BaseAgent]:
        """Create all agents based on the Meta-Router's role definitions.

        For roles with thread_count > 1, multiple agents are created
        with suffixed IDs (e.g., "researcher_t0", "researcher_t1").
        """
        agents = []
        for role in decision.roles:
            self._role_map[role.role_id] = role

            for t_idx in range(role.thread_count):
                thread_suffix = f"_t{t_idx}" if role.thread_count > 1 else ""
                agent_id = f"{role.role_id}{thread_suffix}"

                thread = self._llm_manager.spawn_thread(
                    provider_name=role.assigned_model,
                    thread_id=agent_id,
                )

                context = AgentContext(
                    role_id=role.role_id,
                    role_name=role.role_name,
                    description=role.description,
                    phase_name="",
                    protocol_name="",
                )

                agent = BaseAgent(
                    agent_id=agent_id,
                    thread=thread,
                    context=context,
                )

                self._agents[agent_id] = agent
                agents.append(agent)

        return agents

    def get_agents_for_phase(
        self,
        phase_name: str,
        state: GlobalBlackboardState | None = None,
    ) -> list[BaseAgent]:
        """Return agents assigned to a specific phase, with updated context."""
        phase_agents = []
        for agent_id, agent in self._agents.items():
            role = self._role_map.get(agent.context.role_id)
            if role and phase_name in role.phase_assignments:
                phase_agents.append(agent)
        return phase_agents

    def update_agent_context_for_phase(
        self,
        agent: BaseAgent,
        phase_name: str,
        protocol_name: str,
        protocol_fields: list[str],
        group_name: str = "",
        abstraction_memories: dict[str, str] | None = None,
        iteration: int = 0,
        max_iterations: int = 3,
    ) -> None:
        """Update an agent's context when entering a new phase."""
        agent.context.phase_name = phase_name
        agent.context.protocol_name = protocol_name
        agent.context.protocol_fields = protocol_fields
        agent.context.group_name = group_name
        agent.context.abstraction_memories = abstraction_memories or {}
        agent.context.iteration = iteration
        agent.context.max_iterations = max_iterations

    def refresh_agent_thread(
        self,
        agent_id: str,
        compressed_state: str = "",
    ) -> BaseAgent:
        """Kill and re-spawn an agent's LLM thread.

        Optionally inject compressed state from the old thread into
        the new context description.
        """
        agent = self._agents.get(agent_id)
        if agent is None:
            raise KeyError(f"Agent not found: {agent_id}")

        new_thread = self._llm_manager.refresh_thread(agent.thread.thread_id)
        agent.thread = new_thread

        if compressed_state:
            agent.context.description = (
                f"{agent.context.description}\n\n"
                f"[Refreshed thread — prior context summary]: {compressed_state}"
            )

        return agent

    def get_agent(self, agent_id: str) -> BaseAgent:
        if agent_id not in self._agents:
            raise KeyError(f"Agent not found: {agent_id}")
        return self._agents[agent_id]

    @property
    def all_agents(self) -> dict[str, BaseAgent]:
        return dict(self._agents)
