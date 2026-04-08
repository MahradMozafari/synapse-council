"""Base Phase Sub-Graph builder.

Provides the reusable pattern for constructing LangGraph sub-graphs
that implement a processing phase (Research, Analysis, Debate, etc.).
Each phase sub-graph follows the same structure:

  PhaseInit → [parallel agent execution] → Aggregate → QualityCheck → (loop or exit)
"""

from __future__ import annotations

from typing import Callable


from src.agents.base_agent import BaseAgent
from src.agents.factory import AgentFactory
from src.blackboard.manager import BlackboardManager
from src.blackboard.state_schema import GlobalBlackboardState, PhaseType
from src.protocols.router import ProtocolRouter


class PhaseNodeBuilder:
    """Builds the standard nodes for a phase sub-graph.

    Each phase has:
    1. init_node      — Initialize phase blackboard, set current_phase.
    2. agent_nodes    — One node per agent (run in parallel via fan-out).
    3. aggregate_node — Collect all agent outputs, compute quality score.
    4. quality_node   — Check if quality threshold is met; decide loop/exit.
    5. compress_node  — Compress phase results into abstraction memory.
    """

    def __init__(
        self,
        phase_name: str,
        phase_type: PhaseType,
        factory: AgentFactory,
        protocol_router: ProtocolRouter,
        quality_threshold: float = 0.7,
        max_iterations: int = 3,
    ):
        self.phase_name = phase_name
        self.phase_type = phase_type
        self.factory = factory
        self.protocol_router = protocol_router
        self.quality_threshold = quality_threshold
        self.max_iterations = max_iterations
        self._bb = BlackboardManager()

    def build_init_node(self) -> Callable:
        """Return a node function that initializes the phase."""
        phase_name = self.phase_name
        phase_type = self.phase_type
        bb = self._bb

        def init_phase(state: GlobalBlackboardState) -> dict:
            updates = {}
            updates.update({"current_phase": phase_name, "phase_index": state.get("phase_index", 0)})
            updates.update(bb.init_phase_blackboard(phase_type))
            updates.update(bb.write_execution_log(f"Starting phase: {phase_name}"))
            return updates

        return init_phase

    def build_agent_node(self, agent: BaseAgent, task_builder: Callable | None = None) -> Callable:
        """Return an async node function that executes a single agent."""
        phase_name = self.phase_name
        protocol = self.protocol_router
        bb = self._bb

        async def run_agent(state: GlobalBlackboardState) -> dict:
            memories = state.get("abstraction_memories", {})
            memory_texts = {}
            for domain, mem_data in memories.items():
                if isinstance(mem_data, dict):
                    memory_texts[domain] = mem_data.get("summary", "")

            protocol_name = protocol.get_protocol_for_phase(phase_name)
            required_fields = protocol.get_required_fields(phase_name)

            self.factory.update_agent_context_for_phase(
                agent=agent,
                phase_name=phase_name,
                protocol_name=protocol_name,
                protocol_fields=required_fields,
                group_name=agent.context.group_name,
                abstraction_memories=memory_texts,
                iteration=state.get("phase_blackboards", {}).get(phase_name, {}).get("iteration", 0),
                max_iterations=self.max_iterations,
            )

            task = self._build_task_prompt(state, task_builder)
            output = await agent.execute(state, task)

            entry = agent.to_blackboard_entry(output)
            updates = {}
            updates.update(bb.write_to_phase(state, phase_name, entry))
            updates.update(bb.add_tokens_used(output.tokens_used))
            updates.update(bb.write_execution_log(
                f"[{phase_name}] Agent {agent.context.role_name} produced output (conf={output.confidence:.2f})"
            ))
            return updates

        return run_agent

    def build_aggregate_node(self) -> Callable:
        """Return a node function that aggregates results and scores quality."""
        phase_name = self.phase_name
        bb = self._bb

        def aggregate(state: GlobalBlackboardState) -> dict:
            phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
            entries = phase_bb.get("entries", [])

            if not entries:
                return bb.update_quality_score(phase_name, 0.0)

            confidences = [e.get("confidence", 0.0) for e in entries if isinstance(e, dict)]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            contents = [e.get("content", "") for e in entries if isinstance(e, dict)]
            summary = "\n\n".join(contents[-5:])

            updates = {}
            updates.update(bb.update_phase_summary(phase_name, summary[:3000], avg_confidence))
            updates.update(bb.update_quality_score(phase_name, avg_confidence))
            updates.update(bb.update_confidence(avg_confidence))
            return updates

        return aggregate

    def build_quality_gate(self) -> Callable:
        """Return a conditional edge function: 'continue' or 'exit'."""
        phase_name = self.phase_name
        threshold = self.quality_threshold
        max_iter = self.max_iterations

        def check_quality(state: GlobalBlackboardState) -> str:
            phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
            quality = phase_bb.get("quality_score", 0.0)
            iteration = phase_bb.get("iteration", 0)

            if quality >= threshold:
                return "exit"
            if iteration >= max_iter:
                return "exit"
            return "continue"

        return check_quality

    def build_compress_node(self) -> Callable:
        """Return a node that compresses phase results into abstraction memory."""
        phase_name = self.phase_name
        bb = self._bb

        def compress(state: GlobalBlackboardState) -> dict:
            updates = {}
            updates.update(bb.compress_phase_to_abstraction(state, phase_name))
            updates.update(bb.mark_phase_complete(phase_name))
            updates.update(bb.write_execution_log(
                f"Phase {phase_name} complete. Compressed to abstraction memory."
            ))
            return updates

        return compress

    def _build_task_prompt(
        self,
        state: GlobalBlackboardState,
        custom_builder: Callable | None = None,
    ) -> str:
        """Build the task prompt for an agent in this phase."""
        if custom_builder:
            return custom_builder(state, self.phase_name)

        prompt = state.get("prompt", "")
        phase_bb = state.get("phase_blackboards", {}).get(self.phase_name, {})
        entries = phase_bb.get("entries", [])

        prior_context = ""
        if entries:
            recent = entries[-3:]
            prior_context = "\n\n--- Prior contributions in this phase ---\n"
            for entry in recent:
                if isinstance(entry, dict):
                    src = entry.get("source_agent", "unknown")
                    content = entry.get("content", "")[:500]
                    prior_context += f"\n[{src}]: {content}\n"

        return f"Original question: {prompt}\n{prior_context}\n\nProvide your analysis for the {self.phase_name} phase."
