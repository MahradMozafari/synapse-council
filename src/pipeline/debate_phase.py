"""Debate Phase Sub-Graph.

Structured argumentation phase where agents take positions, critique
each other, provide rebuttals, and make concessions. Uses the
'critique-heavy' protocol. Supports multiple rounds with quality gates.
"""

from __future__ import annotations

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def debate_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Custom task prompt for the debate phase."""
    prompt = state.get("prompt", "")

    research_abs = state.get("abstraction_memories", {}).get("research_abstraction", {})
    research_summary = research_abs.get("summary", "") if isinstance(research_abs, dict) else ""
    analysis_abs = state.get("abstraction_memories", {}).get("analysis_abstraction", {})
    analysis_summary = analysis_abs.get("summary", "") if isinstance(analysis_abs, dict) else ""

    phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
    entries = phase_bb.get("entries", [])

    prior_arguments = ""
    if entries:
        recent = entries[-5:]
        prior_arguments = "\n\n--- Prior arguments in this debate ---\n"
        for entry in recent:
            if isinstance(entry, dict):
                src = entry.get("source_agent", "unknown")
                content = entry.get("content", "")[:600]
                prior_arguments += f"\n[{src}]: {content}\n"

    return f"""DEBATE TASK:
Topic under debate:
"{prompt}"

Research context:
{research_summary[:1500]}

Analysis context:
{analysis_summary[:1500]}

{prior_arguments}

Instructions:
1. Take a clear position on the topic.
2. Support your position with evidence from the research and analysis.
3. Address counterarguments from other participants.
4. Provide rebuttals to critiques of your position.
5. Make honest concessions where warranted.
6. Score the strength of your own argument (0.0–1.0).

Your output MUST be a JSON object with the protocol fields."""


def build_debate_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
) -> dict[str, any]:
    """Build the nodes and edges for the debate phase."""
    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, debate_task_builder)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
