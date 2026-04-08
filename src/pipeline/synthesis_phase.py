"""Synthesis Phase Sub-Graph.

Merges all findings from prior phases into a coherent, unified output.
Resolves conflicts, identifies consensus, and produces the draft final answer.
Uses the 'merge-focused' protocol.
"""

from __future__ import annotations

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def synthesis_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Custom task prompt for the synthesis phase."""
    prompt = state.get("prompt", "")

    memories = state.get("abstraction_memories", {})
    context_parts = []
    for domain, mem_data in memories.items():
        if isinstance(mem_data, dict) and mem_data.get("summary"):
            context_parts.append(f"[{domain}]: {mem_data['summary'][:1000]}")
    context = "\n\n".join(context_parts)

    return f"""SYNTHESIS TASK:
Original question:
"{prompt}"

--- Compressed context from all prior phases ---
{context}

Instructions:
1. Merge all findings into a single, coherent, comprehensive answer.
2. Resolve any conflicts between different perspectives — state how you resolved them.
3. Assess the overall consensus level (0.0–1.0).
4. Note any remaining disagreements that could not be fully resolved.
5. Cite which sources or perspectives contributed to each part of the synthesis.

Your output MUST be a JSON object with the protocol fields."""


def build_synthesis_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
) -> dict[str, any]:
    """Build the nodes and edges for the synthesis phase."""
    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, synthesis_task_builder)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
