"""Review Phase Sub-Graph.

Quality gate phase that validates the synthesized output. Checks for
factual errors, completeness, and overall quality. Must pass quality
threshold to finalize. Uses the 'validation-strict' protocol.
"""

from __future__ import annotations

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def review_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Custom task prompt for the review phase."""
    prompt = state.get("prompt", "")

    synthesis_abs = state.get("abstraction_memories", {}).get("synthesis_abstraction", {})
    synthesis_summary = synthesis_abs.get("summary", "") if isinstance(synthesis_abs, dict) else ""

    synthesis_bb = state.get("phase_blackboards", {}).get("synthesis", {})
    synthesis_content = synthesis_bb.get("phase_summary", "")

    return f"""REVIEW TASK:
Original question:
"{prompt}"

Synthesized answer to review:
{synthesis_content[:3000]}

Synthesis abstraction:
{synthesis_summary[:1000]}

Instructions:
1. Score the overall quality of the synthesized answer (0.0–1.0).
2. Identify any factual errors or inaccuracies.
3. Check completeness — are all aspects of the question addressed?
4. List specific issues with severity levels.
5. Provide actionable suggestions for improvement.
6. Determine PASS or FAIL for the quality gate.

Your output MUST be a JSON object with the protocol fields."""


def build_review_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
) -> dict[str, any]:
    """Build the nodes and edges for the review phase."""
    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, review_task_builder)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
