"""Research Phase Sub-Graph.

Multi-perspective exploration phase. Agents explore the topic broadly,
identify key aspects, gaps, and sources. Uses the 'explore-heavy' protocol.
"""

from __future__ import annotations

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def research_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Custom task prompt for the research phase."""
    prompt = state.get("prompt", "")
    router_dec = state.get("router_decision", {})
    complexity = router_dec.get("complexity", {})
    key_aspects = complexity.get("key_aspects", [])

    task = f"""RESEARCH TASK:
Explore the following question from your unique perspective:

"{prompt}"

Key aspects to investigate: {', '.join(key_aspects) if key_aspects else 'Identify the key aspects yourself.'}

Instructions:
1. Research broadly — cover multiple angles and perspectives.
2. Identify knowledge gaps that need further investigation.
3. Cite or reference any relevant sources, theories, or frameworks.
4. Report your confidence in your findings.

Your output MUST be a JSON object with the protocol fields."""
    return task


def build_research_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
) -> dict[str, any]:
    """Build the nodes and edges for the research phase.

    Returns a dict of {node_name: node_function} to be registered
    in the parent graph.
    """
    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, research_task_builder)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
