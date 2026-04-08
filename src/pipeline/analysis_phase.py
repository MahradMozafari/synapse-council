"""Analysis Phase Sub-Graph.

Deep evaluation of research findings. Evidence-based analysis, assumption
identification, risk assessment, and fact-checking. Uses the
'analysis-focused' protocol. Receives research_abstraction memory.
"""

from __future__ import annotations

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def analysis_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Custom task prompt for the analysis phase."""
    prompt = state.get("prompt", "")

    research_abs = state.get("abstraction_memories", {}).get("research_abstraction", {})
    research_summary = research_abs.get("summary", "") if isinstance(research_abs, dict) else ""

    phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
    entries = phase_bb.get("entries", [])

    prior_analyses = ""
    if entries:
        recent = entries[-5:]
        prior_analyses = "\n\n--- Prior analyses in this phase ---\n"
        for entry in recent:
            if isinstance(entry, dict):
                src = entry.get("source_agent", "unknown")
                content = entry.get("content", "")[:600]
                prior_analyses += f"\n[{src}]: {content}\n"

    return f"""ANALYSIS TASK:
Topic under analysis:
"{prompt}"

Research context (compressed from prior phase):
{research_summary[:2000]}

{prior_analyses}

Instructions:
1. Conduct a deep analysis of the research findings.
2. Identify and evaluate the evidence supporting key claims.
3. List assumptions being made — both explicit and implicit.
4. Assess risks, uncertainties, and areas of low confidence.
5. Perform fact-checking where possible, noting what can and cannot be verified.
6. Structure your analysis points clearly with supporting evidence.

Your output MUST be a JSON object with the protocol fields."""


def build_analysis_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
) -> dict[str, any]:
    """Build the nodes and edges for the analysis phase."""
    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, analysis_task_builder)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
