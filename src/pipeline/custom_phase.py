"""Custom Phase Template.

Extensible template for adding new phase types without modifying
the core pipeline. To create a new phase:

1. Copy this file and rename it (e.g., creative_phase.py).
2. Implement the `custom_task_builder` function with your phase logic.
3. Register the new phase type in config/settings.yaml under
   meta_router.phase_templates.
4. The Meta-Router will include it in the phase plan when appropriate.
"""

from __future__ import annotations

from typing import Any, Callable

from src.blackboard.state_schema import GlobalBlackboardState
from src.pipeline.base_phase import PhaseNodeBuilder


def custom_task_builder(state: GlobalBlackboardState, phase_name: str) -> str:
    """Template task prompt — customize for your phase.

    This function receives the full LangGraph state and the current
    phase name. It should return a task prompt string that will be
    sent to each agent in this phase.

    Available state keys:
    - state["prompt"]: The original user prompt.
    - state["abstraction_memories"]: Compressed summaries from prior phases.
    - state["phase_blackboards"][phase_name]: This phase's blackboard.
    - state["router_decision"]: The Meta-Router's full decision object.
    """
    prompt = state.get("prompt", "")

    memories = state.get("abstraction_memories", {})
    context_parts = []
    for domain, mem_data in memories.items():
        if isinstance(mem_data, dict) and mem_data.get("summary"):
            context_parts.append(f"[{domain}]: {mem_data['summary'][:800]}")
    context = "\n\n".join(context_parts)

    phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
    entries = phase_bb.get("entries", [])

    prior_context = ""
    if entries:
        recent = entries[-3:]
        prior_context = "\n\n--- Prior contributions ---\n"
        for entry in recent:
            if isinstance(entry, dict):
                src = entry.get("source_agent", "unknown")
                content = entry.get("content", "")[:500]
                prior_context += f"\n[{src}]: {content}\n"

    return f"""CUSTOM PHASE TASK:
Original question:
"{prompt}"

--- Context from prior phases ---
{context}

{prior_context}

Provide your contribution for the {phase_name} phase.
Your output MUST be a JSON object with the protocol fields."""


def build_custom_subgraph(
    builder: PhaseNodeBuilder,
    agents: list,
    task_builder: Callable | None = None,
) -> dict[str, Any]:
    """Build the nodes and edges for a custom phase.

    Args:
        builder: The PhaseNodeBuilder configured for this phase.
        agents: Agents assigned to this phase.
        task_builder: Optional custom task builder. Defaults to
            the template `custom_task_builder` above.
    """
    tb = task_builder or custom_task_builder

    nodes = {}
    nodes[f"{builder.phase_name}_init"] = builder.build_init_node()

    for agent in agents:
        node_name = f"{builder.phase_name}_agent_{agent.agent_id}"
        nodes[node_name] = builder.build_agent_node(agent, tb)

    nodes[f"{builder.phase_name}_aggregate"] = builder.build_aggregate_node()
    nodes[f"{builder.phase_name}_compress"] = builder.build_compress_node()

    return nodes
