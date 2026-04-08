"""Root StateGraph — Top-level LangGraph orchestration.

Wires together all pipeline sub-graphs into a single executable graph:
  MetaRouter → [Phase1] → [Phase2] → ... → [PhaseN] → Finalize

The phase sequence is DYNAMIC — determined at runtime by the Meta-Router.
Conditional edges route to the correct next phase based on the router decision.
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END, StateGraph

from src.agents.factory import AgentFactory
from src.blackboard.checkpointer import create_checkpointer
from src.blackboard.manager import BlackboardManager
from src.blackboard.state_schema import GlobalBlackboardState, GroupType, PhaseType
from src.meta_router.router import MetaRouter, ThreadRefreshMonitor
from src.pipeline.base_phase import PhaseNodeBuilder
from src.pipeline.research_phase import research_task_builder
from src.pipeline.analysis_phase import analysis_task_builder
from src.pipeline.debate_phase import debate_task_builder
from src.pipeline.synthesis_phase import synthesis_task_builder
from src.pipeline.review_phase import review_task_builder
from src.protocols.router import ProtocolRouter
from src.utils.config import HICConfig, get_config
from src.utils.llm_provider import LLMProviderManager


# ---------------------------------------------------------------------------
# Phase task builder registry
# ---------------------------------------------------------------------------

PHASE_TASK_BUILDERS: dict[str, Callable] = {
    "research": research_task_builder,
    "deep_research": research_task_builder,
    "analysis": analysis_task_builder,
    "debate": debate_task_builder,
    "counter_debate": debate_task_builder,
    "synthesis": synthesis_task_builder,
    "review": review_task_builder,
}


# ---------------------------------------------------------------------------
# State merge helper
# ---------------------------------------------------------------------------

_LIST_KEYS = {
    "completed_phases",
    "execution_log",
    "error_log",
    "thread_refresh_log",
}

_DICT_MERGE_KEYS = {
    "phase_blackboards",
    "abstraction_memories",
    "active_threads",
    "quality_scores",
}

_COUNTER_KEYS = {
    "total_tokens_used",
}


def _merge_state(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Merge a partial update into an existing state dict.

    Mimics LangGraph reducer semantics:
    - Lists are appended.
    - Dicts are shallow-merged (nested dicts also merged).
    - Counter keys are summed.
    - Everything else is overwritten.
    """
    result = dict(base)
    for key, value in patch.items():
        if key in _COUNTER_KEYS and isinstance(value, (int, float)):
            result[key] = result.get(key, 0) + value
        elif isinstance(value, list) and isinstance(result.get(key), list):
            result[key] = result[key] + value
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            existing = result[key]
            merged = {**existing}
            for k, v in value.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
            result[key] = merged
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# Group → GroupType mapping
# ---------------------------------------------------------------------------

_GROUP_NAME_TO_TYPE: dict[str, GroupType] = {
    "research_team": GroupType.RESEARCH_TEAM,
    "debate_group": GroupType.DEBATE_GROUP,
    "planning_team": GroupType.PLANNING_TEAM,
    "synthesis_team": GroupType.SYNTHESIS_TEAM,
    "review_panel": GroupType.REVIEW_PANEL,
}


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def _build_meta_router_node(
    meta_router: MetaRouter,
    factory: AgentFactory,
    bb: BlackboardManager,
) -> Any:
    """Build the Meta-Router node: analyzes prompt and creates agents."""

    async def meta_router_node(state: GlobalBlackboardState) -> dict:
        prompt = state.get("prompt", "")
        decision = await meta_router.analyze_prompt(prompt)

        factory.create_agents_from_decision(decision)

        updates = {}
        updates["router_decision"] = decision.model_dump()
        updates.update(bb.write_execution_log(
            f"Meta-Router: complexity={decision.complexity.complexity_level}, "
            f"roles={len(decision.roles)}, phases={len(decision.phase_plan)}"
        ))
        updates["token_budget_remaining"] = decision.token_budget
        return updates

    return meta_router_node


def _build_phase_dispatcher_node(
    factory: AgentFactory,
    protocol_router: ProtocolRouter,
    bb: BlackboardManager,
    refresh_monitor: ThreadRefreshMonitor | None = None,
) -> Any:
    """Build a generic phase dispatcher node.

    This node reads the current_phase from state, creates the appropriate
    PhaseNodeBuilder, runs all assigned agents, aggregates results,
    checks quality, and compresses to abstraction memory.

    Supports:
    - Token budget enforcement
    - Group blackboard allocation
    - Thread refresh monitoring
    """

    async def phase_dispatcher(state: GlobalBlackboardState) -> dict:
        current_phase = state.get("current_phase", "")
        router_decision = state.get("router_decision", {})
        phase_plan = router_decision.get("phase_plan", [])

        phase_config = None
        for pp in phase_plan:
            if pp.get("phase_name") == current_phase:
                phase_config = pp
                break

        if phase_config is None:
            return bb.write_error_log(f"No config found for phase: {current_phase}")

        budget_remaining = state.get("token_budget_remaining", float("inf"))
        if isinstance(budget_remaining, (int, float)) and budget_remaining <= 0:
            updates: dict[str, Any] = {}
            updates.update(bb.write_execution_log(
                f"Token budget exhausted — skipping phase {current_phase}."
            ))
            updates.update(bb.mark_phase_complete(current_phase))
            return updates

        phase_type = PhaseType(phase_config.get("phase_type", "research"))
        quality_threshold = phase_config.get("quality_threshold", 0.7)
        max_rounds = phase_config.get("max_rounds", 3)

        builder = PhaseNodeBuilder(
            phase_name=current_phase,
            phase_type=phase_type,
            factory=factory,
            protocol_router=protocol_router,
            quality_threshold=quality_threshold,
            max_iterations=max_rounds,
        )

        init_fn = builder.build_init_node()
        updates = init_fn(state)
        merged_state = _merge_state(state, updates)

        groups = phase_config.get("groups", [])
        agents = factory.get_agents_for_phase(current_phase)

        if groups and agents:
            agent_ids = [a.agent_id for a in agents]
            for group_name in groups:
                group_type = _GROUP_NAME_TO_TYPE.get(group_name)
                if group_type:
                    group_updates = bb.init_group_blackboard(
                        current_phase, group_type, agent_ids,
                    )
                    updates = _merge_state(updates, group_updates)
                    merged_state = _merge_state(merged_state, group_updates)

                    for agent in agents:
                        if not agent.context.group_name:
                            agent.context.group_name = group_name

        if not agents:
            updates.update(bb.write_execution_log(
                f"No agents assigned to phase {current_phase}, skipping."
            ))
            updates.update(bb.mark_phase_complete(current_phase))
            return updates

        task_builder = PHASE_TASK_BUILDERS.get(current_phase)

        for iteration in range(max_rounds):
            for agent in agents:
                agent_fn = builder.build_agent_node(agent, task_builder)
                agent_updates = await agent_fn(merged_state)
                merged_state = _merge_state(merged_state, agent_updates)
                updates = _merge_state(updates, agent_updates)

            agg_fn = builder.build_aggregate_node()
            agg_updates = agg_fn(merged_state)
            merged_state = _merge_state(merged_state, agg_updates)
            updates = _merge_state(updates, agg_updates)

            if refresh_monitor:
                for agent in agents:
                    phase_bb = merged_state.get("phase_blackboards", {}).get(current_phase, {})
                    quality = phase_bb.get("quality_score", 0.0)
                    entries = phase_bb.get("entries", [])
                    latest_content = ""
                    if entries:
                        last_entry = entries[-1]
                        if isinstance(last_entry, dict):
                            latest_content = last_entry.get("content", "")

                    should_refresh, reason = refresh_monitor.should_refresh(
                        agent.agent_id, quality, latest_content,
                    )
                    if should_refresh:
                        try:
                            factory.refresh_agent_thread(agent.agent_id)
                            refresh_log = bb.log_thread_refresh(agent.agent_id, reason)
                            merged_state = _merge_state(merged_state, refresh_log)
                            updates = _merge_state(updates, refresh_log)
                            refresh_monitor.reset_thread(agent.agent_id)
                        except Exception:
                            pass

            gate_fn = builder.build_quality_gate()
            gate_result = gate_fn(merged_state)
            if gate_result == "exit":
                break

        compress_fn = builder.build_compress_node()
        compress_updates = compress_fn(merged_state)
        updates = _merge_state(updates, compress_updates)

        return updates

    return phase_dispatcher


def _build_phase_router(bb: BlackboardManager) -> Any:
    """Build the conditional edge function that routes to the next phase."""

    def route_next_phase(state: GlobalBlackboardState) -> str:
        router_decision = state.get("router_decision", {})
        phase_plan = router_decision.get("phase_plan", [])
        completed = state.get("completed_phases", [])

        for pp in phase_plan:
            phase_name = pp.get("phase_name", "")
            if phase_name not in completed:
                return "run_phase"

        return "finalize"

    return route_next_phase


def _build_advance_phase_node(bb: BlackboardManager) -> Any:
    """Build a node that advances to the next unfinished phase."""

    def advance_phase(state: GlobalBlackboardState) -> dict:
        router_decision = state.get("router_decision", {})
        phase_plan = router_decision.get("phase_plan", [])
        completed = state.get("completed_phases", [])

        for pp in phase_plan:
            phase_name = pp.get("phase_name", "")
            if phase_name not in completed:
                return {
                    "current_phase": phase_name,
                    "phase_index": state.get("phase_index", 0) + 1,
                }

        return {}

    return advance_phase


def _build_finalize_node(bb: BlackboardManager) -> Any:
    """Build the final node that produces the output."""

    def finalize(state: GlobalBlackboardState) -> dict:
        synthesis_bb = state.get("phase_blackboards", {}).get("synthesis", {})
        final_content = synthesis_bb.get("phase_summary", "")

        if not final_content:
            for phase_name in reversed(state.get("completed_phases", [])):
                pb = state.get("phase_blackboards", {}).get(phase_name, {})
                if pb.get("phase_summary"):
                    final_content = pb["phase_summary"]
                    break

        updates = {
            "final_output": final_content or "Unable to generate a final output.",
        }
        updates.update(bb.write_execution_log("Pipeline complete. Final output generated."))
        return updates

    return finalize


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_root_graph(config: HICConfig | None = None) -> Any:
    """Build and compile the root StateGraph.

    Structure:
    meta_router → advance_phase → phase_dispatcher → route_next →
        ↑                                                    |
        └──── (more phases) ←──── advance_phase ←────────────┘
                                                             |
                                           (no more phases) → finalize → END
    """
    cfg = config or get_config()

    llm_manager = LLMProviderManager(cfg)
    meta_router = MetaRouter(cfg, llm_manager)
    factory = AgentFactory(llm_manager)
    protocol_router = ProtocolRouter()
    bb = BlackboardManager()

    refresh_policy = {
        "enabled": cfg.thread_refresh.enabled,
        "confidence_threshold": cfg.thread_refresh.confidence_threshold,
        "repetition_threshold": cfg.thread_refresh.repetition_similarity_threshold,
        "max_rounds_before_refresh": cfg.thread_refresh.max_rounds_before_force_refresh,
        "cooldown_rounds": cfg.thread_refresh.refresh_cooldown_rounds,
        "compression_strategy": cfg.thread_refresh.state_compression_strategy,
    }
    refresh_monitor = ThreadRefreshMonitor(refresh_policy)

    graph = StateGraph(GlobalBlackboardState)

    graph.add_node("meta_router", _build_meta_router_node(meta_router, factory, bb))
    graph.add_node("advance_phase", _build_advance_phase_node(bb))
    graph.add_node("run_phase", _build_phase_dispatcher_node(
        factory, protocol_router, bb, refresh_monitor,
    ))
    graph.add_node("finalize", _build_finalize_node(bb))

    graph.set_entry_point("meta_router")

    graph.add_edge("meta_router", "advance_phase")

    graph.add_conditional_edges(
        "advance_phase",
        _build_phase_router(bb),
        {
            "run_phase": "run_phase",
            "finalize": "finalize",
        },
    )

    graph.add_edge("run_phase", "advance_phase")

    graph.add_edge("finalize", END)

    checkpointer = create_checkpointer(cfg.checkpoint)
    compiled = graph.compile(checkpointer=checkpointer)
    return compiled
