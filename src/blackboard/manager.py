"""Blackboard Manager — CRUD operations across all 4 tiers.

Provides a unified API for reading/writing to Global, Phase, Group,
and Abstraction Memory blackboards. Handles serialization for
LangGraph state compatibility and enforces isolation rules.
"""

from __future__ import annotations

import time

from src.blackboard.state_schema import (
    AbstractionMemory,
    BlackboardEntry,
    GlobalBlackboardState,
    GroupBlackboard,
    GroupType,
    PhaseBlackboard,
    PhaseType,
)


class BlackboardManager:
    """Stateless manager operating on the LangGraph state dict.

    All methods accept the current state and return a partial state
    update dict that LangGraph merges via reducers.
    """

    # ------------------------------------------------------------------
    # L0 — Global Blackboard
    # ------------------------------------------------------------------

    @staticmethod
    def write_execution_log(message: str) -> dict:
        """Append a log entry to the global execution log."""
        return {"execution_log": [f"[{time.strftime('%H:%M:%S')}] {message}"]}

    @staticmethod
    def write_error_log(error: str) -> dict:
        return {"error_log": [f"[{time.strftime('%H:%M:%S')}] {error}"]}

    @staticmethod
    def update_confidence(score: float) -> dict:
        return {"overall_confidence": score}

    @staticmethod
    def update_quality_score(phase: str, score: float) -> dict:
        return {"quality_scores": {phase: score}}

    @staticmethod
    def add_tokens_used(count: int) -> dict:
        return {"total_tokens_used": count}

    # ------------------------------------------------------------------
    # L1 — Phase Blackboard
    # ------------------------------------------------------------------

    @staticmethod
    def init_phase_blackboard(phase_type: PhaseType) -> dict:
        """Create a new phase blackboard and register it in global state."""
        pb = PhaseBlackboard(phase_type=phase_type)
        return {"phase_blackboards": {phase_type.value: pb.model_dump()}}

    @staticmethod
    def write_to_phase(
        state: GlobalBlackboardState,
        phase_name: str,
        entry: BlackboardEntry,
    ) -> dict:
        """Append an entry to a phase blackboard."""
        existing = state.get("phase_blackboards", {}).get(phase_name, {})
        entries = existing.get("entries", [])
        entries = entries + [entry.model_dump()]
        updated = {**existing, "entries": entries}
        return {"phase_blackboards": {phase_name: updated}}

    @staticmethod
    def update_phase_summary(phase_name: str, summary: str, quality: float) -> dict:
        return {
            "phase_blackboards": {
                phase_name: {
                    "phase_summary": summary,
                    "quality_score": quality,
                }
            }
        }

    @staticmethod
    def mark_phase_complete(phase_name: str) -> dict:
        return {
            "phase_blackboards": {phase_name: {"is_complete": True}},
            "completed_phases": [phase_name],
        }

    # ------------------------------------------------------------------
    # L2 — Group Blackboard
    # ------------------------------------------------------------------

    @staticmethod
    def init_group_blackboard(
        phase_name: str,
        group_type: GroupType,
        member_ids: list[str],
    ) -> dict:
        """Create a group blackboard nested inside a phase blackboard."""
        gb = GroupBlackboard(
            group_type=group_type,
            member_ids=member_ids,
        )
        return {
            "phase_blackboards": {
                phase_name: {
                    "group_blackboards": {group_type.value: gb.model_dump()}
                }
            }
        }

    @staticmethod
    def write_to_group(
        state: GlobalBlackboardState,
        phase_name: str,
        group_name: str,
        entry: BlackboardEntry,
        agent_id: str,
    ) -> dict:
        """Write to a group blackboard, enforcing membership isolation."""
        phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
        group_bb = phase_bb.get("group_blackboards", {}).get(group_name, {})

        members = group_bb.get("member_ids", [])
        if members and agent_id not in members:
            raise PermissionError(
                f"Agent {agent_id} is not a member of group {group_name}"
            )

        entries = group_bb.get("entries", []) + [entry.model_dump()]
        return {
            "phase_blackboards": {
                phase_name: {
                    "group_blackboards": {
                        group_name: {"entries": entries}
                    }
                }
            }
        }

    @staticmethod
    def add_group_conclusion(
        phase_name: str,
        group_name: str,
        conclusion: str,
    ) -> dict:
        return {
            "phase_blackboards": {
                phase_name: {
                    "group_blackboards": {
                        group_name: {"shared_conclusions": [conclusion]}
                    }
                }
            }
        }

    # ------------------------------------------------------------------
    # L3 — Abstraction Memory
    # ------------------------------------------------------------------

    @staticmethod
    def write_abstraction_memory(
        domain: str,
        summary: str,
        key_points: list[str],
        token_count: int = 0,
    ) -> dict:
        """Create or overwrite an abstraction memory for a domain."""
        mem = AbstractionMemory(
            domain=domain,
            summary=summary,
            key_points=key_points,
            token_count=token_count,
        )
        return {"abstraction_memories": {domain: mem.model_dump()}}

    @staticmethod
    def read_abstraction_memory(
        state: GlobalBlackboardState,
        domain: str,
    ) -> AbstractionMemory | None:
        """Read the abstraction memory for a domain."""
        data = state.get("abstraction_memories", {}).get(domain)
        if data is None:
            return None
        return AbstractionMemory.model_validate(data)

    @staticmethod
    def compress_phase_to_abstraction(
        state: GlobalBlackboardState,
        phase_name: str,
    ) -> dict:
        """Extract the phase summary and store it as an abstraction memory.

        In production, this would call an LLM to compress; here we
        use the existing phase_summary as a baseline.
        """
        phase_bb = state.get("phase_blackboards", {}).get(phase_name, {})
        summary = phase_bb.get("phase_summary", "")
        entries = phase_bb.get("entries", [])
        key_points = [
            e.get("content", "")[:200]
            for e in entries[-5:]
            if isinstance(e, dict)
        ]
        return BlackboardManager.write_abstraction_memory(
            domain=f"{phase_name}_abstraction",
            summary=summary,
            key_points=key_points,
            token_count=len(summary.split()),
        )

    # ------------------------------------------------------------------
    # Thread tracking helpers
    # ------------------------------------------------------------------

    @staticmethod
    def register_thread(thread_id: str, provider: str, role: str) -> dict:
        return {
            "active_threads": {
                thread_id: {
                    "provider": provider,
                    "role": role,
                    "spawned_at": time.time(),
                    "round_count": 0,
                    "is_alive": True,
                }
            }
        }

    @staticmethod
    def log_thread_refresh(thread_id: str, reason: str) -> dict:
        return {
            "thread_refresh_log": [
                {
                    "thread_id": thread_id,
                    "reason": reason,
                    "timestamp": time.time(),
                }
            ]
        }
