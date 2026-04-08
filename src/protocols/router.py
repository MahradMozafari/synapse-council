"""Protocol Router — Dynamic switching and validation.

Selects the correct protocol for each phase, validates agent outputs
against protocol schemas, and transforms raw LLM output into structured
protocol messages.
"""

from __future__ import annotations

import time
import uuid

from src.agents.base_agent import AgentOutput
from src.protocols.schemas import (
    BaseMessage,
    ProtocolType,
    get_protocol_fields,
    get_protocol_schema,
)


class ProtocolRouter:
    """Routes messages through the correct protocol and validates them."""

    PHASE_PROTOCOL_MAP: dict[str, str] = {
        "research": ProtocolType.EXPLORE_HEAVY,
        "deep_research": ProtocolType.EXPLORE_HEAVY,
        "analysis": ProtocolType.ANALYSIS_FOCUSED,
        "debate": ProtocolType.CRITIQUE_HEAVY,
        "counter_debate": ProtocolType.CRITIQUE_HEAVY,
        "synthesis": ProtocolType.MERGE_FOCUSED,
        "review": ProtocolType.VALIDATION_STRICT,
    }

    def get_protocol_for_phase(self, phase_name: str) -> str:
        """Return the protocol identifier for a phase."""
        return self.PHASE_PROTOCOL_MAP.get(phase_name, ProtocolType.EXPLORE_HEAVY)

    def get_required_fields(self, phase_name: str) -> list[str]:
        """Return the required output fields for a phase's protocol."""
        protocol = self.get_protocol_for_phase(phase_name)
        return get_protocol_fields(protocol)

    def validate_output(
        self,
        agent_output: AgentOutput,
        phase_name: str,
    ) -> tuple[bool, list[str]]:
        """Validate an agent's output against the phase protocol.

        Returns (is_valid, list_of_missing_fields).
        """
        protocol = self.get_protocol_for_phase(phase_name)
        required = get_protocol_fields(protocol)

        if not agent_output.structured_data:
            return False, required

        missing = [
            field for field in required
            if field not in agent_output.structured_data
        ]
        return len(missing) == 0, missing

    def transform_to_message(
        self,
        agent_output: AgentOutput,
        phase_name: str,
        group_name: str = "",
        iteration: int = 0,
    ) -> BaseMessage:
        """Transform an AgentOutput into a typed protocol message.

        Fills base fields and attempts to populate protocol-specific
        fields from the agent's structured_data.
        """
        protocol = self.get_protocol_for_phase(phase_name)
        schema_cls = get_protocol_schema(protocol) or BaseMessage

        base_data = {
            "message_id": str(uuid.uuid4()),
            "sender_agent_id": agent_output.agent_id,
            "sender_role": agent_output.role_id,
            "phase": phase_name,
            "group": group_name,
            "iteration": iteration,
            "timestamp": time.time(),
            "confidence": agent_output.confidence,
            "raw_content": agent_output.content,
        }

        merged = {**base_data, **agent_output.structured_data}
        return schema_cls.model_validate(merged)

    def format_for_context(
        self,
        messages: list[BaseMessage],
        max_tokens: int = 3000,
    ) -> str:
        """Format a list of protocol messages as context for an agent.

        Used when building the task prompt that includes prior round outputs.
        """
        parts = []
        for msg in messages:
            header = f"[{msg.sender_role} | conf={msg.confidence:.2f} | iter={msg.iteration}]"
            body = msg.raw_content[:max_tokens // max(len(messages), 1)]
            parts.append(f"{header}\n{body}")
        return "\n\n---\n\n".join(parts)
