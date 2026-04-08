"""Base Agent Abstraction.

All agents in the Hybrid Intelligence Council inherit from BaseAgent.
Agents are dynamic: their roles, behaviors, and system prompts are
injected at runtime based on Meta-Router decisions.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.blackboard.manager import BlackboardManager
from src.blackboard.state_schema import BlackboardEntry, GlobalBlackboardState
from src.utils.llm_provider import LLMThread


class AgentContext(BaseModel):
    """Runtime context injected into an agent before execution."""
    role_id: str
    role_name: str
    description: str
    phase_name: str
    group_name: str = ""
    protocol_name: str = "explore-heavy"
    protocol_fields: list[str] = Field(default_factory=list)
    abstraction_memories: dict[str, str] = Field(default_factory=dict)
    iteration: int = 0
    max_iterations: int = 3


class AgentOutput(BaseModel):
    """Structured output from an agent's execution."""
    agent_id: str
    role_id: str
    phase_name: str
    content: str = ""
    structured_data: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    tokens_used: int = 0
    timestamp: float = Field(default_factory=time.time)


class BaseAgent:
    """Abstract base class for all council agents.

    Lifecycle:
    1. Created by AgentFactory with an LLMThread and AgentContext.
    2. `build_system_prompt()` generates the full system prompt from context.
    3. `execute()` runs the agent against the current state.
    4. Returns an AgentOutput that the pipeline node converts to state updates.
    """

    def __init__(
        self,
        agent_id: str | None = None,
        thread: LLMThread | None = None,
        context: AgentContext | None = None,
    ):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.thread = thread
        self.context = context
        self._bb = BlackboardManager()

    def build_system_prompt(self) -> str:
        """Construct the system prompt from the agent's context.

        Injects: role description, phase instructions, protocol rules,
        and relevant abstraction memories.
        """
        ctx = self.context
        parts = [
            f"You are {ctx.role_name}.",
            f"Role: {ctx.description}",
            f"\nCurrent phase: {ctx.phase_name} (iteration {ctx.iteration}/{ctx.max_iterations})",
            f"Communication protocol: {ctx.protocol_name}",
        ]

        if ctx.protocol_fields:
            parts.append(
                f"\nYour response MUST include these fields as a JSON object: "
                f"{', '.join(ctx.protocol_fields)}"
            )

        if ctx.abstraction_memories:
            parts.append("\n--- Context from previous phases ---")
            for domain, summary in ctx.abstraction_memories.items():
                parts.append(f"[{domain}]: {summary}")

        if ctx.group_name:
            parts.append(f"\nYou are a member of group: {ctx.group_name}")

        return "\n".join(parts)

    async def execute(
        self,
        state: GlobalBlackboardState,
        task_prompt: str,
    ) -> AgentOutput:
        """Execute the agent on the given task.

        Steps:
        1. Build system prompt from context + abstraction memories.
        2. Call the LLM.
        3. Parse and return structured output.
        """
        system_prompt = self.build_system_prompt()

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=task_prompt),
        ]

        response = await self.thread.instance.ainvoke(messages)

        content = response.content
        if not isinstance(content, str):
            content = str(content)

        structured = self._try_parse_structured(content)

        confidence = structured.get("confidence", 0.5) if structured else 0.5
        tokens = getattr(response, "usage_metadata", {})
        total_tokens = 0
        if isinstance(tokens, dict):
            total_tokens = tokens.get("total_tokens", 0)

        return AgentOutput(
            agent_id=self.agent_id,
            role_id=self.context.role_id,
            phase_name=self.context.phase_name,
            content=content,
            structured_data=structured or {},
            confidence=float(confidence),
            tokens_used=total_tokens,
        )

    def _try_parse_structured(self, content: str) -> dict[str, Any] | None:
        """Attempt to extract a JSON object from the LLM response."""
        import json
        try:
            start = content.index("{")
            end = content.rindex("}") + 1
            return json.loads(content[start:end])
        except (ValueError, json.JSONDecodeError):
            return None

    def to_blackboard_entry(self, output: AgentOutput) -> BlackboardEntry:
        """Convert an AgentOutput to a BlackboardEntry for storage."""
        return BlackboardEntry(
            source_agent=self.agent_id,
            source_phase=output.phase_name,
            content=output.content,
            confidence=output.confidence,
            metadata={
                "role_id": output.role_id,
                "structured_data": output.structured_data,
                "tokens_used": output.tokens_used,
            },
        )
