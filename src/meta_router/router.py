"""Meta-Router Engine.

The brain of the Hybrid Intelligence Council. Analyzes incoming prompts,
classifies complexity, selects architecture patterns, dynamically generates
roles, plans phase sequences, allocates group blackboards, and manages
thread lifecycle including Dynamic Thread Refresh scheduling.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.utils.config import HICConfig, get_config
from src.utils.llm_provider import LLMProviderManager


# ---------------------------------------------------------------------------
# Structured output models for Meta-Router decisions
# ---------------------------------------------------------------------------

class ComplexityAnalysis(BaseModel):
    """Output of prompt complexity classification."""
    complexity_level: str = "medium"
    reasoning: str = ""
    domain: str = "general"
    requires_research: bool = False
    requires_debate: bool = False
    requires_code: bool = False
    estimated_depth: int = 3
    key_aspects: list[str] = Field(default_factory=list)


class RoleDefinition(BaseModel):
    """A dynamically generated agent role."""
    role_id: str
    role_name: str
    description: str
    assigned_model: str
    capabilities_required: list[str] = Field(default_factory=list)
    phase_assignments: list[str] = Field(default_factory=list)
    group_membership: list[str] = Field(default_factory=list)
    thread_count: int = 1


class Phaseplan(BaseModel):
    """A planned phase in the execution sequence."""
    phase_name: str
    phase_type: str
    protocol: str
    groups: list[str] = Field(default_factory=list)
    max_rounds: int = 3
    quality_threshold: float = 0.7


class RouterDecision(BaseModel):
    """Complete decision output from the Meta-Router."""
    complexity: ComplexityAnalysis = Field(default_factory=ComplexityAnalysis)
    roles: list[RoleDefinition] = Field(default_factory=list)
    phase_plan: list[Phaseplan] = Field(default_factory=list)
    group_allocations: dict[str, list[str]] = Field(default_factory=dict)
    thread_config: dict[str, Any] = Field(default_factory=dict)
    estimated_total_rounds: int = 5
    token_budget: int = 100_000
    refresh_policy: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Meta-Router system prompts
# ---------------------------------------------------------------------------

COMPLEXITY_ANALYSIS_PROMPT = """You are the Meta-Router of the Hybrid Intelligence Council, an advanced multi-agent system.

Analyze the following user prompt and produce a JSON complexity analysis.

Consider:
1. How many distinct domains or disciplines does this question span?
2. Does it require deep research, multi-perspective debate, or creative synthesis?
3. What is the estimated depth of analysis needed (1=shallow, 5=extremely deep)?
4. What key aspects or sub-topics should be explored?

Output ONLY valid JSON matching this schema:
{
  "complexity_level": "simple|medium|complex|research|debate|creative",
  "reasoning": "brief explanation",
  "domain": "primary domain",
  "requires_research": true/false,
  "requires_debate": true/false,
  "requires_code": true/false,
  "estimated_depth": 1-5,
  "key_aspects": ["aspect1", "aspect2", ...]
}"""

ROLE_GENERATION_PROMPT = """Based on this complexity analysis and the original prompt, generate dynamic agent roles.

Rules:
- Generate between {min_roles} and {max_roles} roles.
- Each role must have a unique perspective or expertise.
- Assign each role to an appropriate LLM model from: {available_models}
- If the topic benefits from diverse viewpoints, use different models.
- For tasks needing multiple threads of the same model, set thread_count > 1.

Complexity analysis: {complexity}
Original prompt: {prompt}

Available models and their strengths:
{model_capabilities}

Output ONLY valid JSON: a list of role objects matching this schema:
[{{
  "role_id": "unique_id",
  "role_name": "Descriptive Name",
  "description": "What this role does and its perspective",
  "assigned_model": "model_config_key",
  "capabilities_required": ["cap1", "cap2"],
  "phase_assignments": ["research", "debate", ...],
  "group_membership": ["research_team", ...],
  "thread_count": 1
}}]"""

PHASE_PLANNING_PROMPT = """Based on the complexity analysis and generated roles, plan the execution phases.

Rules:
- Select appropriate phases from: research, deep_research, analysis, debate, counter_debate, synthesis, review
- Assign the correct communication protocol to each phase:
  - research/deep_research → "explore-heavy"
  - analysis → "analysis-focused"
  - debate/counter_debate → "critique-heavy"
  - synthesis → "merge-focused"
  - review → "validation-strict"
- Define which groups operate in each phase.
- Set quality thresholds (higher for later phases).
- Simple prompts need fewer phases; complex ones need more.

Complexity: {complexity}
Roles: {roles}

Output ONLY valid JSON: a list of phase objects:
[{{
  "phase_name": "research",
  "phase_type": "research",
  "protocol": "explore-heavy",
  "groups": ["research_team"],
  "max_rounds": 3,
  "quality_threshold": 0.7
}}]"""


# ---------------------------------------------------------------------------
# Meta-Router Implementation
# ---------------------------------------------------------------------------

class MetaRouter:
    """Analyzes prompts and produces a complete RouterDecision.

    Pipeline:
    1. Complexity analysis (classify the prompt)
    2. Role generation (create dynamic agent roles)
    3. Phase planning (sequence of phases with protocols)
    4. Group allocation (which roles in which groups)
    5. Thread configuration (thread counts, refresh policy)
    """

    def __init__(
        self,
        config: HICConfig | None = None,
        llm_manager: LLMProviderManager | None = None,
    ):
        self._config = config or get_config()
        self._llm_manager = llm_manager or LLMProviderManager(self._config)
        self._router_model = self._config.meta_router.classifier_model

    async def analyze_prompt(self, prompt: str) -> RouterDecision:
        """Full Meta-Router pipeline: prompt → RouterDecision."""

        complexity = await self._classify_complexity(prompt)
        roles = await self._generate_roles(prompt, complexity)
        phase_plan = await self._plan_phases(complexity, roles)
        group_allocs = self._compute_group_allocations(roles)
        thread_config = self._compute_thread_config(roles)
        refresh_policy = self._compute_refresh_policy(complexity, phase_plan)

        return RouterDecision(
            complexity=complexity,
            roles=roles,
            phase_plan=phase_plan,
            group_allocations=group_allocs,
            thread_config=thread_config,
            estimated_total_rounds=sum(p.max_rounds for p in phase_plan),
            token_budget=self._estimate_token_budget(complexity),
            refresh_policy=refresh_policy,
        )

    async def _classify_complexity(self, prompt: str) -> ComplexityAnalysis:
        """Step 1: Analyze prompt complexity using the router LLM."""
        thread = self._llm_manager.spawn_thread(self._router_model)
        try:
            response = await thread.instance.ainvoke([
                SystemMessage(content=COMPLEXITY_ANALYSIS_PROMPT),
                HumanMessage(content=prompt),
            ])
            data = json.loads(response.content)
            return ComplexityAnalysis.model_validate(data)
        except Exception:
            return ComplexityAnalysis(
                complexity_level="medium",
                reasoning="Fallback: could not parse complexity analysis",
                estimated_depth=3,
            )
        finally:
            self._llm_manager.kill_thread(thread.thread_id)

    async def _generate_roles(
        self, prompt: str, complexity: ComplexityAnalysis
    ) -> list[RoleDefinition]:
        """Step 2: Generate dynamic agent roles."""
        model_caps = "\n".join(
            f"- {name}: {', '.join(cfg.capabilities)} (tier: {cfg.tier})"
            for name, cfg in self._config.llm_providers.items()
        )
        filled_prompt = ROLE_GENERATION_PROMPT.format(
            min_roles=self._config.meta_router.min_dynamic_roles,
            max_roles=self._config.meta_router.max_dynamic_roles,
            available_models=list(self._config.llm_providers.keys()),
            complexity=complexity.model_dump_json(),
            prompt=prompt,
            model_capabilities=model_caps,
        )
        thread = self._llm_manager.spawn_thread(self._router_model)
        try:
            response = await thread.instance.ainvoke([
                SystemMessage(content="You generate agent role definitions as JSON."),
                HumanMessage(content=filled_prompt),
            ])
            data = json.loads(response.content)
            return [RoleDefinition.model_validate(r) for r in data]
        except Exception:
            return self._fallback_roles(complexity)
        finally:
            self._llm_manager.kill_thread(thread.thread_id)

    async def _plan_phases(
        self, complexity: ComplexityAnalysis, roles: list[RoleDefinition]
    ) -> list[Phaseplan]:
        """Step 3: Plan execution phase sequence."""
        template_key = complexity.complexity_level
        templates = self._config.meta_router.phase_templates
        if template_key in templates:
            phases = templates[template_key]
        else:
            phases = templates.get("medium", ["research", "analysis", "synthesis", "review"])

        protocol_map = {
            "research": "explore-heavy",
            "deep_research": "explore-heavy",
            "analysis": "analysis-focused",
            "debate": "critique-heavy",
            "counter_debate": "critique-heavy",
            "synthesis": "merge-focused",
            "review": "validation-strict",
        }

        quality_escalation = {
            "research": 0.65,
            "deep_research": 0.7,
            "analysis": 0.7,
            "debate": 0.65,
            "counter_debate": 0.65,
            "synthesis": 0.8,
            "review": 0.85,
        }

        plan = []
        for phase_name in phases:
            groups = self._infer_groups_for_phase(phase_name, roles)
            plan.append(Phaseplan(
                phase_name=phase_name,
                phase_type=phase_name,
                protocol=protocol_map.get(phase_name, "explore-heavy"),
                groups=groups,
                max_rounds=min(complexity.estimated_depth, 5),
                quality_threshold=quality_escalation.get(phase_name, 0.7),
            ))
        return plan

    def _infer_groups_for_phase(
        self, phase_name: str, roles: list[RoleDefinition]
    ) -> list[str]:
        """Determine which groups operate in a phase based on role assignments."""
        groups = set()
        for role in roles:
            if phase_name in role.phase_assignments:
                groups.update(role.group_membership)
        if not groups:
            group_map = {
                "research": ["research_team"],
                "deep_research": ["research_team"],
                "analysis": ["research_team"],
                "debate": ["debate_group"],
                "counter_debate": ["debate_group"],
                "synthesis": ["synthesis_team"],
                "review": ["review_panel"],
            }
            return group_map.get(phase_name, ["research_team"])
        return list(groups)

    def _compute_group_allocations(
        self, roles: list[RoleDefinition]
    ) -> dict[str, list[str]]:
        """Map group names to role IDs."""
        allocs: dict[str, list[str]] = {}
        for role in roles:
            for group in role.group_membership:
                allocs.setdefault(group, []).append(role.role_id)
        return allocs

    def _compute_thread_config(self, roles: list[RoleDefinition]) -> dict[str, Any]:
        """Build thread configuration from roles."""
        config = {}
        for role in roles:
            config[role.role_id] = {
                "model": role.assigned_model,
                "thread_count": role.thread_count,
                "threads": [],
            }
        return config

    def _compute_refresh_policy(
        self,
        complexity: ComplexityAnalysis,
        phase_plan: list[Phaseplan],
    ) -> dict[str, Any]:
        """Determine thread refresh policy based on complexity and phases."""
        rc = self._config.thread_refresh
        has_debate = any(p.phase_type in ("debate", "counter_debate") for p in phase_plan)

        return {
            "enabled": rc.enabled,
            "confidence_threshold": rc.confidence_threshold,
            "repetition_threshold": rc.repetition_similarity_threshold,
            "max_rounds_before_refresh": rc.max_rounds_before_force_refresh if has_debate else rc.max_rounds_before_force_refresh + 2,
            "cooldown_rounds": rc.refresh_cooldown_rounds,
            "compression_strategy": rc.state_compression_strategy,
            "aggressive_refresh": complexity.estimated_depth >= 4,
        }

    def _estimate_token_budget(self, complexity: ComplexityAnalysis) -> int:
        """Estimate total token budget based on complexity."""
        base = self._config.system.max_total_tokens
        multipliers = {
            "simple": 0.2,
            "medium": 0.4,
            "complex": 0.7,
            "research": 0.8,
            "debate": 0.9,
            "creative": 0.6,
        }
        mult = multipliers.get(complexity.complexity_level, 0.5)
        return int(base * mult)

    def _fallback_roles(self, complexity: ComplexityAnalysis) -> list[RoleDefinition]:
        """Generate minimal fallback roles when LLM call fails."""
        return [
            RoleDefinition(
                role_id="researcher",
                role_name="Lead Researcher",
                description="Explores the topic broadly",
                assigned_model="gpt4o",
                capabilities_required=["reasoning"],
                phase_assignments=["research", "analysis"],
                group_membership=["research_team"],
            ),
            RoleDefinition(
                role_id="critic",
                role_name="Critical Analyst",
                description="Challenges assumptions and finds weaknesses",
                assigned_model="claude_sonnet",
                capabilities_required=["critique"],
                phase_assignments=["debate", "review"],
                group_membership=["debate_group", "review_panel"],
            ),
            RoleDefinition(
                role_id="synthesizer",
                role_name="Synthesis Expert",
                description="Merges findings into coherent output",
                assigned_model="gemini_flash",
                capabilities_required=["summarization"],
                phase_assignments=["synthesis"],
                group_membership=["synthesis_team"],
            ),
        ]


# ---------------------------------------------------------------------------
# Thread Refresh Monitor
# ---------------------------------------------------------------------------

class ThreadRefreshMonitor:
    """Monitors thread health and decides when to trigger refresh.

    Called by the orchestrator after each round to check whether any
    thread should be killed and re-spawned.
    """

    def __init__(self, refresh_policy: dict[str, Any]):
        self._policy = refresh_policy
        self._round_counts: dict[str, int] = {}
        self._last_outputs: dict[str, str] = {}
        self._cooldowns: dict[str, int] = {}

    def should_refresh(
        self,
        thread_id: str,
        confidence: float,
        latest_output: str,
    ) -> tuple[bool, str]:
        """Check if a thread should be refreshed.

        Returns (should_refresh, reason).
        """
        if not self._policy.get("enabled", True):
            return False, ""

        if self._cooldowns.get(thread_id, 0) > 0:
            self._cooldowns[thread_id] -= 1
            return False, ""

        self._round_counts[thread_id] = self._round_counts.get(thread_id, 0) + 1
        rounds = self._round_counts[thread_id]

        if confidence < self._policy.get("confidence_threshold", 0.4):
            self._trigger_cooldown(thread_id)
            return True, f"Confidence dropped to {confidence:.2f} (threshold: {self._policy['confidence_threshold']})"

        max_rounds = self._policy.get("max_rounds_before_refresh", 5)
        if rounds >= max_rounds:
            self._trigger_cooldown(thread_id)
            return True, f"Reached {rounds} rounds (max: {max_rounds})"

        prev_output = self._last_outputs.get(thread_id, "")
        if prev_output and latest_output:
            similarity = self._compute_similarity(prev_output, latest_output)
            threshold = self._policy.get("repetition_threshold", 0.92)
            if similarity > threshold:
                self._trigger_cooldown(thread_id)
                return True, f"Repetition detected (similarity: {similarity:.3f})"

        self._last_outputs[thread_id] = latest_output
        return False, ""

    def reset_thread(self, thread_id: str) -> None:
        """Reset monitoring state after a refresh."""
        self._round_counts[thread_id] = 0
        self._last_outputs.pop(thread_id, None)

    def _trigger_cooldown(self, thread_id: str) -> None:
        cooldown = self._policy.get("cooldown_rounds", 2)
        self._cooldowns[thread_id] = cooldown
        self._round_counts[thread_id] = 0

    @staticmethod
    def _compute_similarity(text_a: str, text_b: str) -> float:
        """Compute cosine similarity using word overlap (lightweight)."""
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        return len(intersection) / ((len(words_a) * len(words_b)) ** 0.5)
