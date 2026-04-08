"""Model-selection strategy engine for routing roles to the best available provider/model pair with support for fallback chains."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums —‌‌
# ---------------------------------------------------------------------------
class ComponentRole(str, Enum):
    """System components that need an LLM.
    META_ROUTER = "meta_router"
    ORCHESTRATOR = "orchestrator"
    RESEARCHER = "researcher"
    CRITIC = "critic"
    SYNTHESIZER = "synthesizer"
    REVIEWER = "reviewer"
    CODER = "coder"
    CREATIVE = "creative"
    FAST_WORKER = "fast_worker"
    VISION = "vision"
    VOICE = "voice"
    DOCUMENT = "document"
    RAG = "rag"


class CostTier(str, Enum):
    """Cost tiers for model selection.
    ECONOMY = "economy"
    STANDARD = "standard"
    PREMIUM = "premium"


class Capability(str, Enum):
    """LLM capabilities.
    REASONING = "reasoning"
    STRUCTURED_OUTPUT = "structured_output"
    CODE_GENERATION = "code_generation"
    CRITIQUE = "critique"
    SUMMARIZATION = "summarization"
    WRITING = "writing"
    FAST_RESPONSE = "fast_response"
    VISION = "vision"
    VOICE = "voice"
    TOOL_CALLING = "tool_calling"
    MULTILINGUAL = "multilingual"
    GROUNDING = "grounding"


# ---------------------------------------------------------------------------
# Model Registry —‌
# ---------------------------------------------------------------------------
class ModelSpec(BaseModel):
    """Full specification of a model.
    provider: str
    model_id: str
    display_name: str
    capabilities: list[str] = Field(default_factory=list)
    cost_tier: str = "standard"
    max_tokens: int = 8192
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    env_key: str = ""
    env_base_url: str = ""
    speed_rank: int = 5          # 1=fastest, 10=slowest
    quality_rank: int = 5        # 1=best, 10=worst
    supports_streaming: bool = True
    notes: str = ""



MODEL_REGISTRY: dict[str, ModelSpec] = {

    # ── OpenAI ──
    "gpt4o": ModelSpec(
        provider="openai", model_id="gpt-4o",
        display_name="GPT-4o",
        capabilities=["reasoning", "structured_output", "code_generation", "tool_calling", "vision"],
        cost_tier="premium", max_tokens=8192,
        cost_per_1k_input=0.005, cost_per_1k_output=0.015,
        env_key="OPENAI_API_KEY",
        speed_rank=4, quality_rank=2,
    ),
    "gpt4o_mini": ModelSpec(
        provider="openai", model_id="gpt-4o-mini",
        display_name="GPT-4o Mini",
        capabilities=["reasoning", "structured_output", "fast_response", "tool_calling"],
        cost_tier="economy", max_tokens=4096,
        cost_per_1k_input=0.00015, cost_per_1k_output=0.0006,
        env_key="OPENAI_API_KEY",
        speed_rank=2, quality_rank=5,
    ),

    # ── Anthropic ──
    "claude_sonnet": ModelSpec(
        provider="anthropic", model_id="claude-3.5-sonnet-20241022",
        display_name="Claude 3.5 Sonnet",
        capabilities=["reasoning", "writing", "critique", "code_generation", "tool_calling"],
        cost_tier="premium", max_tokens=8192,
        cost_per_1k_input=0.003, cost_per_1k_output=0.015,
        env_key="ANTHROPIC_API_KEY",
        speed_rank=4, quality_rank=1,
    ),
    "claude_haiku": ModelSpec(
        provider="anthropic", model_id="claude-3-haiku-20240307",
        display_name="Claude 3 Haiku",
        capabilities=["reasoning", "fast_response", "summarization", "tool_calling"],
        cost_tier="economy", max_tokens=4096,
        cost_per_1k_input=0.00025, cost_per_1k_output=0.00125,
        env_key="ANTHROPIC_API_KEY",
        speed_rank=2, quality_rank=6,
    ),

    # ── Google ──
    "gemini_flash": ModelSpec(
        provider="google", model_id="gemini-2.0-flash",
        display_name="Gemini 2.0 Flash",
        capabilities=["fast_response", "summarization", "multilingual", "vision", "grounding"],
        cost_tier="economy", max_tokens=8192,
        cost_per_1k_input=0.0001, cost_per_1k_output=0.0004,
        env_key="GOOGLE_API_KEY",
        speed_rank=1, quality_rank=5,
        notes="‌‌brainstorm",
    ),
    "gemini_pro": ModelSpec(
        provider="google", model_id="gemini-1.5-pro",
        display_name="Gemini 1.5 Pro",
        capabilities=["reasoning", "vision", "grounding", "tool_calling", "multilingual"],
        cost_tier="standard", max_tokens=8192,
        cost_per_1k_input=0.00125, cost_per_1k_output=0.005,
        env_key="GOOGLE_API_KEY",
        speed_rank=3, quality_rank=3,
    ),

    # ── Groq (Llama) ──
    "llama_405b": ModelSpec(
        provider="groq", model_id="llama-3.1-405b-reasoning",
        display_name="Llama 3.1 405B (Groq)",
        capabilities=["reasoning", "multilingual", "code_generation"],
        cost_tier="standard", max_tokens=8192,
        cost_per_1k_input=0.002, cost_per_1k_output=0.006,
        env_key="GROQ_API_KEY",
        speed_rank=2, quality_rank=4,
        notes="+‌=",
    ),
    "llama_70b": ModelSpec(
        provider="groq", model_id="llama-3.1-70b-versatile",
        display_name="Llama 3.1 70B (Groq)",
        capabilities=["reasoning", "fast_response", "multilingual"],
        cost_tier="economy", max_tokens=4096,
        cost_per_1k_input=0.0006, cost_per_1k_output=0.0006,
        env_key="GROQ_API_KEY",
        speed_rank=1, quality_rank=6,
    ),

    # ── xAI (Grok) ──
    "grok4": ModelSpec(
        provider="openai_compatible", model_id="grok-4",
        display_name="Grok-4",
        capabilities=["reasoning", "code_generation", "critique", "tool_calling"],
        cost_tier="premium", max_tokens=8192,
        cost_per_1k_input=0.01, cost_per_1k_output=0.03,
        env_key="GROK_API_KEY", env_base_url="GROK_BASE_URL",
        speed_rank=5, quality_rank=2,
        notes="",
    ),
}


# ---------------------------------------------------------------------------
# Role → Model Mapping —
# ---------------------------------------------------------------------------
ROLE_MODEL_PREFERENCE: dict[str, list[str]] = {

    "meta_router": ["gpt4o", "claude_sonnet", "gemini_pro", "grok4"],


    "orchestrator": ["gpt4o", "grok4", "claude_sonnet", "gemini_pro"],


    "researcher": ["claude_sonnet", "gpt4o", "grok4", "llama_405b", "gemini_pro"],


    "critic": ["claude_sonnet", "grok4", "gpt4o", "llama_405b"],


    "synthesizer": ["gemini_flash", "claude_haiku", "gpt4o_mini", "llama_70b"],


    "reviewer": ["claude_sonnet", "gpt4o", "grok4"],


    "coder": ["claude_sonnet", "gpt4o", "grok4", "llama_405b"],


    "creative": ["gemini_flash", "claude_sonnet", "grok4", "llama_405b"],


    "fast_worker": ["gemini_flash", "llama_70b", "claude_haiku", "gpt4o_mini"],


    "vision": ["gemini_flash", "gpt4o", "gemini_pro"],


    "voice": ["gemini_flash", "gpt4o"],

    # Documentation
    "document": ["claude_sonnet", "gemini_pro", "gpt4o"],

    # RAG
    "rag": ["gemini_pro", "gemini_flash", "gpt4o"],
}


# ---------------------------------------------------------------------------
# Provider Availability Check —
# ---------------------------------------------------------------------------
def _is_provider_available(spec: ModelSpec) -> bool:
    """Check if the API key for this model is configured.
    key = os.environ.get(spec.env_key, "")
    if not key:
        return False
    if spec.env_base_url:
        url = os.environ.get(spec.env_base_url, "")
        if not url:
            return False
    return True


# ---------------------------------------------------------------------------
# ProviderStrategy —
# ---------------------------------------------------------------------------
class ProviderStrategy:
    """Smart model selection engine with fallback chains.

    Usage:
        strategy = ProviderStrategy()
        model_key = strategy.select("meta_router")
        model_key = strategy.select("fast_worker", "economy")
        spec = strategy.get_spec(model_key)
        chain = strategy.get_fallback_chain("researcher")

:‌
    """

    def __init__(self, registry: dict[str, ModelSpec] | None = None):
        self._registry = registry or MODEL_REGISTRY

    @property
    def available_models(self) -> list[str]:
        """Return model keys that have valid API keys configured."""
        return [k for k, v in self._registry.items() if _is_provider_available(v)]

    @property
    def available_providers(self) -> set[str]:
        """Return unique provider names that are available."""
        return {self._registry[k].provider for k in self.available_models}

    def get_spec(self, model_key: str) -> ModelSpec:
        if model_key not in self._registry:
            raise KeyError(f"Unknown model: {model_key}")
        return self._registry[model_key]

    def select(
        self,
        role: str,
        cost_tier: str | None = None,
        required_capabilities: list[str] | None = None,
    ) -> str:
        """Select the best available model for a role.

        Args:
            role: Component role (e.g. "meta_router", "researcher")
            cost_tier: Optional cost filter ("economy", "standard", "premium")
            required_capabilities: Optional capability filter

        Returns:
            Model registry key (e.g. "gpt4o", "gemini_flash")

        Raises:
            RuntimeError: If no suitable model is available


        """
        preferences = ROLE_MODEL_PREFERENCE.get(role, list(self._registry.keys()))

        for model_key in preferences:
            spec = self._registry.get(model_key)
            if spec is None:
                continue
            if not _is_provider_available(spec):
                continue
            if cost_tier and spec.cost_tier != cost_tier:
                continue
            if required_capabilities:
                if not all(cap in spec.capabilities for cap in required_capabilities):
                    continue
            return model_key

        available = self.available_models
        if available:
            return available[0]

        raise RuntimeError(
            f"No model available for role '{role}'. "
            f"Please configure at least one API key in your .env file."
        )

    def get_fallback_chain(self, role: str) -> list[str]:
        """Return ordered list of available models for a role.
fallback:
        """
        preferences = ROLE_MODEL_PREFERENCE.get(role, list(self._registry.keys()))
        return [
            k for k in preferences
            if k in self._registry and _is_provider_available(self._registry[k])
        ]

    def select_cheapest(self, capabilities: list[str] | None = None) -> str:
        """Select the cheapest available model.
‌
        """
        candidates = []
        for key in self.available_models:
            spec = self._registry[key]
            if capabilities and not all(c in spec.capabilities for c in capabilities):
                continue
            candidates.append((key, spec.cost_per_1k_output))

        if not candidates:
            raise RuntimeError("No suitable model available")
        return min(candidates, key=lambda x: x[1])[0]

    def select_fastest(self, capabilities: list[str] | None = None) -> str:
        """Select the fastest available model.
‌
        """
        candidates = []
        for key in self.available_models:
            spec = self._registry[key]
            if capabilities and not all(c in spec.capabilities for c in capabilities):
                continue
            candidates.append((key, spec.speed_rank))

        if not candidates:
            raise RuntimeError("No suitable model available")
        return min(candidates, key=lambda x: x[1])[0]

    def select_best_quality(self, capabilities: list[str] | None = None) -> str:
        """Select the highest quality available model.
‌
        """
        candidates = []
        for key in self.available_models:
            spec = self._registry[key]
            if capabilities and not all(c in spec.capabilities for c in capabilities):
                continue
            candidates.append((key, spec.quality_rank))

        if not candidates:
            raise RuntimeError("No suitable model available")
        return min(candidates, key=lambda x: x[1])[0]

    def report(self) -> dict[str, Any]:
        """Generate a full availability and cost report.
‌
        """
        available = self.available_models
        unavailable = [k for k in self._registry if k not in available]

        role_assignments = {}
        for role in ROLE_MODEL_PREFERENCE:
            try:
                model = self.select(role)
                spec = self.get_spec(model)
                role_assignments[role] = {
                    "model": model,
                    "display_name": spec.display_name,
                    "provider": spec.provider,
                    "cost_tier": spec.cost_tier,
                }
            except RuntimeError:
                role_assignments[role] = {"model": None, "error": "No model available"}

        return {
            "available_models": available,
            "unavailable_models": unavailable,
            "available_providers": list(self.available_providers),
            "role_assignments": role_assignments,
            "total_models": len(self._registry),
        }
