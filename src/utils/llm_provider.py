"""LLM Provider Abstraction Layer.

Unified interface for all supported LLMs: Grok-4, Claude-3.5-Sonnet,
GPT-4o, Gemini-2.0-Flash, and Llama-3.1-405B. Supports spawning
multiple threads from the same model.
"""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.utils.config import HICConfig, LLMProviderConfig, get_config


class LLMThread(BaseModel):
    """Represents a single thread (instance) of an LLM."""

    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    provider_name: str
    model_name: str
    instance: Any = None
    round_count: int = 0
    is_alive: bool = True

    model_config = {"arbitrary_types_allowed": True}


def _create_llm_instance(provider_cfg: LLMProviderConfig, **overrides: Any) -> BaseChatModel:
    """Factory: create a LangChain chat model from provider config."""
    params = {
        "temperature": overrides.get("temperature", provider_cfg.temperature),
        "max_tokens": overrides.get("max_tokens", provider_cfg.max_tokens),
    }

    if provider_cfg.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=provider_cfg.model,
            api_key=provider_cfg.api_key,
            **params,
        )

    if provider_cfg.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=provider_cfg.model,
            api_key=provider_cfg.api_key,
            **params,
        )

    if provider_cfg.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=provider_cfg.model,
            google_api_key=provider_cfg.api_key,
            **params,
        )

    if provider_cfg.provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=provider_cfg.model,
            api_key=provider_cfg.api_key,
            **params,
        )

    if provider_cfg.provider == "openai_compatible":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=provider_cfg.model,
            api_key=provider_cfg.api_key,
            base_url=provider_cfg.base_url,
            **params,
        )

    raise ValueError(f"Unsupported LLM provider: {provider_cfg.provider}")


class LLMProviderManager:
    """Manages all LLM providers and thread spawning.

    Supports creating multiple threads from the same model,
    killing threads, and re-spawning with fresh state.
    """

    def __init__(self, config: HICConfig | None = None):
        self._config = config or get_config()
        self._threads: dict[str, LLMThread] = {}

    @property
    def available_providers(self) -> list[str]:
        return list(self._config.llm_providers.keys())

    def get_provider_config(self, provider_name: str) -> LLMProviderConfig:
        if provider_name not in self._config.llm_providers:
            raise KeyError(f"Unknown provider: {provider_name}")
        return self._config.llm_providers[provider_name]

    def spawn_thread(
        self,
        provider_name: str,
        thread_id: str | None = None,
        **overrides: Any,
    ) -> LLMThread:
        """Spawn a new LLM thread (instance) for the given provider."""
        cfg = self.get_provider_config(provider_name)
        instance = _create_llm_instance(cfg, **overrides)
        thread = LLMThread(
            thread_id=thread_id or str(uuid.uuid4()),
            provider_name=provider_name,
            model_name=cfg.model,
            instance=instance,
        )
        self._threads[thread.thread_id] = thread
        return thread

    def kill_thread(self, thread_id: str) -> None:
        """Kill a thread, marking it as dead."""
        if thread_id in self._threads:
            self._threads[thread_id].is_alive = False

    def refresh_thread(
        self,
        thread_id: str,
        **overrides: Any,
    ) -> LLMThread:
        """Kill the old thread and re-spawn a fresh one with the same provider."""
        old = self._threads.get(thread_id)
        if old is None:
            raise KeyError(f"Thread not found: {thread_id}")
        provider_name = old.provider_name
        self.kill_thread(thread_id)
        return self.spawn_thread(provider_name, thread_id=thread_id, **overrides)

    def get_thread(self, thread_id: str) -> LLMThread:
        if thread_id not in self._threads:
            raise KeyError(f"Thread not found: {thread_id}")
        return self._threads[thread_id]

    def list_alive_threads(self) -> list[LLMThread]:
        return [t for t in self._threads.values() if t.is_alive]

    def select_provider_by_capability(self, capability: str) -> list[str]:
        """Return provider names that have the given capability."""
        return [
            name
            for name, cfg in self._config.llm_providers.items()
            if capability in cfg.capabilities
        ]

    def select_cheapest_provider(self, capabilities: list[str] | None = None) -> str:
        """Select the cheapest provider, optionally filtered by capabilities."""
        candidates = self._config.llm_providers.items()
        if capabilities:
            candidates = [
                (n, c) for n, c in candidates
                if all(cap in c.capabilities for cap in capabilities)
            ]
        if not candidates:
            raise ValueError("No provider matches the required capabilities")
        return min(candidates, key=lambda x: x[1].cost_per_1k_output)[0]
