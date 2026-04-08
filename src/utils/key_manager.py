"""API key manager with per-role isolation, fallback handling, usage tracking, and safe masking utilities."""

from __future__ import annotations

import os
import time
from typing import Any

from pydantic import BaseModel, Field


class KeyConfig(BaseModel):
    """Configuration for a single API key. / Settings"""
    env_var: str
    provider: str
    description: str = ""
    roles: list[str] = Field(default_factory=list)
    rate_limit_rpm: int = 0       # 0 = unlimited
    monthly_budget_usd: float = 0  # 0 = unlimited
    is_primary: bool = False


# ---------------------------------------------------------------------------
# Key Layout —
# ---------------------------------------------------------------------------
DEFAULT_KEY_LAYOUT: list[KeyConfig] = [
    # ── OpenAI ──
    KeyConfig(
        env_var="OPENAI_API_KEY", provider="openai",
        description="OpenAI shared key
        roles=["meta_router", "orchestrator", "researcher", "coder"],
        is_primary=True,
    ),
    KeyConfig(
        env_var="OPENAI_API_KEY_ROUTER", provider="openai",
        description="Dedicated key for Meta-Router
        roles=["meta_router"],
        rate_limit_rpm=60,
    ),
    KeyConfig(
        env_var="OPENAI_API_KEY_WORKERS", provider="openai",
        description="Dedicated key for worker agents
        roles=["researcher", "critic", "synthesizer", "reviewer"],
        rate_limit_rpm=120,
    ),

    # ── Anthropic ──
    KeyConfig(
        env_var="ANTHROPIC_API_KEY", provider="anthropic",
        description="Anthropic shared key
        roles=["critic", "reviewer", "coder", "document"],
        is_primary=True,
    ),

    # ── Google ──
    KeyConfig(
        env_var="GOOGLE_API_KEY", provider="google",
        description="Google AI shared key
        roles=["synthesizer", "creative", "fast_worker", "vision", "rag"],
        is_primary=True,
    ),

    # ── Groq ──
    KeyConfig(
        env_var="GROQ_API_KEY", provider="groq",
        description="Groq shared key
        roles=["fast_worker", "researcher"],
        is_primary=True,
    ),

    # ── xAI ──
    KeyConfig(
        env_var="GROK_API_KEY", provider="openai_compatible",
        description="xAI Grok shared key
        roles=["researcher", "critic"],
        is_primary=True,
    ),
]


class KeyUsageRecord(BaseModel):
    """Tracks usage of a key.
    env_var: str
    total_requests: int = 0
    total_tokens: int = 0
    last_used: float = 0
    errors: int = 0
    last_error: str = ""


class KeyManager:
    """Manages API key selection per role with isolation and fallback.

    Usage:
        km = KeyManager()
        key = km.get_key_for_role("meta_router", "openai")
        km.record_usage("OPENAI_API_KEY", tokens=150)
        report = km.usage_report()

:‌.
primary)‌.
    """

    def __init__(self, layout: list[KeyConfig] | None = None):
        self._layout = layout or DEFAULT_KEY_LAYOUT
        self._usage: dict[str, KeyUsageRecord] = {}

    def get_key_for_role(self, role: str, provider: str) -> str:
        """Get the best API key for a given role and provider.

        Priority:
        1. Dedicated key for this role (if exists and configured)
        2. Primary shared key for this provider
        3. Empty string (not configured)

:>provider >
        """

        for kc in self._layout:
            if kc.provider == provider and role in kc.roles and not kc.is_primary:
                val = os.environ.get(kc.env_var, "")
                if val:
                    return val


        for kc in self._layout:
            if kc.provider == provider and kc.is_primary:
                val = os.environ.get(kc.env_var, "")
                if val:
                    return val

        return ""

    def get_env_var_for_role(self, role: str, provider: str) -> str:
        """Get the env variable name (not the value) for logging.

        """
        for kc in self._layout:
            if kc.provider == provider and role in kc.roles and not kc.is_primary:
                if os.environ.get(kc.env_var):
                    return kc.env_var
        for kc in self._layout:
            if kc.provider == provider and kc.is_primary:
                if os.environ.get(kc.env_var):
                    return kc.env_var
        return ""

    def record_usage(self, env_var: str, tokens: int = 0, error: str = "") -> None:
        """Record API usage for a key.
        if env_var not in self._usage:
            self._usage[env_var] = KeyUsageRecord(env_var=env_var)
        rec = self._usage[env_var]
        rec.total_requests += 1
        rec.total_tokens += tokens
        rec.last_used = time.time()
        if error:
            rec.errors += 1
            rec.last_error = error

    def validate_keys(self) -> dict[str, bool]:
        """Check which keys are configured (non-empty).
API)
        """
        result = {}
        seen = set()
        for kc in self._layout:
            if kc.env_var in seen:
                continue
            seen.add(kc.env_var)
            result[kc.env_var] = bool(os.environ.get(kc.env_var, ""))
        return result

    def mask_key(self, key: str) -> str:
        """Mask a key for safe logging.
        if not key or len(key) < 8:
            return "****"
        return key[:4] + "..." + key[-4:]

    def usage_report(self) -> dict[str, Any]:
        """Full usage report for all tracked keys.
        validation = self.validate_keys()
        return {
            "configured_keys": {k: v for k, v in validation.items() if v},
            "missing_keys": [k for k, v in validation.items() if not v],
            "usage": {k: v.model_dump() for k, v in self._usage.items()},
        }

    def get_all_providers_status(self) -> dict[str, bool]:
        """Return provider → available status.
        providers = {}
        for kc in self._layout:
            if kc.is_primary:
                providers[kc.provider] = bool(os.environ.get(kc.env_var, ""))
        return providers
