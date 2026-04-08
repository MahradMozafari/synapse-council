"""Configuration management for Hybrid Intelligence Council.

Loads YAML config with environment variable interpolation and
provides typed access to all configuration sections.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _interpolate_env_vars(value: Any) -> Any:
    """Recursively replace ${VAR} placeholders with environment values."""
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            env_key = match.group(1)
            return os.environ.get(env_key, "")
        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _interpolate_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_vars(item) for item in value]
    return value


class LLMProviderConfig(BaseModel):
    provider: str
    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 8192
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    capabilities: list[str] = Field(default_factory=list)
    tier: str = "standard"


class MetaRouterConfig(BaseModel):
    classifier_model: str = "gpt4o"
    max_dynamic_roles: int = 5
    min_dynamic_roles: int = 2
    complexity_thresholds: dict[str, float] = Field(default_factory=dict)
    phase_templates: dict[str, list[str]] = Field(default_factory=dict)


class ThreadRefreshConfig(BaseModel):
    enabled: bool = True
    confidence_threshold: float = 0.4
    repetition_similarity_threshold: float = 0.92
    max_rounds_before_force_refresh: int = 5
    state_compression_strategy: str = "abstractive_summary"
    refresh_cooldown_rounds: int = 2


class BlackboardTierConfig(BaseModel):
    max_entries: int = 1000
    max_entries_per_phase: int = 500
    max_entries_per_group: int = 200
    auto_summarize_threshold: int = 300
    ttl_seconds: int = 3600
    isolation_strict: bool = False


class BlackboardConfig(BaseModel):
    global_: BlackboardTierConfig = Field(default_factory=BlackboardTierConfig, alias="global")
    phase_level: BlackboardTierConfig = Field(default_factory=BlackboardTierConfig)
    group_level: BlackboardTierConfig = Field(default_factory=BlackboardTierConfig)
    abstraction: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class CheckpointConfig(BaseModel):
    backend: str = "sqlite"
    sqlite_path: str = "./data/checkpoints.db"
    auto_checkpoint_interval: int = 5
    max_versions: int = 50


class ProtocolDef(BaseModel):
    name: str
    required_fields: list[str] = Field(default_factory=list)
    max_message_tokens: int = 4000


class QualityConfig(BaseModel):
    min_confidence_threshold: float = 0.6
    max_iterations: int = 3
    consensus_threshold: float = 0.75
    quality_gate_scores: dict[str, float] = Field(default_factory=dict)


class SystemConfig(BaseModel):
    name: str = "Hybrid Intelligence Council"
    version: str = "1.0.0"
    log_level: str = "INFO"
    max_total_tokens: int = 500_000
    max_phases: int = 10
    default_timeout_seconds: int = 300


class HICConfig(BaseModel):
    """Root configuration for the Hybrid Intelligence Council."""

    system: SystemConfig = Field(default_factory=SystemConfig)
    llm_providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)
    meta_router: MetaRouterConfig = Field(default_factory=MetaRouterConfig)
    thread_refresh: ThreadRefreshConfig = Field(default_factory=ThreadRefreshConfig)
    blackboard: BlackboardConfig = Field(default_factory=BlackboardConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    protocols: dict[str, ProtocolDef] = Field(default_factory=dict)
    quality: QualityConfig = Field(default_factory=QualityConfig)


def load_config(config_path: str | Path = "config/settings.yaml") -> HICConfig:
    """Load and validate configuration from YAML with env-var interpolation."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    interpolated = _interpolate_env_vars(raw)
    return HICConfig.model_validate(interpolated)


_config: HICConfig | None = None


def get_config(config_path: str | Path = "config/settings.yaml") -> HICConfig:
    """Singleton accessor for the global configuration."""
    global _config
    if _config is None:
        _config = load_config(config_path)
    return _config
