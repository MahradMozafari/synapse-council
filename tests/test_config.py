"""Unit tests for configuration management."""

from __future__ import annotations

import os
import pytest

from src.utils.config import (
    HICConfig,
    LLMProviderConfig,
    MetaRouterConfig,
    QualityConfig,
    SystemConfig,
    load_config,
    _interpolate_env_vars,
)


class TestEnvVarInterpolation:
    def test_simple_string(self):
        os.environ["TEST_VAR_ABC"] = "hello"
        result = _interpolate_env_vars("${TEST_VAR_ABC}")
        assert result == "hello"
        del os.environ["TEST_VAR_ABC"]

    def test_missing_var_returns_empty(self):
        result = _interpolate_env_vars("${NONEXISTENT_VAR_XYZ}")
        assert result == ""

    def test_nested_dict(self):
        os.environ["TEST_KEY"] = "value123"
        data = {"outer": {"inner": "${TEST_KEY}"}}
        result = _interpolate_env_vars(data)
        assert result["outer"]["inner"] == "value123"
        del os.environ["TEST_KEY"]

    def test_list_interpolation(self):
        os.environ["TEST_ITEM"] = "item_val"
        data = ["${TEST_ITEM}", "plain"]
        result = _interpolate_env_vars(data)
        assert result == ["item_val", "plain"]
        del os.environ["TEST_ITEM"]

    def test_non_string_passthrough(self):
        assert _interpolate_env_vars(42) == 42
        assert _interpolate_env_vars(True) is True
        assert _interpolate_env_vars(None) is None


class TestConfigModels:
    def test_system_config_defaults(self):
        cfg = SystemConfig()
        assert cfg.name == "Hybrid Intelligence Council"
        assert cfg.version == "1.0.0"
        assert cfg.log_level == "INFO"
        assert cfg.max_total_tokens == 500_000

    def test_llm_provider_config(self):
        cfg = LLMProviderConfig(
            provider="openai",
            model="gpt-4o",
            api_key="test-key",
        )
        assert cfg.provider == "openai"
        assert cfg.temperature == 0.7
        assert cfg.tier == "standard"

    def test_meta_router_config_defaults(self):
        cfg = MetaRouterConfig()
        assert cfg.classifier_model == "gpt4o"
        assert cfg.min_dynamic_roles == 2
        assert cfg.max_dynamic_roles == 5

    def test_quality_config(self):
        cfg = QualityConfig()
        assert cfg.min_confidence_threshold == 0.6
        assert cfg.max_iterations == 3
        assert cfg.consensus_threshold == 0.75


class TestLoadConfig:
    def test_load_settings_yaml(self):
        cfg = load_config("config/settings.yaml")
        assert isinstance(cfg, HICConfig)
        assert cfg.system.name == "Hybrid Intelligence Council"
        assert "gpt4o" in cfg.llm_providers
        assert "claude_sonnet" in cfg.llm_providers
        assert cfg.meta_router.classifier_model == "gpt4o"

    def test_llm_providers_loaded(self):
        cfg = load_config("config/settings.yaml")
        assert len(cfg.llm_providers) == 5
        gpt4o = cfg.llm_providers["gpt4o"]
        assert gpt4o.model == "gpt-4o"
        assert "reasoning" in gpt4o.capabilities

    def test_protocol_definitions_loaded(self):
        cfg = load_config("config/settings.yaml")
        assert "research" in cfg.protocols
        assert cfg.protocols["research"].name == "explore-heavy"
        assert "findings" in cfg.protocols["research"].required_fields

    def test_quality_gates_loaded(self):
        cfg = load_config("config/settings.yaml")
        gates = cfg.quality.quality_gate_scores
        assert gates["research"] == 0.7
        assert gates["review"] == 0.85

    def test_missing_config_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent/path.yaml")
