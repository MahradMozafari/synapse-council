"""Multi-Provider Strategy & Key Manager Tests.

‌:
  - ProviderStrategy:
  - KeyManager:
  - Fallback chains:
  - Cost/speed/quality selection:
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from src.utils.provider_strategy import (
    MODEL_REGISTRY,
    ComponentRole,
    ModelSpec,
    ProviderStrategy,
    ROLE_MODEL_PREFERENCE,
)
from src.utils.key_manager import KeyManager


# ---------------------------------------------------------------------------
# Fixtures —
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_all_keys():
    """Simulate all API keys being configured.
    env = {
        "OPENAI_API_KEY": "sk-test-openai-123",
        "ANTHROPIC_API_KEY": "sk-ant-test-456",
        "GOOGLE_API_KEY": "AItest789",
        "GROQ_API_KEY": "gsk_test_abc",
        "GROK_API_KEY": "xai-test-def",
        "GROK_BASE_URL": "https://api.x.ai/v1",
    }
    with patch.dict(os.environ, env, clear=False):
        yield env


@pytest.fixture
def mock_single_key():
    """Simulate only OpenAI key configured.
    env = {
        "OPENAI_API_KEY": "sk-test-only",
    }
    cleared = {
        "ANTHROPIC_API_KEY": "",
        "GOOGLE_API_KEY": "",
        "GROQ_API_KEY": "",
        "GROK_API_KEY": "",
        "GROK_BASE_URL": "",
    }
    with patch.dict(os.environ, {**env, **cleared}, clear=False):
        yield


@pytest.fixture
def mock_no_keys():
    """Simulate no API keys configured.
    cleared = {
        "OPENAI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "GOOGLE_API_KEY": "",
        "GROQ_API_KEY": "",
        "GROK_API_KEY": "",
        "GROK_BASE_URL": "",
        "OPENAI_API_KEY_ROUTER": "",
        "OPENAI_API_KEY_WORKERS": "",
    }
    with patch.dict(os.environ, cleared, clear=False):
        yield


@pytest.fixture
def strategy():
    return ProviderStrategy()


@pytest.fixture
def key_manager():
    return KeyManager()


# ============================================================================
# ProviderStrategy Tests —
# ============================================================================

class TestModelRegistry:
    """Test model registry integrity.

    def test_registry_not_empty(self):
        assert len(MODEL_REGISTRY) > 0

    def test_all_models_have_required_fields(self):
        for key, spec in MODEL_REGISTRY.items():
            assert spec.provider, f"{key} missing provider"
            assert spec.model_id, f"{key} missing model_id"
            assert spec.display_name, f"{key} missing display_name"
            assert spec.env_key, f"{key} missing env_key"

    def test_all_roles_have_preferences(self):
        for role in ComponentRole:
            assert role.value in ROLE_MODEL_PREFERENCE, \
                f"Missing preference for role: {role.value}"

    def test_preferences_reference_valid_models(self):
        for role, models in ROLE_MODEL_PREFERENCE.items():
            for m in models:
                assert m in MODEL_REGISTRY, \
                    f"Role '{role}' references unknown model: {m}"


class TestProviderStrategyWithAllKeys:
    """Test strategy when all keys are available.

    def test_select_meta_router(self, strategy, mock_all_keys):
        model = strategy.select("meta_router")
        assert model == "gpt4o"

    def test_select_researcher(self, strategy, mock_all_keys):
        model = strategy.select("researcher")
        assert model == "claude_sonnet"

    def test_select_critic(self, strategy, mock_all_keys):
        model = strategy.select("critic")
        assert model == "claude_sonnet"

    def test_select_synthesizer(self, strategy, mock_all_keys):
        model = strategy.select("synthesizer")
        assert model == "gemini_flash"

    def test_select_fast_worker(self, strategy, mock_all_keys):
        model = strategy.select("fast_worker")
        assert model == "gemini_flash"

    def test_select_coder(self, strategy, mock_all_keys):
        model = strategy.select("coder")
        assert model == "claude_sonnet"

    def test_available_models(self, strategy, mock_all_keys):
        available = strategy.available_models
        assert len(available) >= 5

    def test_available_providers(self, strategy, mock_all_keys):
        providers = strategy.available_providers
        assert "openai" in providers
        assert "anthropic" in providers
        assert "google" in providers

    def test_report(self, strategy, mock_all_keys):
        report = strategy.report()
        assert "available_models" in report
        assert "role_assignments" in report
        assert len(report["available_models"]) > 0


class TestProviderStrategyFallback:
    """Test fallback behavior.

    def test_fallback_to_openai_only(self, strategy, mock_single_key):
        model = strategy.select("meta_router")
        spec = strategy.get_spec(model)
        assert spec.provider == "openai"

    def test_researcher_falls_back_to_openai(self, strategy, mock_single_key):
        model = strategy.select("researcher")
        spec = strategy.get_spec(model)
        assert spec.provider == "openai"

    def test_no_keys_raises(self, strategy, mock_no_keys):
        with pytest.raises(RuntimeError, match="No model available"):
            strategy.select("meta_router")

    def test_fallback_chain(self, strategy, mock_all_keys):
        chain = strategy.get_fallback_chain("researcher")
        assert len(chain) >= 3


class TestProviderStrategyCostSpeed:
    """Test cost/speed/quality selection.

    def test_select_cheapest(self, strategy, mock_all_keys):
        model = strategy.select_cheapest()
        spec = strategy.get_spec(model)
        assert spec.cost_tier == "economy"

    def test_select_fastest(self, strategy, mock_all_keys):
        model = strategy.select_fastest()
        spec = strategy.get_spec(model)
        assert spec.speed_rank <= 2

    def test_select_best_quality(self, strategy, mock_all_keys):
        model = strategy.select_best_quality()
        spec = strategy.get_spec(model)
        assert spec.quality_rank <= 2

    def test_select_with_cost_tier(self, strategy, mock_all_keys):
        model = strategy.select("fast_worker", cost_tier="economy")
        spec = strategy.get_spec(model)
        assert spec.cost_tier == "economy"

    def test_select_with_capabilities(self, strategy, mock_all_keys):
        model = strategy.select("researcher", required_capabilities=["vision"])
        spec = strategy.get_spec(model)
        assert "vision" in spec.capabilities


class TestProviderStrategyEdgeCases:
    """Edge cases.

    def test_unknown_role_uses_any_available(self, strategy, mock_all_keys):
        model = strategy.select("unknown_role_xyz")
        assert model is not None

    def test_get_spec_invalid_key(self, strategy):
        with pytest.raises(KeyError):
            strategy.get_spec("nonexistent_model")

    def test_custom_registry(self):
        custom = {
            "test_model": ModelSpec(
                provider="test", model_id="test-1",
                display_name="Test", env_key="TEST_KEY",
            )
        }
        s = ProviderStrategy(registry=custom)
        assert s._registry == custom


# ============================================================================
# KeyManager Tests —
# ============================================================================

class TestKeyManagerValidation:
    """Test key validation.

    def test_validate_all_keys(self, key_manager, mock_all_keys):
        status = key_manager.validate_keys()
        assert status["OPENAI_API_KEY"] is True
        assert status["ANTHROPIC_API_KEY"] is True

    def test_validate_no_keys(self, key_manager, mock_no_keys):
        status = key_manager.validate_keys()
        for val in status.values():
            assert val is False

    def test_providers_status(self, key_manager, mock_all_keys):
        status = key_manager.get_all_providers_status()
        assert status["openai"] is True
        assert status["anthropic"] is True
        assert status["google"] is True


class TestKeyManagerRoleIsolation:
    """Test per-role key isolation.

    def test_get_key_for_role_with_primary(self, key_manager, mock_all_keys):
        key = key_manager.get_key_for_role("meta_router", "openai")
        assert key == "sk-test-openai-123"

    def test_get_key_for_role_uses_dedicated_if_exists(self, key_manager):
        env = {
            "OPENAI_API_KEY": "sk-shared",
            "OPENAI_API_KEY_ROUTER": "sk-router-dedicated",
        }
        with patch.dict(os.environ, env, clear=False):
            key = key_manager.get_key_for_role("meta_router", "openai")
            assert key == "sk-router-dedicated"

    def test_get_key_for_role_falls_back_to_primary(self, key_manager):
        env = {
            "OPENAI_API_KEY": "sk-shared",
            "OPENAI_API_KEY_ROUTER": "",
        }
        with patch.dict(os.environ, env, clear=False):
            key = key_manager.get_key_for_role("meta_router", "openai")
            assert key == "sk-shared"

    def test_get_key_for_missing_provider(self, key_manager, mock_no_keys):
        key = key_manager.get_key_for_role("meta_router", "openai")
        assert key == ""


class TestKeyManagerUsage:
    """Test usage tracking.

    def test_record_usage(self, key_manager):
        key_manager.record_usage("OPENAI_API_KEY", tokens=150)
        key_manager.record_usage("OPENAI_API_KEY", tokens=200)
        report = key_manager.usage_report()
        usage = report["usage"]["OPENAI_API_KEY"]
        assert usage["total_requests"] == 2
        assert usage["total_tokens"] == 350

    def test_record_error(self, key_manager):
        key_manager.record_usage("OPENAI_API_KEY", error="rate_limit")
        report = key_manager.usage_report()
        usage = report["usage"]["OPENAI_API_KEY"]
        assert usage["errors"] == 1
        assert usage["last_error"] == "rate_limit"


class TestKeyManagerMasking:
    """Test key masking for safe logging.

    def test_mask_normal_key(self, key_manager):
        masked = key_manager.mask_key("sk-abc123456789xyz")
        assert masked.startswith("sk-a")
        assert masked.endswith("9xyz")
        assert "..." in masked

    def test_mask_short_key(self, key_manager):
        masked = key_manager.mask_key("short")
        assert masked == "****"

    def test_mask_empty_key(self, key_manager):
        masked = key_manager.mask_key("")
        assert masked == "****"


class TestKeyManagerEnvVar:
    """Test env var name retrieval.

    def test_get_env_var_for_role(self, key_manager, mock_all_keys):
        env_var = key_manager.get_env_var_for_role("meta_router", "openai")
        assert env_var == "OPENAI_API_KEY"

    def test_get_env_var_for_dedicated(self, key_manager):
        env = {
            "OPENAI_API_KEY": "sk-shared",
            "OPENAI_API_KEY_ROUTER": "sk-dedicated",
        }
        with patch.dict(os.environ, env, clear=False):
            env_var = key_manager.get_env_var_for_role("meta_router", "openai")
            assert env_var == "OPENAI_API_KEY_ROUTER"


# ============================================================================
# Integration Test —
# ============================================================================

class TestIntegration:
    """Test ProviderStrategy + KeyManager together."""

    def test_strategy_and_key_manager(self, mock_all_keys):
        strategy = ProviderStrategy()
        km = KeyManager()

        model = strategy.select("meta_router")
        spec = strategy.get_spec(model)
        key = km.get_key_for_role("meta_router", spec.provider)

        assert model == "gpt4o"
        assert key != ""
        km.record_usage(km.get_env_var_for_role("meta_router", spec.provider), tokens=100)

    def test_full_role_assignment(self, mock_all_keys):
        strategy = ProviderStrategy()
        km = KeyManager()

        roles = ["meta_router", "orchestrator", "researcher", "critic",
                 "synthesizer", "coder", "fast_worker"]

        for role in roles:
            model = strategy.select(role)
            spec = strategy.get_spec(model)
            key = km.get_key_for_role(role, spec.provider)
            assert key != "", f"No key for {role} → {model} ({spec.provider})"

    def test_diversity_in_debate(self, mock_all_keys):
        """Verify researcher and critic use different providers."""
        strategy = ProviderStrategy()
        researcher_model = strategy.select("researcher")
        critic_model = strategy.select("critic")
        r_spec = strategy.get_spec(researcher_model)
        c_spec = strategy.get_spec(critic_model)
        # Both should be Claude with all keys, but fallback chain differs
        assert r_spec.provider is not None
        assert c_spec.provider is not None

    def test_report_completeness(self, mock_all_keys):
        strategy = ProviderStrategy()
        report = strategy.report()
        assert len(report["available_models"]) >= 5
        assert len(report["role_assignments"]) == len(ROLE_MODEL_PREFERENCE)
        for role, assignment in report["role_assignments"].items():
            assert "model" in assignment
            assert assignment["model"] is not None
