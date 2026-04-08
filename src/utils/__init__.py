"""Utility modules: configuration, LLM provider management, orchestration."""

from src.utils.config import HICConfig, get_config, load_config
from src.utils.llm_provider import LLMProviderManager, LLMThread

__all__ = [
    "HICConfig",
    "LLMProviderManager",
    "LLMThread",
    "get_config",
    "load_config",
]


def __getattr__(name: str):
    if name in ("CouncilOrchestrator", "QualityTracker", "SessionResult"):
        from src.utils.orchestrator import (
            CouncilOrchestrator,
            QualityTracker,
            SessionResult,
        )
        _map = {
            "CouncilOrchestrator": CouncilOrchestrator,
            "QualityTracker": QualityTracker,
            "SessionResult": SessionResult,
        }
        return _map[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
