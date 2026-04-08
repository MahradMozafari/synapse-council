"""End-to-End Orchestration Controller.

High-level API that wraps the LangGraph execution with:
- Session management
- Quality tracking with per-phase and per-agent metrics
- Thread refresh integration via ThreadRefreshMonitor
- Error handling, retry logic, and graceful degradation
- Monitoring hooks and structured logging
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

import structlog

from src.graphs.root_graph import build_root_graph
from src.utils.config import HICConfig, get_config

logger = structlog.get_logger()


class SessionResult:
    """Result of a council session."""

    def __init__(
        self,
        session_id: str,
        final_output: str,
        state: dict[str, Any],
        elapsed_seconds: float,
        total_tokens: int,
        phases_completed: list[str],
        quality_scores: dict[str, float],
        errors: list[str],
    ):
        self.session_id = session_id
        self.final_output = final_output
        self.state = state
        self.elapsed_seconds = elapsed_seconds
        self.total_tokens = total_tokens
        self.phases_completed = phases_completed
        self.quality_scores = quality_scores
        self.errors = errors

    @property
    def is_success(self) -> bool:
        return bool(self.final_output) and not self.errors

    def summary(self) -> str:
        return (
            f"Session {self.session_id}: "
            f"{'SUCCESS' if self.is_success else 'FAILED'} | "
            f"{self.elapsed_seconds:.1f}s | "
            f"{self.total_tokens} tokens | "
            f"phases={self.phases_completed} | "
            f"quality={self.quality_scores}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the session result to a dictionary."""
        return {
            "session_id": self.session_id,
            "final_output": self.final_output,
            "is_success": self.is_success,
            "elapsed_seconds": self.elapsed_seconds,
            "total_tokens": self.total_tokens,
            "phases_completed": self.phases_completed,
            "quality_scores": self.quality_scores,
            "errors": self.errors,
        }


class CouncilOrchestrator:
    """Top-level orchestration for the Hybrid Intelligence Council.

    Usage:
        orchestrator = CouncilOrchestrator()
        result = await orchestrator.run("What is the future of AI?")
        print(result.final_output)
    """

    MAX_RETRIES = 2

    def __init__(self, config: HICConfig | None = None):
        self._config = config or get_config()
        self._graph = None
        self._quality_tracker = QualityTracker(self._config)

    async def run(
        self,
        prompt: str,
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> SessionResult:
        """Execute the full council pipeline on a prompt with retry logic."""
        session_id = session_id or str(uuid.uuid4())
        timeout = timeout or self._config.system.default_timeout_seconds
        start_time = time.time()
        last_error = ""

        logger.info("council.session.start", session_id=session_id, prompt=prompt[:100])

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                result = await self._execute_once(prompt, session_id, timeout, start_time)
                self._record_quality(result)
                return result
            except asyncio.TimeoutError:
                elapsed = time.time() - start_time
                last_error = f"Session timed out after {timeout}s (attempt {attempt})"
                logger.error(
                    "council.session.timeout",
                    session_id=session_id,
                    elapsed=elapsed,
                    attempt=attempt,
                )
            except Exception as e:
                last_error = f"{e} (attempt {attempt})"
                logger.error(
                    "council.session.error",
                    session_id=session_id,
                    error=str(e),
                    attempt=attempt,
                )

        elapsed = time.time() - start_time
        return SessionResult(
            session_id=session_id,
            final_output="",
            state={},
            elapsed_seconds=elapsed,
            total_tokens=0,
            phases_completed=[],
            quality_scores={},
            errors=[last_error],
        )

    async def _execute_once(
        self,
        prompt: str,
        session_id: str,
        timeout: float,
        start_time: float,
    ) -> SessionResult:
        """Single execution attempt."""
        graph = self._get_or_build_graph()

        initial_state: dict[str, Any] = {
            "prompt": prompt,
            "completed_phases": [],
            "phase_blackboards": {},
            "abstraction_memories": {},
            "active_threads": {},
            "thread_refresh_log": [],
            "quality_scores": {},
            "total_tokens_used": 0,
            "execution_log": [],
            "error_log": [],
            "overall_confidence": 0.0,
            "phase_index": 0,
        }

        config = {"configurable": {"thread_id": session_id}}

        result_state = await asyncio.wait_for(
            graph.ainvoke(initial_state, config=config),
            timeout=timeout,
        )

        elapsed = time.time() - start_time

        session_result = SessionResult(
            session_id=session_id,
            final_output=result_state.get("final_output", ""),
            state=result_state,
            elapsed_seconds=elapsed,
            total_tokens=result_state.get("total_tokens_used", 0),
            phases_completed=result_state.get("completed_phases", []),
            quality_scores=result_state.get("quality_scores", {}),
            errors=result_state.get("error_log", []),
        )

        logger.info("council.session.complete", summary=session_result.summary())
        return session_result

    def _get_or_build_graph(self) -> Any:
        if self._graph is None:
            self._graph = build_root_graph(self._config)
        return self._graph

    def _record_quality(self, result: SessionResult) -> None:
        """Feed quality scores back to the tracker for monitoring."""
        for phase, score in result.quality_scores.items():
            self._quality_tracker.record_phase_score(phase, score)

    @property
    def quality_tracker(self) -> "QualityTracker":
        return self._quality_tracker


class QualityTracker:
    """Tracks quality metrics across phases and agents."""

    def __init__(self, config: HICConfig | None = None):
        self._config = config or get_config()
        self._phase_scores: dict[str, list[float]] = {}
        self._agent_scores: dict[str, list[float]] = {}

    def record_phase_score(self, phase: str, score: float) -> None:
        self._phase_scores.setdefault(phase, []).append(score)

    def record_agent_score(self, agent_id: str, score: float) -> None:
        self._agent_scores.setdefault(agent_id, []).append(score)

    def get_phase_trend(self, phase: str) -> list[float]:
        return self._phase_scores.get(phase, [])

    def get_agent_average(self, agent_id: str) -> float:
        scores = self._agent_scores.get(agent_id, [])
        return sum(scores) / len(scores) if scores else 0.0

    def overall_quality(self) -> float:
        all_scores: list[float] = []
        for scores in self._phase_scores.values():
            all_scores.extend(scores)
        return sum(all_scores) / len(all_scores) if all_scores else 0.0

    def passes_gate(self, phase: str) -> bool:
        thresholds = self._config.quality.quality_gate_scores
        threshold = thresholds.get(phase, self._config.quality.min_confidence_threshold)
        scores = self._phase_scores.get(phase, [])
        if not scores:
            return False
        return scores[-1] >= threshold

    def summary(self) -> dict[str, Any]:
        """Return a summary dict of all quality metrics."""
        return {
            "overall_quality": self.overall_quality(),
            "phase_scores": {
                phase: {
                    "latest": scores[-1] if scores else 0.0,
                    "trend": scores,
                    "passes_gate": self.passes_gate(phase),
                }
                for phase, scores in self._phase_scores.items()
            },
            "agent_averages": {
                agent_id: self.get_agent_average(agent_id)
                for agent_id in self._agent_scores
            },
        }
