"""Unit tests for the orchestration layer."""

from __future__ import annotations


from src.utils.orchestrator import QualityTracker, SessionResult


class TestSessionResult:
    def test_success_result(self):
        result = SessionResult(
            session_id="test-001",
            final_output="AI will transform healthcare...",
            state={"prompt": "test"},
            elapsed_seconds=10.5,
            total_tokens=5000,
            phases_completed=["research", "synthesis"],
            quality_scores={"research": 0.8, "synthesis": 0.85},
            errors=[],
        )
        assert result.is_success
        assert "SUCCESS" in result.summary()
        assert "10.5" in result.summary()

    def test_failed_result_empty_output(self):
        result = SessionResult(
            session_id="test-002",
            final_output="",
            state={},
            elapsed_seconds=5.0,
            total_tokens=0,
            phases_completed=[],
            quality_scores={},
            errors=["Timeout"],
        )
        assert not result.is_success
        assert "FAILED" in result.summary()

    def test_failed_result_with_errors(self):
        result = SessionResult(
            session_id="test-003",
            final_output="partial output",
            state={},
            elapsed_seconds=3.0,
            total_tokens=100,
            phases_completed=["research"],
            quality_scores={},
            errors=["API error"],
        )
        assert not result.is_success


class TestQualityTracker:
    def test_record_and_get_phase_score(self):
        tracker = QualityTracker()
        tracker.record_phase_score("research", 0.7)
        tracker.record_phase_score("research", 0.8)
        trend = tracker.get_phase_trend("research")
        assert trend == [0.7, 0.8]

    def test_empty_phase_trend(self):
        tracker = QualityTracker()
        assert tracker.get_phase_trend("nonexistent") == []

    def test_record_and_get_agent_average(self):
        tracker = QualityTracker()
        tracker.record_agent_score("agent_1", 0.6)
        tracker.record_agent_score("agent_1", 0.8)
        avg = tracker.get_agent_average("agent_1")
        assert abs(avg - 0.7) < 0.01

    def test_empty_agent_average(self):
        tracker = QualityTracker()
        assert tracker.get_agent_average("nobody") == 0.0

    def test_overall_quality(self):
        tracker = QualityTracker()
        tracker.record_phase_score("research", 0.7)
        tracker.record_phase_score("synthesis", 0.9)
        overall = tracker.overall_quality()
        assert abs(overall - 0.8) < 0.01

    def test_passes_gate(self):
        tracker = QualityTracker()
        tracker.record_phase_score("research", 0.75)
        assert tracker.passes_gate("research")

    def test_fails_gate(self):
        tracker = QualityTracker()
        tracker.record_phase_score("review", 0.5)
        assert not tracker.passes_gate("review")

    def test_no_scores_fails_gate(self):
        tracker = QualityTracker()
        assert not tracker.passes_gate("research")
