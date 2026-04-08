"""Unit tests for Meta-Router components."""

from __future__ import annotations


from src.meta_router.router import (
    Phaseplan,
    RoleDefinition,
    RouterDecision,
    ThreadRefreshMonitor,
)


class TestThreadRefreshMonitor:
    """Test the thread refresh decision logic."""

    def _default_policy(self) -> dict:
        return {
            "enabled": True,
            "confidence_threshold": 0.4,
            "repetition_threshold": 0.92,
            "max_rounds_before_refresh": 3,
            "cooldown_rounds": 2,
        }

    def test_no_refresh_when_disabled(self):
        monitor = ThreadRefreshMonitor({"enabled": False})
        should, reason = monitor.should_refresh("t1", 0.1, "text")
        assert not should

    def test_refresh_on_low_confidence(self):
        monitor = ThreadRefreshMonitor(self._default_policy())
        should, reason = monitor.should_refresh("t1", 0.3, "some output")
        assert should
        assert "Confidence" in reason

    def test_no_refresh_on_high_confidence(self):
        monitor = ThreadRefreshMonitor(self._default_policy())
        should, reason = monitor.should_refresh("t1", 0.8, "some output")
        assert not should

    def test_refresh_on_round_limit(self):
        monitor = ThreadRefreshMonitor(self._default_policy())
        # Rounds 1-2: no refresh
        monitor.should_refresh("t1", 0.9, "output 1")
        monitor.should_refresh("t1", 0.9, "output 2")
        # Round 3: hit limit
        should, reason = monitor.should_refresh("t1", 0.9, "output 3")
        assert should
        assert "rounds" in reason.lower()

    def test_cooldown_prevents_immediate_re_refresh(self):
        policy = self._default_policy()
        policy["cooldown_rounds"] = 2
        monitor = ThreadRefreshMonitor(policy)

        # Trigger refresh via low confidence
        should, _ = monitor.should_refresh("t1", 0.1, "bad output")
        assert should

        # Cooldown round 1
        should, _ = monitor.should_refresh("t1", 0.1, "still bad")
        assert not should

        # Cooldown round 2
        should, _ = monitor.should_refresh("t1", 0.1, "still bad again")
        assert not should

    def test_reset_clears_state(self):
        monitor = ThreadRefreshMonitor(self._default_policy())
        monitor.should_refresh("t1", 0.9, "output")
        monitor.should_refresh("t1", 0.9, "output")
        monitor.reset_thread("t1")
        # After reset, round count is 0 again — needs 3 more to trigger
        should, _ = monitor.should_refresh("t1", 0.9, "fresh output")
        assert not should


class TestRouterDecision:
    """Test RouterDecision model construction."""

    def test_default_decision(self):
        decision = RouterDecision()
        assert decision.complexity.complexity_level == "medium"
        assert decision.roles == []
        assert decision.phase_plan == []
        assert decision.estimated_total_rounds == 5

    def test_decision_with_roles(self):
        role = RoleDefinition(
            role_id="researcher",
            role_name="Lead Researcher",
            description="Explores topic",
            assigned_model="gpt4o",
            phase_assignments=["research"],
            group_membership=["research_team"],
        )
        decision = RouterDecision(roles=[role])
        assert len(decision.roles) == 1
        assert decision.roles[0].role_name == "Lead Researcher"

    def test_phase_plan_structure(self):
        phase = Phaseplan(
            phase_name="debate",
            phase_type="debate",
            protocol="critique-heavy",
            groups=["debate_group"],
            max_rounds=5,
            quality_threshold=0.65,
        )
        assert phase.phase_name == "debate"
        assert phase.quality_threshold == 0.65
