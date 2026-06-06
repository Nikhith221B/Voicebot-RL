"""Tests for logged-vs-learned distribution shift diagnostics."""

from __future__ import annotations

from src.action_space import DialogueAction
from src.behavior_policy import MostCommonActionByStagePolicy
from src.evaluation import (
    distribution_shift_report,
    jensen_shannon_divergence,
    total_variation_distance,
)
from src.schemas import Transition


def _transition(
    *,
    call_id: str,
    turn_index: int,
    stage: str,
    action: DialogueAction,
) -> Transition:
    return Transition(
        call_id=call_id,
        turn_index=turn_index,
        state_features={"conversation_stage": stage},
        action=action,
        reward=0.0,
        next_state_features={"conversation_stage": stage},
        done=False,
        reward_components={},
    )


def test_jensen_shannon_is_zero_for_identical_distributions() -> None:
    dist = {"A": 0.5, "B": 0.5}
    assert jensen_shannon_divergence(dist, dist) == 0.0
    assert total_variation_distance(dist, dist) == 0.0


def test_distribution_shift_report_flags_large_stage_shift() -> None:
    transitions = [
        _transition(call_id="c1", turn_index=0, stage="OPENING", action=DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        _transition(call_id="c1", turn_index=2, stage="OPENING", action=DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        _transition(call_id="c2", turn_index=0, stage="QUALIFICATION", action=DialogueAction.ASK_BUDGET),
        _transition(call_id="c2", turn_index=2, stage="QUALIFICATION", action=DialogueAction.ASK_BUDGET),
    ]
    policy = MostCommonActionByStagePolicy().fit(transitions)
    report = distribution_shift_report(policy, transitions, shift_threshold=0.01)

    assert report["overall"]["total_variation_distance"] == 0.0
    assert report["flagged_stages"] == []
    assert "monitoring_plan" in report


def test_distribution_shift_report_detects_changed_recommendations() -> None:
    transitions = [
        _transition(call_id="c1", turn_index=0, stage="OPENING", action=DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        _transition(call_id="c1", turn_index=2, stage="OPENING", action=DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        _transition(call_id="c2", turn_index=0, stage="QUALIFICATION", action=DialogueAction.ASK_BUDGET),
        _transition(call_id="c2", turn_index=2, stage="QUALIFICATION", action=DialogueAction.ASK_TIMELINE),
    ]

    class AlwaysPitchPolicy(MostCommonActionByStagePolicy):
        name = "always_pitch"

        def predict_action(self, state_features):
            return DialogueAction.PITCH_PROJECT

    policy = AlwaysPitchPolicy().fit(transitions)
    report = distribution_shift_report(policy, transitions, shift_threshold=0.05)

    assert report["overall"]["total_variation_distance"] > 0.0
    assert report["flagged_stages"]
    assert report["reliability_warnings"]
