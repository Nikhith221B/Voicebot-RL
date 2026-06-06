"""Tests for the conservative deployable policy layer."""

from __future__ import annotations

import time

from src.action_space import DialogueAction
from src.behavior_policy import MostCommonActionByStagePolicy
from src.conservative_policy import (
    ConservativeDeployablePolicy,
    build_conservative_metrics,
    evaluate_deployable_policy,
)
from src.evaluation import (
    build_immediate_reward_model,
    disagreement_rate,
    fitted_q_value_estimate,
    initial_transitions_by_call,
)
from src.safety import load_safety_config
from tests.conftest import lightweight_fqi
from tests.test_offline_rl import _dataset, _t


def _safety_config():
    return load_safety_config("configs/safety_rules.yaml")


def test_deployable_falls_back_to_baseline_when_q_advantage_low() -> None:
    transitions = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi(n_iterations=5, min_action_support=3).fit(transitions)
    policy = ConservativeDeployablePolicy(
        baseline,
        learned,
        _safety_config(),
        transitions,
        min_q_advantage=999.0,
    )
    records = policy.build_decisions(transitions)
    assert records
    assert all(not record.accepted_override for record in records)
    assert all(record.deployable_action == record.baseline_action for record in records)


def test_deployable_disagreement_lower_than_raw_learned() -> None:
    transitions = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi(n_iterations=5, min_action_support=3).fit(transitions)
    policy = ConservativeDeployablePolicy(
        baseline,
        learned,
        _safety_config(),
        transitions,
        min_stage_action_support=3,
    )
    records = policy.build_decisions(transitions)
    metrics = build_conservative_metrics(
        records,
        raw_learned_policy=learned,
        baseline_policy=baseline,
        transitions=transitions,
    )
    raw_disagreement = disagreement_rate(learned, transitions)
    deployable_disagreement = metrics["deployable_vs_baseline_disagreement_rate"]
    assert deployable_disagreement <= raw_disagreement
    if raw_disagreement > 0:
        assert deployable_disagreement < raw_disagreement


def test_evaluate_deployable_policy_returns_fqe_values() -> None:
    transitions = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi(n_iterations=5, min_action_support=3).fit(transitions)
    policy = ConservativeDeployablePolicy(
        baseline,
        learned,
        _safety_config(),
        transitions,
        min_stage_action_support=3,
    )
    reward_model = build_immediate_reward_model(transitions)
    metrics = evaluate_deployable_policy(
        policy, baseline, learned, transitions, reward_model
    )
    assert "fqe_deployable_value" in metrics
    assert "raw_learned_vs_baseline_disagreement_rate" in metrics
    assert metrics["deployment_note"]


def test_predict_action_matches_decision_record() -> None:
    transitions = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi(n_iterations=5, min_action_support=3).fit(transitions)
    policy = ConservativeDeployablePolicy(
        baseline,
        learned,
        _safety_config(),
        transitions,
        min_stage_action_support=3,
    )
    transition = transitions[0]
    action, record = policy.decide(transition)
    assert action == DialogueAction(record.deployable_action)
    assert policy.predict_action(transition.state_features) == action


def test_predict_actions_on_initial_state_subset_is_fast() -> None:
    transitions = []
    for call_idx in range(50):
        for turn in range(8):
            transitions.append(
                _t(
                    "QUALIFICATION" if turn else "OPENING",
                    DialogueAction.ASK_BUDGET if turn else DialogueAction.GREET_OR_CHECK_AVAILABILITY,
                    1.0 if turn else 0.0,
                    bot_turn_count=turn,
                )
            )
            transitions[-1].call_id = f"c{call_idx}"
            transitions[-1].turn_index = turn

    baseline = MostCommonActionByStagePolicy().fit(transitions)
    learned = lightweight_fqi(n_iterations=5, min_action_support=1).fit(transitions)
    policy = ConservativeDeployablePolicy(
        baseline,
        learned,
        _safety_config(),
        transitions,
        min_stage_action_support=1,
    )
    policy.build_decisions(transitions)
    assert len(policy._cached_deployable_actions) == len(transitions)

    initial_states = [
        transition.state_features
        for transition in initial_transitions_by_call(transitions).values()
    ]
    assert len(initial_states) == 50
    assert len(initial_states) != len(transitions)

    start = time.perf_counter()
    batch_actions = policy.predict_actions(initial_states)
    elapsed = time.perf_counter() - start

    assert len(batch_actions) == len(initial_states)
    assert elapsed < 2.0
    for state, action in zip(initial_states, batch_actions):
        assert action == policy.predict_action(state)

    reward_model = build_immediate_reward_model(transitions)
    start = time.perf_counter()
    fitted_q_value_estimate(policy, learned, transitions)
    assert time.perf_counter() - start < 2.0
