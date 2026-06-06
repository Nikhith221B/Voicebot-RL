"""Tests for baseline policies and immediate-reward evaluation."""

from __future__ import annotations

from src.action_space import DialogueAction
from src.behavior_policy import BehaviorCloningPolicy, MostCommonActionByStagePolicy
from src.evaluation import (
    bootstrap_call_return_distribution,
    bootstrap_policy_value_ci,
    build_immediate_reward_model,
    detect_fqe_ci_degeneracy,
    disagreement_rate,
    enrich_offline_eval_reliability,
    evaluate_policy,
    fitted_q_value_estimate,
    initial_state_diversity,
    logged_average_reward,
    offline_evaluation_report,
    policy_comparison_dataframe,
    policy_shift_warning,
    support_diagnostics,
)
from src.conservative_policy import ConservativeDeployablePolicy
from src.safety import load_safety_config
from src.schemas import Transition


def _t(stage: str, action: DialogueAction, reward: float) -> Transition:
    return Transition(
        call_id="c",
        turn_index=0,
        action=action,
        reward=reward,
        state_features={"conversation_stage": stage, "bot_turn_count": 1},
        next_state_features={"conversation_stage": stage},
        done=False,
    )


def _dataset() -> list[Transition]:
    # OPENING -> mostly GREET; QUALIFICATION -> mostly ASK_BUDGET.
    return [
        _t("OPENING", DialogueAction.GREET_OR_CHECK_AVAILABILITY, 0.0),
        _t("OPENING", DialogueAction.GREET_OR_CHECK_AVAILABILITY, 0.0),
        _t("OPENING", DialogueAction.FOLLOWUP_CONTEXT, -0.5),
        _t("QUALIFICATION", DialogueAction.ASK_BUDGET, 1.0),
        _t("QUALIFICATION", DialogueAction.ASK_BUDGET, 1.0),
        _t("QUALIFICATION", DialogueAction.ASK_LOCATION, -0.8),
    ]


def test_most_common_by_stage_picks_majority() -> None:
    policy = MostCommonActionByStagePolicy().fit(_dataset())
    assert policy.predict_action({"conversation_stage": "OPENING"}) == (
        DialogueAction.GREET_OR_CHECK_AVAILABILITY
    )
    assert policy.predict_action({"conversation_stage": "QUALIFICATION"}) == (
        DialogueAction.ASK_BUDGET
    )


def test_most_common_proba_sums_to_one() -> None:
    policy = MostCommonActionByStagePolicy().fit(_dataset())
    proba = policy.predict_proba({"conversation_stage": "OPENING"})
    assert abs(sum(proba.values()) - 1.0) < 1e-9


def test_most_common_unknown_stage_falls_back_global() -> None:
    policy = MostCommonActionByStagePolicy().fit(_dataset())
    action = policy.predict_action({"conversation_stage": "NONEXISTENT"})
    assert isinstance(action, DialogueAction)


def test_behavior_cloning_trains_and_predicts() -> None:
    data = _dataset() * 5  # repeat for a bit more signal
    bc = BehaviorCloningPolicy(random_state=0).fit(data)
    assert bc.train_accuracy_ is not None
    action = bc.predict_action({"conversation_stage": "QUALIFICATION", "bot_turn_count": 1})
    assert isinstance(action, DialogueAction)
    proba = bc.predict_proba({"conversation_stage": "QUALIFICATION", "bot_turn_count": 1})
    assert abs(sum(proba.values()) - 1.0) < 1e-6


def test_behavior_cloning_batch_predict_actions_on_large_dataset() -> None:
    stages = ["OPENING", "QUALIFICATION", "OBJECTION_HANDLING", "PITCHING", "CLOSING"]
    actions = [
        DialogueAction.GREET_OR_CHECK_AVAILABILITY,
        DialogueAction.ASK_BUDGET,
        DialogueAction.CLARIFY_OR_REPHRASE,
        DialogueAction.PITCH_PROJECT,
        DialogueAction.POLITE_CLOSE,
    ]
    data = [
        Transition(
            call_id=f"c{i // 8}",
            turn_index=i % 8,
            action=actions[i % len(actions)],
            reward=0.0,
            state_features={
                "conversation_stage": stages[i % len(stages)],
                "bot_turn_count": i % 8,
                "slot_hint": i % 4,
            },
            next_state_features={"conversation_stage": stages[(i + 1) % len(stages)]},
            done=False,
        )
        for i in range(10_000)
    ]
    bc = BehaviorCloningPolicy(random_state=0).fit(data)
    states = [t.state_features for t in data]
    batch_actions = bc.predict_actions(states)
    assert len(batch_actions) == len(data)
    for state, batch_action in zip(states, batch_actions):
        assert batch_action == bc.predict_action(state)


def test_logged_average_reward_and_disagreement() -> None:
    data = _dataset()
    assert abs(logged_average_reward(data) - (0.0 + 0.0 - 0.5 + 1.0 + 1.0 - 0.8) / 6) < 1e-9
    policy = MostCommonActionByStagePolicy().fit(data)
    # Policy always picks majority action, so it disagrees on the minority rows (2/6).
    assert abs(disagreement_rate(policy, data) - 2 / 6) < 1e-9


def test_evaluate_policy_has_expected_keys() -> None:
    data = _dataset()
    model = build_immediate_reward_model(data)
    metrics = evaluate_policy(MostCommonActionByStagePolicy().fit(data), data, model)
    for key in (
        "policy", "logged_average_reward", "estimated_immediate_value",
        "estimated_immediate_improvement", "disagreement_rate",
        "policy_action_distribution", "logged_action_distribution", "n_transitions",
    ):
        assert key in metrics


class StubQPolicy(MostCommonActionByStagePolicy):
    """Policy with a tiny Q surface for testing FQE helpers."""

    def _q_row(self, state_features, *, masked: bool) -> dict[str, float]:
        stage = state_features["conversation_stage"]
        if stage == "OPENING":
            return {
                DialogueAction.GREET_OR_CHECK_AVAILABILITY.value: 0.2,
                DialogueAction.FOLLOWUP_CONTEXT.value: 0.8,
            }
        return {
            DialogueAction.ASK_BUDGET.value: 1.5,
            DialogueAction.ASK_LOCATION.value: -0.3,
        }


def test_fitted_q_value_estimate_uses_initial_states() -> None:
    data = [
        _t("OPENING", DialogueAction.GREET_OR_CHECK_AVAILABILITY, 0.0),
        _t("QUALIFICATION", DialogueAction.ASK_BUDGET, 1.0),
    ]
    # Same call id, so only the first transition is an initial-state estimate.
    data[1].call_id = data[0].call_id
    policy = MostCommonActionByStagePolicy().fit(data)
    assert fitted_q_value_estimate(policy, StubQPolicy().fit(data), data) == 0.2


def test_bootstrap_policy_value_ci_is_call_level() -> None:
    data = _dataset()
    ci = bootstrap_policy_value_ci(
        MostCommonActionByStagePolicy().fit(data),
        StubQPolicy().fit(data),
        data,
        n_bootstrap=25,
        seed=0,
    )
    assert ci["n_calls"] == 1  # _dataset uses one call_id
    assert ci["n_bootstrap"] == 25
    assert ci["ci_2_5"] <= ci["mean"] <= ci["ci_97_5"]


def test_support_diagnostics_flags_low_support() -> None:
    data = _dataset()
    learned = MostCommonActionByStagePolicy().fit(data)
    baseline = MostCommonActionByStagePolicy().fit(data)
    diag = support_diagnostics(learned, baseline, data, min_action_support=10)
    assert diag["learned_low_support_rate"] > 0
    assert "action_support_by_stage" in diag
    assert diag["low_support_examples"]


def test_policy_comparison_dataframe_has_expected_columns() -> None:
    data = _dataset()
    policy = MostCommonActionByStagePolicy().fit(data)
    df = policy_comparison_dataframe(policy, policy, data, min_action_support=1)
    for col in (
        "call_id", "turn_index", "stage", "historical_action",
        "baseline_action", "learned_action", "learned_action_support",
        "learned_low_support", "learned_differs_from_baseline", "logged_reward",
    ):
        assert col in df.columns


def test_offline_evaluation_report_shapes() -> None:
    data = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(data)
    learned = MostCommonActionByStagePolicy().fit(data)
    report, diag, comparison = offline_evaluation_report(
        baseline,
        learned,
        StubQPolicy().fit(data),
        data,
        min_action_support=1,
        n_bootstrap=20,
        seed=0,
    )
    assert report["estimator"] == "Fitted Q Evaluation over initial call states"
    assert "baseline_bootstrap_ci" in report
    assert "learned_bootstrap_ci" in report
    assert report["reliability_warnings"]
    assert diag["n_transitions"] == len(data)
    assert len(comparison) == len(data)


def test_initial_state_diversity_counts_unique_openings() -> None:
    data = [
        Transition(
            call_id="c1",
            turn_index=0,
            action=DialogueAction.GREET_OR_CHECK_AVAILABILITY,
            reward=0.0,
            state_features={"conversation_stage": "OPENING", "bot_turn_count": 0},
            next_state_features={"conversation_stage": "OPENING"},
            done=False,
        ),
        Transition(
            call_id="c2",
            turn_index=0,
            action=DialogueAction.GREET_OR_CHECK_AVAILABILITY,
            reward=0.0,
            state_features={"conversation_stage": "OPENING", "bot_turn_count": 0, "extra": 1},
            next_state_features={"conversation_stage": "OPENING"},
            done=False,
        ),
    ]
    diversity = initial_state_diversity(data)
    assert diversity["initial_state_diversity_count"] == 2
    assert diversity["unique_initial_state_fraction"] == 1.0


def test_detect_fqe_ci_degeneracy_flags_zero_std() -> None:
    diversity = {"unique_initial_state_fraction": 0.01, "initial_state_diversity_count": 1}
    ci = {"std": 0.0, "ci_2_5": 1.0, "ci_97_5": 1.0}
    result = detect_fqe_ci_degeneracy(ci, ci, diversity)
    assert result["fqe_ci_degenerate"] is True
    assert result["reason"]


def test_bootstrap_call_return_distribution_has_percentiles() -> None:
    stats = bootstrap_call_return_distribution(
        {"c1": -1.0, "c2": 1.0, "c3": 0.0},
        n_bootstrap=50,
        seed=1,
    )
    assert stats["n_calls"] == 3
    assert stats["p2_5"] <= stats["mean"] <= stats["p97_5"]
    assert "confidence_statement" in stats


def test_enrich_offline_eval_reliability_adds_sections() -> None:
    data = _dataset()
    baseline = MostCommonActionByStagePolicy().fit(data)
    learned = StubQPolicy().fit(data)
    report, _, _ = offline_evaluation_report(
        baseline,
        learned,
        learned,
        data,
        min_action_support=1,
        n_bootstrap=10,
        seed=0,
    )
    deployable = ConservativeDeployablePolicy(
        baseline,
        learned,
        load_safety_config("configs/safety_rules.yaml"),
        data,
        min_stage_action_support=1,
    )
    deployable.build_decisions(data)
    conservative_metrics = {
        "raw_learned_vs_baseline_disagreement_rate": 0.0,
        "deployable_vs_baseline_disagreement_rate": 0.0,
    }
    enriched = enrich_offline_eval_reliability(
        report,
        data,
        baseline,
        deployable,
        conservative_metrics,
        build_immediate_reward_model(data),
        n_bootstrap=10,
        seed=0,
    )
    assert "reliability" in enriched
    assert "fqe_ci_degenerate" in enriched["reliability"]
    assert "logged_call_return_bootstrap" in enriched
    assert "baseline_call_return_bootstrap" in enriched
    assert "deployable_call_return_bootstrap" in enriched
    assert enriched["warnings"]
    assert policy_shift_warning(0.6) is not None
