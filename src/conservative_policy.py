"""Conservative deployable policy: baseline-first with gated learned overrides.

The raw FQI policy is kept for offline analysis. The deployable policy only accepts a
learned override when Q-advantage, logged stage support, and safety constraints all
agree; otherwise it falls back to the baseline and applies safety one more time.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.action_space import DialogueAction
from src.behavior_policy import Policy, StateFeatures
from src.evaluation import (
    _q_values_for_state_actions,
    _stage_action_support,
    disagreement_rate,
    estimate_immediate_value,
    fitted_q_value_estimate,
    policy_action_distribution,
    predict_actions,
)
from src.offline_rl import FittedQIterationPolicy
from src.safety import SafetyConfig, apply_safety_constraints
from src.schemas import Transition

DEPLOYMENT_NOTE = (
    "The raw learned policy is used for offline analysis. It is not the production "
    "policy. The deployable policy only accepts supported, high-advantage, "
    "safety-compliant overrides; otherwise it falls back to the baseline."
)


@dataclass(frozen=True)
class DeployableDecision:
    """One turn-level deployable-policy decision with audit fields."""

    call_id: str
    turn_index: int
    stage: str
    historical_action: str
    baseline_action: str
    learned_action: str
    deployable_action: str
    q_baseline: float | None
    q_learned: float | None
    q_advantage: float | None
    accepted_override: bool
    rejection_reason: str | None
    safety_modified: bool


class ConservativeDeployablePolicy(Policy):
    """Baseline-first policy that accepts learned overrides only when confident."""

    name = "conservative_deployable"

    def __init__(
        self,
        baseline_policy: Policy,
        learned_policy: Policy,
        safety_config: SafetyConfig,
        transitions: list[Transition],
        *,
        min_q_advantage: float = 0.75,
        min_stage_action_support: int = 5,
        max_raw_shift_warning: float = 0.50,
    ) -> None:
        self.baseline_policy = baseline_policy
        self.learned_policy = learned_policy
        self.safety_config = safety_config
        self.min_q_advantage = min_q_advantage
        self.min_stage_action_support = min_stage_action_support
        self.max_raw_shift_warning = max_raw_shift_warning
        self.stage_action_support = _stage_action_support(transitions)
        self.decision_records: list[DeployableDecision] = []
        self._cached_deployable_actions: list[DialogueAction] | None = None

    def fit(self, transitions: list[Transition]) -> "ConservativeDeployablePolicy":
        return self

    def _q_value(self, state_features: StateFeatures, action: DialogueAction) -> float | None:
        q_row = getattr(self.learned_policy, "_q_row", None)
        if not callable(q_row):
            return None
        values = q_row(state_features, masked=False)
        return float(values.get(action.value, 0.0))

    def _learned_passes_pre_checks(
        self,
        state_features: StateFeatures,
        learned_action: DialogueAction,
    ) -> tuple[bool, str | None]:
        if learned_action in self.safety_config.frozen_actions:
            return False, "globally_frozen"

        stage = str(state_features.get("conversation_stage", "UNKNOWN"))
        support_count = self.stage_action_support.get((stage, learned_action.value), 0)
        if support_count < self.min_stage_action_support:
            return False, "insufficient_stage_support"

        safety_result = apply_safety_constraints(
            state_features,
            [learned_action],
            self.safety_config,
        )
        if learned_action not in safety_result.allowed_actions:
            reason = (
                safety_result.blocked_actions[0].reason
                if safety_result.blocked_actions
                else "safety_blocked"
            )
            return False, reason
        return True, None

    def _baseline_actions_batch(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        batch = getattr(self.baseline_policy, "predict_actions", None)
        if callable(batch):
            return batch(state_dicts)
        return [self.baseline_policy.predict_action(state) for state in state_dicts]

    def _learned_actions_batch(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        batch = getattr(self.learned_policy, "predict_actions", None)
        if callable(batch):
            return batch(state_dicts)
        return [self.learned_policy.predict_action(state) for state in state_dicts]

    def _decide_action_from_state_values(
        self,
        state_features: StateFeatures,
        baseline_action: DialogueAction,
        learned_action: DialogueAction,
        q_baseline: float,
        q_learned: float,
    ) -> DialogueAction:
        deployable_action, _, _, _ = self._resolve_deployable_action(
            state_features,
            baseline_action,
            learned_action,
            q_baseline,
            q_learned,
        )
        return deployable_action

    def _resolve_deployable_action(
        self,
        state_features: StateFeatures,
        baseline_action: DialogueAction,
        learned_action: DialogueAction,
        q_baseline: float,
        q_learned: float,
    ) -> tuple[DialogueAction, bool, str | None, bool]:
        accepted_override = False
        rejection_reason: str | None = None
        candidate = baseline_action

        if learned_action == baseline_action:
            rejection_reason = "same_as_baseline"
        elif (q_learned - q_baseline) < self.min_q_advantage:
            rejection_reason = "q_advantage_below_threshold"
        else:
            passes, reason = self._learned_passes_pre_checks(state_features, learned_action)
            if passes:
                accepted_override = True
                candidate = learned_action
            else:
                rejection_reason = reason

        safety_result = apply_safety_constraints(
            state_features, [candidate], self.safety_config
        )
        deployable_action = safety_result.allowed_actions[0]
        safety_modified = deployable_action != candidate
        return deployable_action, accepted_override, rejection_reason, safety_modified

    def build_decisions(self, transitions: list[Transition]) -> list[DeployableDecision]:
        """Evaluate every transition and cache decision records."""
        if not transitions:
            self.decision_records = []
            self._cached_deployable_actions = []
            return []

        states = [transition.state_features for transition in transitions]
        baseline_actions = predict_actions(self.baseline_policy, transitions)
        learned_actions = predict_actions(self.learned_policy, transitions)
        q_baseline_values = _q_values_for_state_actions(
            self.learned_policy,
            states,
            [action.value for action in baseline_actions],
        )
        q_learned_values = _q_values_for_state_actions(
            self.learned_policy,
            states,
            [action.value for action in learned_actions],
        )

        records: list[DeployableDecision] = []
        deployable_actions: list[DialogueAction] = []
        for transition, baseline_action, learned_action, q_baseline, q_learned in zip(
            transitions,
            baseline_actions,
            learned_actions,
            q_baseline_values,
            q_learned_values,
        ):
            deployable_action, record = self._decide_from_values(
                transition,
                baseline_action,
                learned_action,
                float(q_baseline),
                float(q_learned),
            )
            records.append(record)
            deployable_actions.append(deployable_action)

        self.decision_records = records
        self._cached_deployable_actions = deployable_actions
        return self.decision_records

    def _decide_from_values(
        self,
        transition: Transition,
        baseline_action: DialogueAction,
        learned_action: DialogueAction,
        q_baseline: float,
        q_learned: float,
    ) -> tuple[DialogueAction, DeployableDecision]:
        state = transition.state_features
        stage = str(state.get("conversation_stage", "UNKNOWN"))
        q_advantage = round(q_learned - q_baseline, 4)
        deployable_action, accepted_override, rejection_reason, safety_modified = (
            self._resolve_deployable_action(
                state,
                baseline_action,
                learned_action,
                q_baseline,
                q_learned,
            )
        )

        record = DeployableDecision(
            call_id=transition.call_id,
            turn_index=transition.turn_index,
            stage=stage,
            historical_action=transition.action.value,
            baseline_action=baseline_action.value,
            learned_action=learned_action.value,
            deployable_action=deployable_action.value,
            q_baseline=round(q_baseline, 4),
            q_learned=round(q_learned, 4),
            q_advantage=q_advantage,
            accepted_override=accepted_override,
            rejection_reason=rejection_reason,
            safety_modified=safety_modified,
        )
        return deployable_action, record

    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        baseline_action = self.baseline_policy.predict_action(state_features)
        learned_action = self.learned_policy.predict_action(state_features)
        q_baseline = self._q_value(state_features, baseline_action) or 0.0
        q_learned = self._q_value(state_features, learned_action) or 0.0
        return self._decide_action_from_state_values(
            state_features,
            baseline_action,
            learned_action,
            float(q_baseline),
            float(q_learned),
        )

    def decide(self, transition: Transition) -> tuple[DialogueAction, DeployableDecision]:
        """Choose a deployable action for one transition and record the audit trail."""
        baseline_action = self.baseline_policy.predict_action(transition.state_features)
        learned_action = self.learned_policy.predict_action(transition.state_features)
        q_baseline = self._q_value(transition.state_features, baseline_action)
        q_learned = self._q_value(transition.state_features, learned_action)
        if q_baseline is None or q_learned is None:
            q_baseline = q_baseline or 0.0
            q_learned = q_learned or 0.0
        return self._decide_from_values(
            transition,
            baseline_action,
            learned_action,
            float(q_baseline),
            float(q_learned),
        )

    def predict_actions(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        if (
            self._cached_deployable_actions is not None
            and len(self._cached_deployable_actions) == len(state_dicts)
        ):
            return list(self._cached_deployable_actions)
        if not state_dicts:
            return []

        baseline_actions = self._baseline_actions_batch(state_dicts)
        learned_actions = self._learned_actions_batch(state_dicts)
        q_baseline_values = _q_values_for_state_actions(
            self.learned_policy,
            state_dicts,
            [action.value for action in baseline_actions],
        )
        q_learned_values = _q_values_for_state_actions(
            self.learned_policy,
            state_dicts,
            [action.value for action in learned_actions],
        )

        return [
            self._decide_action_from_state_values(
                state,
                baseline_action,
                learned_action,
                float(q_baseline),
                float(q_learned),
            )
            for state, baseline_action, learned_action, q_baseline, q_learned in zip(
                state_dicts,
                baseline_actions,
                learned_actions,
                q_baseline_values,
                q_learned_values,
            )
        ]

    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        return {self.predict_action(state_features).value: 1.0}


def _action_distribution(records: list[DeployableDecision], field: str) -> dict[str, int]:
    return dict(Counter(getattr(record, field) for record in records))


def build_conservative_metrics(
    records: list[DeployableDecision],
    *,
    raw_learned_policy: Policy,
    baseline_policy: Policy,
    transitions: list[Transition],
) -> dict[str, Any]:
    """Aggregate deployable-policy metrics from per-turn decision records."""
    n = len(records)
    if n == 0:
        return {
            "raw_learned_vs_baseline_disagreement_rate": 0.0,
            "deployable_vs_baseline_disagreement_rate": 0.0,
            "accepted_override_rate": 0.0,
            "rejected_override_rate": 0.0,
            "rejection_reasons_count": {},
            "action_distribution_baseline": {},
            "action_distribution_raw_learned": {},
            "action_distribution_deployable": {},
            "safety_block_count": 0,
            "unsupported_action_count": 0,
            "average_q_advantage_accepted": 0.0,
            "average_q_advantage_rejected": 0.0,
        }

    raw_disagreement = disagreement_rate(raw_learned_policy, transitions)
    deployable_disagreement = sum(
        1 for record in records if record.deployable_action != record.baseline_action
    ) / n
    override_candidates = sum(
        1 for record in records if record.learned_action != record.baseline_action
    )
    accepted = sum(1 for record in records if record.accepted_override)
    rejected = sum(
        1
        for record in records
        if record.learned_action != record.baseline_action and not record.accepted_override
    )

    rejection_reasons = Counter(
        record.rejection_reason
        for record in records
        if record.rejection_reason and not record.accepted_override
    )
    accepted_q = [
        record.q_advantage
        for record in records
        if record.accepted_override and record.q_advantage is not None
    ]
    rejected_q = [
        record.q_advantage
        for record in records
        if record.learned_action != record.baseline_action
        and not record.accepted_override
        and record.q_advantage is not None
    ]

    return {
        "raw_learned_vs_baseline_disagreement_rate": round(raw_disagreement, 4),
        "deployable_vs_baseline_disagreement_rate": round(deployable_disagreement, 4),
        "accepted_override_rate": round(accepted / n, 4),
        "rejected_override_rate": round(rejected / n, 4) if override_candidates else 0.0,
        "rejection_reasons_count": dict(rejection_reasons),
        "action_distribution_baseline": _action_distribution(records, "baseline_action"),
        "action_distribution_raw_learned": policy_action_distribution(
            raw_learned_policy, transitions
        ),
        "action_distribution_deployable": _action_distribution(records, "deployable_action"),
        "safety_block_count": sum(1 for record in records if record.safety_modified),
        "unsupported_action_count": rejection_reasons.get("insufficient_stage_support", 0),
        "average_q_advantage_accepted": round(sum(accepted_q) / len(accepted_q), 4)
        if accepted_q
        else 0.0,
        "average_q_advantage_rejected": round(sum(rejected_q) / len(rejected_q), 4)
        if rejected_q
        else 0.0,
        "n_transitions": n,
        "n_accepted_overrides": accepted,
        "n_rejected_overrides": rejected,
        "baseline_policy": baseline_policy.name,
        "raw_learned_policy": raw_learned_policy.name,
        "deployment_note": DEPLOYMENT_NOTE,
    }


def evaluate_deployable_policy(
    deployable_policy: ConservativeDeployablePolicy,
    baseline_policy: Policy,
    learned_policy: FittedQIterationPolicy,
    transitions: list[Transition],
    reward_model,
) -> dict[str, Any]:
    """Evaluate deployable policy and return metrics plus decision records."""
    records = deployable_policy.build_decisions(transitions)
    metrics = build_conservative_metrics(
        records,
        raw_learned_policy=learned_policy,
        baseline_policy=baseline_policy,
        transitions=transitions,
    )
    immediate_value = estimate_immediate_value(deployable_policy, transitions, reward_model)
    logged_value = sum(t.reward for t in transitions) / len(transitions) if transitions else 0.0
    metrics["estimated_immediate_value"] = round(immediate_value, 4)
    metrics["estimated_immediate_improvement"] = round(immediate_value - logged_value, 4)
    metrics["fqe_deployable_value"] = round(
        fitted_q_value_estimate(deployable_policy, learned_policy, transitions),
        4,
    )
    metrics["fqe_baseline_value"] = round(
        fitted_q_value_estimate(baseline_policy, learned_policy, transitions),
        4,
    )
    metrics["fqe_raw_learned_value"] = round(
        fitted_q_value_estimate(learned_policy, learned_policy, transitions),
        4,
    )
    if metrics["raw_learned_vs_baseline_disagreement_rate"] > deployable_policy.max_raw_shift_warning:
        metrics["raw_policy_shift_warning"] = (
            "Raw learned policy disagreement from baseline exceeds "
            f"{deployable_policy.max_raw_shift_warning:.2f}; deployable policy mitigates this."
        )
    return metrics


def save_deployment_comparison_csv(records: list[DeployableDecision], path: Path) -> None:
    """Write per-turn deployment comparison rows."""
    fieldnames = list(asdict(records[0]).keys()) if records else [
        "call_id",
        "turn_index",
        "stage",
        "historical_action",
        "baseline_action",
        "learned_action",
        "deployable_action",
        "q_baseline",
        "q_learned",
        "q_advantage",
        "accepted_override",
        "rejection_reason",
        "safety_modified",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def save_deployable_policy_json(
    deployable_policy: ConservativeDeployablePolicy,
    metrics: dict[str, Any],
    path: Path,
) -> None:
    """Write deployable policy configuration and summary metrics."""
    doc = {
        "policy": deployable_policy.name,
        "version": 1,
        "parameters": {
            "min_q_advantage": deployable_policy.min_q_advantage,
            "min_stage_action_support": deployable_policy.min_stage_action_support,
            "max_raw_shift_warning": deployable_policy.max_raw_shift_warning,
        },
        "wrapped_policies": {
            "baseline": deployable_policy.baseline_policy.name,
            "learned": deployable_policy.learned_policy.name,
        },
        "deployment_note": DEPLOYMENT_NOTE,
        "metrics_summary": {
            key: metrics[key]
            for key in (
                "raw_learned_vs_baseline_disagreement_rate",
                "deployable_vs_baseline_disagreement_rate",
                "accepted_override_rate",
                "rejected_override_rate",
                "fqe_baseline_value",
                "fqe_raw_learned_value",
                "fqe_deployable_value",
                "estimated_immediate_value",
            )
            if key in metrics
        },
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
