"""Offline policy evaluation and support diagnostics.

Estimates how good a policy is **without deploying it**, with assumptions stated
and uncertainty quantified.

Immediate-reward evaluation (myopic, for baselines and quick comparisons):
    * ``logged_average_reward`` — the data-generating bot's value under the reward proxy.
    * ``ImmediateRewardModel`` / ``build_immediate_reward_model`` — a 1-step reward
      model R(stage, action) estimated from logged transitions.
    * ``estimate_immediate_value`` — value of an arbitrary policy under that 1-step
      model (lets us score policies that deviate from the logged actions).
    * ``disagreement_rate`` / ``policy_action_distribution`` / ``logged_action_distribution``
    * ``evaluate_policy`` — convenience that bundles the above into a metrics dict.

Long-horizon offline evaluation:
    * Fitted-Q-style value estimates over initial states.
    * Call-level bootstrap confidence intervals (resample calls, not transitions).
    * Support diagnostics for learned policy recommendations.
    * Policy comparison rows and reliability warnings.

Honesty:
    The immediate-reward estimate is a deliberately simple, **myopic** estimator. It
    assumes reward depends only on (stage, action) and ignores long-term effects and
    hidden confounding. FQE adds multi-step value estimates, bootstrap intervals, and
    reliability warnings. Results are "estimated improvement under the reward proxy
    and logged-data assumptions", never a promised deployment gain.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.action_space import DialogueAction
from src.behavior_policy import Policy, StateFeatures
from src.schemas import Transition

_STAGE_KEY = "conversation_stage"


def predict_actions(policy: Policy, transitions: list[Transition]) -> list[DialogueAction]:
    """Predict the policy's action for every transition.

    Uses the policy's vectorized ``predict_actions`` batch method when available (the
    FQI policy provides one), which is dramatically faster than per-row prediction.
    """
    states = [t.state_features for t in transitions]
    batch = getattr(policy, "predict_actions", None)
    if callable(batch):
        return batch(states)
    return [policy.predict_action(s) for s in states]


def logged_average_reward(transitions: list[Transition]) -> float:
    """Mean immediate reward of the logged (behaviour) policy under the reward proxy."""
    if not transitions:
        return 0.0
    return sum(t.reward for t in transitions) / len(transitions)


@dataclass
class ImmediateRewardModel:
    """A myopic 1-step reward model R(stage, action) with sensible fallbacks."""

    by_stage_action: dict[tuple[str, str], float]
    by_action: dict[str, float]
    global_mean: float

    def predict(self, stage: str, action: str) -> float:
        """Estimated immediate reward for taking ``action`` in ``stage``."""
        if (stage, action) in self.by_stage_action:
            return self.by_stage_action[(stage, action)]
        if action in self.by_action:
            return self.by_action[action]
        return self.global_mean


def build_immediate_reward_model(transitions: list[Transition]) -> ImmediateRewardModel:
    """Estimate mean logged reward grouped by (stage, action), with fallbacks.

    This is a counterfactual approximation: when a policy proposes an action that the
    bot also took in similar (same-stage) states, we have logged evidence for its
    reward. It is only trustworthy where action support exists — support diagnostics
    quantify coverage gaps.
    """
    sa_sum: dict[tuple[str, str], float] = defaultdict(float)
    sa_cnt: dict[tuple[str, str], int] = defaultdict(int)
    a_sum: dict[str, float] = defaultdict(float)
    a_cnt: dict[str, int] = defaultdict(int)
    total = 0.0

    for t in transitions:
        stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
        action = t.action.value
        sa_sum[(stage, action)] += t.reward
        sa_cnt[(stage, action)] += 1
        a_sum[action] += t.reward
        a_cnt[action] += 1
        total += t.reward

    by_stage_action = {k: sa_sum[k] / sa_cnt[k] for k in sa_sum}
    by_action = {a: a_sum[a] / a_cnt[a] for a in a_sum}
    global_mean = total / len(transitions) if transitions else 0.0
    return ImmediateRewardModel(by_stage_action, by_action, global_mean)


def estimate_immediate_value(
    policy: Policy,
    transitions: list[Transition],
    reward_model: ImmediateRewardModel | None = None,
) -> float:
    """Estimate a policy's value as the mean 1-step reward of its chosen actions.

    For each logged state, the policy picks an action and we look up its estimated
    immediate reward from ``reward_model``. Comparing this to
    :func:`logged_average_reward` gives a first, myopic improvement estimate.
    """
    if not transitions:
        return 0.0
    model = reward_model or build_immediate_reward_model(transitions)
    chosen = predict_actions(policy, transitions)
    total = 0.0
    for t, action in zip(transitions, chosen):
        stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
        total += model.predict(stage, action.value)
    return total / len(transitions)


def disagreement_rate(policy: Policy, transitions: list[Transition]) -> float:
    """Fraction of logged states where the policy chooses a different action."""
    if not transitions:
        return 0.0
    chosen = predict_actions(policy, transitions)
    disagreements = sum(1 for t, a in zip(transitions, chosen) if a != t.action)
    return disagreements / len(transitions)


def policy_action_distribution(policy: Policy, transitions: list[Transition]) -> dict[str, int]:
    """Count the actions the policy would take across the logged states."""
    counts: Counter[str] = Counter()
    for action in predict_actions(policy, transitions):
        counts[action.value] += 1
    return dict(counts)


def logged_action_distribution(transitions: list[Transition]) -> dict[str, int]:
    """Count the actions the logged (behaviour) policy actually took."""
    counts: Counter[str] = Counter()
    for t in transitions:
        counts[t.action.value] += 1
    return dict(counts)


def evaluate_policy(
    policy: Policy,
    transitions: list[Transition],
    reward_model: ImmediateRewardModel | None = None,
) -> dict:
    """Bundle immediate-reward evaluation metrics for a policy into a JSON-serializable dict."""
    model = reward_model or build_immediate_reward_model(transitions)
    logged_value = logged_average_reward(transitions)
    estimated_value = estimate_immediate_value(policy, transitions, model)
    return {
        "policy": policy.name,
        "logged_average_reward": round(logged_value, 4),
        "estimated_immediate_value": round(estimated_value, 4),
        "estimated_immediate_improvement": round(estimated_value - logged_value, 4),
        "disagreement_rate": round(disagreement_rate(policy, transitions), 4),
        "policy_action_distribution": policy_action_distribution(policy, transitions),
        "logged_action_distribution": logged_action_distribution(transitions),
        "n_transitions": len(transitions),
    }


# --------------------------------------------------------------------------------------
# FQE-style value estimates, call-level bootstrap CIs, support diagnostics.
# --------------------------------------------------------------------------------------


def initial_transitions_by_call(transitions: list[Transition]) -> dict[str, Transition]:
    """Return the first decision-point transition for each call.

    We estimate policy value over initial states, not over all turn states, because the
    RL value of a policy is an episode-start quantity. This also makes bootstrap
    resampling call-level by construction.
    """
    first: dict[str, Transition] = {}
    for t in transitions:
        if t.call_id not in first or t.turn_index < first[t.call_id].turn_index:
            first[t.call_id] = t
    return first


def fitted_q_value_estimate(
    policy: Policy,
    q_policy,
    transitions: list[Transition],
) -> float:
    """Estimate policy value with a fitted Q model over initial states.

    ``q_policy`` is the trained FQI policy object. For each call's initial state,
    the policy under evaluation chooses an action and the fitted Q model supplies
    ``Q(s0, a_policy)``. This is an FQE-style plug-in estimator: useful, but still
    dependent on the reward proxy, the Q model, and logged-data coverage.
    """
    first = initial_transitions_by_call(transitions)
    if not first:
        return 0.0
    transition_list = list(first.values())
    actions = predict_actions(policy, transition_list)
    values = _q_values_for_state_actions(
        q_policy,
        [t.state_features for t in transition_list],
        [a.value for a in actions],
    )
    return float(np.mean(values))


def _call_level_values(
    policy: Policy,
    q_policy,
    transitions: list[Transition],
) -> dict[str, float]:
    """FQE-style value per call initial state, keyed by call_id."""
    first = initial_transitions_by_call(transitions)
    if not first:
        return {}
    transition_list = list(first.values())
    actions = predict_actions(policy, transition_list)
    q_values = _q_values_for_state_actions(
        q_policy,
        [t.state_features for t in transition_list],
        [a.value for a in actions],
    )
    return {t.call_id: float(v) for t, v in zip(transition_list, q_values)}


def _q_values_for_state_actions(q_policy, states: list[StateFeatures], actions: list[str]) -> np.ndarray:
    """Vectorized fitted-Q lookup for paired ``(state, action)`` rows.

    This intentionally uses the FQI policy's fitted vectorizer/model instead of its
    single-row ``_q_row`` helper; otherwise FQE spends minutes doing thousands of
    tiny RandomForest predictions.
    """
    if not states:
        return np.array([], dtype=float)
    if not all(hasattr(q_policy, attr) for attr in ("_augment", "model", "vectorizer")):
        values = []
        for state, action in zip(states, actions):
            q_values = q_policy._q_row(state, masked=False)  # noqa: SLF001
            values.append(float(q_values.get(action, 0.0)))
        return np.array(values, dtype=float)
    rows = [q_policy._augment(s, a) for s, a in zip(states, actions)]  # noqa: SLF001
    return q_policy.model.predict(q_policy.vectorizer.transform(rows))


def bootstrap_policy_value_ci(
    policy: Policy,
    q_policy,
    transitions: list[Transition],
    *,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap a call-level confidence interval for a policy value estimate.

    Resamples call IDs with replacement. This preserves within-call dependence and is
    the right unit for episode-level uncertainty.
    """
    values_by_call = _call_level_values(policy, q_policy, transitions)
    values = np.array(list(values_by_call.values()), dtype=float)
    if len(values) == 0:
        return {"mean": 0.0, "std": 0.0, "ci_2_5": 0.0, "ci_97_5": 0.0, "n_calls": 0, "n_bootstrap": 0}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    n = len(values)
    for i in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(values[sample_idx]))
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(boot_means, ddof=1)), 4),
        "ci_2_5": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_97_5": round(float(np.percentile(boot_means, 97.5)), 4),
        "n_calls": int(n),
        "n_bootstrap": int(n_bootstrap),
    }


def _state_signature(state_features: StateFeatures) -> tuple[tuple[str, str], ...]:
    """Hashable signature for comparing initial call states."""
    return tuple(sorted((str(key), str(value)) for key, value in state_features.items()))


def initial_state_diversity(transitions: list[Transition]) -> dict[str, float | int]:
    """Count how distinct the first decision-point state is across calls."""
    first = initial_transitions_by_call(transitions)
    signatures = [_state_signature(t.state_features) for t in first.values()]
    n_calls = len(signatures)
    unique = len(set(signatures))
    return {
        "initial_state_diversity_count": unique,
        "unique_initial_state_fraction": round(unique / n_calls, 4) if n_calls else 0.0,
        "n_calls": n_calls,
    }


def detect_fqe_ci_degeneracy(
    baseline_ci: dict,
    learned_ci: dict,
    diversity: dict[str, float | int],
) -> dict[str, bool | str | None]:
    """Detect when FQE bootstrap intervals carry little usable uncertainty."""
    degenerate = (
        baseline_ci.get("std", 0.0) == 0.0
        or learned_ci.get("std", 0.0) == 0.0
        or baseline_ci.get("ci_2_5") == baseline_ci.get("ci_97_5")
        or learned_ci.get("ci_2_5") == learned_ci.get("ci_97_5")
    )
    reasons: list[str] = []
    if degenerate:
        if diversity.get("unique_initial_state_fraction", 1.0) <= 0.05:
            reasons.append("Initial call states are nearly identical across episodes.")
        if baseline_ci.get("std", 0.0) == 0.0:
            reasons.append("Baseline FQE bootstrap standard deviation is zero.")
        if learned_ci.get("std", 0.0) == 0.0:
            reasons.append("Learned-policy FQE bootstrap standard deviation is zero.")
        if not reasons:
            reasons.append("Bootstrap resampling produced a point interval.")
    return {
        "fqe_ci_degenerate": degenerate,
        "reason": "; ".join(reasons) if degenerate else None,
    }


def _call_returns_from_logged_rewards(transitions: list[Transition]) -> dict[str, float]:
    """Sum logged transition rewards within each call."""
    returns: dict[str, float] = defaultdict(float)
    for transition in transitions:
        returns[transition.call_id] += transition.reward
    return dict(returns)


def _policy_call_returns_immediate(
    policy: Policy,
    transitions: list[Transition],
    reward_model: ImmediateRewardModel,
) -> dict[str, float]:
    """Per-call sum of immediate-reward estimates under a candidate policy."""
    by_call: dict[str, list[Transition]] = defaultdict(list)
    for transition in transitions:
        by_call[transition.call_id].append(transition)

    returns: dict[str, float] = {}
    for call_id, call_transitions in by_call.items():
        actions = predict_actions(policy, call_transitions)
        total = 0.0
        for transition, action in zip(call_transitions, actions):
            stage = str(transition.state_features.get(_STAGE_KEY, "UNKNOWN"))
            total += reward_model.predict(stage, action.value)
        returns[call_id] = total
    return returns


_DIAGNOSTIC_CONFIDENCE_STATEMENT = (
    "This is a diagnostic uncertainty estimate, not proof of online improvement."
)


def bootstrap_call_return_distribution(
    call_returns: dict[str, float],
    *,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Bootstrap a call-level return distribution by resampling calls."""
    values = np.array(list(call_returns.values()), dtype=float)
    if len(values) == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "p2_5": 0.0,
            "p97_5": 0.0,
            "bootstrap_std_of_means": 0.0,
            "bootstrap_p2_5": 0.0,
            "bootstrap_p97_5": 0.0,
            "n_calls": 0,
            "n_bootstrap": 0,
            "confidence_statement": _DIAGNOSTIC_CONFIDENCE_STATEMENT,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    n = len(values)
    for i in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(values[sample_idx]))

    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values, ddof=1)), 4),
        "p2_5": round(float(np.percentile(values, 2.5)), 4),
        "p97_5": round(float(np.percentile(values, 97.5)), 4),
        "bootstrap_std_of_means": round(float(np.std(boot_means, ddof=1)), 4),
        "bootstrap_p2_5": round(float(np.percentile(boot_means, 2.5)), 4),
        "bootstrap_p97_5": round(float(np.percentile(boot_means, 97.5)), 4),
        "n_calls": int(n),
        "n_bootstrap": int(n_bootstrap),
        "confidence_statement": _DIAGNOSTIC_CONFIDENCE_STATEMENT,
    }


def policy_shift_warning(
    disagreement_rate_value: float,
    *,
    threshold: float = 0.50,
    label: str = "Policy",
) -> str | None:
    """Return a plain-English warning when a candidate policy shifts far from baseline."""
    if disagreement_rate_value <= threshold:
        return None
    return (
        f"{label} disagrees with baseline on {100.0 * disagreement_rate_value:.1f}% of logged "
        "states; offline value estimates are sensitive to distribution shift."
    )


def enrich_offline_eval_reliability(
    report: dict,
    transitions: list[Transition],
    baseline_policy: Policy,
    deployable_policy: Policy,
    conservative_metrics: dict,
    reward_model: ImmediateRewardModel,
    *,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict:
    """Add reliability diagnostics and call-level bootstrap summaries to offline_eval.json."""
    diversity = initial_state_diversity(transitions)
    ci_diag = detect_fqe_ci_degeneracy(
        report["baseline_bootstrap_ci"],
        report["learned_bootstrap_ci"],
        diversity,
    )
    report["reliability"] = {
        **diversity,
        **ci_diag,
        "raw_policy_shift_warning": policy_shift_warning(
            conservative_metrics.get("raw_learned_vs_baseline_disagreement_rate", 0.0),
            label="Raw learned policy",
        ),
        "deployable_policy_shift_warning": policy_shift_warning(
            conservative_metrics.get("deployable_vs_baseline_disagreement_rate", 0.0),
            label="Deployable policy",
        ),
        "confidence_statement": _DIAGNOSTIC_CONFIDENCE_STATEMENT,
    }
    report["logged_call_return_bootstrap"] = bootstrap_call_return_distribution(
        _call_returns_from_logged_rewards(transitions),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    report["baseline_call_return_bootstrap"] = bootstrap_call_return_distribution(
        _policy_call_returns_immediate(baseline_policy, transitions, reward_model),
        n_bootstrap=n_bootstrap,
        seed=seed + 2,
    )
    report["deployable_call_return_bootstrap"] = bootstrap_call_return_distribution(
        _policy_call_returns_immediate(deployable_policy, transitions, reward_model),
        n_bootstrap=n_bootstrap,
        seed=seed + 3,
    )

    warnings = list(report.get("reliability_warnings", []))
    if ci_diag["fqe_ci_degenerate"] and ci_diag["reason"]:
        warning = f"FQE bootstrap CI is degenerate: {ci_diag['reason']}"
        if warning not in warnings:
            warnings.append(warning)
    for key in ("raw_policy_shift_warning", "deployable_policy_shift_warning"):
        warning = report["reliability"].get(key)
        if warning and warning not in warnings:
            warnings.append(warning)
    report["warnings"] = warnings
    report["reliability_warnings"] = warnings
    return report


def _stage_action_support(transitions: list[Transition]) -> dict[tuple[str, str], int]:
    """Logged support count for every (stage, action)."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for t in transitions:
        counts[(str(t.state_features.get(_STAGE_KEY, "UNKNOWN")), t.action.value)] += 1
    return dict(counts)


def support_diagnostics(
    learned_policy: Policy,
    baseline_policy: Policy,
    transitions: list[Transition],
    *,
    min_action_support: int,
    max_examples: int = 25,
) -> dict:
    """Measure whether learned recommendations are supported by logged behaviour."""
    support = _stage_action_support(transitions)
    learned_actions = predict_actions(learned_policy, transitions)
    baseline_actions = predict_actions(baseline_policy, transitions)

    rows: list[dict] = []
    low_support_examples: list[dict] = []
    disagreement_examples: list[dict] = []
    low_support = 0
    unsupported = 0
    disagreement = 0

    for t, learned, baseline in zip(transitions, learned_actions, baseline_actions):
        stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
        count = support.get((stage, learned.value), 0)
        is_low = count < min_action_support
        is_unsupported = count == 0
        differs = learned != baseline
        low_support += int(is_low)
        unsupported += int(is_unsupported)
        disagreement += int(differs)

        example = {
            "call_id": t.call_id,
            "turn_index": t.turn_index,
            "stage": stage,
            "historical_action": t.action.value,
            "baseline_action": baseline.value,
            "learned_action": learned.value,
            "support_count": count,
            "reward": round(t.reward, 4),
        }
        if is_low and len(low_support_examples) < max_examples:
            low_support_examples.append(example)
        if differs and len(disagreement_examples) < max_examples:
            disagreement_examples.append(example)

    n = len(transitions)
    by_stage: dict[str, dict[str, int]] = defaultdict(dict)
    for (stage, action), count in support.items():
        by_stage[stage][action] = count

    return {
        "n_transitions": n,
        "min_action_support": min_action_support,
        "learned_low_support_rate": round(low_support / n, 4) if n else 0.0,
        "learned_unsupported_rate": round(unsupported / n, 4) if n else 0.0,
        "policy_disagreement_rate_from_baseline": round(disagreement / n, 4) if n else 0.0,
        "action_support_by_stage": dict(by_stage),
        "low_support_examples": low_support_examples,
        "policy_disagreement_examples": disagreement_examples,
    }


def policy_comparison_dataframe(
    learned_policy: Policy,
    baseline_policy: Policy,
    transitions: list[Transition],
    *,
    min_action_support: int,
) -> pd.DataFrame:
    """Row-level comparison of historical, baseline, and learned actions."""
    support = _stage_action_support(transitions)
    learned_actions = predict_actions(learned_policy, transitions)
    baseline_actions = predict_actions(baseline_policy, transitions)
    rows: list[dict] = []
    for t, learned, baseline in zip(transitions, learned_actions, baseline_actions):
        stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
        support_count = support.get((stage, learned.value), 0)
        rows.append(
            {
                "call_id": t.call_id,
                "turn_index": t.turn_index,
                "stage": stage,
                "historical_action": t.action.value,
                "baseline_action": baseline.value,
                "learned_action": learned.value,
                "learned_action_support": support_count,
                "learned_low_support": support_count < min_action_support,
                "learned_differs_from_baseline": learned != baseline,
                "logged_reward": round(t.reward, 4),
            }
        )
    return pd.DataFrame(rows)


def reliability_warnings(
    baseline_ci: dict,
    learned_ci: dict,
    diagnostics: dict,
    *,
    max_low_support_rate: float = 0.05,
) -> list[str]:
    """Generate conservative reliability warnings for the offline estimate."""
    warnings = [
        "FQE is a model-based offline estimate, not a deployment result.",
        "All values depend on the hand-built reward proxy and logged-data coverage.",
    ]
    if diagnostics.get("learned_low_support_rate", 0.0) > max_low_support_rate:
        warnings.append(
            "Learned policy often chooses low-support actions; value estimates are less reliable."
        )
    if diagnostics.get("learned_unsupported_rate", 0.0) > 0.0:
        warnings.append(
            "Learned policy chooses actions with zero logged support in some states."
        )
    if learned_ci["ci_2_5"] <= baseline_ci["ci_97_5"]:
        warnings.append(
            "Learned-policy confidence interval overlaps the baseline; improvement is not statistically separated under this estimator."
        )
    if baseline_ci.get("std", 0.0) == 0.0 or learned_ci.get("std", 0.0) == 0.0:
        warnings.append(
            "Bootstrap interval is degenerate; initial-state features may be too coarse to express call-level uncertainty."
        )
    if diagnostics.get("policy_disagreement_rate_from_baseline", 0.0) > 0.5:
        warnings.append(
            "Learned policy disagrees heavily with the baseline; check inspection/safety reports before trusting deployment."
        )
    warnings.append(
        "Hidden confounding, wrong Q extrapolation, reward misspecification, and distribution shift can make this estimate wrong."
    )
    return warnings


def offline_evaluation_report(
    baseline_policy: Policy,
    learned_policy: Policy,
    q_policy,
    transitions: list[Transition],
    *,
    min_action_support: int,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, dict, pd.DataFrame]:
    """Create the offline evaluation report, diagnostics, and comparison table."""
    baseline_value = fitted_q_value_estimate(baseline_policy, q_policy, transitions)
    learned_value = fitted_q_value_estimate(learned_policy, q_policy, transitions)
    baseline_ci = bootstrap_policy_value_ci(
        baseline_policy, q_policy, transitions, n_bootstrap=n_bootstrap, seed=seed
    )
    learned_ci = bootstrap_policy_value_ci(
        learned_policy, q_policy, transitions, n_bootstrap=n_bootstrap, seed=seed + 1
    )
    diagnostics = support_diagnostics(
        learned_policy,
        baseline_policy,
        transitions,
        min_action_support=min_action_support,
    )
    warnings = reliability_warnings(baseline_ci, learned_ci, diagnostics)
    report = {
        "estimator": "Fitted Q Evaluation over initial call states",
        "assumptions": [
            "Fitted Q model is a useful approximation to the reward proxy's long-term value.",
            "Logged states/actions provide enough support for the evaluated policy.",
            "Transcript-derived state captures the confounders relevant to action choice.",
            "The reward proxy is aligned with desired dialogue behaviour.",
        ],
        "baseline_policy": baseline_policy.name,
        "learned_policy": learned_policy.name,
        "baseline_value": round(float(baseline_value), 4),
        "learned_value": round(float(learned_value), 4),
        "estimated_improvement": round(float(learned_value - baseline_value), 4),
        "baseline_bootstrap_ci": baseline_ci,
        "learned_bootstrap_ci": learned_ci,
        "reliability_warnings": warnings,
    }
    comparison = policy_comparison_dataframe(
        learned_policy,
        baseline_policy,
        transitions,
        min_action_support=min_action_support,
    )
    return report, diagnostics, comparison


# --------------------------------------------------------------------------------------
# Distribution-shift diagnostics: logged behaviour vs learned policy recommendations.
# --------------------------------------------------------------------------------------


def _normalize_counts(counts: dict[str, int]) -> dict[str, float]:
    """Turn raw action counts into a probability distribution."""
    total = sum(counts.values())
    if total == 0:
        return {}
    return {action: count / total for action, count in counts.items()}


def _merge_distributions(
    left: dict[str, float],
    right: dict[str, float],
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Align two distributions over the union of their action keys."""
    actions = sorted(set(left) | set(right))
    if not actions:
        return {}, {}, []
    p = {action: left.get(action, 0.0) for action in actions}
    q = {action: right.get(action, 0.0) for action in actions}
    return p, q, actions


def jensen_shannon_divergence(
    left: dict[str, float],
    right: dict[str, float],
    *,
    epsilon: float = 1e-12,
) -> float:
    """Symmetric divergence between two discrete distributions in [0, ln(2)]."""
    p, q, actions = _merge_distributions(left, right)
    if not actions:
        return 0.0
    m = {action: 0.5 * (p[action] + q[action]) for action in actions}

    def _kl(a: dict[str, float], b: dict[str, float]) -> float:
        total = 0.0
        for action in actions:
            pa = max(a[action], epsilon)
            pb = max(b[action], epsilon)
            total += pa * np.log(pa / pb)
        return float(total)

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def total_variation_distance(left: dict[str, float], right: dict[str, float]) -> float:
    """Half the L1 distance between two discrete distributions."""
    p, q, actions = _merge_distributions(left, right)
    if not actions:
        return 0.0
    return 0.5 * sum(abs(p[action] - q[action]) for action in actions)


def _action_counts_by_stage(
    transitions: list[Transition],
    actions: list[DialogueAction],
) -> dict[str, dict[str, int]]:
    """Count actions grouped by conversation stage."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for t, action in zip(transitions, actions):
        stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
        counts[stage][action.value] += 1
    return {stage: dict(action_counts) for stage, action_counts in counts.items()}


def distribution_shift_report(
    learned_policy: Policy,
    transitions: list[Transition],
    *,
    shift_threshold: float = 0.15,
    max_prob_delta_threshold: float = 0.20,
) -> dict:
    """Compare logged vs learned action distributions to surface deployment shift risk.

    Offline RL assumes the learned policy will encounter states similar to the logs.
    When the learned policy would choose a very different action mix than the bot that
    generated the data, post-deployment state visitation can drift and invalidate OPE.
    """
    if not transitions:
        return {
            "method": "stage_action_distribution_comparison",
            "logged_policy": "historical_transcripts",
            "candidate_policy": learned_policy.name,
            "overall": {},
            "by_stage": [],
            "flagged_stages": [],
            "reliability_warnings": [],
            "monitoring_plan": [],
        }

    learned_actions = predict_actions(learned_policy, transitions)
    logged_by_stage = _action_counts_by_stage(transitions, [t.action for t in transitions])
    learned_by_stage = _action_counts_by_stage(transitions, learned_actions)
    stages = sorted(set(logged_by_stage) | set(learned_by_stage))

    by_stage: list[dict] = []
    flagged_stages: list[str] = []
    stage_js: list[float] = []
    stage_tvd: list[float] = []

    for stage in stages:
        logged_dist = _normalize_counts(logged_by_stage.get(stage, {}))
        learned_dist = _normalize_counts(learned_by_stage.get(stage, {}))
        js = jensen_shannon_divergence(logged_dist, learned_dist)
        tvd = total_variation_distance(logged_dist, learned_dist)
        stage_js.append(js)
        stage_tvd.append(tvd)

        max_delta = 0.0
        max_action = ""
        _, _, actions = _merge_distributions(logged_dist, learned_dist)
        action_deltas: list[dict] = []
        for action in actions:
            delta = learned_dist.get(action, 0.0) - logged_dist.get(action, 0.0)
            action_deltas.append(
                {
                    "action": action,
                    "logged_probability": round(logged_dist.get(action, 0.0), 4),
                    "learned_probability": round(learned_dist.get(action, 0.0), 4),
                    "delta": round(delta, 4),
                }
            )
            if abs(delta) > abs(max_delta):
                max_delta = delta
                max_action = action

        action_deltas.sort(key=lambda row: abs(row["delta"]), reverse=True)
        flagged = js >= shift_threshold or abs(max_delta) >= max_prob_delta_threshold
        if flagged:
            flagged_stages.append(stage)

        by_stage.append(
            {
                "stage": stage,
                "logged_transition_count": sum(logged_by_stage.get(stage, {}).values()),
                "learned_transition_count": sum(learned_by_stage.get(stage, {}).values()),
                "jensen_shannon_divergence": round(js, 4),
                "total_variation_distance": round(tvd, 4),
                "largest_probability_shift": {
                    "action": max_action,
                    "delta": round(max_delta, 4),
                },
                "top_action_shifts": action_deltas[:5],
                "flagged_for_review": flagged,
            }
        )

    overall_logged = _normalize_counts(
        {action: count for stage_counts in logged_by_stage.values() for action, count in stage_counts.items()}
    )
    overall_learned = _normalize_counts(
        {action: count for stage_counts in learned_by_stage.values() for action, count in stage_counts.items()}
    )
    overall_js = jensen_shannon_divergence(overall_logged, overall_learned)
    overall_tvd = total_variation_distance(overall_logged, overall_learned)

    warnings: list[str] = []
    if flagged_stages:
        warnings.append(
            "Learned policy shifts action mass away from logged behaviour in "
            f"{len(flagged_stages)} stage(s): {', '.join(flagged_stages)}. "
            "Post-deployment state visitation may diverge from training logs."
        )
    if overall_tvd >= shift_threshold:
        warnings.append(
            f"Overall logged-vs-learned total-variation distance is {overall_tvd:.3f}; "
            "treat offline value estimates as sensitive to distribution shift."
        )

    monitoring_plan = [
        "Snapshot weekly stage×action histograms from live calls.",
        "Alert when live histogram JS divergence from the training logged distribution exceeds "
        f"{shift_threshold:.2f} in any stage.",
        "If shift persists, freeze the active policy version and roll back via rollback_manifest.json.",
        "Require human inspection of policy_inspection.md examples in flagged stages before re-activation.",
    ]

    return {
        "method": "stage_action_distribution_comparison",
        "logged_policy": "historical_transcripts",
        "candidate_policy": learned_policy.name,
        "shift_thresholds": {
            "jensen_shannon_divergence": shift_threshold,
            "max_probability_delta": max_prob_delta_threshold,
        },
        "overall": {
            "jensen_shannon_divergence": round(overall_js, 4),
            "total_variation_distance": round(overall_tvd, 4),
            "mean_stage_jensen_shannon_divergence": round(float(np.mean(stage_js)), 4) if stage_js else 0.0,
            "mean_stage_total_variation_distance": round(float(np.mean(stage_tvd)), 4) if stage_tvd else 0.0,
        },
        "by_stage": by_stage,
        "flagged_stages": flagged_stages,
        "reliability_warnings": warnings,
        "monitoring_plan": monitoring_plan,
    }
