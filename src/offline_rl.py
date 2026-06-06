"""Conservative offline RL: Fitted Q Iteration over logged transitions.

Learns ``Q(state, action)`` from logged experience while staying **conservative** about
actions that are poorly supported in the data. We deliberately avoid PPO/DQN: the hard
part here is formulation and offline safety, not deep neural RL, and a transparent
value-iteration method is far easier to defend.

Approach:
    * A single sklearn regressor models ``Q(s, a)`` with the action one-hot-encoded as a
      feature alongside the state features (so one model covers all actions).
    * Targets are bootstrapped: ``Q(s,a) <- r + gamma * max_{a'} Q(s', a')`` with
      terminal targets equal to ``r``.
    * **Support masking**: the ``max`` over ``a'`` (and the greedy policy at prediction
      time) only ranges over actions with at least ``min_action_support`` occurrences in
      the same conversation stage. This is a simple behaviour-support constraint (in the
      spirit of BCQ) that stops the policy from chasing high Q-values for actions the
      data never demonstrates in that context.

Outputs (saved by ``train.py``): ``policy.json``, ``q_training_curve.csv``,
``learning_curve.png``.

This is offline RL: no live exploration, no random action injection on real users.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer

from src.action_space import DialogueAction
from src.behavior_policy import Policy, StateFeatures
from src.schemas import Transition

_STAGE_KEY = "conversation_stage"
_ACTION_KEY = "__action__"
_NEG_INF = -1e9


@dataclass
class FQITrainStats:
    """Per-iteration training diagnostics."""

    iteration: int
    bellman_delta: float  # mean |new_target - old_target|
    estimated_value: float  # mean V(s0) over initial states under current Q


class FittedQIterationPolicy(Policy):
    """Conservative Fitted Q Iteration with (stage, action) support masking."""

    name = "fitted_q_iteration"

    def __init__(
        self,
        gamma: float = 0.95,
        n_iterations: int = 30,
        min_action_support: int = 5,
        model=None,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.gamma = gamma
        self.n_iterations = n_iterations
        self.min_action_support = min_action_support
        self.random_state = random_state
        self.n_jobs = n_jobs
        # Default Q-regressor: a modest, shallow forest. Fewer/shallower trees keep the
        # 30+ refits of Fitted Q Iteration tractable and regularize the Q-function
        # (smoother values => less over-extrapolation), which complements the support
        # masking for conservatism. Pass a custom ``model`` to override.
        self.model = model or RandomForestRegressor(
            n_estimators=60,
            max_depth=12,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.vectorizer = DictVectorizer(sparse=False)
        self.actions_: list[str] = []
        self.support_by_stage_: dict[str, set[str]] = {}
        self.stage_action_counts_: dict[str, dict[str, int]] = {}
        self.training_curve_: list[FQITrainStats] = []

    # --- support ---------------------------------------------------------------------

    def _build_support(self, transitions: list[Transition]) -> None:
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for t in transitions:
            stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
            counts[(stage, t.action.value)] += 1

        stages = {s for s, _ in counts}
        for stage in stages:
            supported = {a for a in self.actions_ if counts[(stage, a)] >= self.min_action_support}
            if not supported:  # fall back to any action observed in this stage
                supported = {a for a in self.actions_ if counts[(stage, a)] >= 1}
            self.support_by_stage_[stage] = supported or set(self.actions_)
            self.stage_action_counts_[stage] = {
                a: counts[(stage, a)] for a in self.actions_ if counts[(stage, a)] > 0
            }

    def _supported_actions(self, stage: str) -> set[str]:
        return self.support_by_stage_.get(stage, set(self.actions_))

    # --- vectorization helpers -------------------------------------------------------

    def _augment(self, state_features: StateFeatures, action: str) -> dict:
        aug = dict(state_features)
        aug[_ACTION_KEY] = action
        return aug

    def _action_matrices(self, state_dicts: list[StateFeatures]) -> list[np.ndarray]:
        """One vectorized (state, a) matrix per candidate action."""
        return [
            self.vectorizer.transform([self._augment(s, a) for s in state_dicts])
            for a in self.actions_
        ]

    def _support_mask(self, state_dicts: list[StateFeatures]) -> np.ndarray:
        """Boolean (N, |A|) mask: True where the action is supported in that state's stage."""
        mask = np.zeros((len(state_dicts), len(self.actions_)), dtype=bool)
        for i, s in enumerate(state_dicts):
            supported = self._supported_actions(str(s.get(_STAGE_KEY, "UNKNOWN")))
            for j, a in enumerate(self.actions_):
                mask[i, j] = a in supported
        return mask

    def _masked_q(self, matrices: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
        """Predict Q for every (row, action) and apply the support mask."""
        q = np.column_stack([self.model.predict(m) for m in matrices])
        q = np.where(mask, q, _NEG_INF)
        return q

    # --- training --------------------------------------------------------------------

    def fit(self, transitions: list[Transition]) -> "FittedQIterationPolicy":
        if not transitions:
            raise ValueError("FittedQIterationPolicy.fit requires transitions.")

        self.actions_ = sorted({t.action.value for t in transitions})
        self._build_support(transitions)

        states = [dict(t.state_features) for t in transitions]
        next_states = [dict(t.next_state_features) for t in transitions]
        rewards = np.array([t.reward for t in transitions], dtype=float)
        done = np.array([1.0 if t.done else 0.0 for t in transitions], dtype=float)

        # Fit the vectorizer on the logged (state, action) pairs, then build matrices.
        X_sa = self.vectorizer.fit_transform(
            [self._augment(s, t.action.value) for s, t in zip(states, transitions)]
        )
        next_matrices = self._action_matrices(next_states)
        next_mask = self._support_mask(next_states)

        initial_idx = [i for i, s in enumerate(states) if int(s.get("bot_turn_count", 0)) == 0]
        init_states = [states[i] for i in initial_idx]
        init_matrices = self._action_matrices(init_states) if init_states else []
        init_mask = self._support_mask(init_states) if init_states else None

        targets = rewards.copy()
        self.training_curve_ = []

        for it in range(self.n_iterations):
            self.model.fit(X_sa, targets)

            q_next = self._masked_q(next_matrices, next_mask)
            max_next = q_next.max(axis=1)
            max_next = np.where(np.isfinite(max_next) & (max_next > _NEG_INF / 2), max_next, 0.0)
            new_targets = rewards + self.gamma * (1.0 - done) * max_next

            bellman_delta = float(np.mean(np.abs(new_targets - targets)))
            est_value = self._estimate_initial_value(init_matrices, init_mask)
            self.training_curve_.append(FQITrainStats(it, bellman_delta, est_value))
            targets = new_targets

        # Final fit so Q reflects the last set of targets.
        self.model.fit(X_sa, targets)
        return self

    def _estimate_initial_value(
        self, init_matrices: list[np.ndarray], init_mask: np.ndarray | None
    ) -> float:
        """Mean V(s0) = mean over initial states of max_a Q(s0, a) (supported only)."""
        if not init_matrices or init_mask is None:
            return 0.0
        q = self._masked_q(init_matrices, init_mask)
        v = q.max(axis=1)
        v = np.where(np.isfinite(v) & (v > _NEG_INF / 2), v, 0.0)
        return float(np.mean(v))

    # --- prediction ------------------------------------------------------------------

    def _q_row(self, state_features: StateFeatures, *, masked: bool) -> dict[str, float]:
        """Q-value per action for a single state (optionally support-masked)."""
        stage = str(state_features.get(_STAGE_KEY, "UNKNOWN"))
        supported = self._supported_actions(stage)
        X = self.vectorizer.transform([self._augment(state_features, a) for a in self.actions_])
        preds = self.model.predict(X)
        q: dict[str, float] = {}
        for a, p in zip(self.actions_, preds):
            if masked and a not in supported:
                continue
            q[a] = float(p)
        return q

    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        q = self._q_row(state_features, masked=True)
        if not q:
            q = self._q_row(state_features, masked=False)
        best = max(q, key=q.get)
        return DialogueAction(best)

    def predict_actions(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        """Batch greedy prediction (vectorizes once per action; fast for evaluation)."""
        if not state_dicts:
            return []
        matrices = self._action_matrices(state_dicts)
        mask = self._support_mask(state_dicts)
        q = self._masked_q(matrices, mask)
        best_idx = q.argmax(axis=1)
        return [DialogueAction(self.actions_[j]) for j in best_idx]

    def predict_top_k(
        self, state_features: StateFeatures, k: int = 3
    ) -> list[tuple[DialogueAction, float]]:
        """Top-k supported actions with Q-values, for human inspection."""
        q = self._q_row(state_features, masked=True)
        ranked = sorted(q.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(DialogueAction(a), round(v, 4)) for a, v in ranked]

    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        """Deterministic greedy policy: probability 1.0 on the chosen action."""
        return {self.predict_action(state_features).value: 1.0}

    # --- diagnostics -----------------------------------------------------------------

    def masking_override_rate(self, state_dicts: list[StateFeatures]) -> float:
        """Fraction of states where masking changed the greedy choice.

        High values mean conservatism is actively overriding the unconstrained argmax —
        i.e. the raw Q-function wanted unsupported actions.
        """
        if not state_dicts:
            return 0.0
        matrices = self._action_matrices(state_dicts)
        mask = self._support_mask(state_dicts)
        q_raw = np.column_stack([self.model.predict(m) for m in matrices])
        q_masked = np.where(mask, q_raw, _NEG_INF)
        return float(np.mean(q_raw.argmax(axis=1) != q_masked.argmax(axis=1)))

    def learned_action_distribution(self, state_dicts: list[StateFeatures]) -> dict[str, int]:
        return dict(Counter(a.value for a in self.predict_actions(state_dicts)))

    def recommended_action_by_stage(
        self, state_dicts: list[StateFeatures]
    ) -> dict[str, str]:
        """Most common policy action within each conversation stage (for inspection)."""
        actions = self.predict_actions(state_dicts)
        by_stage: dict[str, Counter] = defaultdict(Counter)
        for s, a in zip(state_dicts, actions):
            by_stage[str(s.get(_STAGE_KEY, "UNKNOWN"))][a.value] += 1
        return {stage: counter.most_common(1)[0][0] for stage, counter in by_stage.items()}
