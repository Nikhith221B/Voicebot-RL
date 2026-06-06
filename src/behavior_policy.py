"""Baseline policies: the bar the learned policy must beat.

Two baselines represent the current scripted behaviour and a simple imitation of it.
The learned offline RL policy is only credible if it improves over these.

Public API:
    * ``Policy`` — the common interface (``fit`` / ``predict_action`` / ``predict_proba``)
      shared by baselines and, later, the offline RL policy.
    * ``MostCommonActionByStagePolicy`` — per-stage most-common historical action.
    * ``BehaviorCloningPolicy`` — an sklearn classifier imitating historical actions;
      its ``predict_proba`` also serves as estimated behaviour-policy propensities for
      off-policy evaluation.

Design note:
    Behaviour cloning is a *baseline*, not the answer — it imitates the current bot and
    faithfully copies its mistakes. That is precisely why we then learn a value-based
    policy on top of the reward signal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Any

from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

from src.action_space import DialogueAction
from src.schemas import Transition

# The feature key that holds the rule-based conversation stage.
_STAGE_KEY = "conversation_stage"

StateFeatures = dict[str, float | int | str]


def _normalize_counter(counter: Counter[str]) -> dict[str, float]:
    """Turn raw action counts into a probability distribution."""
    total = sum(counter.values())
    if total == 0:
        return {}
    return {action: count / total for action, count in counter.items()}


class Policy(ABC):
    """Common policy interface used across baselines, the learner, and evaluation."""

    name: str = "policy"

    @abstractmethod
    def fit(self, transitions: list[Transition]) -> "Policy":
        """Fit the policy on logged transitions. Returns ``self``."""

    @abstractmethod
    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        """Return the action this policy would take in the given state."""

    @abstractmethod
    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        """Return a probability distribution over action values for the given state."""


class MostCommonActionByStagePolicy(Policy):
    """Baseline 1: in each conversation stage, take the most common historical action.

    A faithful, transparent model of "what the scripted bot usually does here".
    """

    name = "most_common_by_stage"

    def __init__(self) -> None:
        self.top_action_by_stage: dict[str, str] = {}
        self.proba_by_stage: dict[str, dict[str, float]] = {}
        self.global_top_action: str = DialogueAction.UNKNOWN.value
        self.global_proba: dict[str, float] = {}

    def fit(self, transitions: list[Transition]) -> "MostCommonActionByStagePolicy":
        per_stage: dict[str, Counter[str]] = defaultdict(Counter)
        overall: Counter[str] = Counter()
        for t in transitions:
            stage = str(t.state_features.get(_STAGE_KEY, "UNKNOWN"))
            per_stage[stage][t.action.value] += 1
            overall[t.action.value] += 1

        self.top_action_by_stage = {
            stage: counts.most_common(1)[0][0] for stage, counts in per_stage.items()
        }
        self.proba_by_stage = {
            stage: _normalize_counter(counts) for stage, counts in per_stage.items()
        }
        if overall:
            self.global_top_action = overall.most_common(1)[0][0]
            self.global_proba = _normalize_counter(overall)
        return self

    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        stage = str(state_features.get(_STAGE_KEY, "UNKNOWN"))
        return DialogueAction(self.top_action_by_stage.get(stage, self.global_top_action))

    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        stage = str(state_features.get(_STAGE_KEY, "UNKNOWN"))
        return dict(self.proba_by_stage.get(stage, self.global_proba))


class BehaviorCloningPolicy(Policy):
    """Baseline 2: a supervised classifier imitating historical bot actions.

    Uses a :class:`DictVectorizer` (one-hot for categorical features, pass-through for
    numerics) plus an sklearn classifier. The default is a shallow decision tree, which
    is fast on large transition tables and still exposes ``predict_proba`` for
    importance-sampling evaluation later.
    """

    name = "behavior_cloning"

    def __init__(self, model: Any | None = None, random_state: int = 42) -> None:
        self.vectorizer = DictVectorizer(sparse=False)
        self.model = model or DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=20,
            random_state=random_state,
        )
        self.classes_: list[str] = []
        self.train_accuracy_: float | None = None

    def fit(self, transitions: list[Transition]) -> "BehaviorCloningPolicy":
        if not transitions:
            raise ValueError("BehaviorCloningPolicy.fit requires at least one transition.")
        X = self.vectorizer.fit_transform([dict(t.state_features) for t in transitions])
        y = [t.action.value for t in transitions]
        self.model.fit(X, y)
        self.classes_ = [str(c) for c in self.model.classes_]
        self.train_accuracy_ = float(self.model.score(X, y))
        return self

    def _vectorize(self, state_features: StateFeatures):
        return self.vectorizer.transform([dict(state_features)])

    def predict_action(self, state_features: StateFeatures) -> DialogueAction:
        predicted = self.model.predict(self._vectorize(state_features))[0]
        return DialogueAction(str(predicted))

    def predict_actions(self, state_dicts: list[StateFeatures]) -> list[DialogueAction]:
        if not state_dicts:
            return []
        X = self.vectorizer.transform([dict(s) for s in state_dicts])
        preds = self.model.predict(X)
        return [DialogueAction(str(p)) for p in preds]

    def predict_proba(self, state_features: StateFeatures) -> dict[str, float]:
        probs = self.model.predict_proba(self._vectorize(state_features))[0]
        return {cls: float(p) for cls, p in zip(self.classes_, probs)}
