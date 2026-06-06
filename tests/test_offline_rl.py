"""Tests for conservative Fitted Q Iteration."""

from __future__ import annotations

from src.action_space import DialogueAction
from src.offline_rl import FittedQIterationPolicy
from tests.conftest import lightweight_fqi
from src.schemas import Transition


def _t(
    stage: str,
    action: DialogueAction,
    reward: float,
    *,
    next_stage: str | None = None,
    done: bool = False,
    bot_turn_count: int = 1,
) -> Transition:
    return Transition(
        call_id="c",
        turn_index=0,
        action=action,
        reward=reward,
        state_features={"conversation_stage": stage, "bot_turn_count": bot_turn_count},
        next_state_features={"conversation_stage": next_stage or stage, "bot_turn_count": bot_turn_count + 1},
        done=done,
    )


def _dataset() -> list[Transition]:
    # In QUALIFICATION, ASK_BUDGET is clearly rewarded; ASK_LOCATION is penalized.
    data: list[Transition] = []
    for _ in range(20):
        data.append(_t("QUALIFICATION", DialogueAction.ASK_BUDGET, 1.0, done=True, bot_turn_count=0))
        data.append(_t("QUALIFICATION", DialogueAction.ASK_LOCATION, -1.0, done=True, bot_turn_count=0))
    return data


def test_fqi_trains_and_records_curve() -> None:
    fqi = lightweight_fqi(n_iterations=5, min_action_support=3).fit(_dataset())
    assert len(fqi.training_curve_) == 5
    assert all(s.bellman_delta >= 0 for s in fqi.training_curve_)


def test_fqi_prefers_higher_reward_action() -> None:
    fqi = lightweight_fqi(n_iterations=8, min_action_support=3).fit(_dataset())
    action = fqi.predict_action({"conversation_stage": "QUALIFICATION", "bot_turn_count": 0})
    assert action == DialogueAction.ASK_BUDGET


def test_fqi_only_returns_supported_actions() -> None:
    # ASK_TIMELINE never appears in the data, so it must never be recommended.
    fqi = lightweight_fqi(n_iterations=5, min_action_support=3).fit(_dataset())
    actions = fqi.predict_actions(
        [{"conversation_stage": "QUALIFICATION", "bot_turn_count": 0} for _ in range(5)]
    )
    assert DialogueAction.ASK_TIMELINE not in actions
    assert all(a.value in fqi.actions_ for a in actions)


def test_fqi_top_k_and_proba() -> None:
    fqi = lightweight_fqi(n_iterations=5, min_action_support=3).fit(_dataset())
    feats = {"conversation_stage": "QUALIFICATION", "bot_turn_count": 0}
    top = fqi.predict_top_k(feats, k=2)
    assert top[0][0] == DialogueAction.ASK_BUDGET
    proba = fqi.predict_proba(feats)
    assert abs(sum(proba.values()) - 1.0) < 1e-9


def test_fqi_default_n_jobs_is_one() -> None:
    assert FittedQIterationPolicy().n_jobs == 1


def test_fqi_batch_matches_single() -> None:
    fqi = lightweight_fqi(n_iterations=5, min_action_support=3).fit(_dataset())
    feats = {"conversation_stage": "QUALIFICATION", "bot_turn_count": 0}
    assert fqi.predict_actions([feats])[0] == fqi.predict_action(feats)
