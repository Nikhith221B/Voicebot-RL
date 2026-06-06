"""Tests for the proxy reward function.

These exercise the learning-core reward logic directly (no full stack), using the real
``configs/reward.yaml`` weights via the default config loader.
"""

from __future__ import annotations

from src.action_space import DialogueAction
from src.reward import RewardContext, get_default_reward_config, score_transition
from src.schemas import DialogueState


def _state(**overrides) -> DialogueState:
    base = dict(call_id="t", turn_number=2, bot_turn_count=1, customer_turn_count=1)
    base.update(overrides)
    return DialogueState(**base)


def test_repeated_question_is_penalized() -> None:
    state = _state()  # budget not known
    nxt = _state()
    reward, comp = score_transition(
        state,
        DialogueAction.ASK_BUDGET,
        nxt,
        call_context=RewardContext(previous_actions=[DialogueAction.ASK_BUDGET]),
    )
    assert "repeated_same_action" in comp
    assert "repeated_same_question" in comp
    assert reward < 0


def test_asked_known_slot_is_penalized() -> None:
    state = _state(has_budget=True)
    _, comp = score_transition(state, DialogueAction.ASK_BUDGET, state)
    assert "asked_known_slot" in comp
    assert comp["asked_known_slot"] < 0


def test_callback_after_busy_is_rewarded() -> None:
    state = _state(customer_said_busy=True)
    reward, comp = score_transition(state, DialogueAction.SCHEDULE_CALLBACK, state)
    assert "callback_after_busy_or_request" in comp
    assert reward > 0


def test_slot_fill_is_rewarded() -> None:
    state = _state(has_budget=False)
    nxt = _state(has_budget=True)
    _, comp = score_transition(state, DialogueAction.ASK_BUDGET, nxt)
    assert comp.get("slot_filled_budget", 0.0) > 0


def test_pitch_after_stop_contact_strongly_penalized() -> None:
    state = _state(customer_said_stop=True)
    reward, comp = score_transition(state, DialogueAction.PITCH_PROJECT, state)
    assert "pitch_after_stop_contact" in comp
    # Pitching after a stop request both pitches AND ignores the stop -> very negative.
    assert "ignored_stop_contact" in comp
    cfg = get_default_reward_config()
    assert comp["pitch_after_stop_contact"] == cfg.negative["pitch_after_stop_contact"]
    assert reward <= cfg.negative["pitch_after_stop_contact"]


def test_premature_escalation_is_penalized() -> None:
    state = _state()  # zero slots filled
    _, comp = score_transition(state, DialogueAction.ESCALATE_TO_HUMAN, state)
    assert "premature_escalation" in comp
    assert "escalation_after_qualification" not in comp


def test_escalation_after_qualification_is_rewarded() -> None:
    state = _state(has_budget=True, has_location=True)  # 2 slots == threshold
    reward, comp = score_transition(state, DialogueAction.ESCALATE_TO_HUMAN, state)
    assert "escalation_after_qualification" in comp
    assert "premature_escalation" not in comp
    assert reward > 0


def test_components_sum_to_total() -> None:
    state = _state(customer_said_stop=True)
    reward, comp = score_transition(state, DialogueAction.PITCH_PROJECT, state)
    assert abs(reward - sum(comp.values())) < 1e-9


def test_terminal_stop_ignored_penalty_only_when_done() -> None:
    state = _state(customer_said_stop=True)
    # Not done: no terminal stop_contact_ignored component.
    _, comp_open = score_transition(
        state, DialogueAction.POLITE_CLOSE, state,
        call_context=RewardContext(done=False, stop_contact_ignored=True),
    )
    assert "stop_contact_ignored" not in comp_open
    # Done: terminal penalty applies.
    _, comp_done = score_transition(
        state, DialogueAction.POLITE_CLOSE, state,
        call_context=RewardContext(done=True, stop_contact_ignored=True),
    )
    assert "stop_contact_ignored" in comp_done
