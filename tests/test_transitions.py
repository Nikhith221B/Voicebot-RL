"""Tests for the transition builder."""

from __future__ import annotations

from src.schemas import Call, Speaker, Turn
from src.transitions import (
    build_transitions,
    reward_component_summary,
    transitions_to_dataframe,
)


def _turn(i: int, speaker: Speaker, text: str) -> Turn:
    return Turn(index=i, speaker=speaker, text=text)


def _call() -> Call:
    return Call(
        call_id="c1",
        turns=[
            _turn(0, Speaker.BOT, "Hi Rohan here - is this a good time to talk?"),
            _turn(1, Speaker.CUSTOMER, "I want a 3 BHK apartment in Sector 65"),
            _turn(2, Speaker.BOT, "And what's your budget range for this?"),
            _turn(3, Speaker.CUSTOMER, "Around 80 lakhs"),
            _turn(4, Speaker.BOT, "No problem at all. Have a nice day."),
        ],
    )


def test_build_transitions_one_per_bot_turn() -> None:
    transitions = build_transitions([_call()])
    assert len(transitions) == 3  # three bot turns
    assert all(t.call_id == "c1" for t in transitions)
    assert [t.turn_index for t in transitions] == [0, 2, 4]


def test_only_last_transition_is_done() -> None:
    transitions = build_transitions([_call()])
    assert [t.done for t in transitions] == [False, False, True]


def test_transition_has_required_fields() -> None:
    t = build_transitions([_call()])[0]
    assert t.state_features  # non-empty
    assert t.next_state_features
    assert isinstance(t.reward, float)
    assert isinstance(t.reward_components, dict)


def test_dataframe_is_flat_and_complete() -> None:
    df = transitions_to_dataframe(build_transitions([_call()]))
    assert len(df) == 3
    for col in ("call_id", "turn_index", "action", "reward", "done"):
        assert col in df.columns
    assert any(c.startswith("state_") for c in df.columns)
    assert any(c.startswith("next_") for c in df.columns)
    # No NaNs left in reward-component columns.
    rc_cols = [c for c in df.columns if c.startswith("rc_")]
    if rc_cols:
        assert not df[rc_cols].isna().any().any()


def test_reward_component_summary_columns() -> None:
    summary = reward_component_summary(build_transitions([_call()]))
    assert list(summary.columns) == [
        "component", "times_triggered", "total_reward", "mean_when_triggered",
    ]
