"""Build offline RL transitions from parsed calls.

Converts each call (episode) into a sequence of ``(state, action, reward, next_state,
done)`` tuples — one transition per bot turn — which is the experience the offline
learners and evaluators consume.

Public API:
    * ``build_transitions(calls, *, config) -> list[Transition]``
    * ``transitions_to_dataframe(transitions) -> pd.DataFrame`` (flat, Parquet-ready)
    * ``reward_component_summary(transitions) -> pd.DataFrame``

Design notes:
    * ``next_state`` is the state before the next bot turn, or the terminal state for
      the final decision (``done=True``).
    * Bootstrap resampling later happens at the **call** level, so every transition
      keeps its ``call_id``.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from src.action_space import DialogueAction
from src.reward import RewardConfig, RewardContext, get_default_reward_config, score_transition
from src.schemas import Call, Speaker, Transition
from src.state_builder import build_decision_points, build_terminal_state, state_to_features

_CLOSING_ACTIONS = {DialogueAction.STOP_CONTACT, DialogueAction.POLITE_CLOSE}


def _next_customer_turn(call: Call, after_index: int):
    """Return the first customer turn after ``after_index``, or ``None``."""
    for turn in call.turns[after_index + 1 :]:
        if turn.speaker is Speaker.CUSTOMER:
            return turn
    return None


def _stop_contact_ignored(decision_points) -> bool:
    """True if the customer asked to stop but a later bot action ignored that."""
    return any(
        state.customer_said_stop and action not in _CLOSING_ACTIONS
        for _, state, action in decision_points
    )


def build_transitions(
    calls: list[Call], *, config: RewardConfig | None = None
) -> list[Transition]:
    """Build one :class:`Transition` per bot turn across all calls."""
    cfg = config or get_default_reward_config()
    transitions: list[Transition] = []

    for call in calls:
        decision_points = build_decision_points(call)
        if not decision_points:
            continue

        all_actions = [action for _, _, action in decision_points]
        terminal_state = build_terminal_state(call, all_actions)
        stop_ignored = _stop_contact_ignored(decision_points)
        n = len(decision_points)

        for i, (turn_index, state, action) in enumerate(decision_points):
            done = i == n - 1
            next_state = terminal_state if done else decision_points[i + 1][1]
            ctx = RewardContext(
                done=done,
                previous_actions=all_actions[:i],
                stop_contact_ignored=stop_ignored if done else False,
            )
            reward, components = score_transition(
                state,
                action,
                next_state,
                current_turn=call.turns[turn_index],
                next_customer_turn=_next_customer_turn(call, turn_index),
                call_context=ctx,
                config=cfg,
            )
            transitions.append(
                Transition(
                    call_id=call.call_id,
                    turn_index=turn_index,
                    action=action,
                    reward=reward,
                    reward_components=components,
                    state_features=state_to_features(state),
                    next_state_features=state_to_features(next_state),
                    done=done,
                )
            )
    return transitions


def transitions_to_dataframe(transitions: list[Transition]) -> pd.DataFrame:
    """Flatten transitions into a Parquet-ready table.

    State features are prefixed ``state_`` / ``next_``; reward components are prefixed
    ``rc_`` (missing components fill to 0.0, since a non-triggered component is 0).
    """
    rows: list[dict] = []
    for t in transitions:
        row: dict[str, object] = {
            "call_id": t.call_id,
            "turn_index": t.turn_index,
            "action": t.action.value,
            "reward": t.reward,
            "done": t.done,
        }
        row.update({f"state_{k}": v for k, v in t.state_features.items()})
        row.update({f"next_{k}": v for k, v in t.next_state_features.items()})
        row.update({f"rc_{k}": v for k, v in t.reward_components.items()})
        rows.append(row)

    df = pd.DataFrame(rows)
    rc_cols = [c for c in df.columns if c.startswith("rc_")]
    if rc_cols:
        df[rc_cols] = df[rc_cols].fillna(0.0)
    return df


def reward_component_summary(transitions: list[Transition]) -> pd.DataFrame:
    """Aggregate reward components across all transitions for auditing."""
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for t in transitions:
        for name, value in t.reward_components.items():
            totals[name] += value
            counts[name] += 1

    rows = [
        {
            "component": name,
            "times_triggered": counts[name],
            "total_reward": round(totals[name], 4),
            "mean_when_triggered": round(totals[name] / counts[name], 4) if counts[name] else 0.0,
        }
        for name in sorted(totals, key=lambda k: abs(totals[k]), reverse=True)
    ]
    return pd.DataFrame(rows, columns=["component", "times_triggered", "total_reward", "mean_when_triggered"])
