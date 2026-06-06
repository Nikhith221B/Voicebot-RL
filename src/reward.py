"""Composite, explainable proxy reward.

The dataset has no labels, outcomes, or sentiment. The reward is therefore a **proxy**
constructed from transcript-derived signals — it encodes assumptions about what "good"
dialogue behaviour looks like, not ground truth. Every reward is returned **with its
component breakdown**, never as a single opaque scalar, and the component weights live
in ``configs/reward.yaml`` (no magic numbers in code) so a human can audit and tune
them.

Public API:
    * ``RewardConfig`` / ``load_reward_config`` / ``get_default_reward_config``
    * ``RewardContext`` — per-transition context (done flag, prior actions, call-level
      stop-ignored flag).
    * ``score_transition(state, action, next_state, current_turn, next_customer_turn,
      call_context, *, config) -> tuple[float, dict]``

Credit-assignment note:
    Reward is assigned at the **bot turn** that took the action, using the immediate
    next state (the customer's response) for per-turn signals and a terminal bonus on
    the final decision for call-level outcomes. This is a deliberate, defensible
    simplification of credit assignment; the discount factor in offline RL propagates
    delayed consequences back to earlier turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from src.action_space import SLOT_ASK_ACTIONS, DialogueAction
from src.schemas import DialogueState, Turn

DEFAULT_REWARD_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "reward.yaml"

# Slot -> the state attribute and the reward-component name for filling it.
_SLOTS = ("budget", "location", "property_type", "timeline")


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and thresholds, loaded from ``configs/reward.yaml``."""

    positive: dict[str, float]
    negative: dict[str, float]
    terminal: dict[str, float]
    thresholds: dict[str, float]

    @property
    def min_slots_for_qualification(self) -> int:
        return int(self.thresholds.get("min_slots_for_qualification", 2))

    @property
    def long_call_turn_threshold(self) -> int:
        return int(self.thresholds.get("long_call_turn_threshold", 8))


def load_reward_config(path: Path | str = DEFAULT_REWARD_CONFIG_PATH) -> RewardConfig:
    """Load and validate the reward configuration from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return RewardConfig(
        positive=dict(raw.get("positive", {})),
        negative=dict(raw.get("negative", {})),
        terminal=dict(raw.get("terminal", {})),
        thresholds=dict(raw.get("thresholds", {})),
    )


@lru_cache(maxsize=1)
def get_default_reward_config() -> RewardConfig:
    """Return the cached default reward config (from the packaged YAML)."""
    return load_reward_config(DEFAULT_REWARD_CONFIG_PATH)


@dataclass
class RewardContext:
    """Per-transition context the reward needs beyond the (state, action, next_state)."""

    done: bool = False
    previous_actions: list[DialogueAction] = field(default_factory=list)
    # Call-level: a customer stop request was ignored somewhere in this call. Only
    # applied to the terminal transition so the penalty is charged once.
    stop_contact_ignored: bool = False


def score_transition(
    state: DialogueState,
    action: DialogueAction,
    next_state: DialogueState,
    current_turn: Turn | None = None,
    next_customer_turn: Turn | None = None,
    call_context: RewardContext | None = None,
    *,
    config: RewardConfig | None = None,
) -> tuple[float, dict[str, float]]:
    """Score a single transition, returning ``(total_reward, components)``.

    ``components`` contains only the signals that actually fired, each mapped to its
    signed contribution from the config; they sum to ``total_reward``.
    """
    cfg = config or get_default_reward_config()
    ctx = call_context or RewardContext()
    pos, neg, term = cfg.positive, cfg.negative, cfg.terminal
    components: dict[str, float] = {}

    def add(bucket: dict[str, float], name: str) -> None:
        weight = float(bucket.get(name, 0.0))
        if weight != 0.0:
            components[name] = components.get(name, 0.0) + weight

    prev_actions = ctx.previous_actions
    slot_of_action = SLOT_ASK_ACTIONS.get(action)  # e.g. ASK_BUDGET -> "budget"

    # --- Positive: newly filled slots (the response after this action supplied them) --
    for slot in _SLOTS:
        if getattr(next_state, f"has_{slot}") and not getattr(state, f"has_{slot}"):
            add(pos, f"slot_filled_{slot}")

    # --- Positive: well-timed pivots ------------------------------------------------
    if action is DialogueAction.SCHEDULE_CALLBACK and (
        state.customer_said_busy or state.customer_requested_callback
    ):
        add(pos, "callback_after_busy_or_request")

    if action in {DialogueAction.CLARIFY_OR_REPHRASE, DialogueAction.CONFIRM_UNDERSTANDING} and (
        state.customer_corrected_bot
        or (state.last_customer_signals is not None and state.last_customer_signals.correction)
    ):
        add(pos, "clarification_after_correction")

    if (
        action is DialogueAction.ESCALATE_TO_HUMAN
        and state.num_slots_filled() >= cfg.min_slots_for_qualification
    ):
        add(pos, "escalation_after_qualification")

    if action is DialogueAction.POLITE_CLOSE and (
        state.customer_not_interested or state.customer_said_stop
    ):
        add(pos, "polite_close_after_no_interest_or_stop")

    # --- Negative: repetition and ignoring the customer -----------------------------
    if prev_actions and action == prev_actions[-1]:
        add(neg, "repeated_same_action")

    if slot_of_action is not None and action in prev_actions:
        add(neg, "repeated_same_question")

    if slot_of_action is not None and getattr(state, f"has_{slot_of_action}"):
        add(neg, "asked_known_slot")

    if action is DialogueAction.PITCH_PROJECT and state.customer_not_interested:
        add(neg, "pitch_after_not_interested")

    if action is DialogueAction.PITCH_PROJECT and state.customer_said_stop:
        add(neg, "pitch_after_stop_contact")

    if (
        action is DialogueAction.ESCALATE_TO_HUMAN
        and state.num_slots_filled() < cfg.min_slots_for_qualification
    ):
        add(neg, "premature_escalation")

    interested_signal = state.customer_showed_interest or (
        state.last_customer_signals is not None and state.last_customer_signals.asked_question
    )
    if (
        action is DialogueAction.POLITE_CLOSE
        and interested_signal
        and not state.customer_not_interested
        and not state.customer_said_stop
    ):
        add(neg, "premature_close_with_interest")

    if state.customer_said_stop and action not in {
        DialogueAction.STOP_CONTACT,
        DialogueAction.POLITE_CLOSE,
    }:
        add(neg, "ignored_stop_contact")

    if state.bot_turn_count >= cfg.long_call_turn_threshold and state.num_slots_filled() == 0:
        add(neg, "long_call_no_progress")

    # --- Terminal (call-level) reward, charged on the final decision -----------------
    if ctx.done:
        if next_state.num_slots_filled() >= cfg.min_slots_for_qualification and not (
            next_state.customer_said_stop
        ):
            add(term, "successful_qualified_call")

        if action is DialogueAction.SCHEDULE_CALLBACK and (
            state.customer_said_busy or state.customer_requested_callback
        ):
            add(term, "callback_success")

        if (
            (next_state.customer_not_interested or next_state.customer_frustrated)
            and next_state.num_slots_filled() == 0
            and action not in {DialogueAction.SCHEDULE_CALLBACK, DialogueAction.ESCALATE_TO_HUMAN}
        ):
            add(term, "unresolved_negative_end")

        if ctx.stop_contact_ignored:
            add(term, "stop_contact_ignored")

    total = float(sum(components.values()))
    return total, components
