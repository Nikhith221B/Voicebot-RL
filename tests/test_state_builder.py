"""Tests for customer-signal extraction and state building."""

from __future__ import annotations

from src.action_space import DialogueAction
from src.schemas import Call, ConversationStage, Speaker, Turn
from src.state_builder import (
    build_state_before_turn,
    build_states_for_call,
    extract_customer_signals,
    state_to_features,
)


def _turn(index: int, speaker: Speaker, text: str) -> Turn:
    return Turn(index=index, speaker=speaker, text=text)


# --- Customer-signal extraction --------------------------------------------------------


def test_signals_busy_and_callback() -> None:
    sig = extract_customer_signals("Not now, call me later.")
    assert sig.busy is True
    assert sig.callback_requested is True


def test_signals_stop_contact_english_and_hindi() -> None:
    assert extract_customer_signals("Stop calling me.").stop_contact is True
    hi = extract_customer_signals("बकवास बंद कर।")
    assert hi.stop_contact is True
    assert hi.frustration is True
    assert hi.language_mode == "hindi"


def test_signals_slots() -> None:
    assert extract_customer_signals("I want a 3 BHK apartment").gave_property_type is True
    assert extract_customer_signals("Somewhere in Sector 65").gave_location is True
    assert extract_customer_signals("My budget is around 80 lakhs").gave_budget is True
    assert extract_customer_signals("Looking to buy in 3 months").gave_timeline is True


def test_signals_question_and_correction() -> None:
    sig = extract_customer_signals("What? Can you explain that again?")
    assert sig.asked_question is True
    assert sig.correction is True


def test_signals_skepticism_is_negative_not_positive() -> None:
    sig = extract_customer_signals("Everyone sells the same thing.")
    assert sig.negative_sentiment is True
    assert sig.positive_sentiment is False


def test_signals_empty_or_silence() -> None:
    sig = extract_customer_signals("...")
    assert sig.gave_any_slot() is False
    assert sig.negative_sentiment is False


# --- State construction ----------------------------------------------------------------


def _sample_call() -> Call:
    # bot, customer(gives property), bot, customer(busy+callback), bot
    return Call(
        call_id="c1",
        turns=[
            _turn(0, Speaker.BOT, "Hi Rohan here - is this a good time to talk?"),
            _turn(1, Speaker.CUSTOMER, "I want a villa"),
            _turn(2, Speaker.BOT, "And what's your budget range for this?"),
            _turn(3, Speaker.CUSTOMER, "Not now, call me later."),
            _turn(4, Speaker.BOT, "No worries - when's a better time? I'll set a reminder to call back."),
        ],
    )


def test_state_before_first_turn_is_opening() -> None:
    call = _sample_call()
    state = build_state_before_turn(call, turn_index=0, previous_actions=[])
    assert state.last_bot_action is None
    assert state.conversation_stage is ConversationStage.OPENING
    assert state.bot_turn_count == 0
    assert state.customer_turn_count == 0
    assert state.num_slots_filled() == 0


def test_state_accumulates_slot_and_last_action() -> None:
    call = _sample_call()
    state = build_state_before_turn(
        call, turn_index=2, previous_actions=[DialogueAction.GREET_OR_CHECK_AVAILABILITY]
    )
    assert state.has_property_type is True
    assert state.last_bot_action is DialogueAction.GREET_OR_CHECK_AVAILABILITY
    assert state.bot_turn_count == 1
    assert state.customer_turn_count == 1


def test_state_busy_callback_sets_stage() -> None:
    call = _sample_call()
    state = build_state_before_turn(
        call,
        turn_index=4,
        previous_actions=[DialogueAction.GREET_OR_CHECK_AVAILABILITY, DialogueAction.ASK_BUDGET],
    )
    assert state.customer_said_busy is True
    assert state.customer_requested_callback is True
    assert state.conversation_stage is ConversationStage.CALLBACK_OR_ESCALATION


def test_repeated_action_and_question_counts() -> None:
    actions = [
        DialogueAction.ASK_BUDGET,
        DialogueAction.ASK_BUDGET,
        DialogueAction.ASK_BUDGET,
    ]
    call = _sample_call()
    state = build_state_before_turn(call, turn_index=4, previous_actions=actions)
    assert state.repeated_action_count == 3  # trailing run of ASK_BUDGET
    assert state.repeated_question_count == 2  # 3 budget asks -> 2 redundant


def test_build_states_for_call_one_per_bot_turn_and_no_leak() -> None:
    call = _sample_call()
    states = build_states_for_call(call)
    assert len(states) == call.n_bot_turns == 3
    # The state for the first bot turn must not know the property slot yet.
    first_idx, first_state = states[0]
    assert first_idx == 0
    assert first_state.has_property_type is False
    # By the third bot turn (idx 4), property is known from turn 1.
    assert states[-1][1].has_property_type is True


def test_state_to_features_schema_is_complete() -> None:
    call = _sample_call()
    _, state = build_states_for_call(call)[0]
    feats = state_to_features(state)
    required = {
        "turn_number", "bot_turn_count", "customer_turn_count", "last_bot_action",
        "conversation_stage", "has_property_type", "has_location", "has_budget",
        "has_timeline", "num_slots_filled", "customer_said_busy",
        "customer_requested_callback", "customer_not_interested", "customer_said_stop",
        "customer_corrected_bot", "customer_frustrated", "customer_showed_interest",
        "repeated_action_count", "repeated_question_count", "last_customer_language",
        "last_customer_asked_question", "last_customer_negative",
    }
    assert set(feats.keys()) == required
    assert feats["last_bot_action"] == "NONE"  # first decision point
