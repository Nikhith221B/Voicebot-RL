"""Customer-signal extraction and MDP state construction.

Before each bot action we build an interpretable state from the conversation so far.
The state is explicitly a **partial observation**: we never see the customer's true
intent, only noisy signals inferred from transcript text (English / Hindi / Hinglish,
with ASR noise). Everything here is deterministic and explainable.

Public API:
    * ``extract_customer_signals(text) -> CustomerSignals``
    * ``build_state_before_turn(call, turn_index, previous_actions) -> DialogueState``
    * ``state_to_features(state) -> dict[str, float | int | str]``
    * ``build_states_for_call(call) -> list[tuple[int, DialogueState]]`` (convenience:
      computes per-bot-turn states and the actions that precede them).
"""

from __future__ import annotations

import re

from src.action_mapper import map_bot_text_to_action
from src.action_space import SLOT_ASK_ACTIONS, DialogueAction
from src.schemas import (
    Call,
    ConversationStage,
    CustomerSignals,
    DialogueState,
    Speaker,
)
from src.text_utils import contains_any, detect_language_mode, normalize_text

# --------------------------------------------------------------------------------------
# Signal lexicons. Lowercased English plus Devanagari (Hindi) phrases observed in the
# data. Matched as substrings against normalized, lowercased text (lowercasing is a
# no-op for Devanagari). Kept as data, not code, so they are easy to audit and extend.
# --------------------------------------------------------------------------------------

_INTERESTED = (
    "go on", "tell me", "yes, go", "yes, tell", "sounds interesting", "interested",
    "बताइए", "बताइये", "हाँ जी", "हां जी", "yes please", "i want to know",
)
_NOT_INTERESTED = (
    "not interested", "no thanks", "no thank you", "don't want", "do not want",
    "not looking", "not for me", "नहीं चाहिए", "नहीं चाहिये", "मुझे नहीं चाहिए",
    "no need", "leave it",
)
_BUSY = (
    "not now", "no time", "busy", "abhi time nahi", "abhi nahi", "अभी टाइम नहीं",
    "अभी नहीं", "अभी समय नहीं", "in a meeting", "driving", "call me later",
)
_CALLBACK = (
    "call me later", "call later", "call back", "call me", "ring me", "phone me",
    "baad mein", "बाद में", "call me tomorrow", "call after", "callback",
)
_STOP_CONTACT = (
    "stop calling", "stop call", "don't call", "do not call", "stop contacting",
    "remove my number", "take me off", "leave me alone", "do not contact",
    "बंद कर", "बंद करो", "बकवास बंद", "मत करो", "call mat",
)
_PROPERTY_TYPE = (
    "apartment", "villa", "flat", "bhk", "plot", "house", "studio", "penthouse",
    "बीएचके", "फ्लैट", "विला", "मकान",
)
_LOCATION = (
    "sector", "gurgaon", "gurugram", "noida", "delhi", "golf course", "dwarka",
    "ghaziabad", "faridabad", "nagar", "extension", "phase ",
)
_TIMELINE = (
    "month", "year", "week", "tomorrow", "next ", "soon", "immediately", "within",
    "by end", "morning", "evening", "asap", "महीने", "साल", "हफ्ते", "after 10",
)
_CORRECTION = (
    "explain that again", "can you explain", "didn't understand", "did not understand",
    "don't understand", "what do you mean", "come again", "repeat", "what?",
    "i said", "no i meant", "that's not", "समझ में नहीं", "समझ नहीं", "matlab",
    "क्या मतलब", "samajh nahi",
)
_FRUSTRATION = (
    "foolish", "stupid", "nonsense", "rubbish", "waste of time", "irritating",
    "annoying", "useless", "shut up", "idiot", "बकवास", "बेवकूफ", "मूर्ख",
    "भरोसा नहीं", "don't trust", "do not trust",
)
_SKEPTICISM = (
    "everyone sells the same", "how are you different", "different from others",
    "not sure about this", "i'm not sure", "im not sure", "doubt", "भरोसा नहीं",
)
_POSITIVE = (
    "interesting", "sounds good", "great", "sure", "good", "nice", "perfect",
    "हाँ", "हां", "अच्छा", "ठीक है", "okay, that sounds",
)

# Amounts like "50 lakh", "1.2 crore", "30 lacs", "₹50,00,000", "around 80 lakhs".
_BUDGET_RE = re.compile(
    r"(₹|rs\.?\b|\binr\b)|"
    r"\b\d[\d,\.]*\s*(lakh|lakhs|lac|lacs|crore|crores|cr|k|thousand|million)\b|"
    r"\bबजट\b|\bलाख\b|\bकरोड़?\b",
    re.IGNORECASE,
)
# A question: explicit "?" or a leading interrogative (English or romanized Hindi).
_QUESTION_RE = re.compile(
    r"\?|^(what|who|why|when|where|how|which|is this|kya|kaise|kaun|kyun|kitna)\b",
    re.IGNORECASE,
)


def extract_customer_signals(text: str) -> CustomerSignals:
    """Infer interpretable signals from one customer utterance.

    All matching is substring/regex based and deterministic. Several signals may be
    true simultaneously. Returns an all-default :class:`CustomerSignals` for empty or
    purely non-linguistic input (e.g. ``"..."``).
    """
    norm = normalize_text(text)
    lower = norm.lower()
    language = detect_language_mode(norm)

    if not lower or lower in {"...", ".", "-"}:
        return CustomerSignals(language_mode=language)

    interested = contains_any(lower, _INTERESTED)
    not_interested = contains_any(lower, _NOT_INTERESTED)
    busy = contains_any(lower, _BUSY)
    callback_requested = contains_any(lower, _CALLBACK)
    stop_contact = contains_any(lower, _STOP_CONTACT)
    gave_property_type = contains_any(lower, _PROPERTY_TYPE)
    gave_location = contains_any(lower, _LOCATION)
    gave_timeline = contains_any(lower, _TIMELINE)
    gave_budget = bool(_BUDGET_RE.search(norm))
    asked_question = bool(_QUESTION_RE.search(norm))
    correction = contains_any(lower, _CORRECTION)
    frustration = contains_any(lower, _FRUSTRATION)
    skepticism = contains_any(lower, _SKEPTICISM)
    positive = contains_any(lower, _POSITIVE)

    negative_sentiment = frustration or not_interested or stop_contact or skepticism
    # A clearly negative utterance is not "positive" even if it trips a soft cue.
    positive_sentiment = positive and not negative_sentiment

    return CustomerSignals(
        interested=interested and not negative_sentiment,
        not_interested=not_interested,
        busy=busy,
        callback_requested=callback_requested,
        stop_contact=stop_contact,
        gave_property_type=gave_property_type,
        gave_location=gave_location,
        gave_budget=gave_budget,
        gave_timeline=gave_timeline,
        asked_question=asked_question,
        correction=correction,
        frustration=frustration,
        positive_sentiment=positive_sentiment,
        negative_sentiment=negative_sentiment,
        language_mode=language,
    )


def infer_conversation_stage(
    last_bot_action: DialogueAction | None,
    *,
    customer_said_stop: bool,
    customer_requested_callback: bool,
    customer_not_interested: bool,
    customer_frustrated: bool,
    customer_corrected_bot: bool,
) -> ConversationStage:
    """Assign a coarse conversation stage from the last action and customer state.

    Priority order (most decisive first): closing > callback/escalation > objection
    handling > pitching > qualification > opening.
    """
    a = last_bot_action
    if a in {DialogueAction.POLITE_CLOSE, DialogueAction.STOP_CONTACT} or customer_said_stop:
        return ConversationStage.CLOSING
    if (
        a in {DialogueAction.SCHEDULE_CALLBACK, DialogueAction.ESCALATE_TO_HUMAN}
        or customer_requested_callback
    ):
        return ConversationStage.CALLBACK_OR_ESCALATION
    if (
        customer_not_interested
        or customer_frustrated
        or customer_corrected_bot
        or a in {
            DialogueAction.EXPLAIN_DIFFERENTIATION,
            DialogueAction.CLARIFY_OR_REPHRASE,
            DialogueAction.CONFIRM_UNDERSTANDING,
        }
    ):
        return ConversationStage.OBJECTION_HANDLING
    if a is DialogueAction.PITCH_PROJECT:
        return ConversationStage.PITCHING
    if a in SLOT_ASK_ACTIONS:
        return ConversationStage.QUALIFICATION
    if a in {DialogueAction.GREET_OR_CHECK_AVAILABILITY, DialogueAction.FOLLOWUP_CONTEXT} or a is None:
        return ConversationStage.OPENING
    return ConversationStage.QUALIFICATION


def _trailing_run_length(actions: list[DialogueAction]) -> int:
    """Number of times the final action repeats consecutively at the tail."""
    if not actions:
        return 0
    last = actions[-1]
    count = 0
    for a in reversed(actions):
        if a == last:
            count += 1
        else:
            break
    return count


def _redundant_question_count(actions: list[DialogueAction]) -> int:
    """Number of duplicate slot-asking questions issued so far."""
    slots = [SLOT_ASK_ACTIONS[a] for a in actions if a in SLOT_ASK_ACTIONS]
    return len(slots) - len(set(slots))


def build_state_before_turn(
    call: Call, turn_index: int, previous_actions: list[DialogueAction]
) -> DialogueState:
    """Build the :class:`DialogueState` observed just before ``call.turns[turn_index]``.

    Args:
        call: The call (episode).
        turn_index: Index of the upcoming bot turn within ``call.turns``.
        previous_actions: Dialogue actions for every bot turn strictly before
            ``turn_index``, in order. Passed in so callers can reuse the mapping.

    Only information from turns ``[0, turn_index)`` is used, so the state never leaks
    the action or the future.
    """
    bot_turn_count = 0
    customer_turn_count = 0
    has = {"property_type": False, "location": False, "budget": False, "timeline": False}
    said_busy = requested_callback = not_interested = said_stop = False
    corrected = frustrated = showed_interest = False
    last_customer_signals: CustomerSignals | None = None

    for turn in call.turns[:turn_index]:
        if turn.speaker is Speaker.BOT:
            bot_turn_count += 1
            continue
        if turn.speaker is Speaker.CUSTOMER:
            customer_turn_count += 1
            sig = extract_customer_signals(turn.text)
            last_customer_signals = sig
            has["property_type"] |= sig.gave_property_type
            has["location"] |= sig.gave_location
            has["budget"] |= sig.gave_budget
            has["timeline"] |= sig.gave_timeline
            said_busy |= sig.busy
            requested_callback |= sig.callback_requested
            not_interested |= sig.not_interested
            said_stop |= sig.stop_contact
            corrected |= sig.correction
            frustrated |= sig.frustration
            showed_interest |= sig.interested

    last_bot_action = previous_actions[-1] if previous_actions else None
    stage = infer_conversation_stage(
        last_bot_action,
        customer_said_stop=said_stop,
        customer_requested_callback=requested_callback,
        customer_not_interested=not_interested,
        customer_frustrated=frustrated,
        customer_corrected_bot=corrected,
    )

    return DialogueState(
        call_id=call.call_id,
        turn_number=turn_index,
        bot_turn_count=bot_turn_count,
        customer_turn_count=customer_turn_count,
        last_bot_action=last_bot_action,
        conversation_stage=stage,
        has_property_type=has["property_type"],
        has_location=has["location"],
        has_budget=has["budget"],
        has_timeline=has["timeline"],
        customer_said_busy=said_busy,
        customer_requested_callback=requested_callback,
        customer_not_interested=not_interested,
        customer_said_stop=said_stop,
        customer_corrected_bot=corrected,
        customer_frustrated=frustrated,
        customer_showed_interest=showed_interest,
        repeated_action_count=_trailing_run_length(previous_actions),
        repeated_question_count=_redundant_question_count(previous_actions),
        last_customer_signals=last_customer_signals,
    )


def state_to_features(state: DialogueState) -> dict[str, float | int | str]:
    """Flatten a :class:`DialogueState` into a model-ready feature dict.

    Booleans become 0/1, enums become their string values, and ``None`` last-action is
    encoded as ``"NONE"``. The learners and evaluators consume this dict.
    """
    last_sig = state.last_customer_signals
    return {
        "turn_number": state.turn_number,
        "bot_turn_count": state.bot_turn_count,
        "customer_turn_count": state.customer_turn_count,
        "last_bot_action": state.last_bot_action.value if state.last_bot_action else "NONE",
        "conversation_stage": state.conversation_stage.value,
        "has_property_type": int(state.has_property_type),
        "has_location": int(state.has_location),
        "has_budget": int(state.has_budget),
        "has_timeline": int(state.has_timeline),
        "num_slots_filled": state.num_slots_filled(),
        "customer_said_busy": int(state.customer_said_busy),
        "customer_requested_callback": int(state.customer_requested_callback),
        "customer_not_interested": int(state.customer_not_interested),
        "customer_said_stop": int(state.customer_said_stop),
        "customer_corrected_bot": int(state.customer_corrected_bot),
        "customer_frustrated": int(state.customer_frustrated),
        "customer_showed_interest": int(state.customer_showed_interest),
        "repeated_action_count": state.repeated_action_count,
        "repeated_question_count": state.repeated_question_count,
        "last_customer_language": last_sig.language_mode if last_sig else "none",
        "last_customer_asked_question": int(last_sig.asked_question) if last_sig else 0,
        "last_customer_negative": int(last_sig.negative_sentiment) if last_sig else 0,
    }


def build_decision_points(
    call: Call,
) -> list[tuple[int, DialogueState, DialogueAction]]:
    """Build every bot decision point in a call.

    Returns ``(turn_index, state_before_turn, action_taken)`` for each bot turn,
    computing the preceding bot actions on the fly. This is the canonical per-turn
    view used by the transition builder.
    """
    results: list[tuple[int, DialogueState, DialogueAction]] = []
    previous_actions: list[DialogueAction] = []
    for idx, turn in enumerate(call.turns):
        if turn.speaker is not Speaker.BOT:
            continue
        state = build_state_before_turn(call, idx, previous_actions)
        action = map_bot_text_to_action(turn.text)
        results.append((idx, state, action))
        previous_actions.append(action)
    return results


def build_terminal_state(call: Call, actions: list[DialogueAction]) -> DialogueState:
    """Build the terminal state after the final bot turn (cumulative end-of-call view).

    Uses ``turn_index = len(call.turns)`` so it folds in the customer's response to the
    last bot action. Used as ``next_state`` for the terminal transition.
    """
    return build_state_before_turn(call, len(call.turns), actions)


def build_states_for_call(call: Call) -> list[tuple[int, DialogueState]]:
    """Build ``(turn_index, state)`` for every bot decision point in a call."""
    return [(idx, state) for idx, state, _ in build_decision_points(call)]
