"""Tests for the action mapper.

Coverage uses the bot's real templated utterances (and their colliding variants) so the
rules are validated against the actual data, not idealized inputs.
"""

from __future__ import annotations

import pytest

from src.action_mapper import explain_action_mapping, map_bot_text_to_action
from src.action_space import DialogueAction


@pytest.mark.parametrize(
    "text, expected",
    [
        ("And what's your budget range for this?", DialogueAction.ASK_BUDGET),
        ("What type of property are you looking for - apartment or villa?",
         DialogueAction.ASK_PROPERTY_TYPE),
        ("Which location are you interested in?", DialogueAction.ASK_LOCATION),
        ("What's your timeline for buying?", DialogueAction.ASK_TIMELINE),
        ("Perfect, I'll set a reminder and call you back. Have a nice day.",
         DialogueAction.SCHEDULE_CALLBACK),
        ("No worries - when's a better time? I'll set a reminder to call back.",
         DialogueAction.SCHEDULE_CALLBACK),
        ("Based on this, would you like a specialist to contact you with options?",
         DialogueAction.ESCALATE_TO_HUMAN),
        ("Great - I can have someone get in touch with the details. Shall I?",
         DialogueAction.ESCALATE_TO_HUMAN),
        ("No problem at all. Have a nice day.", DialogueAction.POLITE_CLOSE),
        ("Understood. I'll leave it here then. Have a nice day.", DialogueAction.POLITE_CLOSE),
        ("So DAMAC Islands is a great option right now - would you like to know more?",
         DialogueAction.PITCH_PROJECT),
        ("Sure - it's ten percent to book, one percent a month, twenty-five on handover.",
         DialogueAction.PITCH_PROJECT),
        ("That's a fair concern, honestly. Let me explain how we're different.",
         DialogueAction.EXPLAIN_DIFFERENTIATION),
        ("Hi Rohan here - is this a good time to talk?",
         DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        ("Hello! This is Riya. Do you have a quick minute?",
         DialogueAction.GREET_OR_CHECK_AVAILABILITY),
        ("You filled out a form about property options, so I wanted to check in.",
         DialogueAction.FOLLOWUP_CONTEXT),
        ("Let me repeat that for you clearly.", DialogueAction.CLARIFY_OR_REPHRASE),
    ],
)
def test_common_utterances_map_correctly(text: str, expected: DialogueAction) -> None:
    assert map_bot_text_to_action(text) == expected


def test_unmatched_text_maps_to_unknown() -> None:
    assert map_bot_text_to_action("asdf qwerty zxcv") == DialogueAction.UNKNOWN
    assert map_bot_text_to_action("") == DialogueAction.UNKNOWN


def test_callback_outranks_close_suffix() -> None:
    # The trailing "Have a nice day." must not turn a callback into a POLITE_CLOSE.
    info = explain_action_mapping("Perfect, I'll set a reminder and call you back. Have a nice day.")
    assert info["action"] == DialogueAction.SCHEDULE_CALLBACK.value


def test_clean_utterance_is_high_confidence() -> None:
    info = explain_action_mapping("And what's your budget range for this?")
    assert info["action"] == DialogueAction.ASK_BUDGET.value
    assert info["confidence"] == "high"
    assert info["matched_rule"] == "ask_budget"


def test_colliding_utterance_is_low_confidence() -> None:
    # Two glued templates (property + budget) -> ambiguous -> low confidence.
    info = explain_action_mapping("What type of property are you lAnd what's your budget range for this?")
    assert info["confidence"] == "low"
    assert len(info["all_matches"]) >= 2


def test_explain_reports_unknown() -> None:
    info = explain_action_mapping("random gibberish here")
    assert info["action"] == DialogueAction.UNKNOWN.value
    assert info["matched_rule"] is None
    assert info["confidence"] == "low"
