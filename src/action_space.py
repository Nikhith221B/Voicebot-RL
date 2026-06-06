"""The discrete dialogue-act action space.

The bot's real output is free-form language, but we deliberately do **not** model the
action as text. A finite, inspectable set of dialogue acts keeps the action space
small enough for reliable offline evaluation, makes the policy auditable, and lets a
separate template layer map an act to a safe utterance.

Defines:
    * ``DialogueAction`` — the enum of acts, including ``UNKNOWN`` for bot turns that
      cannot be confidently mapped.
    * convenience groupings used by later phases (slot-asking actions, terminal
      actions, the per-action slot mapping).
"""

from __future__ import annotations

from enum import Enum


class DialogueAction(str, Enum):
    """A single, discrete dialogue act the policy can choose.

    ``str``-valued so the enum serializes cleanly to JSON / CSV / Parquet.
    """

    GREET_OR_CHECK_AVAILABILITY = "GREET_OR_CHECK_AVAILABILITY"
    FOLLOWUP_CONTEXT = "FOLLOWUP_CONTEXT"
    ASK_PROPERTY_TYPE = "ASK_PROPERTY_TYPE"
    ASK_LOCATION = "ASK_LOCATION"
    ASK_BUDGET = "ASK_BUDGET"
    ASK_TIMELINE = "ASK_TIMELINE"
    PITCH_PROJECT = "PITCH_PROJECT"
    EXPLAIN_DIFFERENTIATION = "EXPLAIN_DIFFERENTIATION"
    CLARIFY_OR_REPHRASE = "CLARIFY_OR_REPHRASE"
    CONFIRM_UNDERSTANDING = "CONFIRM_UNDERSTANDING"
    SCHEDULE_CALLBACK = "SCHEDULE_CALLBACK"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    POLITE_CLOSE = "POLITE_CLOSE"
    STOP_CONTACT = "STOP_CONTACT"
    UNKNOWN = "UNKNOWN"


#: All actions in declaration order.
ALL_ACTIONS: list[DialogueAction] = list(DialogueAction)

#: Actions that are real, choosable acts (everything except the catch-all UNKNOWN).
KNOWN_ACTIONS: list[DialogueAction] = [a for a in DialogueAction if a is not DialogueAction.UNKNOWN]

#: Slot-asking actions, mapped to the qualification slot they request. Used by the
#: reward function (penalize re-asking a known slot) and the safety layer.
SLOT_ASK_ACTIONS: dict[DialogueAction, str] = {
    DialogueAction.ASK_PROPERTY_TYPE: "property_type",
    DialogueAction.ASK_LOCATION: "location",
    DialogueAction.ASK_BUDGET: "budget",
    DialogueAction.ASK_TIMELINE: "timeline",
}

#: Actions that typically end the call (terminal acts).
TERMINAL_ACTIONS: set[DialogueAction] = {
    DialogueAction.POLITE_CLOSE,
    DialogueAction.STOP_CONTACT,
}
