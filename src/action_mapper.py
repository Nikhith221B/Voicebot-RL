"""Map historical bot utterances to discrete dialogue acts.

Turns the free-form bot text in the logs into the ``DialogueAction`` the behaviour
policy effectively took — this is what makes the logged data usable as offline RL
experience. The mapping is deterministic and rule-based (keyword/phrase matching) so
every label can be explained and defended; there is no opaque classifier deciding what
the bot did.

How matching works:
    * Each :class:`Rule` owns a set of distinctive phrases and a base confidence.
    * ``RULES`` is ordered by **priority** (most decisive intent first). The chosen
      action is the highest-priority rule that matches.
    * Confidence is downgraded to ``"low"`` when the utterance matches rules for two or
      more *different* actions — which is exactly the signature of the dataset's
      "colliding" bot utterances (two templates glued together). This keeps ambiguity
      visible instead of hiding it.

Design notes specific to this dataset:
    * Many templates share a generic ``"Have a nice day."`` suffix, so ``POLITE_CLOSE``
      keys off distinctive close phrases (``"no problem at all"``, ``"leave it here"``,
      ``"not interested right now, that's fine"``) rather than the suffix.
    * Callback and escalation outrank closing, because a callback/handoff utterance
      that also says "have a nice day" is a callback/escalation, not a plain close.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.action_space import DialogueAction
from src.text_utils import find_keyword_matches, normalize_text

Confidence = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class Rule:
    """A single mapping rule: if any phrase matches, the action is a candidate."""

    action: DialogueAction
    keywords: tuple[str, ...]
    base_confidence: Confidence = "high"
    name: str = ""

    def matches(self, normalized_lower_text: str) -> list[str]:
        """Return the keywords from this rule that appear in the (lowercased) text."""
        return find_keyword_matches(normalized_lower_text, self.keywords)


# Rules in PRIORITY order: the first matching rule wins. Decisive intents (stop,
# callback, escalation, slot asks) come before softer ones (pitch, explain, clarify),
# and boilerplate (greeting, follow-up, close) comes last.
RULES: tuple[Rule, ...] = (
    Rule(
        DialogueAction.STOP_CONTACT,
        keywords=(
            "remove you from our list",
            "won't call again",
            "will not call again",
            "stop contacting you",
            "take you off our list",
            "won't contact you again",
        ),
        name="stop_contact_phrases",
    ),
    Rule(
        DialogueAction.SCHEDULE_CALLBACK,
        keywords=(
            "call you back",
            "call back",
            "set a reminder",
            "when's a better time",
            "when is a better time",
            "better time to call",
            "when suits you",
            "i'll call you back at a better time",
            "baad mein call",  # hinglish: "call later"
        ),
        name="callback_phrases",
    ),
    Rule(
        DialogueAction.ESCALATE_TO_HUMAN,
        keywords=(
            "someone in touch",
            "someone get in touch",
            "get someone in touch",
            "get in touch with the details",
            "have someone get in touch",
            "specialist to contact",
            "specialist",
            "connect you with",
            "transfer you to",
        ),
        name="escalation_phrases",
    ),
    Rule(
        DialogueAction.ASK_BUDGET,
        keywords=("budget", "price range", "how much are you looking to spend"),
        name="ask_budget",
    ),
    Rule(
        DialogueAction.ASK_TIMELINE,
        keywords=("timeline", "when are you looking to buy", "how soon", "time frame"),
        name="ask_timeline",
    ),
    Rule(
        DialogueAction.ASK_PROPERTY_TYPE,
        keywords=("type of property", "apartment or villa", "apartment or a villa"),
        name="ask_property_type",
    ),
    Rule(
        DialogueAction.ASK_LOCATION,
        keywords=(
            "which location",
            "location are you interested",
            "which area",
            "preferred location",
        ),
        name="ask_location",
    ),
    Rule(
        DialogueAction.PITCH_PROJECT,
        keywords=(
            "great option right now",
            "would you like to know more",
            "strong option",
            "really strong option on this corridor",
            "ten percent to book",
            "percent a month",
            "on handover",
            "interested?",
        ),
        name="pitch_project",
    ),
    Rule(
        DialogueAction.EXPLAIN_DIFFERENTIATION,
        keywords=(
            "how we're different",
            "completely different",
            "different from the others",
            "understand the skepticism",
            "fair concern",
            "fair point",
        ),
        name="explain_differentiation",
    ),
    Rule(
        DialogueAction.CLARIFY_OR_REPHRASE,
        keywords=(
            "let me repeat",
            "repeat that for you",
            "let me say that again",
            "let's move on",
            "not really an issue",
        ),
        base_confidence="medium",
        name="clarify_or_rephrase",
    ),
    Rule(
        DialogueAction.CONFIRM_UNDERSTANDING,
        keywords=(
            "just to confirm",
            "so you're saying",
            "did i get that right",
            "to make sure i understood",
            "let me confirm",
        ),
        base_confidence="medium",
        name="confirm_understanding",
    ),
    Rule(
        DialogueAction.FOLLOWUP_CONTEXT,
        keywords=(
            "filled out a form",
            "following up",
            "shown interest",
            "wanted to check in",
            "earlier shown interest",
        ),
        name="followup_context",
    ),
    Rule(
        DialogueAction.GREET_OR_CHECK_AVAILABILITY,
        keywords=(
            "is this a good time",
            "good time to talk",
            "quick minute",
            "do you have a minute",
            "do you have a quick minute",
        ),
        name="greet_or_check_availability",
    ),
    Rule(
        DialogueAction.POLITE_CLOSE,
        keywords=(
            "no problem at all",
            "leave it here",
            "not interested right now, that's fine",
            "if you're not interested right now",
        ),
        name="polite_close",
    ),
)


def _matching_rules(text: str) -> list[Rule]:
    """Return rules that match the text, in priority (declaration) order."""
    norm = normalize_text(text).lower()
    if not norm:
        return []
    return [rule for rule in RULES if rule.matches(norm)]


def map_bot_text_to_action(text: str) -> DialogueAction:
    """Map a single bot utterance to a :class:`DialogueAction`.

    Returns the highest-priority matching action, or ``UNKNOWN`` if nothing matches.
    """
    matches = _matching_rules(text)
    return matches[0].action if matches else DialogueAction.UNKNOWN


def explain_action_mapping(text: str) -> dict:
    """Explain how ``text`` was mapped, for auditing.

    Returns a dict with:
        * ``action``        — the chosen :class:`DialogueAction` (its string value),
        * ``matched_rule``  — the name of the winning rule (or ``None``),
        * ``confidence``    — ``"high"`` / ``"medium"`` / ``"low"``,
        * ``all_matches``   — every rule name that matched (collision diagnostics),
        * ``matched_keywords`` — the keywords that fired for the winning rule.
    """
    matches = _matching_rules(text)
    if not matches:
        return {
            "action": DialogueAction.UNKNOWN.value,
            "matched_rule": None,
            "confidence": "low",
            "all_matches": [],
            "matched_keywords": [],
        }

    winner = matches[0]
    distinct_actions = {m.action for m in matches}
    # Two or more *different* actions matched -> ambiguous (a colliding utterance).
    confidence: Confidence = "low" if len(distinct_actions) >= 2 else winner.base_confidence

    norm = normalize_text(text).lower()
    return {
        "action": winner.action.value,
        "matched_rule": winner.name,
        "confidence": confidence,
        "all_matches": [m.name for m in matches],
        "matched_keywords": winner.matches(norm),
    }
