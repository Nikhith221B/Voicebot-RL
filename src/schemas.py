"""Typed data models shared across the pipeline.

This module is the single source of truth for the structured objects that flow between
stages. Models are Pydantic v2 ``BaseModel`` subclasses so they are typed, validated,
and trivially serialized to JSON / JSONL.

Core models:
    * ``Speaker``            — who produced a turn (BOT / CUSTOMER / UNKNOWN).
    * ``Turn``               — one utterance: speaker, text, timestamp, order index.
    * ``Call``               — one episode: call_id + ordered list of ``Turn``.
    * ``ParsedDatasetStats`` — corpus-level counts (calls, turns, bot/customer turns).

Also defines ``CustomerSignals``, ``DialogueState``, and ``Transition`` for the MDP.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from src.action_space import DialogueAction


class Speaker(str, Enum):
    """The party that produced a turn.

    ``UNKNOWN`` is kept rather than dropped so parsing stays lossless and defensive:
    an unrecognized speaker label is surfaced for inspection instead of silently
    discarded.
    """

    BOT = "BOT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


class Turn(BaseModel):
    """A single utterance within a call.

    Attributes:
        index: 0-based position in the call, in **log order** (the order the lines
            appear in the transcript). We deliberately do not re-sort by timestamp:
            out-of-order timestamps (barge-ins) are meaningful signal in this dataset.
        speaker: Normalized speaker (BOT / CUSTOMER / UNKNOWN).
        text: Cleaned utterance text (whitespace-normalized). May still contain ASR
            noise and code-switching by design.
        timestamp: Parsed UTC timestamp if available, else ``None``.
        speaker_label: The raw speaker label as it appeared in the file.
        raw_line: The original line, retained for debugging/auditing.
    """

    index: int
    speaker: Speaker
    text: str
    timestamp: datetime | None = None
    speaker_label: str = ""
    raw_line: str = ""


class Call(BaseModel):
    """One phone call = one RL episode.

    Attributes:
        call_id: Stable identifier, derived from the filename stem.
        turns: Turns in log order.
        source_file: Original file path (for traceability).
        declared_message_count: Message count declared in the file footer, if present
            (used only as a soft cross-check, never as ground truth).
        parse_warnings: Non-fatal issues encountered while parsing this call.
    """

    call_id: str
    turns: list[Turn] = Field(default_factory=list)
    source_file: str | None = None
    declared_message_count: int | None = None
    parse_warnings: list[str] = Field(default_factory=list)

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def n_bot_turns(self) -> int:
        return sum(1 for t in self.turns if t.speaker is Speaker.BOT)

    @property
    def n_customer_turns(self) -> int:
        return sum(1 for t in self.turns if t.speaker is Speaker.CUSTOMER)

    @property
    def n_unknown_turns(self) -> int:
        return sum(1 for t in self.turns if t.speaker is Speaker.UNKNOWN)

    def bot_turns(self) -> list[Turn]:
        """Return only the bot turns (the decision points of the MDP)."""
        return [t for t in self.turns if t.speaker is Speaker.BOT]


class ParsedDatasetStats(BaseModel):
    """Corpus-level parsing statistics, used for the run summary."""

    n_files: int = 0
    n_parsed_calls: int = 0
    n_failed_files: int = 0
    n_empty_calls: int = 0
    n_turns: int = 0
    n_bot_turns: int = 0
    n_customer_turns: int = 0
    n_unknown_turns: int = 0
    avg_turns_per_call: float = 0.0

    @classmethod
    def from_calls(
        cls,
        calls: list[Call],
        *,
        n_files: int,
        n_failed_files: int,
    ) -> "ParsedDatasetStats":
        """Aggregate parsing statistics from a list of parsed calls."""
        n_turns = sum(c.n_turns for c in calls)
        n_parsed = len(calls)
        return cls(
            n_files=n_files,
            n_parsed_calls=n_parsed,
            n_failed_files=n_failed_files,
            n_empty_calls=sum(1 for c in calls if c.n_turns == 0),
            n_turns=n_turns,
            n_bot_turns=sum(c.n_bot_turns for c in calls),
            n_customer_turns=sum(c.n_customer_turns for c in calls),
            n_unknown_turns=sum(c.n_unknown_turns for c in calls),
            avg_turns_per_call=(n_turns / n_parsed) if n_parsed else 0.0,
        )


# --------------------------------------------------------------------------------------
# Customer signals, conversation stage, and MDP state.
# --------------------------------------------------------------------------------------


class ConversationStage(str, Enum):
    """Coarse, rule-based phase of the call.

    A small interpretable stage variable that lets baselines condition on "where" the
    call is, and lets the safety layer reason about appropriate actions per stage.
    """

    OPENING = "OPENING"
    QUALIFICATION = "QUALIFICATION"
    PITCHING = "PITCHING"
    OBJECTION_HANDLING = "OBJECTION_HANDLING"
    CALLBACK_OR_ESCALATION = "CALLBACK_OR_ESCALATION"
    CLOSING = "CLOSING"


class CustomerSignals(BaseModel):
    """Interpretable signals inferred from a single customer utterance.

    These are noisy, transcript-derived inferences — NOT observed ground truth. Several
    can be true at once (e.g. ``busy`` and ``callback_requested``). Booleans default to
    ``False`` so an empty/garbled utterance yields an all-false, ``unknown``-language
    signal rather than an error.
    """

    interested: bool = False
    not_interested: bool = False
    busy: bool = False
    callback_requested: bool = False
    stop_contact: bool = False
    gave_property_type: bool = False
    gave_location: bool = False
    gave_budget: bool = False
    gave_timeline: bool = False
    asked_question: bool = False
    correction: bool = False
    frustration: bool = False
    positive_sentiment: bool = False
    negative_sentiment: bool = False
    language_mode: str = "unknown"

    def gave_any_slot(self) -> bool:
        """True if this utterance supplied any qualification slot."""
        return any(
            (self.gave_property_type, self.gave_location, self.gave_budget, self.gave_timeline)
        )


class DialogueState(BaseModel):
    """The MDP state observed *before* a bot turn (a partial observation).

    Built only from turns preceding the decision point, so it never leaks the future.
    Slot/objection flags are cumulative over the call so far; ``last_customer_signals``
    captures the most recent customer utterance specifically.
    """

    call_id: str
    turn_number: int  # position (0-based index) of the upcoming bot turn within the call
    bot_turn_count: int  # number of bot turns BEFORE this decision point
    customer_turn_count: int  # number of customer turns before this decision point

    last_bot_action: DialogueAction | None = None
    conversation_stage: ConversationStage = ConversationStage.OPENING

    # Cumulative qualification knowledge.
    has_property_type: bool = False
    has_location: bool = False
    has_budget: bool = False
    has_timeline: bool = False

    # Cumulative customer states observed so far.
    customer_said_busy: bool = False
    customer_requested_callback: bool = False
    customer_not_interested: bool = False
    customer_said_stop: bool = False
    customer_corrected_bot: bool = False
    customer_frustrated: bool = False
    customer_showed_interest: bool = False

    # Repetition / loop indicators.
    repeated_action_count: int = 0  # trailing run length of the last bot action
    repeated_question_count: int = 0  # number of redundant (duplicate) slot questions

    # Snapshot of the most recent customer utterance's signals (or None at call start).
    last_customer_signals: CustomerSignals | None = None

    def num_slots_filled(self) -> int:
        """How many of the four qualification slots are known so far."""
        return sum(
            (self.has_property_type, self.has_location, self.has_budget, self.has_timeline)
        )


# --------------------------------------------------------------------------------------
# Offline RL transitions.
# --------------------------------------------------------------------------------------


class Transition(BaseModel):
    """One offline RL transition: (state, action, reward, next_state, done).

    States are stored as flattened feature dicts (the representation the learners and
    evaluators consume). ``reward_components`` keeps the reward explainable: it maps
    each triggered signal to its signed contribution, and they sum to ``reward``.
    """

    call_id: str
    turn_index: int  # index of the bot turn within the call
    action: DialogueAction
    reward: float
    reward_components: dict[str, float] = Field(default_factory=dict)
    state_features: dict[str, float | int | str] = Field(default_factory=dict)
    next_state_features: dict[str, float | int | str] = Field(default_factory=dict)
    done: bool = False
