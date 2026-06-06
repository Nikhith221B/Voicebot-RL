"""Tests for the transcript parser.

Coverage:
    * parses a simple AI/customer transcript into ordered, correctly-attributed turns,
    * derives call_id from the filename,
    * handles missing/malformed timestamps without crashing,
    * does not crash on messy / metadata / colliding lines,
    * preserves log order rather than re-sorting by timestamp (barge-ins),
    * parse_transcript_dir skips unreadable files gracefully.
"""

from __future__ import annotations

from pathlib import Path

from src.parser import (
    classify_speaker,
    parse_timestamp,
    parse_transcript_dir,
    parse_transcript_file,
    parse_transcript_text,
)
from src.schemas import Speaker

SIMPLE = """\
============================================================
CALL TRANSCRIPT
Call SID : abc-123
============================================================

[2026-05-25 11:56:00 UTC]  AI ASSISTANT : Hello! Do you have a minute?

[2026-05-25 11:56:02 UTC]  CUSTOMER    : Yes, tell me.

[2026-05-25 11:56:07 UTC]  AI ASSISTANT : What's your budget range?

============================================================
END OF TRANSCRIPT  (3 messages)
============================================================
"""


def test_parses_simple_transcript() -> None:
    call = parse_transcript_text(SIMPLE, call_id="abc-123")
    assert call.n_turns == 3
    assert call.turns[0].speaker is Speaker.BOT
    assert call.turns[1].speaker is Speaker.CUSTOMER
    assert call.turns[2].speaker is Speaker.BOT
    assert call.turns[0].text == "Hello! Do you have a minute?"
    assert call.turns[0].timestamp is not None
    # The "Call SID :" header line must not become a turn.
    assert call.n_bot_turns == 2
    assert call.n_customer_turns == 1
    assert call.declared_message_count == 3


def test_call_id_from_filename(tmp_path: Path) -> None:
    f = tmp_path / "0cf1325d-8353.txt"
    f.write_text(SIMPLE, encoding="utf-8")
    call = parse_transcript_file(f)
    assert call.call_id == "0cf1325d-8353"
    assert call.source_file == str(f)


def test_handles_missing_timestamp() -> None:
    text = "AI ASSISTANT : Hello there\nCUSTOMER : Hi\n"
    call = parse_transcript_text(text, call_id="no-ts")
    assert call.n_turns == 2
    assert call.turns[0].timestamp is None
    assert call.turns[0].speaker is Speaker.BOT
    assert call.turns[1].speaker is Speaker.CUSTOMER


def test_malformed_timestamp_does_not_crash() -> None:
    text = "[not-a-date]  AI ASSISTANT : Hello\n"
    call = parse_transcript_text(text, call_id="bad-ts")
    assert call.n_turns == 1
    assert call.turns[0].timestamp is None
    assert call.turns[0].text == "Hello"


def test_does_not_crash_on_messy_lines() -> None:
    text = (
        "============================================================\n"
        "garbage line with no speaker\n"
        "[2026-05-25 11:56:00 UTC]  AI ASSISTANT : What type of property are you lWhat "
        "type of property are you looking for?\n"
        "[2026-05-25 11:56:02 UTC]  CUSTOMER    : \n"  # empty utterance
        "\n"
    )
    call = parse_transcript_text(text, call_id="messy")
    # Both timestamped lines are turns; the colliding bot text is preserved verbatim.
    assert call.n_turns == 2
    assert "lWhat" in call.turns[0].text
    assert call.turns[1].text == ""


def test_preserves_log_order_not_timestamp_order() -> None:
    # Second bot line is timestamped earlier (a barge-in); order must stay as logged.
    text = (
        "[2026-05-25 11:56:17 UTC]  CUSTOMER    : Hmm.\n"
        "[2026-05-25 11:56:15 UTC]  AI ASSISTANT : Which location?\n"
    )
    call = parse_transcript_text(text, call_id="order")
    assert call.turns[0].speaker is Speaker.CUSTOMER
    assert call.turns[1].speaker is Speaker.BOT
    assert call.turns[0].index == 0
    assert call.turns[1].index == 1


def test_unicode_hindi_preserved() -> None:
    text = "[2026-05-25 11:56:00 UTC]  CUSTOMER    : अभी टाइम नहीं\n"
    call = parse_transcript_text(text, call_id="hi")
    assert call.turns[0].text == "अभी टाइम नहीं"


def test_classify_speaker_variants() -> None:
    assert classify_speaker("AI ASSISTANT") is Speaker.BOT
    assert classify_speaker("Bot") is Speaker.BOT
    assert classify_speaker("Assistant") is Speaker.BOT
    assert classify_speaker("customer") is Speaker.CUSTOMER
    assert classify_speaker("User") is Speaker.CUSTOMER
    assert classify_speaker("Human") is Speaker.CUSTOMER
    assert classify_speaker("Operator99") is Speaker.UNKNOWN


def test_parse_timestamp_tolerates_utc_suffix() -> None:
    ts = parse_timestamp("2026-05-25 11:56:00 UTC")
    assert ts is not None and ts.year == 2026 and ts.hour == 11
    assert parse_timestamp("garbage") is None


def test_parse_dir_skips_and_collects(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(SIMPLE, encoding="utf-8")
    (tmp_path / "b.txt").write_text("AI ASSISTANT : Hi\nCUSTOMER : Bye\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignore me", encoding="utf-8")  # not .txt
    calls = parse_transcript_dir(tmp_path)
    assert len(calls) == 2
    assert {c.call_id for c in calls} == {"a", "b"}
