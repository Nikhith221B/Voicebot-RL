"""Transcript parser: raw ``.txt`` logs -> structured ``Call`` objects.

The dataset is messy production output, so this module is intentionally **defensive**.
It must not crash on malformed lines; instead it records a ``parse_warning`` and keeps
going. Concretely it handles:

    * varied speaker labels (AI / AI ASSISTANT / Assistant / Bot / Agent vs
      CUSTOMER / User / Human / Caller),
    * timestamps that are present, missing, malformed, or out of order,
    * header/footer/separator lines (including the ``Call SID :`` line, which
      superficially looks like a turn),
    * utterances that wrap onto continuation lines.

Design decisions:
    * ``call_id`` is derived from the filename stem (stable, independent of contents).
    * Turn order is **log order** (the order lines appear). We do NOT re-sort by
      timestamp: out-of-order timestamps (barge-ins) are meaningful signal here.
      Timestamps are still parsed and retained for later feature extraction.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

from src.schemas import Call, ParsedDatasetStats, Speaker, Turn
from src.text_utils import normalize_text

logger = logging.getLogger("voicebot_rl.parser")

# A timestamped turn line, e.g. "[2026-05-25 11:56:00 UTC]  AI ASSISTANT : Hello!"
_TS_TURN_RE = re.compile(
    r"^\s*\[(?P<ts>[^\]]*)\]\s*(?P<speaker>[^:]+?)\s*:\s*(?P<text>.*)$"
)
# A turn line without a timestamp, e.g. "CUSTOMER : Hello!" (the speaker is validated
# against the known-label sets before this is accepted as a turn).
_NO_TS_TURN_RE = re.compile(r"^\s*(?P<speaker>[A-Za-z][A-Za-z ._/-]*?)\s*:\s*(?P<text>.*)$")

# Footer line declaring the message count, e.g. "END OF TRANSCRIPT  (27 messages)".
_MSG_COUNT_RE = re.compile(r"END OF TRANSCRIPT\s*\((?P<count>\d+)\s*messages\)", re.IGNORECASE)

# Known speaker labels (compared case-insensitively after whitespace collapse).
_BOT_LABELS = {"ai", "ai assistant", "assistant", "bot", "agent", "system", "voicebot"}
_CUSTOMER_LABELS = {"customer", "user", "human", "caller", "client", "lead"}

# Candidate timestamp formats, tried in order. The dataset uses the first one.
_TS_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M")


def classify_speaker(label: str) -> Speaker:
    """Map a raw speaker label to a normalized :class:`Speaker`."""
    norm = " ".join(label.strip().lower().split())
    if norm in _BOT_LABELS:
        return Speaker.BOT
    if norm in _CUSTOMER_LABELS:
        return Speaker.CUSTOMER
    return Speaker.UNKNOWN


def parse_timestamp(raw: str) -> datetime | None:
    """Parse a transcript timestamp, tolerating a trailing ``UTC`` and odd spacing.

    Returns ``None`` if the timestamp cannot be parsed; callers must not assume a
    timestamp is present.
    """
    if not raw:
        return None
    cleaned = raw.strip()
    # Drop a trailing timezone token like "UTC" (timestamps are documented as UTC).
    cleaned = re.sub(r"\s*UTC\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def _is_structural_line(stripped: str) -> bool:
    """True for header/footer/separator lines that are not dialogue turns."""
    if not stripped:
        return True
    if set(stripped) == {"="}:  # separator rule line
        return True
    upper = stripped.upper()
    if upper.startswith(("CALL TRANSCRIPT", "CALL SID", "END OF TRANSCRIPT")):
        return True
    return False


def parse_transcript_text(text: str, call_id: str, *, source_file: str | None = None) -> Call:
    """Parse raw transcript text into a :class:`Call`.

    Split out from :func:`parse_transcript_file` so the core logic is testable without
    touching the filesystem.
    """
    call = Call(call_id=call_id, source_file=source_file)
    current: Turn | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()

        # Footer message-count cross-check (non-authoritative).
        count_match = _MSG_COUNT_RE.search(stripped)
        if count_match:
            call.declared_message_count = int(count_match.group("count"))
            continue

        if _is_structural_line(stripped):
            continue

        ts_match = _TS_TURN_RE.match(raw_line)
        if ts_match:
            current = _make_turn(
                index=len(call.turns),
                speaker_label=ts_match.group("speaker"),
                raw_text=ts_match.group("text"),
                timestamp=parse_timestamp(ts_match.group("ts")),
                raw_line=raw_line,
            )
            call.turns.append(current)
            continue

        no_ts_match = _NO_TS_TURN_RE.match(raw_line)
        if no_ts_match:
            speaker = classify_speaker(no_ts_match.group("speaker"))
            # Without a timestamp, only treat as a turn if the speaker is recognized;
            # otherwise it is likely metadata or noise (e.g. "Call SID : <uuid>").
            if speaker is not Speaker.UNKNOWN:
                current = _make_turn(
                    index=len(call.turns),
                    speaker_label=no_ts_match.group("speaker"),
                    raw_text=no_ts_match.group("text"),
                    timestamp=None,
                    raw_line=raw_line,
                )
                call.turns.append(current)
                continue

        # Unrecognized, non-structural line: treat as a continuation of the current
        # utterance (wrapped text). If there is no current turn, note and skip it.
        if current is not None:
            current.text = normalize_text(f"{current.text} {stripped}")
        else:
            call.parse_warnings.append(f"Ignored pre-turn line: {stripped[:80]!r}")

    return call


def _make_turn(
    *, index: int, speaker_label: str, raw_text: str, timestamp: datetime | None, raw_line: str
) -> Turn:
    """Build a :class:`Turn`, normalizing text and classifying the speaker."""
    return Turn(
        index=index,
        speaker=classify_speaker(speaker_label),
        text=normalize_text(raw_text),
        timestamp=timestamp,
        speaker_label=speaker_label.strip(),
        raw_line=raw_line,
    )


def parse_transcript_file(path: Path) -> Call:
    """Parse a single transcript file into a :class:`Call`.

    ``call_id`` is the filename stem. Reads as UTF-8 with replacement so malformed
    bytes never raise.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    call = parse_transcript_text(text, call_id=path.stem, source_file=str(path))

    if call.declared_message_count is not None and call.declared_message_count != call.n_turns:
        call.parse_warnings.append(
            f"Declared {call.declared_message_count} messages but parsed {call.n_turns} turns."
        )
    return call


def parse_transcript_dir(path: Path) -> list[Call]:
    """Parse every ``.txt`` file in a directory into a list of :class:`Call`.

    Files that fail to parse are logged and skipped rather than aborting the run, so
    one bad file cannot take down the whole pipeline.
    """
    path = Path(path)
    files = sorted(path.glob("*.txt"))
    calls: list[Call] = []
    n_failed = 0
    for file in files:
        try:
            calls.append(parse_transcript_file(file))
        except Exception as exc:  # defensive: never let one file kill the run
            n_failed += 1
            logger.warning("Failed to parse %s: %s", file.name, exc)
    if n_failed:
        logger.warning("%d/%d transcript files failed to parse.", n_failed, len(files))
    return calls


def parse_transcript_dir_with_stats(path: Path) -> tuple[list[Call], ParsedDatasetStats]:
    """Parse a directory and also return aggregate :class:`ParsedDatasetStats`."""
    path = Path(path)
    files = sorted(path.glob("*.txt"))
    calls: list[Call] = []
    n_failed = 0
    for file in files:
        try:
            calls.append(parse_transcript_file(file))
        except Exception as exc:  # defensive
            n_failed += 1
            logger.warning("Failed to parse %s: %s", file.name, exc)
    stats = ParsedDatasetStats.from_calls(calls, n_files=len(files), n_failed_files=n_failed)
    return calls, stats
