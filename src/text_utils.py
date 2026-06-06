"""Low-level text utilities for noisy, code-switched transcript text.

Shared, dependency-light, pure helpers used by the parser and (in later phases) the
action mapper, customer-signal extraction, and reward logic. Everything here is
deterministic and explainable — no ML — so the heuristics are easy to defend.

Provides:
    * ``normalize_text`` / ``collapse_whitespace`` — safe cleanup for both Latin and
      Devanagari scripts.
    * ``detect_language_mode`` — english / hindi / hinglish / unknown.
    * ``contains_any`` / ``find_keyword_matches`` — keyword matching helpers.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Literal

# Devanagari Unicode block (covers Hindi). Used to detect script mixing.
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WHITESPACE_RE = re.compile(r"\s+")

LanguageMode = Literal["english", "hindi", "hinglish", "unknown"]


def collapse_whitespace(text: str) -> str:
    """Collapse any run of whitespace (incl. newlines/tabs) into single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Normalize an utterance for downstream matching.

    Applies Unicode NFC normalization (so composed/decomposed Devanagari compares
    equal) and collapses whitespace. Casing is intentionally preserved here; callers
    that want case-insensitive matching lowercase explicitly.
    """
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return collapse_whitespace(normalized)


def has_devanagari(text: str) -> bool:
    """True if the text contains any Devanagari (Hindi) character."""
    return bool(_DEVANAGARI_RE.search(text))


def has_latin(text: str) -> bool:
    """True if the text contains any Latin (A–Z) letter."""
    return bool(_LATIN_RE.search(text))


def detect_language_mode(text: str) -> LanguageMode:
    """Classify the dominant script mix of an utterance.

    This is a coarse, transparent heuristic based on script presence — not a real
    language identifier. It is enough to flag code-switching, which is what the MDP
    state cares about.

    Returns one of: ``"english"``, ``"hindi"``, ``"hinglish"``, ``"unknown"``.
    """
    devanagari = has_devanagari(text)
    latin = has_latin(text)
    if devanagari and latin:
        return "hinglish"
    if devanagari:
        return "hindi"
    if latin:
        return "english"
    return "unknown"


def contains_any(text: str, keywords: Iterable[str], *, case_insensitive: bool = True) -> bool:
    """Return True if any keyword/phrase appears as a substring of ``text``."""
    haystack = text.lower() if case_insensitive else text
    for kw in keywords:
        needle = kw.lower() if case_insensitive else kw
        if needle and needle in haystack:
            return True
    return False


def find_keyword_matches(
    text: str, keywords: Iterable[str], *, case_insensitive: bool = True
) -> list[str]:
    """Return the subset of ``keywords`` that appear as substrings of ``text``."""
    haystack = text.lower() if case_insensitive else text
    matches: list[str] = []
    for kw in keywords:
        needle = kw.lower() if case_insensitive else kw
        if needle and needle in haystack:
            matches.append(kw)
    return matches
