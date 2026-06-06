"""Tests for text normalization and keyword helpers."""

from __future__ import annotations

from src.text_utils import (
    collapse_whitespace,
    contains_any,
    detect_language_mode,
    find_keyword_matches,
    normalize_text,
)


def test_collapse_and_normalize() -> None:
    assert collapse_whitespace("  a\t b\n c ") == "a b c"
    assert normalize_text("  Hello   world \n") == "Hello world"
    assert normalize_text("") == ""


def test_detect_language_mode() -> None:
    assert detect_language_mode("What's your budget?") == "english"
    assert detect_language_mode("अभी टाइम नहीं") == "hindi"
    assert detect_language_mode("Haan अभी time नहीं") == "hinglish"
    assert detect_language_mode("!!! ???") == "unknown"


def test_keyword_helpers() -> None:
    text = "Please call me later, not now"
    assert contains_any(text, ["call me later", "busy"])
    assert not contains_any(text, ["budget", "location"])
    assert find_keyword_matches(text, ["call me later", "now", "budget"]) == [
        "call me later",
        "now",
    ]
