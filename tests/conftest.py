"""Shared pytest fixtures for synthetic transcript files."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.tree import DecisionTreeRegressor

from src.offline_rl import FittedQIterationPolicy

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "transcripts"


def lightweight_fqi(**kwargs) -> FittedQIterationPolicy:
    """Small FQI policy for fast, stable unit tests."""
    defaults = {
        "n_iterations": 3,
        "min_action_support": 1,
        "random_state": 0,
        "n_jobs": 1,
        "model": DecisionTreeRegressor(max_depth=4, random_state=0),
    }
    defaults.update(kwargs)
    return FittedQIterationPolicy(**defaults)


@pytest.fixture
def fixtures_dir() -> Path:
    """Directory containing small synthetic ``.txt`` call transcripts."""
    return FIXTURES_DIR


@pytest.fixture
def simple_transcript_text() -> str:
    """Standard three-turn transcript with headers and timestamps."""
    return (FIXTURES_DIR / "simple_three_turn.txt").read_text(encoding="utf-8")


@pytest.fixture
def minimal_pipeline_transcript() -> str:
    """Short multi-turn call used by the end-to-end CLI smoke test."""
    return (FIXTURES_DIR / "minimal_call.txt").read_text(encoding="utf-8")


@pytest.fixture
def transcript_data_dir(tmp_path: Path, minimal_pipeline_transcript: str) -> Path:
    """Temporary directory with one minimal transcript for pipeline tests."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "c1.txt").write_text(minimal_pipeline_transcript, encoding="utf-8")
    return data_dir
