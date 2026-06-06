"""Tests for reward component reporting artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.reporting import (
    reward_component_totals_dataframe,
    write_reward_component_artifacts,
    write_reward_component_chart,
)


def _summary_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"component": "slot_filled_budget", "times_triggered": 10, "total_reward": 10.0, "mean_when_triggered": 1.0},
            {"component": "repeated_same_question", "times_triggered": 8, "total_reward": -8.0, "mean_when_triggered": -1.0},
            {"component": "ignored_stop_contact", "times_triggered": 2, "total_reward": -6.0, "mean_when_triggered": -3.0},
        ]
    )


def test_reward_component_totals_dataframe_sorts_signed_totals() -> None:
    totals = reward_component_totals_dataframe(_summary_df())
    assert list(totals["component"]) == [
        "repeated_same_question",
        "ignored_stop_contact",
        "slot_filled_budget",
    ]
    assert "abs_total_reward" in totals.columns


def test_write_reward_component_artifacts_creates_png_and_csv(tmp_path: Path) -> None:
    png_path = tmp_path / "reward_components.png"
    csv_path = tmp_path / "reward_component_totals.csv"
    write_reward_component_artifacts(
        _summary_df(),
        png_path=png_path,
        totals_csv_path=csv_path,
    )
    assert png_path.exists()
    assert csv_path.exists()
    saved = pd.read_csv(csv_path)
    assert len(saved) == 3
    assert "total_reward" in saved.columns


def test_write_reward_component_chart_handles_empty_summary(tmp_path: Path) -> None:
    png_path = tmp_path / "reward_components.png"
    write_reward_component_chart(pd.DataFrame(), png_path)
    assert png_path.exists()
