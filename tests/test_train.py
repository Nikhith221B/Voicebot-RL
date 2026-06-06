"""Tests for pipeline orchestration, output directories, and reproducibility."""

from __future__ import annotations

from pathlib import Path

from src import train
from src.action_space import DialogueAction
from tests.conftest import lightweight_fqi
from tests.test_offline_rl import _dataset


def test_run_pipeline_creates_missing_output_dir(
    transcript_data_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "nested" / "run_out"
    assert not out_dir.exists()
    config = train.parse_args(
        [
            "--data",
            str(transcript_data_dir),
            "--out",
            str(out_dir),
            "--iterations",
            "2",
            "--min-action-support",
            "1",
        ]
    )
    assert train.run_pipeline(config) == 0
    assert out_dir.is_dir()
    assert (out_dir / "parsed_calls.jsonl").exists()


def test_fqi_reproducible_with_same_seed() -> None:
    data = _dataset()
    a = lightweight_fqi(n_iterations=6, min_action_support=3, random_state=99).fit(data)
    b = lightweight_fqi(n_iterations=6, min_action_support=3, random_state=99).fit(data)
    feats = {"conversation_stage": "QUALIFICATION", "bot_turn_count": 0}
    assert a.predict_action(feats) == b.predict_action(feats)
    assert a.predict_top_k(feats, k=2) == b.predict_top_k(feats, k=2)


def test_fqi_trains_under_alternate_seed() -> None:
    data = _dataset()
    policy = lightweight_fqi(n_iterations=6, min_action_support=3, random_state=2).fit(data)
    feats = {"conversation_stage": "QUALIFICATION", "bot_turn_count": 0}
    assert policy.predict_action(feats) == DialogueAction.ASK_BUDGET
