"""Tests for the training CLI.

Verifies argument parsing, defaults, ``--help``, and a short end-to-end run that
creates the output directory and parsed-call artifact.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import train


def test_help_exits_zero() -> None:
    parser = train.build_arg_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])
    assert excinfo.value.code == 0


def test_default_config_values() -> None:
    config = train.parse_args([])
    assert config.data_dir == Path(train.DEFAULT_DATA_DIR)
    assert config.out_dir == Path(train.DEFAULT_OUT_DIR)
    assert config.gamma == train.DEFAULT_GAMMA
    assert config.iterations == train.DEFAULT_ITERATIONS
    assert config.min_action_support == train.DEFAULT_MIN_ACTION_SUPPORT
    assert config.seed == train.DEFAULT_SEED


def test_overrides_are_parsed() -> None:
    config = train.parse_args(
        [
            "--data", "some/data",
            "--out", "some/out",
            "--gamma", "0.9",
            "--iterations", "10",
            "--min-action-support", "3",
            "--seed", "7",
        ]
    )
    assert config.data_dir == Path("some/data")
    assert config.out_dir == Path("some/out")
    assert config.gamma == 0.9
    assert config.iterations == 10
    assert config.min_action_support == 3
    assert config.seed == 7


def test_run_pipeline_parses_and_writes_jsonl(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "c1.txt").write_text(
        "[2026-05-25 11:56:00 UTC]  AI ASSISTANT : Hi Rohan here - is this a good time to talk?\n"
        "[2026-05-25 11:56:02 UTC]  CUSTOMER    : Yes, tell me.\n"
        "[2026-05-25 11:56:05 UTC]  AI ASSISTANT : And what's your budget range for this?\n"
        "[2026-05-25 11:56:08 UTC]  CUSTOMER    : Around 80 lakhs.\n"
        "[2026-05-25 11:56:11 UTC]  AI ASSISTANT : No problem at all. Have a nice day.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "run"
    config = train.parse_args(
        [
            "--data",
            str(data_dir),
            "--out",
            str(out_dir),
            "--iterations",
            "2",
            "--min-action-support",
            "1",
        ]
    )
    exit_code = train.run_pipeline(config)
    assert exit_code == 0
    assert out_dir.exists()
    assert (out_dir / "parsed_calls.jsonl").exists()


def test_run_pipeline_errors_on_missing_data_dir(tmp_path: Path) -> None:
    config = train.parse_args(["--data", str(tmp_path / "nope"), "--out", str(tmp_path / "run")])
    assert train.run_pipeline(config) == 1
