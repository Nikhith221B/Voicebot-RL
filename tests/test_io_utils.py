"""Tests for parquet/CSV I/O fallback helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src import train
from src.io_utils import read_dataframe, save_dataframe


def parquet_engine_available() -> bool:
    """Return True when pandas can write parquet via pyarrow or fastparquet."""
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


requires_parquet = pytest.mark.skipif(
    not parquet_engine_available(),
    reason="No parquet engine installed (pyarrow or fastparquet)",
)


@requires_parquet
def test_save_dataframe_writes_parquet_when_available(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    parquet_path = tmp_path / "transitions.parquet"

    metadata = save_dataframe(df, parquet_path)

    assert metadata["format"] == "parquet"
    assert metadata["fallback_used"] is False
    assert parquet_path.exists()
    assert not (tmp_path / "transitions.csv").exists()
    loaded = pd.read_parquet(parquet_path)
    assert len(loaded) == 2


def test_save_dataframe_csv_fallback_when_parquet_raises(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1], "b": ["x"]})
    parquet_path = tmp_path / "transitions.parquet"
    csv_path = tmp_path / "transitions.csv"

    with patch.object(pd.DataFrame, "to_parquet", side_effect=ImportError("No module named 'pyarrow'")):
        metadata = save_dataframe(df, parquet_path, csv_fallback_path=csv_path)

    assert metadata["format"] == "csv"
    assert metadata["fallback_used"] is True
    assert "pyarrow" in metadata["reason"]
    assert csv_path.exists()
    assert not parquet_path.exists()
    loaded = pd.read_csv(csv_path)
    assert len(loaded) == 1


@requires_parquet
def test_read_dataframe_prefers_parquet(tmp_path: Path) -> None:
    df = pd.DataFrame({"value": [3, 4]})
    parquet_path = tmp_path / "transitions.parquet"
    csv_path = tmp_path / "transitions.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    loaded = read_dataframe(parquet_path, csv_path)

    assert len(loaded) == 2
    assert loaded["value"].tolist() == [3, 4]


def test_read_dataframe_uses_csv_when_parquet_missing(tmp_path: Path) -> None:
    df = pd.DataFrame({"value": [7]})
    csv_path = tmp_path / "transitions.csv"
    df.to_csv(csv_path, index=False)

    loaded = read_dataframe(tmp_path / "transitions.parquet", csv_path)

    assert len(loaded) == 1
    assert loaded["value"].iloc[0] == 7


def test_read_dataframe_uses_csv_when_parquet_read_fails(tmp_path: Path) -> None:
    df = pd.DataFrame({"value": [9]})
    csv_path = tmp_path / "transitions.csv"
    parquet_path = tmp_path / "transitions.parquet"
    df.to_csv(csv_path, index=False)
    parquet_path.write_text("not parquet", encoding="utf-8")

    loaded = read_dataframe(parquet_path, csv_path)

    assert len(loaded) == 1
    assert loaded["value"].iloc[0] == 9


def test_run_pipeline_survives_missing_parquet_engine(
    transcript_data_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "csv_fallback_run"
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

    with patch.object(pd.DataFrame, "to_parquet", side_effect=ImportError("No module named 'pyarrow'")):
        assert train.run_pipeline(config) == 0

    io_metadata = (out_dir / "io_metadata.json").read_text(encoding="utf-8")
    assert '"fallback_used": true' in io_metadata
    assert (out_dir / "transitions.csv").exists()
    assert not (out_dir / "transitions.parquet").exists()
