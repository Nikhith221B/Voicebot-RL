"""Dataframe I/O helpers with parquet-first save and CSV fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("voicebot_rl.io")


def _csv_path_for(parquet_path: Path, csv_fallback_path: Path | None) -> Path:
    return csv_fallback_path or parquet_path.with_suffix(".csv")


def save_dataframe(
    df: pd.DataFrame,
    parquet_path: Path | str,
    csv_fallback_path: Path | str | None = None,
) -> dict[str, Any]:
    """Save a dataframe as parquet, falling back to CSV if parquet is unavailable."""
    parquet_path = Path(parquet_path)
    csv_path = _csv_path_for(parquet_path, Path(csv_fallback_path) if csv_fallback_path else None)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_parquet(parquet_path, index=False)
        return {
            "format": "parquet",
            "path": str(parquet_path),
            "fallback_used": False,
        }
    except (ImportError, ModuleNotFoundError, ValueError, OSError) as exc:
        reason = str(exc)
        logger.warning(
            "Parquet save failed for %s (%s); writing CSV fallback to %s",
            parquet_path,
            reason,
            csv_path,
        )
        df.to_csv(csv_path, index=False)
        return {
            "format": "csv",
            "path": str(csv_path),
            "fallback_used": True,
            "reason": reason,
        }


def read_dataframe(
    preferred_parquet_path: Path | str,
    fallback_csv_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load a dataframe from parquet, or from CSV if parquet is missing or unreadable."""
    parquet_path = Path(preferred_parquet_path)
    csv_path = _csv_path_for(parquet_path, Path(fallback_csv_path) if fallback_csv_path else None)

    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except (ImportError, ModuleNotFoundError, ValueError, OSError) as exc:
            logger.warning(
                "Parquet read failed for %s (%s); trying CSV fallback %s",
                parquet_path,
                exc,
                csv_path,
            )

    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError(
        f"No readable transitions dataframe found at {parquet_path} or {csv_path}"
    )
