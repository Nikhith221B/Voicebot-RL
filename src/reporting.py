"""Run artifact reporting helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def reward_component_totals_dataframe(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare reward component totals for export and plotting."""
    if summary_df.empty:
        return pd.DataFrame(
            columns=["component", "times_triggered", "total_reward", "mean_when_triggered"]
        )
    totals_df = summary_df.copy()
    totals_df["abs_total_reward"] = totals_df["total_reward"].abs()
    return totals_df.sort_values("total_reward", ascending=True).reset_index(drop=True)


def write_reward_component_chart(
    summary_df: pd.DataFrame,
    path: Path,
    *,
    max_components: int = 20,
) -> None:
    """Plot signed total reward contribution by component."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals_df = reward_component_totals_dataframe(summary_df)
    if totals_df.empty:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No reward components to plot", ha="center", va="center")
        ax.axis("off")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return

    plot_df = totals_df.reindex(
        totals_df["abs_total_reward"].sort_values(ascending=True).index
    ).tail(max_components)
    colors = ["tab:red" if value < 0 else "tab:green" for value in plot_df["total_reward"]]

    fig, ax = plt.subplots(figsize=(10, max(4.0, 0.4 * len(plot_df))))
    ax.barh(plot_df["component"], plot_df["total_reward"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Total reward contribution across transitions")
    ax.set_ylabel("Reward component")
    ax.set_title("Reward component decomposition")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_reward_component_artifacts(
    summary_df: pd.DataFrame,
    *,
    png_path: Path,
    totals_csv_path: Path,
    max_components: int = 20,
) -> pd.DataFrame:
    """Write ``reward_components.png`` and ``reward_component_totals.csv``."""
    totals_df = reward_component_totals_dataframe(summary_df)
    totals_df.to_csv(totals_csv_path, index=False)
    write_reward_component_chart(summary_df, png_path, max_components=max_components)
    return totals_df
