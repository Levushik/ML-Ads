from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_tables(
    scored_df: pd.DataFrame,
    top_df: pd.DataFrame,
    reports_dir: Path | str,
) -> None:
    """
    Save the full scored DataFrame and the top‑performing DataFrame as CSV files.

    Args:
        scored_df: DataFrame with all scored ads.
        top_df: DataFrame with the top ads per (segment, product).
        reports_dir: Directory where the CSV files will be saved.
    """
    out_path = Path(reports_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    scored_df.to_csv(out_path / "ads_scored.csv", index=False)
    top_df.to_csv(out_path / "ads_top.csv", index=False)


def plot_ctr_distribution(
    ad_ts: pd.DataFrame,
    reports_dir: Path | str,
) -> None:
    """
    Plot a histogram of the CTR distribution from the time‑series data.

    Args:
        ad_ts: DataFrame containing a 'CTR' column (CTR in percent).
        reports_dir: Directory where the plot will be saved.
    """
    out_path = Path(reports_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.hist(ad_ts["CTR"], bins=20, edgecolor="black")
    plt.xlabel("CTR, %")
    plt.ylabel("Count")
    plt.title("Synthetic CTR distribution")
    plt.tight_layout()
    plt.savefig(out_path / "ctr_distribution.png")
    plt.close()


def plot_score_vs_len(
    scored_df: pd.DataFrame,
    reports_dir: Path | str,
) -> None:
    """
    Create a scatter plot of score vs. text length.

    Args:
        scored_df: DataFrame with columns 'text_len_chars' and 'score'.
        reports_dir: Directory where the plot will be saved.
    """
    out_path = Path(reports_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.scatter(scored_df["text_len_chars"], scored_df["score"], alpha=0.7)
    plt.xlabel("Text length (chars)")
    plt.ylabel("Score")
    plt.title("Score vs text length")
    plt.tight_layout()
    plt.savefig(out_path / "score_vs_len.png")
    plt.close()


def plot_score_vs_relevance(
    scored_df: pd.DataFrame,
    reports_dir: Path | str,
) -> None:
    """
    Create a scatter plot of score vs. relevance score.

    Args:
        scored_df: DataFrame with columns 'relevance_score' and 'score'.
        reports_dir: Directory where the plot will be saved.
    """
    out_path = Path(reports_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.scatter(scored_df["relevance_score"], scored_df["score"], alpha=0.7)
    plt.xlabel("Relevance score")
    plt.ylabel("Score")
    plt.title("Score vs relevance")
    plt.tight_layout()
    plt.savefig(out_path / "score_vs_relevance.png")
    plt.close()


def plot_ctr_vs_relevance(
    scored_df: pd.DataFrame,
    reports_dir: Path | str,
) -> None:
    """
    Create a scatter plot of mean CTR vs. relevance score.

    Args:
        scored_df: DataFrame with columns 'ctr_mean' and 'relevance_score'.
        reports_dir: Directory where the plot will be saved.
    """
    out_path = Path(reports_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.scatter(scored_df["relevance_score"], scored_df["ctr_mean"], alpha=0.7)
    plt.xlabel("Relevance score")
    plt.ylabel("Mean CTR, %")
    plt.title("CTR vs relevance")
    plt.tight_layout()
    plt.savefig(out_path / "ctr_vs_relevance.png")
    plt.close()
    