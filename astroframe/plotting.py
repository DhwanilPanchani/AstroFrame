"""Matplotlib visualisations of benchmark results."""

import logging
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")  # non-interactive backend; safe in Dask workers and CI

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent / "results"


def plot_runtime_vs_workers(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot wall-clock runtime against worker count.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark DataFrame with ``worker_count`` and ``elapsed_seconds``
        columns (output of :func:`~astroframe.benchmark.run_benchmark`).
    output_path : Path, optional
        File path for the saved PNG.
        Default: ``results/runtime_vs_workers.png``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure object (also saved to disk).
    """
    if output_path is None:
        output_path = _RESULTS_DIR / "runtime_vs_workers.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        df["worker_count"],
        df["elapsed_seconds"],
        marker="o",
        linewidth=2,
        color="#1f77b4",
        label="Measured",
    )
    ax.set_xlabel("Number of Dask Workers")
    ax.set_ylabel("Wall-clock Time (s)")
    ax.set_title("AstroFrame: Runtime vs. Worker Count")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    logger.info("Saved runtime plot to %s", output_path)
    return fig


def plot_speedup_curve(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot actual speedup vs. worker count with an ideal linear reference.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark DataFrame with ``worker_count`` and ``speedup`` columns
        (output of :func:`~astroframe.benchmark.compute_speedup`).
    output_path : Path, optional
        File path for the saved PNG.
        Default: ``results/speedup_curve.png``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure object (also saved to disk).
    """
    if output_path is None:
        output_path = _RESULTS_DIR / "speedup_curve.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workers = df["worker_count"]
    speedup = df["speedup"]

    fig, ax = plt.subplots(figsize=(7, 4))

    # Ideal linear speedup reference
    ax.plot(
        workers,
        workers,
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label="Ideal linear speedup",
    )

    # Actual speedup
    ax.plot(
        workers,
        speedup,
        marker="o",
        linewidth=2,
        color="#d62728",
        label="Measured speedup",
    )

    # Annotate the 4-worker speedup if present
    row_4 = df.loc[df["worker_count"] == 4]
    if not row_4.empty:
        s4 = row_4["speedup"].iloc[0]
        ax.annotate(
            f"{s4:.2f}×",
            xy=(4, s4),
            xytext=(4.2, s4 * 0.92),
            fontsize=10,
            color="#d62728",
        )

    ax.set_xlabel("Number of Dask Workers")
    ax.set_ylabel("Speedup (relative to 1 worker)")
    ax.set_title("AstroFrame: Speedup Curve")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    logger.info("Saved speedup plot to %s", output_path)
    return fig
