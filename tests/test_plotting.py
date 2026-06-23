"""Tests for astroframe.plotting — runtime and speedup visualisations."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from astroframe.plotting import plot_runtime_vs_workers, plot_speedup_curve


@pytest.fixture
def benchmark_df() -> pd.DataFrame:
    """Synthetic benchmark DataFrame matching the measured run."""
    n_rows = [10000, 10000, 10000]
    elapsed = [96.8, 62.8, 46.1]
    return pd.DataFrame(
        {
            "worker_count": [1, 2, 4],
            "elapsed_seconds": elapsed,
            "n_rows": n_rows,
            "n_partitions": [4, 4, 4],
            "rows_per_second": [n / e for n, e in zip(n_rows, elapsed)],
            "speedup": [1.0, 1.54, 2.10],
        }
    )


def test_plot_runtime_saves_file(benchmark_df, tmp_path):
    """plot_runtime_vs_workers must write a PNG to the given output path."""
    out = tmp_path / "runtime.png"
    fig = plot_runtime_vs_workers(benchmark_df, output_path=out)
    assert out.exists()
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_speedup_saves_file(benchmark_df, tmp_path):
    """plot_speedup_curve must write a PNG to the given output path."""
    out = tmp_path / "speedup.png"
    fig = plot_speedup_curve(benchmark_df, output_path=out)
    assert out.exists()
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_runtime_returns_figure(benchmark_df, tmp_path):
    """Return value of plot_runtime_vs_workers must be a matplotlib Figure."""
    fig = plot_runtime_vs_workers(benchmark_df, output_path=tmp_path / "r.png")
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)


def test_plot_speedup_has_annotation(benchmark_df, tmp_path):
    """plot_speedup_curve must annotate the 4-worker speedup on the axes."""
    fig = plot_speedup_curve(benchmark_df, output_path=tmp_path / "s.png")
    ax = fig.axes[0]
    texts = ax.texts
    assert len(texts) >= 1, "Expected at least one annotation on the speedup axes"
    plt.close(fig)
