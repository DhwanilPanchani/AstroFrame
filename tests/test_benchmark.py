"""Tests for astroframe.benchmark — timing harness and speedup computation."""

import math
from pathlib import Path

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Unit tests (offline — no network required)
# ---------------------------------------------------------------------------

def _make_benchmark_df(worker_counts=None, elapsed=None):
    """Build a synthetic benchmark DataFrame for unit testing."""
    if worker_counts is None:
        worker_counts = [1, 2, 4]
    if elapsed is None:
        elapsed = [10.0, 6.0, 4.0]
    return pd.DataFrame(
        {
            "worker_count": worker_counts,
            "n_rows": [1000] * len(worker_counts),
            "n_partitions": [4] * len(worker_counts),
            "elapsed_seconds": elapsed,
            "rows_per_second": [1000 / e for e in elapsed],
        }
    )


def test_compute_speedup_baseline_is_one():
    """Speedup at 1 worker must equal exactly 1.0."""
    from astroframe.benchmark import compute_speedup

    df = _make_benchmark_df()
    result = compute_speedup(df)
    assert "speedup" in result.columns
    one_worker = result.loc[result["worker_count"] == 1, "speedup"]
    assert math.isclose(one_worker.iloc[0], 1.0, rel_tol=1e-9)


def test_compute_speedup_values_increase_with_workers():
    """More workers → faster elapsed → higher speedup (given declining elapsed)."""
    from astroframe.benchmark import compute_speedup

    df = _make_benchmark_df(worker_counts=[1, 2, 4], elapsed=[10.0, 6.0, 4.0])
    result = compute_speedup(df)
    speedups = result.sort_values("worker_count")["speedup"].tolist()
    assert speedups[0] < speedups[1] < speedups[2]


def test_compute_speedup_no_baseline_returns_nan():
    """If no 1-worker row exists, speedup should be NaN for all rows."""
    import math
    from astroframe.benchmark import compute_speedup

    df = _make_benchmark_df(worker_counts=[2, 4], elapsed=[6.0, 4.0])
    result = compute_speedup(df)
    assert result["speedup"].isna().all()


def test_benchmark_columns_present():
    """run_benchmark must return a DataFrame with all required columns."""
    # We don't hit the network — test via a monkey-patched cone_search +
    # run_distributed_analysis.
    import astroframe.benchmark as bm
    from unittest.mock import MagicMock, patch

    fake_catalog = MagicMock()
    fake_catalog._ddf.npartitions = 2

    fake_result_df = pd.DataFrame(
        {
            "source_id": range(100),
            "lc_amplitude": [1.0] * 100,
            "lc_period_estimate": [2.0] * 100,
            "lc_variability_score": [0.05] * 100,
        }
    )

    with patch("astroframe.benchmark.cone_search", return_value=fake_catalog), \
         patch("astroframe.benchmark.run_distributed_analysis",
               return_value=(fake_result_df, 1.5)), \
         patch.object(pd.DataFrame, "to_parquet"):

        result = bm.run_benchmark(83.8, -5.4, 0.5, worker_counts=[1, 2])

    expected_cols = {
        "worker_count", "n_rows", "n_partitions",
        "elapsed_seconds", "rows_per_second", "speedup",
    }
    assert expected_cols.issubset(set(result.columns))
    assert len(result) == 2


def test_results_saved_to_parquet(tmp_path):
    """After run_benchmark, a Parquet file must exist at the specified path."""
    import astroframe.benchmark as bm
    from unittest.mock import MagicMock, patch

    fake_catalog = MagicMock()
    fake_catalog._ddf.npartitions = 2

    fake_result_df = pd.DataFrame(
        {
            "source_id": range(50),
            "lc_amplitude": [1.0] * 50,
            "lc_period_estimate": [2.0] * 50,
            "lc_variability_score": [0.05] * 50,
        }
    )

    output_file = tmp_path / "benchmark_results.parquet"

    with patch("astroframe.benchmark.cone_search", return_value=fake_catalog), \
         patch("astroframe.benchmark.run_distributed_analysis",
               return_value=(fake_result_df, 2.0)):

        bm.run_benchmark(83.8, -5.4, 0.5, worker_counts=[1], output_path=output_file)

    assert output_file.exists()
    saved = pd.read_parquet(output_file)
    assert len(saved) == 1
    assert "worker_count" in saved.columns


# ---------------------------------------------------------------------------
# Integration test (hits network + real Dask cluster — slow)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_benchmark_integration_two_workers(tmp_path):
    """Full benchmark with [1, 2] workers must produce valid speedup data."""
    from astroframe.benchmark import run_benchmark

    output = tmp_path / "bm.parquet"
    df = run_benchmark(83.8, -5.4, 0.5, worker_counts=[1, 2], output_path=output)

    assert len(df) == 2
    assert output.exists()
    assert df.loc[df["worker_count"] == 1, "speedup"].iloc[0] == pytest.approx(1.0, rel=1e-6)
