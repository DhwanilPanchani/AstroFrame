"""Tests for astroframe.analysis — partition analysis and distributed pipeline."""

import numpy as np
import pandas as pd
import pytest

from astroframe.analysis import analyze_partition


def _make_partition(n: int = 10, with_nans: bool = False) -> pd.DataFrame:
    """Return a minimal synthetic Gaia-like partition DataFrame."""
    rng = np.random.default_rng(42)
    flux = rng.uniform(100.0, 5000.0, n)
    flux_err = flux * rng.uniform(0.01, 0.1, n)
    snr = flux / flux_err
    n_obs = rng.integers(50, 400, n).astype(float)

    df = pd.DataFrame(
        {
            "source_id": np.arange(n, dtype=np.int64),
            "ra": rng.uniform(80.0, 90.0, n),
            "dec": rng.uniform(-10.0, 0.0, n),
            "phot_g_mean_flux": flux,
            "phot_g_mean_flux_error": flux_err,
            "phot_g_mean_flux_over_error": snr,
            "phot_g_n_obs": n_obs,
        }
    )
    if with_nans:
        df.loc[::3, "phot_g_mean_flux"] = np.nan
        df.loc[::3, "phot_g_mean_flux_error"] = np.nan
        df.loc[::3, "phot_g_mean_flux_over_error"] = np.nan
    return df


def test_analyze_partition_returns_expected_columns():
    """Output DataFrame must include the three new variability columns."""
    df = _make_partition(20)
    out = analyze_partition(df)
    assert "lc_amplitude" in out.columns
    assert "lc_period_estimate" in out.columns
    assert "lc_variability_score" in out.columns


def test_analyze_partition_preserves_row_count():
    """Output must have the same number of rows as the input."""
    df = _make_partition(15)
    out = analyze_partition(df)
    assert len(out) == len(df)


def test_analyze_partition_handles_missing_values():
    """Rows with NaN inputs must not raise; they should produce NaN outputs."""
    df = _make_partition(12, with_nans=True)
    out = analyze_partition(df)
    assert len(out) == len(df)
    # Rows with NaN flux should propagate NaN amplitude, not raise
    nan_rows = df["phot_g_mean_flux"].isna()
    assert out.loc[nan_rows, "lc_amplitude"].isna().all()


def test_analyze_partition_amplitude_nonnegative():
    """lc_amplitude (2 × flux_error) must be non-negative for valid rows."""
    df = _make_partition(20)
    out = analyze_partition(df)
    valid = out["lc_amplitude"].dropna()
    assert (valid >= 0).all()


def test_analyze_partition_period_positive():
    """lc_period_estimate must be positive for rows with valid n_obs."""
    df = _make_partition(20)
    out = analyze_partition(df)
    valid = out["lc_period_estimate"].dropna()
    assert (valid > 0).all()


def test_analyze_partition_variability_score_in_range():
    """lc_variability_score must lie in [0, 1] for valid rows."""
    df = _make_partition(20)
    out = analyze_partition(df)
    valid = out["lc_variability_score"].dropna()
    assert (valid >= 0).all()
    assert (valid <= 1).all()


def test_analyze_partition_does_not_mutate_input():
    """analyze_partition must not modify the original DataFrame."""
    df = _make_partition(10)
    original_cols = df.columns.tolist()
    analyze_partition(df)
    assert df.columns.tolist() == original_cols


@pytest.mark.integration
def test_run_distributed_analysis_returns_dataframe():
    """Full distributed analysis on a real cone search result must return a DataFrame."""
    import pandas as pd
    from astroframe.query import cone_search
    from astroframe.analysis import run_distributed_analysis

    catalog = cone_search(83.8, -5.4, 0.5)
    result_df, elapsed = run_distributed_analysis(catalog, n_workers=1)
    assert isinstance(result_df, pd.DataFrame)
    assert len(result_df) > 0
    assert "lc_amplitude" in result_df.columns
    assert elapsed > 0
