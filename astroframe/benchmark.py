"""Timing harness that sweeps worker counts and records benchmark results."""

import logging
from pathlib import Path
from typing import List

import pandas as pd

from astroframe.query import cone_search
from astroframe.analysis import run_distributed_analysis

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent / "results"


def run_benchmark(
    ra: float,
    dec: float,
    radius_deg: float,
    worker_counts: List[int] = None,
    catalog_url: str = "https://epyc.astro.washington.edu/~lincc-frameworks/hats_surveys/gaia_dr3/",
    output_path: Path = None,
) -> pd.DataFrame:
    """Run the full query + analysis pipeline at multiple worker counts.

    For each worker count the function performs a fresh cone search and then
    runs :func:`~astroframe.analysis.run_distributed_analysis`.  Results are
    saved as a Parquet file at ``results/benchmark_results.parquet``.

    Parameters
    ----------
    ra : float
        Right ascension of the cone centre, in degrees.
    dec : float
        Declination of the cone centre, in degrees.
    radius_deg : float
        Search radius, in degrees.
    worker_counts : list[int]
        Worker counts to benchmark.  Default is ``[1, 2, 4, 8]``.
    catalog_url : str
        HATS catalog root URL or local path.
    output_path : Path, optional
        Override output file path.  Default is
        ``results/benchmark_results.parquet``.

    Returns
    -------
    pd.DataFrame
        One row per worker count with columns:
        ``worker_count``, ``n_rows``, ``n_partitions``,
        ``elapsed_seconds``, ``rows_per_second``.
    """
    if worker_counts is None:
        worker_counts = [1, 2, 4, 8]

    if output_path is None:
        output_path = _RESULTS_DIR / "benchmark_results.parquet"

    records = []
    for n_workers in worker_counts:
        logger.info("--- Benchmark: %d worker(s) ---", n_workers)
        catalog = cone_search(ra, dec, radius_deg, catalog_url=catalog_url)
        n_partitions = catalog._ddf.npartitions

        result_df, elapsed = run_distributed_analysis(catalog, n_workers=n_workers)
        n_rows = len(result_df)
        rows_per_second = n_rows / elapsed if elapsed > 0 else 0.0

        records.append(
            {
                "worker_count": n_workers,
                "n_rows": n_rows,
                "n_partitions": n_partitions,
                "elapsed_seconds": elapsed,
                "rows_per_second": rows_per_second,
            }
        )
        logger.info(
            "  workers=%d  rows=%d  elapsed=%.2f s  throughput=%.0f rows/s",
            n_workers,
            n_rows,
            elapsed,
            rows_per_second,
        )

    df = pd.DataFrame(records)
    df = compute_speedup(df)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Benchmark results saved to %s", output_path)

    return df


def compute_speedup(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``speedup`` column relative to the single-worker baseline.

    The speedup at N workers is defined as:
    ``elapsed(1 worker) / elapsed(N workers)``.  The baseline is the row
    where ``worker_count == 1``; if no such row exists, speedup values are
    NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark DataFrame containing at least ``worker_count`` and
        ``elapsed_seconds`` columns.

    Returns
    -------
    pd.DataFrame
        Same DataFrame with a ``speedup`` column added.
    """
    df = df.copy()
    baseline_rows = df.loc[df["worker_count"] == 1, "elapsed_seconds"]
    if baseline_rows.empty:
        df["speedup"] = float("nan")
    else:
        baseline = baseline_rows.iloc[0]
        df["speedup"] = baseline / df["elapsed_seconds"]
    return df
