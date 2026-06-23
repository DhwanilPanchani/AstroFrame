"""Distributed analysis layer: lightcurvelynx reference population + Dask map_partitions."""

import logging
import time
from typing import Tuple

import numpy as np
import pandas as pd

import lsdb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# lightcurvelynx reference population
# ---------------------------------------------------------------------------

_GAIA_G_WAVELENGTHS_A = np.linspace(3200, 10500, 100)
_GAIA_G_TRANSMISSION = np.exp(-0.5 * ((_GAIA_G_WAVELENGTHS_A - 6730) / 1800) ** 2)


def build_reference_population(n_samples: int = 1000) -> pd.DataFrame:
    """Generate a synthetic population of eclipsing binary stars via lightcurvelynx.

    Uses ``EclipsingBinaryStar`` with uniformly-distributed parameters to
    build a reference population that characterises the expected range of
    variability amplitudes and periods for this class of objects.  The
    population is computed once and used downstream to contextualise
    variability scores derived from real Gaia photometry.

    Parameters
    ----------
    n_samples : int
        Number of synthetic objects to simulate.  Default is 1000.

    Returns
    -------
    pd.DataFrame
        One row per synthetic object with columns:
        ``period_days``, ``amplitude_njy``, ``mean_flux_njy``.
    """
    from lightcurvelynx.models.periodic_variable_star import EclipsingBinaryStar
    from lightcurvelynx.simulate import compute_noise_free_lightcurves
    from lightcurvelynx.models.physical_model import Passband, PassbandGroup
    from lightcurvelynx.math_nodes.scipy_random import ScipyRandomDist

    pb_table = np.column_stack([_GAIA_G_WAVELENGTHS_A, _GAIA_G_TRANSMISSION])
    pb = Passband(pb_table, survey="Gaia", filter_name="G")
    pbg = PassbandGroup([pb])

    model = EclipsingBinaryStar(
        period=ScipyRandomDist("uniform", loc=0.5, scale=9.5),
        ra=ScipyRandomDist("uniform", loc=0.0, scale=360.0),
        dec=ScipyRandomDist("uniform", loc=-60.0, scale=120.0),
        # Nearby stellar population (10–500 pc) keeps flux values non-negligible
        distance=ScipyRandomDist("uniform", loc=10.0, scale=490.0),
        redshift=0.0,
        t0=59000.0,
        inclination=ScipyRandomDist("uniform", loc=60.0, scale=30.0),
        major_semiaxis=ScipyRandomDist("uniform", loc=0.02, scale=0.18),
        primary_radius=ScipyRandomDist("uniform", loc=0.5, scale=2.5),
        secondary_radius=ScipyRandomDist("uniform", loc=0.3, scale=1.5),
        primary_temperature=ScipyRandomDist("uniform", loc=4000.0, scale=6000.0),
        secondary_temperature=ScipyRandomDist("uniform", loc=3000.0, scale=4000.0),
    )

    gs = model.sample_parameters(num_samples=n_samples)

    lcs = compute_noise_free_lightcurves(
        model,
        gs,
        pbg,
        rest_frame_phase_min=0.0,
        rest_frame_phase_max=10.0,
        rest_frame_phase_step=0.25,
    )

    periods = np.array([model.get_param(gs, "period")[i] for i in range(n_samples)])

    amplitudes = np.array(
        [lcs.iloc[i]["lightcurve"]["G"].max() - lcs.iloc[i]["lightcurve"]["G"].min()
         for i in range(n_samples)]
    )
    means = np.array(
        [lcs.iloc[i]["lightcurve"]["G"].mean() for i in range(n_samples)]
    )

    ref_pop = pd.DataFrame(
        {"period_days": periods, "amplitude_njy": amplitudes, "mean_flux_njy": means}
    )
    logger.info(
        "Reference population: n=%d, amplitude range [%.3g, %.3g] nJy",
        n_samples,
        ref_pop["amplitude_njy"].min(),
        ref_pop["amplitude_njy"].max(),
    )
    return ref_pop


# ---------------------------------------------------------------------------
# Partition-level analysis (runs inside Dask workers)
# ---------------------------------------------------------------------------

def analyze_partition(
    partition_df: pd.DataFrame,
    flux_col: str = "phot_g_mean_flux",
    flux_err_col: str = "phot_g_mean_flux_error",
) -> pd.DataFrame:
    """Compute variability statistics on a single Gaia photometry partition.

    This function runs entirely in NumPy and is safe to call inside
    ``map_partitions`` on a Dask worker.  It must NOT import lightcurvelynx
    — the reference population operates at population level and is computed
    separately (see :func:`build_reference_population`).

    Parameters
    ----------
    partition_df : pd.DataFrame
        A single Dask partition from an LSDB catalog.
    flux_col : str
        Column name for mean G-band flux (e-/s). Default: ``phot_g_mean_flux``.
    flux_err_col : str
        Column name for mean G-band flux error. Default: ``phot_g_mean_flux_error``.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with three new columns appended:
        ``lc_amplitude``, ``lc_period_estimate``, ``lc_variability_score``.
    """
    df = partition_df.copy()

    # --- flux amplitude proxy -------------------------------------------
    # Without epoch photometry we estimate amplitude from the error budget.
    # The amplitude is proxied as 2 × flux_error (half-amplitude ≈ 1 σ for
    # a sinusoidal variable).  Missing values are filled with NaN.
    flux = pd.to_numeric(df.get(flux_col), errors="coerce")
    flux_err = pd.to_numeric(df.get(flux_err_col), errors="coerce")

    df["lc_amplitude"] = np.where(
        flux_err.notna() & (flux_err > 0),
        2.0 * flux_err.to_numpy(dtype=float, na_value=np.nan),
        np.nan,
    )

    # --- period estimate ------------------------------------------------
    # Gaia DR3 source catalog does not carry epoch photometry, so we cannot
    # fit a period from the partition alone.  We encode the observation-count
    # proxy: longer baselines (more transits → higher n_obs) resolve shorter
    # periods.  The heuristic period estimate is T_baseline / n_obs where
    # T_baseline ≈ 3 years = 1095 days.
    _GAIA_BASELINE_DAYS = 1095.0
    n_obs = pd.to_numeric(df.get("phot_g_n_obs"), errors="coerce")
    n_obs_arr = n_obs.to_numpy(dtype=float, na_value=np.nan)
    df["lc_period_estimate"] = np.where(
        n_obs.notna() & (n_obs > 0),
        _GAIA_BASELINE_DAYS / np.where(n_obs_arr > 0, n_obs_arr, 1.0),
        np.nan,
    )

    # --- variability score ----------------------------------------------
    # Fractional flux variation: σ_F / <F>.  High values flag variable stars.
    # Clipped to [0, 1] to avoid runaway scores from near-zero mean flux.
    snr = pd.to_numeric(df.get("phot_g_mean_flux_over_error"), errors="coerce")
    variability_score = np.where(
        snr.notna() & (snr > 0),
        np.clip(1.0 / snr.to_numpy(dtype=float, na_value=np.nan), 0.0, 1.0),
        np.nan,
    )
    df["lc_variability_score"] = variability_score

    return df


# ---------------------------------------------------------------------------
# Distributed pipeline
# ---------------------------------------------------------------------------

def run_distributed_analysis(
    catalog: lsdb.Catalog,
    flux_col: str = "phot_g_mean_flux",
    flux_err_col: str = "phot_g_mean_flux_error",
    n_workers: int = 4,
) -> Tuple[pd.DataFrame, float]:
    """Run variability analysis across all catalog partitions in parallel.

    Spins up a ``dask.distributed.LocalCluster`` with ``n_workers`` processes,
    applies :func:`analyze_partition` to every partition via
    ``map_partitions``, then materialises results with ``.compute()``.

    Parameters
    ----------
    catalog : lsdb.Catalog
        Lazy LSDB catalog (output of :func:`~astroframe.query.cone_search`
        or :func:`~astroframe.query.box_search`).
    flux_col : str
        G-band flux column.  Default: ``phot_g_mean_flux``.
    flux_err_col : str
        G-band flux error column.  Default: ``phot_g_mean_flux_error``.
    n_workers : int
        Number of Dask LocalCluster workers.  Default: 4.

    Returns
    -------
    result_df : pd.DataFrame
        Fully materialised DataFrame with variability columns added.
    elapsed_seconds : float
        Wall-clock time for the distributed compute call.
    """
    from dask.distributed import Client, LocalCluster

    logger.info("Spinning up LocalCluster with %d worker(s)", n_workers)
    with LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True) as cluster:
        with Client(cluster) as client:
            logger.info("Dask dashboard: %s", client.dashboard_link)

            lazy_result = catalog.map_partitions(
                analyze_partition,
                flux_col=flux_col,
                flux_err_col=flux_err_col,
            )

            t0 = time.perf_counter()
            result_df = lazy_result.compute()
            elapsed = time.perf_counter() - t0

    logger.info(
        "Distributed analysis complete: %d rows in %.2f s (%.0f rows/s)",
        len(result_df),
        elapsed,
        len(result_df) / elapsed if elapsed > 0 else 0,
    )
    return result_df, elapsed
