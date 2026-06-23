"""LSDB cone and box search wrappers for HATS catalogs."""

import logging
from typing import Tuple

import lsdb

logger = logging.getLogger(__name__)

_GAIA_DR3_URL = "https://epyc.astro.washington.edu/~lincc-frameworks/hats_surveys/gaia_dr3/"


def cone_search(
    ra: float,
    dec: float,
    radius_deg: float,
    catalog_url: str = _GAIA_DR3_URL,
) -> lsdb.Catalog:
    """Return a lazy LSDB Catalog restricted to a cone on the sky.

    Phase 1 (HEALPix index) prunes irrelevant partitions; Phase 2
    (point-in-polygon) filters rows within surviving partitions.
    Neither phase is short-circuited — .compute() is intentionally
    deferred to the caller.

    Parameters
    ----------
    ra : float
        Right ascension of the cone centre, in degrees.
    dec : float
        Declination of the cone centre, in degrees.
    radius_deg : float
        Search radius, in degrees.
    catalog_url : str
        URL or local path of the HATS catalog root.

    Returns
    -------
    lsdb.Catalog
        Lazy catalog filtered to the requested cone.
    """
    catalog = lsdb.open_catalog(catalog_url)
    radius_arcsec = radius_deg * 3600.0
    result = catalog.cone_search(ra, dec, radius_arcsec=radius_arcsec)

    n_partitions = get_partition_count(result)
    logger.info(
        "cone_search ra=%.4f dec=%.4f radius=%.4f deg → %d partition(s) touched",
        ra,
        dec,
        radius_deg,
        n_partitions,
    )
    return result


def box_search(
    ra_range: Tuple[float, float],
    dec_range: Tuple[float, float],
    catalog_url: str = _GAIA_DR3_URL,
) -> lsdb.Catalog:
    """Return a lazy LSDB Catalog restricted to a rectangular box on the sky.

    Parameters
    ----------
    ra_range : tuple[float, float]
        (ra_min, ra_max) in degrees.
    dec_range : tuple[float, float]
        (dec_min, dec_max) in degrees.
    catalog_url : str
        URL or local path of the HATS catalog root.

    Returns
    -------
    lsdb.Catalog
        Lazy catalog filtered to the requested box.
    """
    catalog = lsdb.open_catalog(catalog_url)
    result = catalog.box_search(ra=ra_range, dec=dec_range)

    n_partitions = get_partition_count(result)
    logger.info(
        "box_search ra=%s dec=%s → %d partition(s) touched",
        ra_range,
        dec_range,
        n_partitions,
    )
    return result


def get_partition_count(catalog: lsdb.Catalog) -> int:
    """Return the number of HEALPix partitions currently loaded in a catalog.

    Parameters
    ----------
    catalog : lsdb.Catalog
        A lazy LSDB catalog (result of open_catalog, cone_search, or box_search).

    Returns
    -------
    int
        Number of partitions (Dask divisions minus one).
    """
    return catalog._ddf.npartitions
