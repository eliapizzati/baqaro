"""Corrections to how the data enter the likelihood (2026-10-22; DEFAULT ON since
the 2026-10-25 flip, ``fiducial.LIKELIHOOD_FIXES_DEFAULT``).

Four corrections, each behind its own environment variable. The bare default is
the fiducial's likelihood (all four on); ``BAQARO_LIKELIHOOD_FIXES=0`` restores
the audit-era likelihood of every pre-2026-10-22 chain and DE optimum, ``=1``
forces all four on; an individual variable, when set, wins over the master
(``=0`` switches that one off again).

``BAQARO_QLF_X_BARYCENTRE``
    Place each rebinned QLF point at the inverse-variance-weighted barycentre
    of the survey points in the bin, not at the bin centre. The bin value is
    the weighted mean of log Phi over those points, and on the steep bright end
    their barycentre sits 0.06-0.12 dex faint of the centre, so pairing the
    mean with the centre biases the data vector high there.
``BAQARO_QLF_NONDET_FROM_EDGE``
    Start the bright-end non-detection band at the upper edge of the brightest
    bin (the brightest data point) instead of 0.1 dex above that bin's
    centre, which lies inside the brightest detected bin. The far end of the
    band is unchanged (``nondet_max_dlogL`` above the bin centre).
``BAQARO_QLF_CONTINUOUS_NOBS``
    Use the continuous effective count in the Poisson bins instead of rounding
    it to an integer (rounding 1.55-1.88 up to 2 moves the Cash optimum
    0.03-0.11 dex above the data).
``BAQARO_CORR_CROSS_DATA_EDGES``
    Volume-average the model cross-correlation on the data's own r_p bin
    edges (from ``Corr_data.xerrs``) instead of on the cached generic grid
    followed by interpolation onto the data abscissae.

Every switch changes the likelihood: tag chains with ``BAQARO_MCMC_NOTES``.
"""

import os

from baqaro.utils.fiducial import LIKELIHOOD_FIXES_DEFAULT

FIX_VARS = (
    "BAQARO_QLF_X_BARYCENTRE",
    "BAQARO_QLF_NONDET_FROM_EDGE",
    "BAQARO_QLF_CONTINUOUS_NOBS",
    "BAQARO_CORR_CROSS_DATA_EDGES",
)
MASTER_VAR = "BAQARO_LIKELIHOOD_FIXES"

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def enabled(var):
    """True if the correction ``var`` is on (its own variable, else the master)."""
    if var not in FIX_VARS:
        raise KeyError(f"{var!r} is not one of {FIX_VARS}")
    raw = os.environ.get(var, "").strip().lower()
    if raw:
        if raw in _TRUE:
            return True
        if raw in _FALSE:
            return False
        raise ValueError(f"{var}={raw!r}: expected one of {_TRUE + _FALSE}")
    master = os.environ.get(MASTER_VAR, "").strip().lower()
    if master:
        if master in _TRUE:
            return True
        if master in _FALSE:
            return False
        raise ValueError(f"{MASTER_VAR}={master!r}: expected one of {_TRUE + _FALSE}")
    return bool(LIKELIHOOD_FIXES_DEFAULT)


def active():
    """The corrections that are on, in ``FIX_VARS`` order."""
    return [v for v in FIX_VARS if enabled(v)]
