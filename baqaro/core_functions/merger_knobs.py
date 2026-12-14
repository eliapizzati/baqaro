"""Merger-physics knobs applied to the BH-BH merger events of one snapshot.

The forward model (``main_evolution.py`` / ``main_evolution_chunked.py``)
deposits the full BH mass of every dying-and-merging halo into its target the
moment the halo tree says so. That is the *upper limit* of the BH merger
channel: every halo merger is a BH merger, at the halo-merger time, with no
mass lost. The three knobs below parametrise the ways real BH binaries fall
short of that, so the merger channel can be bracketed:

``fraction``  -- BAQARO_MERGER_FRACTION, default 1.0.
    Each BH-BH pair completes with this probability; the rest are dropped and
    the secondary's mass is lost from the population (stalled binaries,
    three-body ejections, recoil kicks that empty the halo). A Bernoulli draw
    from ``rng``, so it is reproducible for a fixed seed.
``q_min``     -- BAQARO_MERGER_QMIN, default 0.0.
    Pairs with mass ratio ``q = min(M1, M2) / max(M1, M2) < q_min`` never
    complete (the lighter BH's dynamical-friction time exceeds a Hubble time);
    their secondary mass is lost.
``fq``        -- BAQARO_MERGER_FQ_Q0 (default 0 = off) and BAQARO_MERGER_FQ_GAMMA
    (default 1), 2026-09-06. A mass-ratio-dependent completion probability
    ``f(q) = min(1, (q / q0)^gamma)``: unequal pairs stall (binary hardening,
    three-body ejections) while equal pairs complete. Contains the constant
    ``fraction`` (gamma -> 0 at fixed f) and the ``q_min`` step (gamma -> inf)
    as limits; drawn per pair from ``rng`` like ``fraction``.
``gw_loss``   -- BAQARO_MERGER_GW_LOSS, default 0.0.
    Scale factor on the gravitational-wave mass loss of the remnant,
    ``M_rem = (M1 + M2) (1 - gw_loss * (0.2 eta + 0.208 eta^2))`` with
    ``eta = q/(1+q)^2`` the symmetric mass ratio (Tichy & Marronetti 2008,
    non-spinning fit; 6.3% of the total mass for an equal-mass pair, 0.2 q
    of the secondary's mass for q << 1). ``gw_loss = 1`` is the physical
    value; it is a scale so the effect can be exaggerated for tests.

All three act only on pairs where BOTH black holes exist. A BH landing in a
halo that never seeded one is not a binary: it simply becomes that halo's BH,
untouched by the knobs (and it is not recorded in the merger catalogue
either, which already drops zero-mass partners on load).

The knobs are applied to the *immediate* (pre-chain-resolution) pairs, using
the destination mass at the start of the snapshot. For chains A -> B -> C in
one snapshot the GW loss of the (A, B) event therefore ignores B's own
deposit into C; the error is second order and confined to same-snapshot
chains.
"""

from __future__ import annotations

import os
from collections import namedtuple

import numpy as np


class MergerKnobs(namedtuple("MergerKnobs", "fraction q_min gw_loss fq_q0 fq_gamma",
                             defaults=(1.0, 0.0, 0.0, 0.0, 1.0))):
    """The knob set; positional order (fraction, q_min, gw_loss) is kept so the
    drivers' 3-tuples still work (missing fields take their defaults)."""
    __slots__ = ()

    @property
    def fq(self):
        return (self.fq_q0, self.fq_gamma)


MERGER_KNOBS_DEFAULT = MergerKnobs()


TM08_LINEAR = 0.2      # Tichy & Marronetti 2008, Eq. for M_f/M: 1 - 0.2 eta - 0.208 eta^2
TM08_QUADRATIC = 0.208


def read_merger_knobs_from_env():
    """``MergerKnobs`` from BAQARO_MERGER_FRACTION / _QMIN / _GW_LOSS / _FQ_Q0 / _FQ_GAMMA, validated."""
    fraction = float(os.environ.get("BAQARO_MERGER_FRACTION", "1"))
    q_min = float(os.environ.get("BAQARO_MERGER_QMIN", "0"))
    gw_loss = float(os.environ.get("BAQARO_MERGER_GW_LOSS", "0"))
    fq_q0 = float(os.environ.get("BAQARO_MERGER_FQ_Q0", "0"))
    fq_gamma = float(os.environ.get("BAQARO_MERGER_FQ_GAMMA", "1"))
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"BAQARO_MERGER_FRACTION={fraction} must be in (0, 1]")
    if not (0.0 <= q_min < 1.0):
        raise ValueError(f"BAQARO_MERGER_QMIN={q_min} must be in [0, 1)")
    if not (0.0 <= gw_loss <= 4.0):
        raise ValueError(f"BAQARO_MERGER_GW_LOSS={gw_loss} must be in [0, 4]")
    if not (0.0 <= fq_q0 < 1.0):
        raise ValueError(f"BAQARO_MERGER_FQ_Q0={fq_q0} must be in [0, 1) (0 = off)")
    if not (fq_gamma > 0.0):
        raise ValueError(f"BAQARO_MERGER_FQ_GAMMA={fq_gamma} must be > 0")
    return MergerKnobs(fraction, q_min, gw_loss, fq_q0, fq_gamma)


def merger_knobs_active(fraction=1.0, q_min=0.0, gw_loss=0.0, fq_q0=0.0, fq_gamma=1.0):
    return fraction < 1.0 or q_min > 0.0 or gw_loss > 0.0 or fq_q0 > 0.0


def merger_knob_suffix(fraction=1.0, q_min=0.0, gw_loss=0.0, fq_q0=0.0, fq_gamma=1.0):
    """Filename tokens, one per knob off its default (see sim_config.physics_toggle_suffix)."""
    s = ""
    if fraction < 1.0:
        s += f"_fmrg{fraction:g}"
    if q_min > 0.0:
        s += f"_qmin{q_min:g}"
    if fq_q0 > 0.0:
        s += f"_fq{fq_q0:g}g{fq_gamma:g}"
    if gw_loss > 0.0:
        s += f"_gwloss{gw_loss:g}"
    return s


def completion_probability_fq(q, q0, gamma):
    """``f(q) = min(1, (q/q0)^gamma)``; 1 everywhere when ``q0 <= 0`` (off)."""
    q = np.asarray(q, dtype=np.float64)
    if q0 <= 0.0:
        return np.ones_like(q)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.minimum(1.0, np.power(np.maximum(q, 0.0) / q0, gamma))


def gw_mass_loss_fraction(q):
    """Fraction of M1 + M2 radiated, Tichy & Marronetti (2008) non-spinning fit."""
    q = np.asarray(q, dtype=np.float64)
    eta = q / (1.0 + q) ** 2
    return TM08_LINEAR * eta + TM08_QUADRATIC * eta ** 2


def apply_merger_knobs(src_masses, dest_masses, *, fraction=1.0, q_min=0.0,
                       gw_loss=0.0, rng=None, fq=(0.0, 1.0)):
    """Decide which of this snapshot's BH deposits happen and with what mass.

    Parameters
    ----------
    src_masses : (N,) BH mass of each dying halo (its deposit before the knobs).
    dest_masses : (N,) BH mass of the immediate target at the start of the
        snapshot (post-accretion, pre-merger).
    fraction, q_min, gw_loss, fq : see the module docstring; ``fq = (q0, gamma)``.
    rng : ``numpy.random.Generator``, required when ``fraction < 1`` or ``q0 > 0``.

    Returns
    -------
    keep : (N,) bool -- pairs that still merge.
    deposit : (N,) float64 -- mass to add to the target for the kept pairs
        (``src_masses`` minus the GW loss); entries of dropped pairs are 0.
    stats : dict with the counts and masses removed by each knob.
    """
    src = np.asarray(src_masses, dtype=np.float64)
    dst = np.asarray(dest_masses, dtype=np.float64)
    n = src.size
    keep = np.ones(n, dtype=bool)
    stats = dict(n_pairs=int(n), n_binary=0, n_dropped_qmin=0, n_dropped_fq=0, n_dropped_fraction=0,
                 mass_dropped=0.0, mass_gw_lost=0.0)
    fq_q0, fq_gamma = fq
    if n == 0:
        return keep, src.copy(), stats

    binary = (src > 0.0) & (dst > 0.0)
    stats["n_binary"] = int(binary.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(binary, np.minimum(src, dst) / np.maximum(np.maximum(src, dst), 1e-300), 1.0)

    if q_min > 0.0:
        drop = binary & (q < q_min)
        stats["n_dropped_qmin"] = int(drop.sum())
        stats["mass_dropped"] += float(src[drop].sum())
        keep &= ~drop
    if fq_q0 > 0.0:
        if rng is None:
            raise ValueError("apply_merger_knobs: rng is required when fq q0 > 0")
        drop = binary & keep & (rng.random(n) >= completion_probability_fq(q, fq_q0, fq_gamma))
        stats["n_dropped_fq"] = int(drop.sum())
        stats["mass_dropped"] += float(src[drop].sum())
        keep &= ~drop
    if fraction < 1.0:
        if rng is None:
            raise ValueError("apply_merger_knobs: rng is required when fraction < 1")
        drop = binary & keep & (rng.random(n) >= fraction)
        stats["n_dropped_fraction"] = int(drop.sum())
        stats["mass_dropped"] += float(src[drop].sum())
        keep &= ~drop

    deposit = np.where(keep, src, 0.0)
    if gw_loss > 0.0:
        loss = np.where(binary & keep, gw_loss * gw_mass_loss_fraction(q) * (src + dst), 0.0)
        loss = np.minimum(loss, deposit)          # never remove more than the deposit
        stats["mass_gw_lost"] = float(loss.sum())
        deposit = deposit - loss
    return keep, deposit, stats
