"""Shared access to the HBT-HERONS subhalo catalogue (``OrderedSubSnap_{snap:03d}.hdf5``).

One place for what several packages used to each do their own way: where the
catalogue and ``output_list.txt`` live for the active simulation and machine,
the per-snapshot redshifts and the nearest snapshot to a redshift, chunked
sequential reads of the billion-row datasets, reading a few fields for given
TrackIds with the unit conversions, positions/velocities for a sorted row
set, and the "every subhalo alive at this snapshot above a peak-mass cut"
catalogue. Extracted on 2026-11-04 from ``clustering_direct``,
``plotting_common/load_data_to_plot`` and several analysis packages; the
production saver's template-based readers stay in :mod:`orphan_classification`
and are untouched.

Conventions (verified on both FLAMINGO boxes):

* ``Subhalos/TrackId[i] == i`` -- the row index in any snapshot file IS the
  TrackId, and the file at snapshot ``s`` holds every track born at ``0..s``.
* Masses (``LastMaxMass``, ``Mbound``, ``BoundM200Crit``, ...) are in 1e10 Msun
  (``RAW_HBT_TO_MSUN``); positions are h-free comoving Mpc in ``[0, boxsize)``
  (``ComovingAveragePosition`` may need wrapping); velocities are physical
  peculiar km/s.
* Alive at snapshot ``s``: ``SnapshotIndexOfDeath == -1`` or ``> s``.
* h5py fancy indexing with millions of indices is pathologically slow (one
  hyperslab per element): read sequentially in blocks and index in numpy
  (:func:`read_chunked`, :func:`read_positions_velocities`).

``sim`` and ``source`` default to the active simulation (``sim_config``) and
``BAQARO_SOURCE_DIR`` -- read at CALL time, so a module importing this before
the environment is pinned does not freeze the machine choice.
"""
from __future__ import annotations

import os
import time

import h5py
import numpy as np

from baqaro.utils.my_dir import get_input_path_HBT_data
from baqaro.utils.my_units import halo_mass_units_hbt, mass_units

__all__ = [
    "RAW_HBT_TO_MSUN", "DEFAULT_ROW_FIELDS", "HBT_COLUMN_NAMES",
    "resolve_source", "resolve_sim", "box_cmpc",
    "hbt_dir", "hbt_template", "hbt_file", "redshift_file", "open_hbt",
    "simulation_redshifts", "snap_for_redshift",
    "read_chunked", "fancy_read_sorted", "alive_mask",
    "column_name", "convert_field", "read_rows", "read_positions_velocities",
    "read_positions", "select_alive_above_mass",
]

#: raw HBT mass field -> Msun (1e10; = halo_mass_units_hbt * mass_units, utils/my_units.py)
RAW_HBT_TO_MSUN = float(halo_mass_units_hbt) * float(mass_units)

#: HDF5 chunk cache for the multi-GB datasets.
_RDCC = dict(rdcc_nbytes=256 * 1024 * 1024, rdcc_nslots=10007)

DEFAULT_ROW_FIELDS = ("ComovingAveragePosition", "PhysicalAverageVelocity",
                      "LastMaxMass", "Mbound", "SnapshotIndexOfDeath")

#: HBT dataset -> the short column name the catalogue dicts use.
HBT_COLUMN_NAMES = {
    "ComovingAveragePosition": "pos",
    "PhysicalAverageVelocity": "vel",
    "LastMaxMass": "m_peak",
    "Mbound": "m_bound",
    "SnapshotIndexOfDeath": "death_snap",
}


# ---------------------------------------------------------------------------
# Where things are
# ---------------------------------------------------------------------------
def resolve_source(source=None):
    """The machine (``machine_igm`` / ``machine_cosma`` / ``local``): the argument,
    else ``BAQARO_SOURCE_DIR``, else ``machine_igm``."""
    return source or os.environ.get("BAQARO_SOURCE_DIR", "machine_igm")


def resolve_sim(sim=None):
    """The simulation name: the argument, else the active one (``sim_config``)."""
    if sim:
        return sim
    from baqaro.utils.sim_config import simulation_name
    return simulation_name


def box_cmpc(sim=None):
    """Box side in h-free comoving Mpc (2800 for both FLAMINGO boxes)."""
    from baqaro.utils.sim_config import SIMS, boxsize
    return float(SIMS[sim].boxsize) if sim else float(boxsize)


def hbt_dir(sim=None, source=None):
    return os.path.join(get_input_path_HBT_data(resolve_source(source)), resolve_sim(sim), "HBT_compressed")


def hbt_template(sim=None, source=None):
    """Format string consumable as ``template.format(snap_nr=s)`` (what
    ``halo_mass_histories_saver`` / ``orphan_classification`` take)."""
    return os.path.join(hbt_dir(sim, source), "OrderedSubSnap_{snap_nr:03d}.hdf5")


def hbt_file(snap, sim=None, source=None):
    return os.path.join(hbt_dir(sim, source), f"OrderedSubSnap_{int(snap):03d}.hdf5")


def redshift_file(sim=None, source=None):
    return os.path.join(get_input_path_HBT_data(resolve_source(source)), resolve_sim(sim), "output_list.txt")


def open_hbt(snap, sim=None, source=None, rdcc_mb=256):
    """Open one snapshot file read-only with an enlarged HDF5 chunk cache."""
    return h5py.File(hbt_file(snap, sim, source), "r",
                     rdcc_nbytes=int(rdcc_mb) * 1024 * 1024, rdcc_nslots=10007)


def simulation_redshifts(sim=None, source=None, max_snap=None):
    """Per-snapshot redshift from ``output_list.txt`` (index == snapshot number);
    ``max_snap`` truncates to ``max_snap + 1`` entries."""
    z = np.atleast_1d(np.loadtxt(redshift_file(sim, source)))
    return z if max_snap is None else z[: int(max_snap) + 1]


def snap_for_redshift(z_target, sim=None, source=None):
    """Nearest simulation snapshot to ``z_target``: ``(snap, z_snap)``."""
    zs = simulation_redshifts(sim, source)
    snap = int(np.argmin(np.abs(zs - z_target)))
    return snap, float(zs[snap])


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_chunked(dset, dtype, step=50_000_000, rows=None):
    """Sequential chunked read of a whole dataset, or a fancy read of ``rows``
    (any order, duplicates allowed) returned in the order given."""
    if rows is not None:
        rows = np.asarray(rows)
        order = np.argsort(rows)
        out = np.asarray(dset[rows[order]]).astype(dtype, copy=False)
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        return out[inv]
    N = dset.shape[0]
    out = np.empty((N,) + dset.shape[1:], dtype=dtype)
    for i0 in range(0, N, step):
        out[i0:i0 + step] = dset[i0:i0 + step]
    return out


def fancy_read_sorted(dataset, indices):
    """Fancy-index a 1D or 2D h5py dataset at ``indices`` (any order, duplicates
    allowed): h5py needs strictly increasing unique selections, so sort, read,
    unsort. Returns the dataset's dtype in the original order."""
    indices = np.asarray(indices)
    if indices.size == 0:
        return np.empty((0,) + dataset.shape[1:], dtype=dataset.dtype)
    uniq, inverse = np.unique(indices, return_inverse=True)
    data_uniq = dataset[uniq.tolist()] if uniq.size < 1024 else dataset[list(uniq)]
    return data_uniq[inverse]


def alive_mask(death_snap, snap):
    """HBT liveness at ``snap``: never died, or died after this snapshot."""
    death_snap = np.asarray(death_snap)
    return (death_snap == -1) | (death_snap > snap)


def column_name(name):
    return HBT_COLUMN_NAMES.get(name, name)


def convert_field(name, vals, box=None):
    """Masses to Msun, positions wrapped into the box; everything else as read."""
    if name in ("LastMaxMass", "Mbound", "BoundM200Crit"):
        return np.asarray(vals).astype(np.float64) * RAW_HBT_TO_MSUN
    if name in ("ComovingAveragePosition", "ComovingMostBoundPosition"):
        return np.mod(vals, box if box is not None else box_cmpc())
    return vals


def read_rows(snap, track_ids, fields=DEFAULT_ROW_FIELDS, sim=None, source=None):
    """A few HBT fields for given TrackIds (any order, duplicates allowed), as a dict
    ``{"track_id", "pos", "vel", "m_peak", "m_bound", "death_snap", ...}`` with
    the unit conversions of :func:`convert_field`."""
    tid = np.asarray(track_ids, dtype=np.int64)
    out = {"track_id": tid}
    box = box_cmpc(sim)
    with open_hbt(snap, sim, source) as f:
        N = f["Subhalos/TrackId"].shape[0]
        if tid.size and tid.max() >= N:
            raise ValueError(f"track id {tid.max()} >= N_subhalos={N} at snap {snap}: "
                             "object not born yet at this snapshot")
        uniq, inv = np.unique(tid, return_inverse=True)
        for name in fields:
            vals = np.asarray(f["Subhalos/" + name][uniq])
            out[column_name(name)] = convert_field(name, vals, box)[inv]
    return out


def read_positions_velocities(sub, rows, box=None, step=50_000_000):
    """Positions (wrapped, cMpc, float32) and velocities (km/s, float32) for SORTED
    row indices of an open ``Subhalos`` group, streaming the two (N, 3) datasets
    once instead of fancy-indexing them."""
    box = box if box is not None else box_cmpc()
    N = sub["TrackId"].shape[0]
    pos = np.empty((rows.size, 3), np.float32)
    vel = np.empty((rows.size, 3), np.float32)
    for i0 in range(0, N, step):
        sl = slice(i0, min(i0 + step, N))
        r = rows[(rows >= sl.start) & (rows < sl.stop)]
        if r.size == 0:
            continue
        o = np.searchsorted(rows, sl.start)
        pos[o:o + r.size] = np.mod(sub["ComovingAveragePosition"][sl][r - sl.start], box)
        vel[o:o + r.size] = sub["PhysicalAverageVelocity"][sl][r - sl.start]
    return pos, vel


def read_positions(snap, track_ids, sim=None, source=None, fancy_max=500_000):
    """``ComovingAveragePosition`` (N, 3) float64, wrapped into the box, for SORTED
    TrackIds. Small samples use one h5py fancy read; large ones read the whole
    dataset once and index in memory (cheaper than millions of scattered reads)."""
    ids = np.ascontiguousarray(track_ids)
    box = box_cmpc(sim)
    with open_hbt(snap, sim, source) as f:
        dset = f["Subhalos/ComovingAveragePosition"]
        N = dset.shape[0]
        if ids.size and ids.max() >= N:
            raise ValueError(f"global id {ids.max()} >= N_subhalos {N} at snap {snap} "
                             "— sample contains halos not yet born at this snapshot.")
        if ids.size <= fancy_max:
            pos = np.asarray(dset[ids])
        else:
            full = np.asarray(dset[:])
            pos = full[ids]
            del full
    return np.mod(pos, box)


def select_alive_above_mass(snap, log_m_min, mass_field="LastMaxMass", sim=None, source=None,
                            verbose=True, log_prefix="[hbt]"):
    """Every subhalo alive at ``snap`` with ``mass_field >= 10**log_m_min`` Msun, as a
    dict of arrays in ascending-TrackId order: ``snap``, ``z``, ``log_m_min``,
    ``mass_field``, ``track_id``, ``m_peak``, ``m_bound``, ``pos`` (cMpc, wrapped),
    ``vel`` (km/s). Streams each (N,) dataset once; ~80 s for the 1.4e9 rows of
    snap 39 at a 10^10.75 cut."""
    t0 = time.time()
    box = box_cmpc(sim)
    with open_hbt(snap, sim, source) as f:
        sub = f["Subhalos"]
        N = sub["TrackId"].shape[0]
        a = float(np.asarray(f["Cosmology/ScaleFactor"]).ravel()[0])
        death = read_chunked(sub["SnapshotIndexOfDeath"], np.int32)
        alive = alive_mask(death, snap)
        del death
        m_raw = read_chunked(sub[mass_field], np.float32)
        m = m_raw.astype(np.float64) * RAW_HBT_TO_MSUN
        del m_raw
        keep = alive & (m >= 10.0 ** log_m_min)
        del alive
        rows = np.flatnonzero(keep)
        del keep
        if verbose:
            print(f"  {log_prefix} snap {snap} (z={1/a-1:.4f}): N_subhalos={N:,}, "
                  f"kept {rows.size:,} alive with log10 {mass_field} >= {log_m_min:.3f} "
                  f"-> n = {rows.size / box**3:.3e} cMpc^-3  ({time.time()-t0:.0f}s)")
        cat = {"snap": snap, "z": 1.0 / a - 1.0, "log_m_min": log_m_min,
               "mass_field": mass_field, "track_id": rows.astype(np.int64),
               column_name(mass_field): m[rows]}
        del m
        cat["pos"], cat["vel"] = read_positions_velocities(sub, rows, box)
        other = "Mbound" if mass_field == "LastMaxMass" else "LastMaxMass"
        mo = read_chunked(sub[other], np.float32)
        cat[column_name(other)] = mo[rows].astype(np.float64) * RAW_HBT_TO_MSUN
        del mo
    if verbose:
        print(f"  {log_prefix} positions+velocities read ({time.time()-t0:.0f}s)")
    return cat
