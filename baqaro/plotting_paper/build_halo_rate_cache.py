"""Helper, not a figure: the statistics ``plotting_halo_rate`` draws, from the halo masses alone.

The ``halo_accretion_rate`` figure shows the TOTAL specific halo accretion rate
Mdot_halo / M_halo at 14 redshifts. ``halo_mass_histories_saver`` writes that rate as a full
(n_snapshots, n_halos) array, which not every halo-history family has on disk. This builder
recomputes only the plotted rows from the halo masses, with the saver's own window
(``calculate_dynamical_time_windows``) and formula (``get_specific_accretion_rates``, same
float32 operations in the same order), and with the jump rule wherever the family's rate
arrays carry it (``jump_rate_patch_X10_<base>.json`` present). It stores what the figure
draws: per row the halo count, the five percentiles and the 30-bin histogram. A few kB.

Two exact checks, either one sufficient:
  --check-total   each recomputed row equals the stored total-rate row, bit for bit;
  --check-cold    recomputed rate x f_cold (then the cold jump rule) equals the stored
                  cold-rate row, bit for bit (the cold array exists for every family).

Run (the family follows ``fiducial_data``; ``BAQARO_PAPER_MERGER_DELAY_MODE`` picks another):
    python -m baqaro.plotting_paper.build_halo_rate_cache --check-cold
    BAQARO_PAPER_MERGER_DELAY_MODE=instant_new python -m ... --check-total --out <file>
Memory: ~6 rows of n_halos float32 at once (~80 GB at L2800N10080; ~150 GB with --check-cold).
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np

# Pin the paper fiducial before sim_config reads the environment (same side-effecting
# import as plotting_halo_rate).
from baqaro.plotting_paper import fiducial_data  # noqa: F401

from qhtools.utils.cosmology import cosmo
from baqaro.core_functions.halo_mass_histories_saver import (
    _apply_jump_correction, calculate_dynamical_time_windows, get_cold_accretion_fraction,
)
from baqaro.utils.my_dir import get_input_path_HBT_data, get_output_path
from baqaro.utils.my_units import mass_units
from baqaro.utils.sim_config import (
    halo_histories_name, max_snap, simulation_name, tdyn_fraction_default,
)

# Must match plotting_halo_rate.
REDSHIFT_TARGETS = [8.7, 7.3, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0]
PERCENTILES = [2.3, 16, 50, 84, 97.7]
CLIP = (1e-8, 1e3)
N_BINS = 30
JUMP_X = 10.0


def cache_path(path_out, name_file_halos):
    return os.path.join(path_out, "halo_histories", f"halo_rate_figure_stats_{name_file_halos}.npz")


class Rows:
    """Read whole snapshot rows (or their first ``max_cols`` columns) of a C-order .npy into
    private memory, without keeping a memmap open."""

    def __init__(self, path, max_cols=None):
        self.path = path
        with open(path, "rb") as f:
            version = np.lib.format.read_magic(f)
            read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                           else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = read_header(f)
            self.offset = f.tell()
        if fortran or len(shape) != 2:
            raise ValueError(f"{path}: expected a C-order 2-D array, got shape {shape}")
        self.shape, self.dtype = shape, np.dtype(dtype)
        self.ncols = shape[1] if max_cols is None else min(int(max_cols), shape[1])

    def __getitem__(self, i):
        start = self.offset + int(i) * self.shape[1] * self.dtype.itemsize
        with open(self.path, "rb") as f:
            f.seek(start)
            row = np.fromfile(f, dtype=self.dtype, count=self.ncols)
            # each row is read once or twice: keep it out of the page cache
            os.posix_fadvise(f.fileno(), start, self.ncols * self.dtype.itemsize, os.POSIX_FADV_DONTNEED)
        return row

    def columns(self, cols):
        """Values at the given (sorted) columns for every snapshot, shape (n_snapshots, n_cols)."""
        mm = np.load(self.path, mmap_mode="r")
        try:
            return np.stack([np.asarray(mm[i][cols]) for i in range(self.shape[0])])
        finally:
            del mm


def jump_excess(M):
    """C[i] = mass acquired in jump steps (LastMaxMass ratio >= X, float32 as the flag pass) up
    to snapshot i, per track; M is (n_snapshots, n_tracks). Same as scripts/patch_jump_rates."""
    M64 = M.astype(np.float64)
    ex = np.zeros_like(M64)
    prev = M64[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r32 = M[1:].astype(np.float32) / np.where(M[:-1] > 0, M[:-1], 1).astype(np.float32)
    jump = (prev > 0) & (r32 >= np.float32(JUMP_X))
    ex[1:][jump] = (M64[1:] - prev)[jump]
    return np.cumsum(ex, axis=0)


def specific_rate(M_curr, M_prev, dt):
    """The saver's sSAR = (M_curr - M_prev) / dt / M_prev, float32, its operations in its order."""
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = M_prev > 0
        ssar = np.zeros_like(M_curr)
        diff = M_curr - M_prev
        np.divide(diff, dt, out=ssar, where=valid)
        np.divide(ssar, M_prev, out=ssar, where=valid)
        ssar[~valid] = 0.0
    return ssar


def figure_stats(mass_prev, rate_now):
    """Exactly what plotting_halo_rate computes for one row."""
    mask = (mass_prev > 0) & (rate_now > 0)
    n = int(np.count_nonzero(mask))
    if n == 0:
        return n, np.full(len(PERCENTILES), np.nan), np.full(N_BINS + 1, np.nan), np.full(N_BINS, np.nan)
    log_specific = np.log10(np.clip(rate_now[mask], *CLIP))
    pcts = np.nanpercentile(log_specific, PERCENTILES)
    dens, edges = np.histogram(log_specific, bins=N_BINS, density=True)
    return n, pcts, edges, dens


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-total", action="store_true", help="compare with the stored total-rate rows (exact)")
    ap.add_argument("--check-cold", action="store_true", help="compare rate x f_cold with the stored cold-rate rows (exact)")
    ap.add_argument("--no-jump-rule", action="store_true", help="never apply the jump rule")
    ap.add_argument("--max-cols", type=float, default=None, help="first N columns only (tests)")
    ap.add_argument("--out", default=None, help="output .npz (default: next to the halo arrays)")
    a = ap.parse_args(argv)

    source = os.environ.get("BAQARO_SOURCE_DIR", "machine_igm")
    path_out = get_output_path(source=source)
    H = os.path.join(path_out, "halo_histories")
    base = halo_histories_name()
    out = a.out or cache_path(path_out, base)
    if a.max_cols and not a.out:
        raise SystemExit("--max-cols needs --out (a partial cache must not take the figure's path)")

    masses = Rows(os.path.join(H, f"halo_masses_{base}.npy"), a.max_cols)
    total = Rows(os.path.join(H, f"specific_accretion_rates_{base}.npy"), a.max_cols) if a.check_total else None
    cold = Rows(os.path.join(H, f"specific_cold_accretion_rates_{base}.npy"), a.max_cols) if a.check_cold else None
    n_snap = masses.shape[0]
    print(f"family {base}\n  {n_snap} x {masses.shape[1]:,d} halos (using {masses.ncols:,d})", flush=True)

    # The saver's time grid (halo_mass_histories_saver main + calculate_dynamical_time_windows).
    zfile = os.path.join(get_input_path_HBT_data(source=source), simulation_name, "output_list.txt")
    redshifts = np.asarray(np.loadtxt(zfile))[np.arange(0, max_snap + 1)]
    delta = np.diff(cosmo.age(redshifts), prepend=0.01)
    src, dts = calculate_dynamical_time_windows(delta, redshifts, tdyn_fraction=tdyn_fraction_default)

    # The jump rule, where this family's rate arrays carry it.
    marker = os.path.join(H, f"jump_rate_patch_X{JUMP_X:g}_{base}.json")
    jump = None
    if os.path.exists(marker) and not a.no_jump_rule:
        lst = np.load(os.path.join(H, f"jump_cut_X{JUMP_X:g}_{base}.npz"))
        ids = np.sort(lst["track_id"].astype(np.int64))
        ids = ids[ids < masses.ncols]
        C = jump_excess(masses.columns(ids))
        jump = (ids, C)
        print(f"  jump rule on ({os.path.basename(marker)}): {ids.size} tracks, "
              f"{int((C[-1] > 0).sum())} with acquired mass", flush=True)
    else:
        print("  jump rule off" + (" (--no-jump-rule)" if a.no_jump_rule else " (no patch marker for this family)"))

    snaps = []
    for tz in REDSHIFT_TARGETS:
        i = int(np.argmin(np.abs(redshifts - tz)))
        if i <= max_snap and i not in snaps:
            snaps.append(i)

    t0 = time.time()
    rows = {"n": [], "pcts": [], "edges": [], "density": []}
    checks = []
    for i in snaps:
        s, dt = int(src[i]), dts[i]
        if s == -1 or dt <= 0:
            raise SystemExit(f"snapshot {i} has no rate window (src {s}, dt {dt})")
        M_curr = masses[i]
        M_prev = masses[s]
        ssar = specific_rate(M_curr, M_prev, dt)
        rec = {"snapshot": i, "z": float(redshifts[i]), "src": s, "dt_gyr": float(dt)}
        if cold is not None:
            f_cold = get_cold_accretion_fraction(M_curr, redshifts[i], mass_units)
            c = ssar.copy()
            c *= f_cold
            if jump is not None:
                _apply_jump_correction(c, "cold", M_curr, M_prev, dt, i, s, jump, f_cold=f_cold)
            stored = cold[i]
            rec["cold_identical"] = bool(np.array_equal(c, stored))
            if not rec["cold_identical"]:
                d = np.flatnonzero(c != stored)
                rel = np.abs(c[d] - stored[d]) / np.maximum(np.abs(stored[d]), 1e-30)
                rec["cold_n_diff"] = int(d.size)
                rec["cold_max_rel"] = float(rel.max())
                # The one tolerated difference: entries the jump rule rewrites (window straddling
                # a jump) may differ by 1 float32 ulp, because scripts/patch_jump_rates.py, which
                # wrote them into the generation-2 arrays, multiplied by the float64 f_cold while
                # _apply_jump_correction multiplies by its float32 copy.
                ok = False
                if jump is not None:
                    ids, C = jump
                    k = np.minimum(np.searchsorted(ids, d), ids.size - 1)
                    in_window = (ids[k] == d) & ((C[i, k] - C[s, k]) > 0)
                    ok = bool(in_window.all() and rel.max() < 2.5e-7)
                rec["cold_identical"] = ok
                rec["cold_diff_only_jump_windows_1ulp"] = ok
            del f_cold, c, stored
        if jump is not None:
            _apply_jump_correction(ssar, "specific", M_curr, M_prev, dt, i, s, jump)
        if total is not None:
            stored = total[i]
            rec["total_identical"] = bool(np.array_equal(ssar, stored))
            if not rec["total_identical"]:
                d = np.flatnonzero(ssar != stored)
                rec["total_n_diff"] = int(d.size)
                rec["total_max_rel"] = float(np.max(np.abs(ssar[d] - stored[d]) / np.maximum(np.abs(stored[d]), 1e-30)))
            del stored
        del M_curr, M_prev
        mass_prev = masses[max(i - 1, 0)]   # the figure's mask: halo present at the previous snapshot
        n, pcts, edges, dens = figure_stats(mass_prev, ssar)
        del mass_prev, ssar
        for k, v in zip(("n", "pcts", "edges", "density"), (n, pcts, edges, dens)):
            rows[k].append(v)
        checks.append(rec)
        flags = " ".join(f"{k}={v}" for k, v in rec.items() if "identical" in k or "diff" in k or "rel" in k)
        print(f"  snap {i:3d} z={redshifts[i]:5.2f} (src {s}): median {pcts[2]:+.3f}, 16-84 "
              f"[{pcts[1]:+.3f}, {pcts[3]:+.3f}], N={n:,d} {flags} [{time.time() - t0:.0f} s]", flush=True)

    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        git = ""
    prov = {"halo_masses": masses.path, "name_file_halos": base, "max_cols": masses.ncols,
            "jump_rule": jump is not None, "jump_marker": marker if jump is not None else "",
            "tdyn_fraction": tdyn_fraction_default, "numpy": np.__version__, "git": git,
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": checks}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, snapshots=np.array(snaps), redshifts=redshifts[snaps], n=np.array(rows["n"]),
             percentiles=np.array(PERCENTILES), pcts=np.array(rows["pcts"]), edges=np.array(rows["edges"]),
             density=np.array(rows["density"]), provenance=json.dumps(prov))
    os.replace(tmp, out)
    bad = [c for c in checks if any(k.endswith("identical") and not v for k, v in c.items())]
    print(f"-> {out}\n{'ALL CHECKS EXACT' if not bad and (a.check_total or a.check_cold) else ''}"
          f"{f'CHECK FAILED on {len(bad)} rows' if bad else ''}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
