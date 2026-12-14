"""
PAPER FIGURE: distribution of the specific halo accretion rate.

Top panel  : per-redshift histograms of log10 of the specific halo accretion
             rate, Mdot_halo / M_halo  [Gyr^-1], coloured by redshift;
             dotted vertical lines mark the medians. (This reads the TOTAL
             specific halo accretion rate Mdot_halo / M_halo — i.e. NOT
             multiplied by the cold-accretion fraction. Swap the input file
             back to specific_cold_accretion_rates_*.npy for the cold variant.)
Bottom panel: redshift evolution of the median (line) and 16-84% band.

The halo family (full catalogue, no subsample; no BH-evolution run needed) is the
paper fiducial's, pinned by ``fiducial_data``. Two sources for the rows, same figure:

* the TOTAL-rate array ``specific_accretion_rates_<family>.npy`` written by
  ``core_functions/halo_mass_histories_saver.py``, read directly when it exists;
* otherwise the statistics cache ``halo_rate_figure_stats_<family>.npz`` (a few kB:
  per redshift the halo count, the five percentiles and the 30-bin histogram),
  built from the halo masses by ``plotting_paper/build_halo_rate_cache.py`` with
  the saver's own window and formula and checked bit for bit against the stored
  rate rows. The generation-2 family (``instant_new_v2``) has no total-rate array,
  so the fiducial figure reads the cache.

``BAQARO_HALO_RATE_FROM_ARRAYS=1`` refuses the cache (the array must exist);
``BAQARO_HALO_RATE_CACHE=<file>`` reads that cache file whatever is on disk.
``BAQARO_HALO_RATE_COLD=1`` renders the COLD variant from the cold-rate array,
which is DIFFERENT PHYSICS from the published figure -- it is not a substitute for it.

The on-disk arrays are (n_snapshots, n_halos) C-order, so a snapshot row is
``arr[i]``; the filename comes from ``sim_config.halo_histories_name()``.

Run:
    env BAQARO_SAVE_FIGS=1 BAQARO_HEADLESS=1 python -m baqaro.plotting_paper.plotting_halo_rate
Build the cache (once per halo family, ~1 h, ~80 GB):
    python -m baqaro.plotting_paper.build_halo_rate_cache --check-cold
"""

import os

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# Pin the paper fiducial run BEFORE sim_config / the os.environ reads below see
# the environment (it force-sets BAQARO_SIM / BAQARO_MAX_SNAP / BAQARO_FOLD_SUBHALO_MASS
# / BAQARO_MERGER_DELAY_MODE). Side-effecting import — must precede sim_config.
# BAQARO_SOURCE_DIR is intentionally left ambient (machine choice, not run identity).
from baqaro.plotting_paper import fiducial_data  # noqa: F401

from baqaro.utils.my_dir import get_input_path_HBT_data, get_output_path
from baqaro.utils.sim_config import halo_histories_name, simulation_name, max_snap
from baqaro.plotting_paper import build_halo_rate_cache as _cache

from baqaro.plotting_paper import plot_config
from baqaro.plotting_paper.plot_config import cmap_z
from baqaro.plotting_common.plot_config import save_fig, maybe_show


# ==============================================================================
# CONFIG
# ==============================================================================
name_fig = "halo_accretion_rate"

# Redshift-driven (sim-independent): for each target z the script picks the
# nearest snapshot in the loaded sim's z grid. One list, shared with the cache builder.
REDSHIFT_TARGETS = _cache.REDSHIFT_TARGETS

# The halo family follows sim_config (env-overridable; the side-effecting
# fiducial_data import above force-sets the BAQARO_* env vars it reads).
source_dir = os.environ.get("BAQARO_SOURCE_DIR", "machine_igm")
min_snap = 0


# ==============================================================================
# PATHS
# ==============================================================================
path_sim = get_input_path_HBT_data(source=source_dir)
path_out = get_output_path(source=source_dir)
redshift_file = os.path.join(path_sim, f"{simulation_name}/output_list.txt")

name_file_halos = halo_histories_name()
path_file_halo_masses = os.path.join(path_out, "halo_histories", f"halo_masses_{name_file_halos}.npy")
# TOTAL rate by default; BAQARO_HALO_RATE_COLD=1 selects the cold-accretion
# variant. The two arrays are generated separately by halo_mass_histories_saver,
# and they are NOT both present for every family -- the generation-2 fiducial
# family has only the cold one -- so the total-rate figure falls back to the
# statistics cache, and a missing input is reported with the alternatives rather
# than as a bare numpy FileNotFoundError.
_rate_cold = os.environ.get("BAQARO_HALO_RATE_COLD", "0") == "1"
_rate_stem = "specific_cold_accretion_rates" if _rate_cold else "specific_accretion_rates"
path_file_specific = os.path.join(path_out, "halo_histories", f"{_rate_stem}_{name_file_halos}.npy")
path_file_cache = os.environ.get("BAQARO_HALO_RATE_CACHE") or _cache.cache_path(path_out, name_file_halos)
_from_arrays_only = os.environ.get("BAQARO_HALO_RATE_FROM_ARRAYS", "0") == "1"
if os.environ.get("BAQARO_HALO_RATE_CACHE"):
    # An explicit cache file (e.g. the gate output in the logs) wins over the arrays.
    if _rate_cold or _from_arrays_only or not os.path.exists(path_file_cache):
        raise SystemExit(f"[halo-rate] BAQARO_HALO_RATE_CACHE={path_file_cache}: file missing, or combined "
                         "with BAQARO_HALO_RATE_COLD / BAQARO_HALO_RATE_FROM_ARRAYS")
    use_cache = True
else:
    use_cache = (not _rate_cold and not _from_arrays_only and not os.path.exists(path_file_specific)
                 and os.path.exists(path_file_cache))
if use_cache:
    # A cache older than its inputs is stale: the masses, or the rate arrays the jump
    # rule was patched into (marker file), changed after it was built.
    _inputs = [path_file_halo_masses,
               os.path.join(path_out, "halo_histories", f"jump_rate_patch_X{_cache.JUMP_X:g}_{name_file_halos}.json")]
    _newer = [p for p in _inputs if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(path_file_cache)]
    if _newer:
        raise SystemExit(f"\n[halo-rate] The statistics cache\n    {path_file_cache}\nis older than "
                         + ", ".join(os.path.basename(p) for p in _newer)
                         + "\n  -> rebuild it: python -m baqaro.plotting_paper.build_halo_rate_cache --check-cold\n")
elif not os.path.exists(path_file_specific):
    import glob as _glob
    _alt_stem = "specific_accretion_rates" if _rate_cold else "specific_cold_accretion_rates"
    _alt = os.path.join(path_out, "halo_histories", f"{_alt_stem}_{name_file_halos}.npy")
    _have = sorted(os.path.basename(f).split("_maxsnap")[1].split("_")[0]
                   for f in _glob.glob(os.path.join(path_out, "halo_histories",
                                                    f"{_rate_stem}_{simulation_name}_maxsnap*.npy")))
    raise SystemExit(
        f"\n[halo-rate] Missing the {'COLD' if _rate_cold else 'TOTAL'} specific "
        f"accretion-rate array for max_snap={max_snap}:\n    {path_file_specific}\n"
        f"  - max_snap values that DO have it: {_have or 'none'}\n"
        f"  - the other variant is {'present' if os.path.exists(_alt) else 'also absent'}"
        f"{' -> rerun with BAQARO_HALO_RATE_COLD=' + ('0' if _rate_cold else '1') if os.path.exists(_alt) else ''}\n"
        + ("" if _rate_cold else
           f"  - the statistics cache is {'refused (BAQARO_HALO_RATE_FROM_ARRAYS=1)' if _from_arrays_only else 'absent'}:\n"
           f"    {path_file_cache}\n"
           f"    build it with python -m baqaro.plotting_paper.build_halo_rate_cache --check-cold\n")
        + "  - or regenerate the array with core_functions/halo_mass_histories_saver.py\n")


# ==============================================================================
# LOAD
# ==============================================================================
snapshots = np.arange(min_snap, max_snap + 1)
redshifts = np.asarray(np.loadtxt(redshift_file))[snapshots]

if use_cache:
    print("Reading the halo-rate statistics cache", path_file_cache)
    _stats = np.load(path_file_cache)
    _stats_row = {int(s): k for k, s in enumerate(_stats["snapshots"])}
else:
    print("Loading halo masses from", path_file_halo_masses)
    # mmap, read-only. Layout is (n_snapshots, n_halos) C-order: arr[i] is a
    # contiguous, zero-copy row for snapshot i.
    halo_masses_all = np.load(path_file_halo_masses, mmap_mode="r")
    print("Loading specific accretion rates from", path_file_specific)
    halo_specific_accretion_rates_all = np.load(path_file_specific, mmap_mode="r")
    print("  array shape:", halo_masses_all.shape)


# ==============================================================================
# FIGURE
# ==============================================================================
fig = plt.figure(figsize=(6, 7))
gs = matplotlib.gridspec.GridSpec(2, 1, height_ratios=[3, 1])
ax1 = fig.add_subplot(gs[0])   # top: per-z histograms
ax2 = fig.add_subplot(gs[1])   # bottom: median vs redshift

# Snapshots nearest each target redshift (de-duplicated, in range).
snapshots_to_plot = []
for _tz in REDSHIFT_TARGETS:
    _i = int(np.argmin(np.abs(redshifts - _tz)))
    if _i <= max_snap and _i not in snapshots_to_plot:
        snapshots_to_plot.append(_i)
redshifts_plot = redshifts[snapshots_to_plot]
z_lo, z_hi = redshifts_plot.min(), redshifts_plot.max()
if use_cache and sorted(_stats_row) != sorted(snapshots_to_plot):
    raise SystemExit(f"[halo-rate] cache snapshots {sorted(_stats_row)} != figure snapshots "
                     f"{sorted(snapshots_to_plot)}: rebuild the cache")


def _z_color(z):
    return cmap_z((z - z_lo) / (z_hi - z_lo)) if z_hi > z_lo else cmap_z(0.5)


percentiles_plot = []
for i in snapshots_to_plot:
    redshift = redshifts[i]
    prev = max(i - 1, 0)  # mass at the previous snapshot (halo must exist)
    print(f"Working on z={redshift:.2f} (snap {i})")

    if use_cache:
        k = _stats_row[i]
        n, pcts, edges, dens = (int(_stats["n"][k]), _stats["pcts"][k],
                                _stats["edges"][k], _stats["density"][k])
    else:
        # Snapshot-major rows (NOT arr[:, i] — the array is (n_snap, n_halo)).
        # figure_stats: mask (halo present at the previous snapshot, rate > 0), clip
        # to [1e-8, 1e3] Gyr^-1, log10, percentiles + 30-bin density histogram.
        n, pcts, edges, dens = _cache.figure_stats(halo_masses_all[prev],
                                                   halo_specific_accretion_rates_all[i])
    if n == 0:
        print(f"  no positive accretion rates at snap {i}")
        continue
    print(f"  median={pcts[2]:.2f}, 16-84%=[{pcts[1]:.2f}, {pcts[3]:.2f}], N={n}")

    color = _z_color(redshift)
    # One point per bin at its left edge, weighted by the bin's density: the same
    # step outline as ax.hist(log_specific, bins=30, density=True).
    ax1.hist(edges[:-1], bins=edges, weights=dens, histtype="step", lw=2, color=color)
    ax1.axvline(pcts[2], ls=":", lw=1.5, color=color)
    percentiles_plot.append((redshift, pcts))

# Bottom panel: median + 16-84% band vs redshift (sorted by z).
percentiles_plot.sort(key=lambda t: t[0])
z_arr = np.array([t[0] for t in percentiles_plot])
pct_arr = np.array([t[1] for t in percentiles_plot])  # (N, 5)
p2p3, p16, p50, p84, p97p7 = (
    pct_arr[:, 0], pct_arr[:, 1], pct_arr[:, 2], pct_arr[:, 3], pct_arr[:, 4]
)

# 2-sigma band (2.3-97.7%), lighter alpha than the 1-sigma band.
ax2.fill_between(z_arr, p2p3, p97p7, alpha=0.08, color="darkgray", label="2.3-97.7%")
ax2.fill_between(z_arr, p16, p84, alpha=0.2, color="darkgray", label="16-84%")
ax2.plot(z_arr, p50, color="darkgray", lw=2, label="median")

# Redshift colorbar on the top panel.
cbar = fig.colorbar(
    plt.cm.ScalarMappable(cmap=cmap_z, norm=plt.Normalize(vmin=z_lo, vmax=z_hi)),
    ax=ax1,
)
cbar.set_label("Redshift")
cbar.set_ticks(np.arange(z_lo, z_hi, 0.6))

# Labels: top x-axis spells out "specific halo accretion rate" alongside
# the math; bottom y-axis uses just the math (axis is narrow). This reads the
# TOTAL specific halo accretion rate (no cold-fraction factor — see file
# docstring); the labels are generic so they hold for either variant.
ax1.set_xlabel(
    r"log$_{10}$ specific halo accretion rate, "
    r"s$\dot{M}_\mathrm{acc}$=$\dot{M}_{\rm halo}/M_{\rm halo}$ [Gyr$^{-1}$]"
)
_axis_quantity = r"$\log_{10}\, \dot{M}_{\rm halo}/M_{\rm halo}$ [Gyr$^{-1}$]"
ax1.set_ylabel("PDF")
ax1.set_yscale("log")
ax1.set_ylim(1e-5, 1e1)
ax1.set_xlim(-4.2, 2.1)
ax1.xaxis.set_minor_locator(AutoMinorLocator())

ax2.set_xlabel("Redshift")
ax2.set_ylabel(_axis_quantity)
ax2.set_yticks(np.arange(-2.5, 1.5, 0.5))
ax2.xaxis.set_minor_locator(AutoMinorLocator())
ax2.yaxis.set_minor_locator(AutoMinorLocator())

fig.subplots_adjust(left=0.16, right=0.965, top=0.965, bottom=0.08, hspace=0.25, wspace=0.0)

save_fig(fig, plot_config.FIGURES_DIR, name_fig, force_dir=True)
maybe_show()
