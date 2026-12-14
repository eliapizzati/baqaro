"""
Centralized simulation configuration.

All entry points should import sim parameters from this module rather
than redefining them locally. To switch the pipeline between simulations,
set ``BAQARO_SIM`` (default ``L2800N10080``) — every consumer picks up the
new sim through the module-level aliases (``boxsize``,
``N_particles_per_side``, ``simulation_name``, ``max_snap``,
``fold_subhalo_mass``, ``merger_delay_mode``).

Per-run overrides
-----------------
``max_snap`` (``BAQARO_MAX_SNAP``), ``fold_subhalo_mass``
(``BAQARO_FOLD_SUBHALO_MASS``) and ``merger_delay_mode``
(``BAQARO_MERGER_DELAY_MODE``) are exposed as env-overridable module-level
defaults. Individual scripts may still shadow them locally for testing
(e.g. ``max_snap = 14``) without affecting other consumers.
"""

import os
import re
from dataclasses import dataclass


_ENV_TRUE = ("1", "true", "yes", "on")
_ENV_FALSE = ("0", "", "false", "no", "off")


def env_bool(name, default=False):
    """Tolerantly parse a ``BAQARO_*`` boolean environment variable.

    Truthy: ``1`` / ``true`` / ``yes`` / ``on``; falsy: ``0`` / ``""`` /
    ``false`` / ``no`` / ``off`` (case-insensitive, whitespace-stripped).
    Unset or unrecognised → ``default``.

    Single canonical home for model/data-affecting toggle parsing, so
    ``BAQARO_MERGER_ON=true`` can never silently read as False the way a strict
    ``== "1"`` comparison would. Cosmetic
    toggles (headless / save-figs / plot flags) deliberately keep their local
    ``== "1"`` checks — the tolerant parser is reserved for toggles that change
    the physics or the on-disk data.
    """
    val = os.environ.get(name)
    if val is None:
        return default
    v = val.strip().lower()
    if v in _ENV_TRUE:
        return True
    if v in _ENV_FALSE:
        return False
    return default


@dataclass(frozen=True)
class SimSpec:
    """Specification of a SWIFT/HBT simulation."""

    # Comoving box side length in **Mpc**, h-FREE. FLAMINGO names its boxes in
    # comoving Mpc (L2800 = 2.8 cGpc), and every consumer uses ``boxsize**3``
    # directly as a Mpc^3 volume for the h-free Mpc^-3 mass functions.
    # Do NOT "fix" this by dividing by h.
    boxsize: int
    N_particles_per_side: int   # DM particles per side
    max_snap: int               # default production max snapshot index

    # Mass-bin geometry for the stratified subsample, in log10(M_halo / Msun).
    # Resolution-dependent, so it lives per-simulation rather than as a global.
    #
    #   log_M_lo : should sit just below the lowest populated bin at this
    #              simulation's resolution (nbound_threshold = 40 particles).
    #              Alive-at-z_root halos BELOW it are dropped from the subset
    #              entirely — closure only recovers them if they later merge
    #              into a heavier descendant — so a floor set too high
    #              undercounts the faint end.
    #   log_M_hi : the mirror image. Alive halos AT OR ABOVE it fall outside
    #              the digitize range, are never selected as roots, and being
    #              alive cannot enter via closure either, so they are silently
    #              DROPPED. At 15.5 this bites only below z ~ 0.16, where the
    #              2.8 cGpc boxes first produce haloes above 10^15.5 (14 of
    #              them by z=0, the largest 10^15.63).
    #   n_bins   : chosen to give ~0.25 dex bins across [log_M_lo, log_M_hi].
    #
    # Consumers derive the on-disk subset tag from this geometry (see
    # ``tree_subsample.resolve_subset_tag``), so changing any of the three
    # repoints every bare run at a different subset. Override per run with
    # BAQARO_SUBSAMPLE_LOG_M_LO / _HI / _NBINS.
    subsample_log_M_lo: float = 11.0
    subsample_log_M_hi: float = 15.5
    subsample_n_bins: int = 18

    # Time-window averaging fraction for accretion-rate computation
    # (see calculate_dynamical_time_windows). Larger value ⇒ wider
    # lookback when Δt[i] < tdyn_fraction × t_dyn — useful for sims
    # whose Δt/t_dyn is small enough that single-snap rates are noisy.
    # 0.20 is the legacy L2800N5040 default; 0.25 is a slight bump for
    # L2800N10080 whose Δt/t_dyn cadence is finer in some regimes.
    tdyn_fraction_default: float = 0.2

    # Histogram bin ranges for the training pipeline's saved functions.
    # These MUST be sim-aware because L2800N10080's 0.9 dex lower halo
    # resolution floor lets it populate halo-mass bins down to log M ~ 10.5
    # that L2800N5040 cannot resolve. Default values below are the
    # L2800N5040 production ranges; override in the L2800N10080 SimSpec.
    log_M_halo_qhmf_lo: float = 11.5   # QHMF lowest log10(M_halo / Msun) edge
    log_M_halo_qhmf_hi: float = 14.5   # QHMF highest log10(M_halo / Msun) edge

    # ---------------------------------------------------------------- z grids
    # TWO grids, deliberately separate. Sharing one constant is a trap: the
    # multinode forward run and the training pipeline would read the same
    # tuple, so widening the grid for a forward run would silently re-index
    # every training HDF5 and desync the emulators built on them.
    #
    # Both MUST be sim-specific because the snap → z mapping differs between
    # boxes (snap 28 = z=2.5 on L2800N5040 but z=9.8 on L2800N10080, which has
    # 145 snaps vs 79). Each consumer filters to ``[s for s in <grid> if s <=
    # max_snap]``, so short-range runs get a truncated but z-correct subset.

    # (1) TRAINING grid — emulation/main_training.py. The emulators' z axis.
    # The L2800N5040 default samples z ≈ 7.3, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0,
    # 1.5, 1.0, 0.75, 0.5, 0.25, 0.0 — keep its content stable for regression
    # compatibility with existing training HDF5s. The L2800N10080 list mirrors
    # that z grid as closely as the available snapshot schedule allows.
    # ⚠ Changing this invalidates existing training data / emulators.
    training_snapshots_default: tuple = (6, 8, 10, 14, 18, 28, 38, 48, 58, 63, 68, 73, 78)

    # (2) MULTINODE EVOLUTION grid — core_functions/main_evolution_chunked.py.
    # The z grid of the full-box forward run's summary stats, and the default
    # set of per-halo catalogue anchors. Free to be much denser than the
    # training grid: stats are ~KB, and only the CATALOGUE dump is expensive
    # (~n_union × 4 B × 2 ≈ 18 GB per anchor at the full box), which
    # BAQARO_CATALOG_ANCHOR_SNAPS can restrict to a subset independently.
    # ``None`` ⇒ fall back to the training grid.
    multinode_evolution_snapshots_default: tuple | None = None

    # NOTE: plotting scripts are redshift-driven (declare their own
    # REDSHIFT_TARGETS list and resolve via argmin against the loaded sim's
    # redshifts array). No sim-specific snapshot-to-plot table needed.

    @property
    def name(self) -> str:
        return "L{:04d}N{:04d}".format(self.boxsize, self.N_particles_per_side)


# Registry of known simulations.
#
# ``max_snap`` is the *production default* for each sim (highest snapshot
# index currently usable). Scripts may override locally for testing.
#
# Subsample geometry: ``log_M_lo`` is tuned to the lowest populated bin
# at the sim's resolution floor (nbound_threshold=40 particles ≡ ~0.9 dex
# lower at L2800N10080 because each particle is 8× lighter). Bumping
# log_M_lo down captures the faint-end halo population that would
# otherwise miss the subsample (an alive-at-z_root halo below log_M_lo
# is dropped even by closure). See ``core_functions/tree_subsample.py``.
SIMS = {
    "L2800N5040": SimSpec(
        boxsize=2800,
        N_particles_per_side=5040,
        max_snap=78,
        subsample_log_M_lo=11.0,
        subsample_log_M_hi=15.5,
        subsample_n_bins=18,
    ),
    "L2800N10080": SimSpec(
        boxsize=2800,
        N_particles_per_side=10080,
        max_snap=144,  # z=0 production target (snap 144). Set BAQARO_MAX_SNAP
                       # lower for short-range (higher-z) runs.
        # 8× more particles → 8× lighter m_p → halo floor drops ~0.9 dex.
        # ⚠ The geometry below ("K22": log_M_hi=15.5 over 22 bins) is what the
        # adopted fiducial was built on — its training set, emulators, chains
        # and forward run all carry
        # `subset/tag = root144_flatN500000_K22_logM10.0to15.5_seed42_v3`.
        # A bare run has to reproduce the fiducial, so the default follows it.
        # A "K24" variant (log_M_hi=16.0, n_bins=24) also exists on disk and
        # loads with explicit
        # BAQARO_SUBSAMPLE_LOG_M_HI=16.0 BAQARO_SUBSAMPLE_NBINS=24.
        subsample_log_M_lo=10.0,
        subsample_log_M_hi=15.5,
        subsample_n_bins=22,  # ~0.25 dex bin width over 10.0-15.5
        tdyn_fraction_default=0.25,
        # The L2800N5040 z ladder remapped onto the 145-snap L2800N10080
        # schedule (nearest snapshot to each target z), plus half-integer rungs
        # at z = 6.5, 5.5, 4.5, 3.5 that densify the range where the QLF and
        # BHMF data live. Short-range runs are auto-filtered by ``max_snap``,
        # so the post-z=1.5 entries are simply ignored until reached.
        # target z → snap (achieved z) — verified against output_list.txt:
        # 7.26→35 (7.315), 6.50→37 (6.708), 6.04→39 (6.145), 5.50→42 (5.377),
        # 5.00→44 (5.024), 4.50→47 (4.532), 4.00→51 (3.937), 3.50→54 (3.534),
        # 3.00→59, 2.50→65, 2.00→71, 1.50→78, 1.00→90, 0.75→98 (0.741),
        # 0.50→107, 0.25→118 (0.261), 0.00→144
        # (z=6.5 takes snap 37 rather than the nearest snap 38 (z=6.421), which
        # sits only 0.28 in z from the z=6.04 rung.)
        training_snapshots_default=(35, 37, 39, 42, 44, 47, 51, 54, 59, 65, 71,
                                    78, 90, 98, 107, 118, 144),
        # Multinode forward-run grid: a strict SUPERSET of the 17 training
        # rungs above, so it reproduces the training z ladder exactly and
        # refines between its rungs. 41 snapshots, z = 8.68 → 0, median Δz 0.21
        # against 0.50 for training. All 41 carry real HBT data — the
        # catalogue is complete over 0..144, with no nearest-snap fallbacks.
        multinode_evolution_snapshots_default=(
            31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 49,
            51, 52, 54, 56, 59, 62, 65, 68, 71, 74, 75, 77, 78, 80, 83, 85,
            90, 96, 98, 103, 107, 111, 118, 122, 144),
        # 1 dex lower halo-mass floor than L2800N5040 (matches the
        # resolution gain from 8× more particles).
        log_M_halo_qhmf_lo=10.5,
        log_M_halo_qhmf_hi=14.5,
    ),
}

# === Production default ===
# The L2800N10080 z=0 (max_snap=144) configuration is the production
# baseline; the full-range halo arrays are available on disk. Set
# BAQARO_MAX_SNAP lower for short-range (higher-z) runs.


# === Active simulation ===
# Set the ``BAQARO_SIM`` env var to switch — e.g.
#   BAQARO_SIM=L2800N5040 python -m ...
# This is preferred over editing the default below, because it lets parallel
# jobs target different sims without race-y file edits.
ACTIVE_SIM = os.environ.get("BAQARO_SIM", "L2800N10080")


SIM = SIMS[ACTIVE_SIM]

# Module-level aliases resolved from the active simulation. Import these
# rather than hardcoding values:
#     from baqaro.utils.sim_config import boxsize, max_snap
boxsize = SIM.boxsize
N_particles_per_side = SIM.N_particles_per_side
simulation_name = SIM.name

# ``max_snap`` honours the per-run ``BAQARO_MAX_SNAP`` override and falls back
# to the active simulation's production default (144 for L2800N10080 at z=0,
# 78 for L2800N5040). Import it from here rather than re-reading the env var
# with a hardcoded fallback, which would not track the active simulation.
max_snap = int(os.environ.get("BAQARO_MAX_SNAP", str(SIM.max_snap)))

# --- Halo-data variant selection (single source of truth) ------------------
# Both flags select which on-disk halo products / merger classification a run
# consumes, and are appended to output filenames downstream. Centralised here
# so every entry point shares one default; override per run with the env vars.
#
#   fold_subhalo_mass  — load the mass-conserving ``_foldmass`` halo
#                        files (BAQARO_FOLD_SUBHALO_MASS=1/0, default on).
#   merger_delay_mode  — halo merger-timing classification
#                        (BAQARO_MERGER_DELAY_MODE, default "instant_new").
fold_subhalo_mass = env_bool("BAQARO_FOLD_SUBHALO_MASS", True)

# Merger-timing modes understood by ``core_functions.halo_mass_histories_saver
# .get_merger_trees`` (and appended to halo-product filenames when not
# "instant_old").
MERGER_DELAY_MODES = (
    "instant_old",
    "instant_new",
    "no_merge",
)
MERGER_DELAY_MODE_ALIASES = {
}


# Product GENERATION tag (2026-09-09): ``<mode>_v<N>`` names a fresh generation
# of the halo products (arrays, trees, reverse index, subset + eager caches,
# multinode partitions, forward runs, training files) built with the SAME
# physics as ``<mode>``. The tag is part of every filename because every
# builder appends the full mode token, so a new generation never overwrites or
# reuses an older one -- the only way to rebuild the production inputs without
# touching the files the published products were made from. Behaviour is
# decided on the FAMILY (``merger_mode_family``); the tag is naming only.
# ``instant_new_v2`` = the first regeneration after the SinkTrackId repair (unwrapped sink
# targets, Bug-#13 fold on the right parents). No tag = generation 1.
PRODUCT_GENERATION_RE = re.compile(r"^(?P<family>.+?)_v(?P<gen>[1-9]\d*)$")


def split_merger_delay_mode(mode):
    """``(family, generation)`` of a mode token; generation is None when untagged."""
    m = PRODUCT_GENERATION_RE.match(str(mode))
    if m is None:
        return str(mode), None
    return m.group("family"), int(m.group("gen"))


def merger_mode_family(mode):
    """The mode that decides behaviour: the token with its ``_v<N>`` tag stripped."""
    return split_merger_delay_mode(mode)[0]


def with_generation(family, generation):
    """``family`` tagged with ``_v<generation>`` (None / 1 -> untagged)."""
    return family if generation in (None, 1) else f"{family}_v{int(generation)}"


def canonical_merger_delay_mode(mode, warn=True):
    """Map a legacy mode name to its canonical one; unknown names pass through.
    A ``_v<N>`` generation tag is preserved on the canonical family."""
    family, gen = split_merger_delay_mode(mode)
    canon = MERGER_DELAY_MODE_ALIASES.get(family, family)
    if warn and canon != family:
        import warnings
        warnings.warn(f"merger_delay_mode={family!r} is a legacy alias of {canon!r}; "
                      f"using {canon!r}",
                      DeprecationWarning, stacklevel=2)
    return with_generation(canon, gen)




def is_merger_delay_mode(mode):
    """True for a usable canonical mode (one of MERGER_DELAY_MODES), with or
    without a ``_v<N>`` generation tag."""
    family = merger_mode_family(mode)
    return family in MERGER_DELAY_MODES


# Default = the fiducial's halo generation (utils/fiducial.py, 2026-10-25):
# a bare run reads the generation-2 products; a max_snap without them fails loudly.
from baqaro.utils import fiducial as _fid_mode   # literals only, safe here
merger_delay_mode = canonical_merger_delay_mode(
    os.environ.get("BAQARO_MERGER_DELAY_MODE", _fid_mode.MERGER_DELAY_MODE))

# --- Halo-mass definition (2026-11-06) ---------------------------------------
# Which per-subhalo mass the halo-history arrays hold (``halo_mass_histories_saver``
# reads it; every consumer inherits it through the ``_mdef_{key}`` filename token,
# which ``halo_histories_name`` and ``RunIdentity.halo_tokens`` append right after
# the merger-mode token). ``lastmax`` is the historical definition and emits no
# token, so every pre-2026-11 filename is unchanged.
#
#   key              per-snapshot mass                       over time
#   lastmax          Subhalos/LastMaxMass                    HBT's own running peak of Mbound
#   nested_peak      nested_sum(Mbound)                      running max over snapshots
#   nested           nested_sum(Mbound)                      raw, forward-filled after death
#   m200c_incl_peak  BoundM200Crit + nested sats within R200 running max  (the SO-like inclusive mass)
#   m200c_incl       same                                    raw, forward-filled
#   mbound_incl_peak Mbound + nested sats within R200c       running max  (bound-inclusive, no pseudo-evolution)
#   mbound_incl      same                                    raw, forward-filled
#   mbound_peak    Mbound                       running max (gate: must reproduce lastmax)
#   mbound         Mbound                       raw, forward-filled
#   m200c_peak     BoundM200Crit                running max
#   m200c          BoundM200Crit                raw, forward-filled
#
# ``nested_sum`` = the subhalo's own Mbound plus the Mbound of everything nested
# below it (Subhalos/NestedParentTrackId, any depth) = the FoF group's bound mass
# (``hbt_catalog.nested_sum``; measured equal to the HostHaloId sum).
# ``m200c_incl`` = the subhalo's BoundM200Crit (its own bound particles inside its
# 200 rho_crit radius) plus the Mbound of every subhalo nested below it, any depth,
# whose centre lies inside that radius (periodic distances): the spherical-overdensity
# inclusive mass that SOAP's M200c measures, minus the unbound particles in the
# sphere; unlike the FoF-bound nested sum it does not count bridged or infalling
# neighbours outside R200c (2026-11-06). The sub-threshold mass fold is OFF for both inclusive
# families, which already contain their sub-threshold substructure.
@dataclass(frozen=True)
class HaloMassDef:
    field: str            # HBT dataset under Subhalos/
    nested: bool          # sum over the NestedParentTrackId hierarchy (FoF-bound mass)
    peak: bool            # running maximum over snapshots (else forward fill)
    so_incl: bool = False  # + nested subhalos within the object's BoundR200Crit (SO-like)

    @property
    def inclusive(self):
        """Contains its own substructure: the fold must be off."""
        return self.nested or self.so_incl


HALO_MASS_DEFS = {
    "lastmax": HaloMassDef("LastMaxMass", False, False),
    "nested_peak": HaloMassDef("Mbound", True, True),
    "nested": HaloMassDef("Mbound", True, False),
    "mbound_peak": HaloMassDef("Mbound", False, True),
    "mbound": HaloMassDef("Mbound", False, False),
    "m200c_peak": HaloMassDef("BoundM200Crit", False, True),
    "m200c": HaloMassDef("BoundM200Crit", False, False),
    "m200c_incl_peak": HaloMassDef("BoundM200Crit", False, True, so_incl=True),
    "m200c_incl": HaloMassDef("BoundM200Crit", False, False, so_incl=True),
    # bound mass of the object + nested subhalos within its R200c: no FoF bridging (satellites
    # beyond R200c excluded) and no pseudo-evolution (the base is the bound mass, not an SO mass)
    "mbound_incl_peak": HaloMassDef("Mbound", False, True, so_incl=True),
    "mbound_incl": HaloMassDef("Mbound", False, False, so_incl=True),
}
INCLUSIVE_KEY_PREFIXES = ("nested", "m200c_incl", "mbound_incl")   # mirrored in run_identity (import-free)
HALO_MASS_DEF_DEFAULT = _fid_mode.HALO_MASS_DEF


def canonical_halo_mass_def(key):
    """Validate a halo-mass-definition key (``BAQARO_HALO_MASS_DEF``); empty = default."""
    key = (key or "").strip() or HALO_MASS_DEF_DEFAULT
    if key not in HALO_MASS_DEFS:
        raise ValueError(f"unknown halo-mass definition {key!r}; "
                         f"BAQARO_HALO_MASS_DEF must be one of {sorted(HALO_MASS_DEFS)}")
    return key


def halo_mass_def_token(key):
    """``""`` for ``lastmax`` (no token, historical names unchanged), else ``_mdef_{key}``."""
    key = canonical_halo_mass_def(key)
    return "" if key == "lastmax" else f"_mdef_{key}"


def is_nested_def(key):
    return HALO_MASS_DEFS[canonical_halo_mass_def(key)].nested


def is_inclusive_def(key):
    return HALO_MASS_DEFS[canonical_halo_mass_def(key)].inclusive


def is_peak_def(key):
    return HALO_MASS_DEFS[canonical_halo_mass_def(key)].peak


halo_mass_def = canonical_halo_mass_def(os.environ.get("BAQARO_HALO_MASS_DEF", ""))


def check_fold_for_halo_mass_def(fold, key):
    """The sub-threshold mass fold deposits a sub-threshold satellite's mass on the parent it sinks
    into; a NESTED definition already holds that satellite inside the parent's mass
    (while nested, and in the parent's own Mbound after the sink), so folding would
    count it twice. Nested keys therefore require ``fold_subhalo_mass=False`` (the
    name carries no ``_foldmass``); raise otherwise, both in the saver and in every
    consumer, so a wrong launch fails before touching data."""
    key = canonical_halo_mass_def(key)
    if fold and HALO_MASS_DEFS[key].inclusive:
        raise ValueError(f"halo-mass definition {key!r} is inclusive, it already contains "
                         "the sub-threshold substructure the fold would deposit: set "
                         "BAQARO_FOLD_SUBHALO_MASS=0 with BAQARO_HALO_MASS_DEF=" + key)


check_fold_for_halo_mass_def(fold_subhalo_mass, halo_mass_def)

# Subsample geometry aliases (resolution-dependent; see SimSpec docstring).
subsample_log_M_lo = SIM.subsample_log_M_lo
subsample_log_M_hi = SIM.subsample_log_M_hi
subsample_n_bins = SIM.subsample_n_bins

# Time-window averaging fraction (sim-dependent — finer Δt/t_dyn at
# L2800N10080 motivates a slightly larger value than L2800N5040).
tdyn_fraction_default = SIM.tdyn_fraction_default

# ---------------------------------------------------------------------------
# Snapshot (z) grids — see SimSpec. TWO grids with separate owners:
#   training_snapshots_default            -> emulation/main_training.py
#   multinode_evolution_snapshots_default -> core_functions/main_evolution_chunked.py
# Keep them distinct: widening the forward-run grid must NOT re-index the
# training HDF5s / emulators.
# ---------------------------------------------------------------------------
def _parse_snap_list(env_name, fallback):
    """Comma-separated snapshot list from the env, else ``fallback``.

    Sorted + de-duplicated. Raises on a non-integer entry rather than silently
    dropping it (a typo'd grid would otherwise produce a valid-looking run on
    the wrong redshifts).
    """
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(fallback)
    try:
        snaps = sorted({int(s) for s in raw.split(",") if s.strip()})
    except ValueError as exc:
        raise ValueError(f"{env_name}={raw!r}: expected comma-separated ints") from exc
    if not snaps:
        raise ValueError(f"{env_name}={raw!r}: parsed to an empty snapshot list")
    return snaps


training_snapshots_default = _parse_snap_list(
    "BAQARO_TRAINING_SNAPSHOTS", SIM.training_snapshots_default)

# ``None`` in the SimSpec ⇒ the multinode run mirrors the training grid.
multinode_evolution_snapshots_default = _parse_snap_list(
    "BAQARO_MULTINODE_EVOLUTION_SNAPSHOTS",
    SIM.multinode_evolution_snapshots_default
    if SIM.multinode_evolution_snapshots_default is not None
    else training_snapshots_default)

# Back-compat alias. The old name meant "the training grid" everywhere it was
# read, so it keeps pointing there. Prefer the explicit names above.
snapshots_to_save_default = training_snapshots_default

# Training-output halo-mass histogram range (per-sim).
log_M_halo_qhmf_lo = SIM.log_M_halo_qhmf_lo
log_M_halo_qhmf_hi = SIM.log_M_halo_qhmf_hi


# ---------------------------------------------------------------------------
# FIDUCIAL model-identity defaults.
# ---------------------------------------------------------------------------
# These make a BARE invocation of the pipeline (no BAQARO_* env vars) reproduce
# the adopted fiducial end-to-end, so no per-command env block is needed. Each
# is still individually overridable by its ``BAQARO_*`` var (the constants below
# are only the *fallback* the readers pass to ``os.environ.get``). The physics
# tokens (``_g6.21``/``_feffcorr``) are emitted by ``growth_feff_suffix`` below;
# the notes tokens name the training/emulator products of THIS batch on disk.
# With the K22 subset geometry above, a bare run resolves to
# `..._clean_z0_g6.21_K22_final_sub_...K22...g6.21_feffcorr...`.
#
# ⚠ Changing any of these silently repoints every bare reader to a different
# on-disk product. Do it only alongside a matching regeneration, and update
# the documentation in the same commit.
# Note that `plotting_paper/fiducial_data.py` does NOT read these constants: it
# pins its own product names explicitly, so the figures and a bare pipeline run
# can be moved to a new batch independently.
# The fiducial itself lives in utils/fiducial.py -- ONE place, plain literals,
# no env reads -- so it can also be imported by plotting_paper/fiducial_data.py
# BEFORE that module pins os.environ. These names are the historical aliases the
# entry points already import; they are re-exports, not a second definition.
from baqaro.utils import fiducial as _fid

FIDUCIAL_GROWTH_SUM_MAX = _fid.GROWTH_SUM_MAX            # ~498x M_BH growth/snap
FIDUCIAL_MADAU_FEFF_CORRECTION = _fid.MADAU_FEFF_CORRECTION  # -> `_feffcorr` token
FIDUCIAL_ADAF_ETA_CRIT = _fid.ADAF_ETA_CRIT              # 0 = off; >0 -> `_adaf{eta}` token
FIDUCIAL_ADAF_MASS_BUDGET = _fid.ADAF_MASS_BUDGET        # "consistent" | "wind" -> `_adaf{eta}wind`
FIDUCIAL_SMOOTH_TRAINING = _fid.SMOOTH_TRAINING          # SG pre-smoothing of training curves
FIDUCIAL_NOTES_TRAINING = _fid.NOTES_TRAINING            # training HDF5 notes token
FIDUCIAL_NOTES_EMULATION = _fid.NOTES_EMULATION          # emulator .xz notes token
#: Registry key of the ADOPTED fiducial parameter set. Forward-run outputs carry
#: it as the `_bestfit_<name>` filename token, so any reader that resolves a run
#: path needs it to reproduce the fiducial on a bare invocation. Kept here rather
#: than in plotting_paper/fiducial_data.py so plotting_common does not have to
#: depend on plotting_paper to know what "the fiducial" is.
FIDUCIAL_BESTFIT_NAME = _fid.BESTFIT_NAME


def halo_histories_name(max_snap_=None, nbound_threshold=40,
                        halo_filtering_mode="global", tdyn_fraction=None, *,
                        simulation_name_=None, fold_subhalo_mass_=None,
                        merger_delay_mode_=None, halo_mass_def_=None):
    """Canonical `name_file_halos` for the halo-history .npy products.

    Returns
    ``{sim}_maxsnap{N}_nboundthresh{T}_halofilter_{mode}_tdynfraction_{f}[_foldmass][_{merger_delay_mode}][_mdef_{key}]``
    — i.e. the SAME string `halo_mass_histories_saver.py` writes and
    `plotting_common/load_data_to_plot.py` reads. The keyword-only ``*_``
    arguments override the module aliases (``simulation_name``,
    ``fold_subhalo_mass``, ``merger_delay_mode``, ``halo_mass_def``); the four
    producers and the saver pass their own resolved values so the name can
    never disagree with the arrays they load (2026-11-06, the single builder).

    ⚠ The trailing `_foldmass` / `_{merger_delay_mode}` tokens are NOT optional
    decoration — both variants coexist on disk, e.g. `..._tdynfraction_0.2.npy`
    alongside `..._tdynfraction_0.2_foldmass_instant_new.npy`. A token-less name
    silently loads the arrays built WITHOUT the sub-threshold mass fold, which
    have a different halo-mass budget, and with the legacy `instant_old` merger
    classification. Always build the name through this helper rather than
    formatting it inline, so no caller has to remember the tokens.
    """
    ms = max_snap if max_snap_ is None else max_snap_
    tf = tdyn_fraction_default if tdyn_fraction is None else tdyn_fraction
    sim = simulation_name if simulation_name_ is None else simulation_name_
    fold = fold_subhalo_mass if fold_subhalo_mass_ is None else fold_subhalo_mass_
    mode = merger_delay_mode if merger_delay_mode_ is None else merger_delay_mode_
    mdef = halo_mass_def if halo_mass_def_ is None else halo_mass_def_
    name = "{}_maxsnap{}_nboundthresh{}_halofilter_{}_tdynfraction_{}".format(
        sim, ms, nbound_threshold, halo_filtering_mode, tf)
    if fold:
        name += "_foldmass"
    if mode != "instant_old":
        name += "_{}".format(mode)
    name += halo_mass_def_token(mdef)
    return name


def adaf_eta_crit_from_env():
    """The ADAF critical Eddington ratio of this run, read from the env.

    ``BAQARO_ADAF_ETA_CRIT`` (default ``FIDUCIAL_ADAF_ETA_CRIT`` = 0 = off). Any
    value > 0 switches the radiatively inefficient luminosity regime on in the
    engines (``bh_accretion_fast.evolve_BHs_fast(adaf_eta_crit=)``): for
    eta < eta_crit the luminosity is ``L_bol * eta / eta_crit`` (Habouzit+22
    eq. for f_Edd <= 0.1, after Churazov+05) and the mass budget uses the same
    eps_eff = eps * eta/eta_crit, i.e. (1 - eps_eff) per sub-step (consistent
    budget, 2026-10-13). Habouzit+22 use 0.1. The same parse feeds ``adaf_suffix`` so the
    filename token can never disagree with the physics run. An empty string
    means "unset" (fiducial); anything that is not a finite number >= 0 raises.
    """
    raw = os.environ.get("BAQARO_ADAF_ETA_CRIT", "").strip()
    if raw == "":
        val = float(FIDUCIAL_ADAF_ETA_CRIT)
    else:
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f"BAQARO_ADAF_ETA_CRIT={raw!r} is not a number "
                             "(use e.g. 0.1; 0 or unset = off)") from None
    if not (val >= 0.0) or val == float("inf"):      # also rejects NaN
        raise ValueError(f"BAQARO_ADAF_ETA_CRIT={raw!r} must be a finite number >= 0 "
                         "(0 = off, 0.1 = Habouzit+22)")
    return val


def adaf_mass_budget_from_env():
    """Where the ADAF regime's unradiated energy goes, read from the env.

    ``BAQARO_ADAF_MASS_BUDGET`` (default ``FIDUCIAL_ADAF_MASS_BUDGET`` =
    ``"wind"`` since 2026-10-26): ``consistent`` = advected into the BH, eps_eff in the mass
    budget; ``wind`` = carried off by an outflow, so the mass growth is the
    no-ADAF one and only L_bol is dimmed (``bh_accretion_fast.evolve_BHs_fast(
    adaf_mass_budget=)``). Implemented in every producer since 2026-10-25
    (``main_evolution``, ``main_evolution_chunked``, ``main_evolution_full_history``,
    ``main_training``/``run_single_model``, the DRW generator). Anything else raises.
    """
    raw = os.environ.get("BAQARO_ADAF_MASS_BUDGET", "").strip().lower()
    val = raw or FIDUCIAL_ADAF_MASS_BUDGET
    if val not in ("consistent", "wind"):
        raise ValueError(f"BAQARO_ADAF_MASS_BUDGET={raw!r}: expected 'consistent' or 'wind'")
    return val


def check_adaf_feff(adaf_eta_crit, adaf_mass_budget, madau_feff_correction, *, producer="run"):
    """Refuse the one ADAF configuration whose mean growth is silently wrong.

    Under the CONSISTENT budget the transfer-table path (Branch B) and Branch C
    apply eps_eff at the median eta and recover the mean growth only through the
    ADAF-aware f_eff grid (``madau_feff.feff_per_halo``). With the f_eff correction
    OFF that mean is biased (>2% where the regime bites, in both eps models: the
    ``test_adaf_growth_consistency`` gate measures it), yet the product would carry a
    valid-looking ``_adaf{eta}`` token without ``_feffcorr`` (review M2, 2026-10-25).
    The WIND budget runs the kernels with ADAF off, so it is unaffected. Every
    driver calls this right after the env parse; ``BAQARO_ALLOW_ADAF_NOFEFF=1``
    downgrades the error to a warning for deliberate A/B diagnostics.
    """
    if adaf_eta_crit > 0.0 and adaf_mass_budget == "consistent" and not madau_feff_correction:
        msg = (f"[ADAF] {producer}: BAQARO_ADAF_ETA_CRIT={adaf_eta_crit:g} with the consistent "
               "mass budget needs BAQARO_MADAU_FEFF_CORRECTION=1: without the ADAF-aware f_eff "
               "grid the table (Branch B) and Branch C mean growth is biased (>2% where the regime "
               "bites). Set BAQARO_MADAU_FEFF_CORRECTION=1, use BAQARO_ADAF_MASS_BUDGET=wind, or "
               "BAQARO_ALLOW_ADAF_NOFEFF=1 for a deliberate diagnostic.")
        if env_bool("BAQARO_ALLOW_ADAF_NOFEFF", False):
            print("WARNING " + msg)
        else:
            raise ValueError(msg)


def adaf_suffix(eta_crit=None, mass_budget=None):
    """``_adaf{eta_crit}[wind]`` when the ADAF regime is on, else ``""``.

    ``eta_crit`` defaults to ``adaf_eta_crit_from_env()`` and ``mass_budget`` to
    ``adaf_mass_budget_from_env()``. Rendered with ``:g`` (``0.1 -> _adaf0.1``,
    ``0.01 -> _adaf0.01``), in the same style as the ``_g{cap}`` token; the
    ``wind`` budget appends ``wind`` (``_adaf0.03wind``). Emitted by
    ``growth_feff_suffix`` for every reader and appended inline, right after
    ``_feffcorr``, by the four producers (``main_evolution``,
    ``main_evolution_chunked``, ``main_evolution_full_history``, ``main_training``).
    """
    from baqaro.utils.run_identity import adaf_token
    val = adaf_eta_crit_from_env() if eta_crit is None else float(eta_crit)
    budget = adaf_mass_budget_from_env() if mass_budget is None else mass_budget
    try:
        return adaf_token(val, budget)
    except ValueError:
        raise ValueError("BAQARO_ADAF_MASS_BUDGET=wind needs the ADAF regime on "
                         "(BAQARO_ADAF_ETA_CRIT > 0)") from None


def refuse_adaf_wind(producer):
    """Raise if BAQARO_ADAF_MASS_BUDGET=wind reaches a producer that does not implement it.

    No producer calls this any more (all five were ported on 2026-10-25); kept for a
    future producer that rebuilds BH growth and has not been taught the budget.
    """
    if adaf_eta_crit_from_env() > 0.0 and adaf_mass_budget_from_env() == "wind":
        raise NotImplementedError(
            f"BAQARO_ADAF_MASS_BUDGET=wind is not implemented in {producer}: running it "
            f"here would write a `wind` token over consistent-budget physics.")


def growth_feff_suffix():
    """Filename suffix for the growth-cap + madau-f_eff (+ ADAF) model variants.

    Returns the ``_g{cap}[_feffcorr][_adaf{eta}]`` tokens (in that order) that
    ``main_training.py`` appends to a run's ``name_file`` AFTER the
    ``_sub_{subset_tag}`` token, read from the env at call time:

    - ``BAQARO_GROWTH_SUM_MAX`` (default ``FIDUCIAL_GROWTH_SUM_MAX`` = 6.21 ⇒
      ``_g6.21``; integer caps render as ``_g4``, fractional as ``_g4.6``; set
      ``=50`` to disable the cap and drop the token)
    - ``BAQARO_MADAU_FEFF_CORRECTION`` (default ON ⇒ ``_feffcorr``; set ``=0`` to
      drop it)
    - ``BAQARO_ADAF_ETA_CRIT`` (default 0 = off ⇒ no token; ``=0.1`` ⇒
      ``_adaf0.1``, see ``adaf_eta_crit_from_env``; added 2026-10-13)

    A bare reader therefore resolves to the ``_g6.21_feffcorr`` products;
    products built under a different cap need an explicit
    ``BAQARO_GROWTH_SUM_MAX`` override to be found.

    This is the single canonical home for the token logic — every consumer
    (training, pooling, emulation, inference, CV, emulator-vs-real,
    comparison plots) must call this rather than re-deriving it inline, so
    a capped/_feffcorr run resolves to the same filenames everywhere.
    """
    # The grammar itself lives in utils.run_identity (model_suffix); this reads the
    # env and hands over. feff keeps its tolerant idiom (bit-identical to the
    # runtime feff parses in main_evolution / main_training / the engines) rather
    # than env_bool, so the _feffcorr token can never diverge from the physics.
    from baqaro.utils.run_identity import model_suffix
    g = float(os.environ.get("BAQARO_GROWTH_SUM_MAX", str(FIDUCIAL_GROWTH_SUM_MAX)))
    feff = (os.environ.get("BAQARO_MADAU_FEFF_CORRECTION",
                           "1" if FIDUCIAL_MADAU_FEFF_CORRECTION else "0")
            .strip().lower() not in ("0", "", "false", "no", "off"))
    return model_suffix(g, feff, adaf_eta_crit_from_env(), adaf_mass_budget_from_env())


def physics_toggle_suffix():
    """Filename suffix for the model-changing physics toggles of main_evolution.

    Each of these env vars *changes the physics* of a forward run, so it must
    be reflected in ``name_file`` (like ``_g{cap}`` / ``_feffcorr`` /
    ``_clipfloor``); otherwise a diagnostic run with e.g.
    ``BAQARO_MERGER_ON=0 BAQARO_BESTFIT_NAME=qcc_ck22final_v1`` would land on
    the SAME path as the fiducial run. This helper emits a token for each
    toggle that is off its production default, read from the env at call time
    (mirrors ``growth_feff_suffix``):

    - ``BAQARO_MERGER_ON``          (default on)      → ``_nomerge`` when off
    - ``BAQARO_RAD_EFFICIENCY_MODEL`` (default ``madau+``) → ``_radeff_{model}``
    - ``BAQARO_TAU_COH_ZERO``       (default off)     → ``_tau0`` (Branch C)
    - ``BAQARO_FORCE_NO_SAMPLER``   (default off)     → ``_nosampler`` (Branch A)

    Appended AFTER the ``_g{cap}[_feffcorr]`` tokens in both
    ``main_evolution.py`` and ``main_evolution_chunked.py``. All production
    defaults ⇒ empty string ⇒ fiducial filenames unchanged.

    The boolean predicates go through the shared tolerant ``env_bool`` — the
    SAME parser the drivers now use for these toggles — so the token can never
    disagree with the physics actually run (e.g. ``BAQARO_MERGER_ON=true``
    disables mergers AND emits ``_nomerge``).
    """
    suffix = ""
    if not env_bool("BAQARO_MERGER_ON", True):
        suffix += "_nomerge"
    rad_model = os.environ.get("BAQARO_RAD_EFFICIENCY_MODEL", "madau+")
    if rad_model != "madau+":
        suffix += f"_radeff_{rad_model}"
    if env_bool("BAQARO_TAU_COH_ZERO", False):
        suffix += "_tau0"
    if env_bool("BAQARO_FORCE_NO_SAMPLER", False):
        suffix += "_nosampler"
    # Merger-physics knobs (2026-09-04): BAQARO_MERGER_FRACTION / _QMIN /
    # _GW_LOSS -> ``_fmrg{f}`` / ``_qmin{q}`` / ``_gwloss{x}`` when off their
    # defaults (1 / 0 / 0). Same parser as the drivers (merger_knobs).
    from baqaro.core_functions.merger_knobs import (
        merger_knob_suffix, read_merger_knobs_from_env,
    )
    suffix += merger_knob_suffix(*read_merger_knobs_from_env())
    return suffix
