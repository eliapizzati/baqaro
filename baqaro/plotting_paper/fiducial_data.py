"""
Pins the FIDUCIAL data run for the PAPER figures (``plotting_paper/``).

``plotting_common/load_data_to_plot.py`` reads ``BAQARO_SIM`` /
``BAQARO_MAX_SNAP`` / ``BAQARO_NOTES_FILE`` / ``BAQARO_BESTFIT_NAME`` /
``BAQARO_SUBSET_TAG`` / ... **at import time** and builds the evolution-HDF5
path + ``DataLoader`` from them.  The exploratory scripts
deliberately let those vary so you can experiment.  The PAPER figures must instead always load ONE settled run.

This module is the single choke-point for that.  It **force-sets** the
run-identity env vars to the fiducial values *before* importing
``load_data_to_plot``, so whatever ``BAQARO_*`` you have exported while
experimenting elsewhere cannot leak into the paper figures.
It then re-exports the resolved paths + loader helper.  **Paper scripts import
data handles from here, never from ``load_data_to_plot`` directly.**

Re-pointing the paper
---------------------
Edit ``PAPER_FIDUCIAL`` below — one place, all paper figures move together.

One-off override (``BAQARO_PAPER_*`` escape hatch)
-------------------------------------------------
To regenerate the paper figures against a *different* run without editing this
file (e.g. to compare against the legacy L2800N5040 z=0 production run), set the
parallel ``BAQARO_PAPER_<X>`` var, which wins over the fiducial default for that
key only::

    env BAQARO_PAPER_SIM=L2800N5040 BAQARO_PAPER_MAX_SNAP=78 \
        BAQARO_PAPER_FOLD_SUBHALO_MASS=0 BAQARO_PAPER_MERGER_DELAY_MODE=instant_old \
        BAQARO_PAPER_BESTFIT_NAME= BAQARO_PAPER_SUBSET_TAG= \
        python -m baqaro.plotting_paper.plotting_erdf_model

Plain ``BAQARO_SIM`` etc. are IGNORED here by design — that's the whole point.

Note: ``BAQARO_SOURCE_DIR`` (machine_igm vs machine_cosma) is a *machine*
choice, not part of the run identity, so it is left to the ambient
environment.
"""

import os

# utils.fiducial is a LEAF module: plain literals, no env reads, no package
# imports -- so importing it here, BEFORE os.environ is pinned below, cannot
# bind anything to the ambient environment. (Importing utils.sim_config here
# instead WOULD: its simulation_name/max_snap aliases are env-derived at import,
# which is exactly the ordering trap the pinning below exists to avoid.)
from baqaro.utils import fiducial as _fid
from baqaro.utils import fiducial_paths as _fp
from baqaro.utils.run_identity import RunIdentity


# ---------------------------------------------------------------------------
# THE FIDUCIAL RUN.  Edit here to re-point every paper figure at once.
# Keys are the BAQARO_* vars load_data_to_plot / sim_config consume; values are
# the pinned fiducial.  Empty string neutralises a token: load_data_to_plot
# uses `if bestfit_name:` / `if subset_tag:`, so "" => no _bestfit / _sub token
# (i.e. full-sim legacy production output).
# ---------------------------------------------------------------------------
# THE ADOPTED FIDUCIAL: L2800N10080 z=0 (snap 144), the joint QLF + cERDF +
# clustering best fit `qcclfz7_adaf003_K22_v1` (utils/fiducial.BESTFIT_NAME): the
# radiatively inefficient regime below eta_crit = 0.03 with the unradiated energy
# carried off by a wind (light dimmed, mass growth unchanged), the per-object cERDF
# likelihood tempered at T=5000 with the corrected QLF/clustering terms and the z=7
# QLF, generation-2 merger trees (`instant_new_v2`), K22 stratified subsample at
# growth cap g=6.21 (~500x/snap) with the madau f_eff correction ON.
# Params (bestfit_registry): eta0=-1.230071, eta_evol=0.839931, std0=0.496464,
# logtcoh=5.824241, logfseed=-6.376841, sigmaseed=0.496323.
# The products, all named from utils/fiducial:
#   * emulators       notes `adaf003_z0_g6.21_K22_smooth`
#   * chains          mcmc_notes `adaf003lfz7_100k` (MCMC_FIDUCIAL below)
#   * population run  the multinode full-catalogue forward run
#                     (`multinode_root144_v4`, foldmass + instant_new_v2, no notes token)
#   * full histories  clipboost cap mode (`_capcb8`)
# Forward run, emulators and chains share one subset geometry (K22) and one cap
# (g6.21), so no figure mixes two model definitions.
PAPER_FIDUCIAL = {
    "BAQARO_SIM": _fid.SIM,
    "BAQARO_MAX_SNAP": str(_fid.MAX_SNAP),
    # The multinode full-catalogue forward run: the population figures
    # (QLF/cERDF/QHMF/BHMF/clustering/merger/…) read the FULL 2.255-billion-halo
    # catalogue (`multinode_root144_v4`, weights all == 1, no subsample shot
    # noise) rather than the K22 500k/bin subsample. Same model (the fiducial
    # bestfit, g6.21, feffcorr, ADAF) — only the halo sampling differs. The run carries no notes
    # token, so BAQARO_NOTES_FILE="". 41 snapshots saved (z=8.68→0);
    # snapshot_index_for_redshift picks the closest + warns on any mis-snap.
    "BAQARO_NOTES_FILE": _fid.PAPER_NOTES_FILE,
    "BAQARO_FOLD_SUBHALO_MASS": "1" if _fid.FOLD_SUBHALO_MASS else "0",
    "BAQARO_MERGER_DELAY_MODE": _fid.MERGER_DELAY_MODE,
    "BAQARO_BESTFIT_NAME": _fid.BESTFIT_NAME,
    # Multinode full-catalogue run (all halos, weights==1). To fall back to the
    # K22 500k/bin subsample forward run set
    # BAQARO_PAPER_SUBSET_TAG=root144_flatN500000_K22_logM10.0to15.5_seed42_v3.
    "BAQARO_SUBSET_TAG": _fid.PAPER_SUBSET_TAG,
    # growth cap g=6.21 (~500x/snap). Set BAQARO_PAPER_GROWTH_SUM_MAX=50.0 to
    # address an uncapped run.
    "BAQARO_GROWTH_SUM_MAX": str(_fid.GROWTH_SUM_MAX),
    # madau f_eff correction ON: the fiducial's forward run + emulators
    # are all _feffcorr, and must never be mixed with uncorrected products. Pinned so an
    # ambient value cannot swap the model unnoticed.
    "BAQARO_MADAU_FEFF_CORRECTION": "1" if _fid.MADAU_FEFF_CORRECTION else "0",
    # ADAF regime (Habouzit+22): eta_crit = 0.03 in the fiducial (the wind budget
    # below). Pinned so an ambient BAQARO_ADAF_ETA_CRIT cannot repoint the paper
    # figures (growth_feff_suffix adds `_adaf{eta}` from it);
    # BAQARO_PAPER_ADAF_ETA_CRIT=0 addresses a run without the regime.
    "BAQARO_ADAF_ETA_CRIT": str(_fid.ADAF_ETA_CRIT),
    # Where the ADAF regime's unradiated energy goes ("consistent" | "wind",
    # 2026-10-24); "wind" appends `wind` to the `_adaf{eta}` token.
    "BAQARO_ADAF_MASS_BUDGET": _fid.ADAF_MASS_BUDGET,
}


def _resolve(key, default):
    """Fiducial default, overridable per-key by the parallel BAQARO_PAPER_<X>."""
    paper_key = "BAQARO_PAPER_" + key[len("BAQARO_"):]
    return os.environ.get(paper_key, default)


# Force-set the BAQARO_* vars BEFORE load_data_to_plot (and sim_config, which it
# imports) read the environment.  This must run before the import below.
RESOLVED = {key: _resolve(key, default) for key, default in PAPER_FIDUCIAL.items()}
for _key, _val in RESOLVED.items():
    os.environ[_key] = _val


# ---------------------------------------------------------------------------
# The three sub-fiducials below (full-history / duty-cycle / high-z lightcurves)
# are DIFFERENT on-disk products of the SAME physical model. They legitimately
# differ in max_snap, selection_tag and subset_tag — but the model identity
# (which best-fit params, which notes_file, which cap / f_eff state) must track
# PAPER_FIDUCIAL, or a repoint leaves Figs 5 / 16 / 19 rendering the
# OLD model beside the new one. Inherit those four keys by default; every
# key stays individually overridable via the BAQARO_PAPER_{FH,DC,LC_FH}_<X> hatch.
# ---------------------------------------------------------------------------
# notes_file is a LAUNCH-TIME filename label, not model identity. It is EMPTY
# for every fiducial product. One rule: notes is "" unless a run genuinely
# needs disambiguating (e.g. the samplerdemo_* / detest_* runs, where it still does
# real work). The constant is kept purely as the BAQARO_PAPER_FH_NOTES_FILE override
# hook for pointing at an older generation. TRUE model identity (bestfit_name /
# growth / f_eff) tracks PAPER_FIDUCIAL via _MODEL_IDENTITY below.
_FULL_HISTORY_NOTES = os.environ.get("BAQARO_PAPER_FH_NOTES_FILE", "")

_MODEL_IDENTITY = {
    "notes_file": _FULL_HISTORY_NOTES,
    "bestfit_name": RESOLVED["BAQARO_BESTFIT_NAME"],
    "growth_sum_max": RESOLVED["BAQARO_GROWTH_SUM_MAX"],
    "feffcorr": RESOLVED["BAQARO_MADAU_FEFF_CORRECTION"],
    # ADAF regime (`_adaf{eta}`): model identity, so it follows PAPER_FIDUCIAL
    # (off -> no token, the existing full-history names are unchanged).
    "adaf_eta_crit": RESOLVED["BAQARO_ADAF_ETA_CRIT"],
    "adaf_mass_budget": RESOLVED["BAQARO_ADAF_MASS_BUDGET"],
    # Full-history cap mode token, e.g. `capcb8` for BAQARO_FH_CAP_MODE=clipboost
    # f=8. A product choice, not model identity: empty by default (the freeze
    # products); BAQARO_PAPER_FH_CAP_TOKEN=capcb8 addresses the clipboost files
    # (per-dict hatches BAQARO_PAPER_DC_CAP_TOKEN / BAQARO_PAPER_LC_FH_CAP_TOKEN).
    "cap_token": os.environ.get("BAQARO_PAPER_FH_CAP_TOKEN", _fid.FH_CAP_TOKEN),
}


# ---------------------------------------------------------------------------
# Now build the fiducial paths / loader via the canonical machinery and
# re-export.  Imported AFTER the env is pinned, so it sees the fiducial.
# ---------------------------------------------------------------------------
from baqaro.plotting_common.load_data_to_plot import (  # noqa: E402
    run_identity,          # the population run's RunIdentity (path_file = run_identity.forward_run_file(path_out))
    path_file,
    path_file_full_history,
    path_out,
    path_plots,
    path_file_halo_masses,
    name_file,
    name_file_halos,
    max_snap,
    boxsize,
    simulation_name,
    source_dir,
    subset_tag,
    erdf_model,
    load_simulation_metadata,
    load_simulation_metadata_full_history,
    luminosity_function_auto,
    mass_function_auto,
    weighted_median,
    weighted_percentile,
    snapshot_index_for_redshift,
    full_simulation_redshifts,
)


# ---------------------------------------------------------------------------
# FULL-HISTORY fiducial (sub-step BH tracks for the single-tree figure).
# These come from a SEPARATE, small `main_evolution_full_history` run — a
# first-born selection at z=0 — NOT the big root144 subsample forward run that
# PAPER_FIDUCIAL points at. So it has its own notes_file / bestfit and no subset
# tag, and is built EXPLICITLY here (the env pin above can't express it without
# clobbering the main fiducial). Override any token with BAQARO_PAPER_FH_<X>;
# pick the tree to draw with BAQARO_PAPER_TREE_IDX (default = first target).
# ---------------------------------------------------------------------------
FULL_HISTORY_FIDUCIAL = {
    "sim": "L2800N10080",
    # firstborn100 z=0 run (max_snap=144): the single-tree figure's pruner
    # keeps branches with lifetimes of >= 50 snapshots, which leaves only the
    # trunk on a 71-snapshot (z=2) tree. The firstborn100 z=0 trees span the
    # full 144 snapshots, so the rank-14 backbone has enough mergers to fill
    # the panel.
    "max_snap": str(_fp.FH_SINGLE_TREE["max_snap"]),
    "foldmass": "1",
    "merger_delay_mode": RESOLVED["BAQARO_MERGER_DELAY_MODE"],
    "selection_tag": _fp.FH_SINGLE_TREE["selection_tag"],
    "subset_tag": "",
    # notes_file / bestfit_name / growth_sum_max / feffcorr inherited from
    # PAPER_FIDUCIAL — see _MODEL_IDENTITY.
    **_MODEL_IDENTITY,
}


def _resolve_fh(key, default):
    """Full-history fiducial default, overridable by BAQARO_PAPER_FH_<KEY>."""
    return os.environ.get("BAQARO_PAPER_FH_" + key.upper(), default)


FH_RESOLVED = {k: _resolve_fh(k, v) for k, v in FULL_HISTORY_FIDUCIAL.items()}


def _build_identity(d):
    """The forward-run / full-history :class:`RunIdentity` of a token dict (sim, max_snap,
    foldmass, merger_delay_mode, selection_tag, notes_file, bestfit_name, subset_tag,
    growth_sum_max, feffcorr, adaf_eta_crit, adaf_mass_budget, cap_token). Product paths
    come from its methods (bounded names, legacy files resolved; utils/run_identity.py)."""
    return RunIdentity.from_tokens(dict(d, erdf_model=erdf_model))


def _build_name_file(d):
    """The forward-run / full-history name for a token dict (see ``_build_identity``).

    One grammar for producers and readers: ``utils.run_identity.RunIdentity`` --
    this used to re-implement the token chain inline (as did eight other sites),
    which is how a reader could look for a file that was never written.
    """
    return _build_identity(d).name_file


def _growth_feff_tokens(d):
    """`_g{cap}[_feffcorr][_adaf{eta}[wind]]` built from a token dict, NOT from the
    environment: each fiducial dict here describes a DIFFERENT on-disk product and so
    carries its own cap/f_eff state (the evolution-side cap must never leak into the
    MCMC/emulator name; a BAQARO_PAPER_GROWTH_SUM_MAX override repoints the forward
    run only, while the emulator identity is set in MCMC_FIDUCIAL)."""
    return RunIdentity.from_tokens(dict(d, sim="x", max_snap=0, merger_delay_mode="instant_old")).model_suffix


# ---------------------------------------------------------------------------
# SUBSAMPLE forward-run name_file (for PHYSICS-VARIANT overlays).
# The fiducial `name_file` above is now the MULTINODE full-catalogue run, but the
# physics-toggle variants (`_tau0` / `_tau7` / `_radeff_constant` / `_nomerge`)
# were only ever launched on the K22 500k/bin SUBSAMPLE. So a figure that draws a
# MULTINODE fiducial curve against SUBSAMPLE variation curves (e.g.
# `plotting_bhmf_erdf_highz`) must build the variant paths from THIS name_file,
# not from the multinode one. Same model (the fiducial bestfit, g6.21, f_eff, ADAF);
# only the halo sampling differs (both carry an empty notes token). `_build_name_file`
# with no selection_tag reproduces the forward-run token order exactly.
_VARIANTS_SUBSET = {
    "sim": RESOLVED["BAQARO_SIM"],
    "max_snap": RESOLVED["BAQARO_MAX_SNAP"],
    "foldmass": RESOLVED["BAQARO_FOLD_SUBHALO_MASS"],
    "merger_delay_mode": RESOLVED["BAQARO_MERGER_DELAY_MODE"],
    "selection_tag": "",
    # Empty for every fiducial product (see _FULL_HISTORY_NOTES).
    "notes_file": os.environ.get("BAQARO_PAPER_VARIANTS_NOTES_FILE", ""),
    "bestfit_name": RESOLVED["BAQARO_BESTFIT_NAME"],
    "subset_tag": os.environ.get(
        "BAQARO_PAPER_VARIANTS_SUBSET_TAG", _fp.K22_SUBSET_TAG),
    "growth_sum_max": RESOLVED["BAQARO_GROWTH_SUM_MAX"],
    "feffcorr": RESOLVED["BAQARO_MADAU_FEFF_CORRECTION"],
    # `_adaf{eta}[wind]` (the fiducial's token is `_adaf0.03wind`); 0 -> no token.
    "adaf_eta_crit": RESOLVED["BAQARO_ADAF_ETA_CRIT"],
    "adaf_mass_budget": RESOLVED["BAQARO_ADAF_MASS_BUDGET"],
}
#: The K22 subsample run's identity: a physics variant's path is
#: ``run_identity_variants.replace(physics_suffix="_nomerge").forward_run_file(path_out)``.
run_identity_variants = _build_identity(_VARIANTS_SUBSET)
name_file_variants = run_identity_variants.name_file


# ---------------------------------------------------------------------------
# FULL-CATALOGUE forward runs to z ~ 4 (`plotting_bhmf_erdf_highz`, 2026-10-22).
# Every halo (no subsample, no `_sub` token, weights == 1), evolved only to
# max_snap 51 (z = 3.94, the figure's z=4 snapshot), fiducial plus the physics
# variants (`_tau0`, `_tau7`, `_radeff_constant`). Stopping at z ~ 4 is what
# makes the full catalogue affordable for the variants. Model identity follows
# PAPER_FIDUCIAL; each key is overridable by BAQARO_PAPER_HZ_<KEY>.
HIGHZ_FULLCAT_FIDUCIAL = {
    "sim": RESOLVED["BAQARO_SIM"],
    "max_snap": str(_fp.HIGHZ_FULLCAT_MAX_SNAP),
    "foldmass": RESOLVED["BAQARO_FOLD_SUBHALO_MASS"],
    "merger_delay_mode": RESOLVED["BAQARO_MERGER_DELAY_MODE"],
    "selection_tag": "",
    "notes_file": "",
    "bestfit_name": RESOLVED["BAQARO_BESTFIT_NAME"],
    "subset_tag": "",
    "growth_sum_max": RESOLVED["BAQARO_GROWTH_SUM_MAX"],
    "feffcorr": RESOLVED["BAQARO_MADAU_FEFF_CORRECTION"],
    "adaf_eta_crit": RESOLVED["BAQARO_ADAF_ETA_CRIT"],
    "adaf_mass_budget": RESOLVED["BAQARO_ADAF_MASS_BUDGET"],
}
HZ_RESOLVED = {k: os.environ.get("BAQARO_PAPER_HZ_" + k.upper(), v)
               for k, v in HIGHZ_FULLCAT_FIDUCIAL.items()}
run_identity_highz_fullcat = _build_identity(HZ_RESOLVED)
name_file_highz_fullcat = run_identity_highz_fullcat.name_file


run_identity_full_history_fid = _build_identity(FH_RESOLVED)
name_file_full_history_fid = run_identity_full_history_fid.name_file
path_file_full_history_fid = run_identity_full_history_fid.full_history_file(path_out)


# ---------------------------------------------------------------------------
# DUTY-CYCLE fiducial (z~6 duty-cycle distribution figure). This is a THIRD
# distinct full-history run: a mass-threshold selection that evolves ALL alive
# halos above log M_halo > 11.5, so the f_duty distribution of the L_bol>10^46.5
# QSO sample is measured on a COMPLETE sample (not first-born, not
# tree_subsample). Same fiducial BH params as PAPER_FIDUCIAL, foldmass +
# instant_new, no subset.
#
# max_snap = 40 (z=5.879), NOT 39. Two reasons:
#   1. The QLF/BHMF comparison must sit at the snapshot the rest of the paper
#      calls z=6 — `snapshot_index_for_redshift(6.0)` = 40, since
#      |6.0-5.879| < |6.0-6.145| (the nearest snapshot is kept).
#   2. It makes the z=6.145 QSO sample MORE COMPLETE. Selection is on halo mass
#      at the tree root, so a maxsnap39 run drops halos below 10^11.5 at z=6.14
#      that nonetheless host an L>10^46.5 quasar there. Rooting at snap 40 admits
#      them (LastMaxMass is monotonic, so the snap-40 cut is a strict superset):
#      the bright sample went 230 -> 269 objects.
# The QSO selection itself STAYS at snap 39: a z-target of 6.1 picks
# argmin|z-6.1| = 39, matching the observed sample (median z=6.275).
# Override any token with BAQARO_PAPER_DC_<X>.
# ---------------------------------------------------------------------------
DUTY_CYCLE_FIDUCIAL = {
    "sim": "L2800N10080",
    "max_snap": str(_fp.FH_DUTY_CYCLE["max_snap"]),
    "foldmass": "1",
    "merger_delay_mode": RESOLVED["BAQARO_MERGER_DELAY_MODE"],
    "selection_tag": _fp.FH_DUTY_CYCLE["selection_tag"],   # all halos with log M_halo > 11.5 at the root snap
    "subset_tag": "",
    # Model identity inherited from PAPER_FIDUCIAL — see _MODEL_IDENTITY.
    **_MODEL_IDENTITY,
}


# ---------------------------------------------------------------------------
# HIGH-Z LIGHTCURVES fiducial (the lightcurves_highz figure). DISTINCT from
# the single-tree FH fiducial:
#
#   * single-tree         -> firstborn100 z=0 (max_snap=144); the pruner needs
#                            ≥50-snap lifetimes so trees must span the full
#                            144 snapshots to fill the panel.
#   * lightcurves_highz   -> massthr13.5 z=2 (max_snap=71); the script
#                            picks 6 hand-curated halo indices that represent
#                            distinctive luminous z~6 QSO progenitors from
#                            inside the merger closure of massive z=2 hosts
#                            (pinned by storage id).
#                            Those IDs are baked in as the default in the
#                            script via BAQARO_PAPER_LC_IDS; this fiducial just
#                            points at the right HDF5 file.
#
# Override any token with BAQARO_PAPER_LC_FH_<X>.
# ---------------------------------------------------------------------------
LIGHTCURVES_HIGHZ_FIDUCIAL = {
    "sim": "L2800N10080",
    "max_snap": str(_fp.FH_LIGHTCURVES_HIGHZ["max_snap"]),
    "foldmass": "1",
    "merger_delay_mode": RESOLVED["BAQARO_MERGER_DELAY_MODE"],
    # The fiducial LC run was produced with selection tag `massthr13.5` (no
    # `_sub` suffix); the tag here must match the file on disk. Override via
    # BAQARO_PAPER_LC_FH_SELECTION_TAG.
    "selection_tag": _fp.FH_LIGHTCURVES_HIGHZ["selection_tag"],
    "subset_tag": "",
    # Model identity inherited from PAPER_FIDUCIAL — see _MODEL_IDENTITY.
    **_MODEL_IDENTITY,
}


def _resolve_lc_fh(key, default):
    """LC-high-z fiducial default, overridable by BAQARO_PAPER_LC_FH_<KEY>."""
    return os.environ.get("BAQARO_PAPER_LC_FH_" + key.upper(), default)


LC_FH_RESOLVED = {k: _resolve_lc_fh(k, v)
                  for k, v in LIGHTCURVES_HIGHZ_FIDUCIAL.items()}

run_identity_lc_highz_fid = _build_identity(LC_FH_RESOLVED)
name_file_lc_highz_fid = run_identity_lc_highz_fid.name_file
path_file_lc_highz_fid = run_identity_lc_highz_fid.full_history_file(path_out)


def _resolve_dc(key, default):
    """Duty-cycle fiducial default, overridable by BAQARO_PAPER_DC_<KEY>."""
    return os.environ.get("BAQARO_PAPER_DC_" + key.upper(), default)


DC_RESOLVED = {k: _resolve_dc(k, v) for k, v in DUTY_CYCLE_FIDUCIAL.items()}

run_identity_duty_cycle_fid = _build_identity(DC_RESOLVED)
name_file_duty_cycle_fid = run_identity_duty_cycle_fid.name_file
path_file_duty_cycle_fid = run_identity_duty_cycle_fid.full_history_file(path_out)


# ---------------------------------------------------------------------------
# MCMC fiducial (posterior corner figure). Chains are named by the EMULATOR
# name_file (built by inference/main_mcmc.py — note: NO `_6d` token, NO
# `_bestfit`) + the active-likelihood combo + optional notes. The adopted
# fiducial's inference: the `qcclfz7_adaf003_K22_v1` chains — the per-object cERDF at
# T=5000, corrected QLF/clustering terms, z=7 QLF — on the `adaf003_z0_g6.21_K22_smooth`
# emulators (mcmc_notes `adaf003lfz7_100k`). The per-combo active-likelihood tag
# (qlf / qlf+cerdf / ...) is appended by the corner script. Override with
# BAQARO_PAPER_MCMC_<X>.
# CONSISTENT with PAPER_FIDUCIAL: the emulators and chains live on the K22 subset
# at the g6.21 cap; the population forward run is the full catalogue (PAPER_SUBSET_TAG)
# of the same model at the same cap.
# ---------------------------------------------------------------------------
MCMC_FIDUCIAL = {
    "sim": "L2800N10080",
    "max_snap": str(_fid.MAX_SNAP),
    "foldmass": "1",
    "merger_delay_mode": _fid.MERGER_DELAY_MODE,
    "notes_file_emulation": _fid.NOTES_EMULATION,
    "subset_tag": _fp.K22_SUBSET_TAG,
    # The fiducial's production chains (4 x 100k; utils/fiducial.MCMC_NOTES).
    "mcmc_notes": _fid.MCMC_NOTES,
    # Cap + f_eff CONSISTENT: these emulators WERE trained with the growth cap and
    # the madau f_eff correction, so their name carries both `_g6.21` and
    # `_feffcorr`.
    "growth_sum_max": "6.21",
    "feffcorr": "1",
    # ADAF regime + budget of the emulators (`_adaf{eta}[wind]` token), from the fiducial.
    "adaf_eta_crit": str(_fid.ADAF_ETA_CRIT),
    "adaf_mass_budget": _fid.ADAF_MASS_BUDGET,
}


def _resolve_mcmc(key, default):
    """MCMC fiducial default, overridable by BAQARO_PAPER_MCMC_<KEY>."""
    return os.environ.get("BAQARO_PAPER_MCMC_" + key.upper(), default)


MCMC_RESOLVED = {k: _resolve_mcmc(k, v) for k, v in MCMC_FIDUCIAL.items()}


def _build_mcmc_identity(d):
    """The emulator / chain :class:`RunIdentity` of a token dict (inference/main_mcmc.py's
    identity: the emulation notes token, no bestfit, model tokens after `_sub_`), through the
    one grammar. The cap / f_eff / ADAF tokens are keyed on the EMULATOR's training
    run -- read from this dict, not the env (override with
    BAQARO_PAPER_MCMC_GROWTH_SUM_MAX / BAQARO_PAPER_MCMC_FEFFCORR). Chains:
    ``.mcmc_file(path_out, "qlf+cerdf+corr", mcmc_notes)``; emulators: ``.emulator_file(path_out, "qlf")``."""
    # Emulator names carry no selection / cap-mode token even if the dict has one.
    tokens = dict(d, notes_file=d["notes_file_emulation"], bestfit_name="", selection_tag="",
                  cap_token="", erdf_model=erdf_model)
    return RunIdentity.from_tokens(tokens)


def _build_mcmc_name_file(d):
    """The emulator / chain name of a token dict (see ``_build_mcmc_identity``)."""
    return _build_mcmc_identity(d).name_file


run_identity_mcmc = _build_mcmc_identity(MCMC_RESOLVED)
name_file_mcmc = run_identity_mcmc.name_file
mcmc_notes = MCMC_RESOLVED["mcmc_notes"]
mcmc_dir = os.path.join(path_out, "mcmc")

# Propagate the MCMC emulator notes to the ambient env so that
# inference/comparison_config.py (which reads BAQARO_NOTES_FILE_EMULATION /
# BAQARO_MCMC_NOTES at import) resolves to THIS fiducial's chains + emulators when
# a paper script imports it AFTER this module. The shared sim/max_snap/fold/
# merger/subset vars are already pinned by PAPER_FIDUCIAL above, so
# comparison_config.name_file then equals name_file_mcmc.
os.environ["BAQARO_NOTES_FILE_EMULATION"] = MCMC_RESOLVED["notes_file_emulation"]
os.environ["BAQARO_MCMC_NOTES"] = MCMC_RESOLVED["mcmc_notes"]
# CRITICAL: the population run now lives on the MULTINODE full catalogue, so
# PAPER_FIDUCIAL force-set the ambient BAQARO_SUBSET_TAG to `multinode_root144_v4`
# (line ~107). But the emulators + chains were trained on the K22 500k/bin
# SUBSAMPLE, and comparison_config.py reads the ambient BAQARO_SUBSET_TAG to build
# their name_file. Re-pin it here to the MCMC fiducial's (K22) subset so
# comparison_config.name_file == name_file_mcmc. The population path_file/loader
# were already resolved above (import time) against the multinode tag, so this
# re-pin is safe — nothing downstream re-reads BAQARO_SUBSET_TAG for the run paths.
os.environ["BAQARO_SUBSET_TAG"] = MCMC_RESOLVED["subset_tag"]


def load_paper_emulators(flags):
    """Load the MCMC-fiducial GP emulators for the requested quantities.

    ``flags`` is a dict like ``{"qlf": True, "bhmf": False, "cerdf": True,
    "qhmf": True}``. Returns the ``load_emulators`` dict (each value an emulator
    or ``None``). Used by the posterior-predictive comparison figure. The heavy
    ``emulation`` import is deferred to here so the (many) evolution-only paper
    scripts don't pull it in.
    """
    from baqaro.emulation.loading_helpers import load_emulators
    return load_emulators(str(path_out), run_identity_mcmc, flags)


__all__ = [
    "PAPER_FIDUCIAL",
    "RESOLVED",
    "FULL_HISTORY_FIDUCIAL",
    "FH_RESOLVED",
    "DUTY_CYCLE_FIDUCIAL",
    "DC_RESOLVED",
    "MCMC_FIDUCIAL",
    "MCMC_RESOLVED",
    "path_file",
    "path_file_full_history",
    "path_file_full_history_fid",
    "name_file_full_history_fid",
    "name_file_variants",
    "path_file_duty_cycle_fid",
    "name_file_duty_cycle_fid",
    "LIGHTCURVES_HIGHZ_FIDUCIAL",
    "LC_FH_RESOLVED",
    "path_file_lc_highz_fid",
    "name_file_lc_highz_fid",
    "name_file_mcmc",
    "run_identity",
    "run_identity_variants",
    "run_identity_highz_fullcat",
    "run_identity_full_history_fid",
    "run_identity_duty_cycle_fid",
    "run_identity_lc_highz_fid",
    "run_identity_mcmc",
    "mcmc_dir",
    "mcmc_notes",
    "load_paper_emulators",
    "path_out",
    "path_plots",
    "path_file_halo_masses",
    "name_file",
    "name_file_halos",
    "max_snap",
    "boxsize",
    "simulation_name",
    "source_dir",
    "subset_tag",
    "load_simulation_metadata",
    "load_simulation_metadata_full_history",
    "luminosity_function_auto",
    "mass_function_auto",
    "weighted_median",
    "weighted_percentile",
]


def print_fiducial():
    """Print the pinned fiducial selection + the resolved evolution paths."""
    print("[plotting_paper] FIDUCIAL data run:")
    for key, val in RESOLVED.items():
        tag = "" if val == PAPER_FIDUCIAL[key] else "  (BAQARO_PAPER override)"
        print(f"    {key} = {val!r}{tag}")
    print(f"    -> path_file = {path_file}")
    print("[plotting_paper] FULL-HISTORY fiducial (single-tree figure):")
    for key, val in FH_RESOLVED.items():
        tag = "" if val == FULL_HISTORY_FIDUCIAL[key] else "  (BAQARO_PAPER_FH override)"
        print(f"    {key} = {val!r}{tag}")
    print(f"    -> path_file_full_history_fid = {path_file_full_history_fid}")
    print("[plotting_paper] DUTY-CYCLE fiducial (z~6 duty-cycle figure):")
    for key, val in DC_RESOLVED.items():
        tag = "" if val == DUTY_CYCLE_FIDUCIAL[key] else "  (BAQARO_PAPER_DC override)"
        print(f"    {key} = {val!r}{tag}")
    print(f"    -> path_file_duty_cycle_fid = {path_file_duty_cycle_fid}")
    print("[plotting_paper] HIGH-Z FULL-CATALOGUE runs (bhmf_erdf_highz):")
    for key, val in HZ_RESOLVED.items():
        tag = "" if val == HIGHZ_FULLCAT_FIDUCIAL[key] else "  (BAQARO_PAPER_HZ override)"
        print(f"    {key} = {val!r}{tag}")
    print(f"    -> {run_identity_highz_fullcat.forward_run_file(path_out)}")
    print("       variants: the same identity with physics_suffix _tau0 / _radeff_constant, "
          "param_override_suffix _tau7")
    print("[plotting_paper] MCMC fiducial (corner figure):")
    for key, val in MCMC_RESOLVED.items():
        tag = "" if val == MCMC_FIDUCIAL[key] else "  (BAQARO_PAPER_MCMC override)"
        print(f"    {key} = {val!r}{tag}")
    print(f"    -> chains: {run_identity_mcmc.mcmc_file(path_out, 'qlf+cerdf+corr', mcmc_notes)}")
    print("       (one per likelihood combo: run_identity_mcmc.mcmc_file(path_out, <combo>, mcmc_notes))")
