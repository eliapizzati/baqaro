"""Identities (and so filenames) of the adopted fiducial's on-disk products, env-free.

``plotting_paper/fiducial_data.py`` is the paper figures' choke point: it pins
``os.environ`` to the fiducial, imports the plotting loader, and exposes resolved
paths with ``BAQARO_PAPER_*`` escape hatches. Over 2026 it also became the de-facto
"where are the fiducial products" oracle for everything else — the release
scripts and several analysis packages all imported it for a path, paying for the
env pinning and the loader import they did not want.

This module is the env-free half: plain :class:`~.run_identity.RunIdentity`
objects built from ``utils.fiducial`` and the product selectors below. It reads no
environment variable and imports nothing heavy, so any script can ask
``fiducial_paths.population_run().forward_run_file(path_out)`` and get the same
name ``fiducial_data.path_file`` resolves to under a clean environment (the gate
``tests/test_run_identity.py`` checks the two agree for every product).
``fiducial_data`` keeps its override mechanism and builds its defaults from here.

Product selectors (what distinguishes the fiducial's products from each other —
NOT model identity, which is ``utils.fiducial``):
"""
from __future__ import annotations

from baqaro.utils import fiducial as _fid
from baqaro.utils.run_identity import RunIdentity

#: The K22 stratified subsample of the z=0 tree roots (the run the emulators and
#: chains are trained on, and the one the physics-variant twins were launched on).
K22_SUBSET_TAG = "root144_flatN500000_K22_logM10.0to15.5_seed42_v3"

#: Full-history products: (max_snap, selection_tag). Selection tags are the
#: auto-derived ``main_evolution_full_history`` tokens.
FH_SINGLE_TREE = {"max_snap": 144, "selection_tag": "firstborn100"}   # the single-tree figure
FH_DUTY_CYCLE = {"max_snap": 40, "selection_tag": "massthr11.5"}      # z~6 duty cycle (paper I)
FH_LIGHTCURVES_HIGHZ = {"max_snap": 71, "selection_tag": "massthr13.5"}  # the lightcurves_highz figure
FH_PAPER2_SOURCE = {"max_snap": 40, "selection_tag": "massthr11.2_fine"}  # paper II's one source run

#: Full-catalogue forward runs stopped at z ~ 4 (``plotting_bhmf_erdf_highz``).
HIGHZ_FULLCAT_MAX_SNAP = 51

__all__ = [
    "K22_SUBSET_TAG", "FH_SINGLE_TREE", "FH_DUTY_CYCLE", "FH_LIGHTCURVES_HIGHZ",
    "FH_PAPER2_SOURCE", "HIGHZ_FULLCAT_MAX_SNAP",
    "model_identity", "population_run", "k22_subsample_run", "highz_fullcat_run",
    "full_history_run", "emulator_identity", "mcmc_notes",
]


def model_identity(**overrides) -> RunIdentity:
    """The fiducial MODEL on the fiducial halo data, with no product selector:
    sim, z=0 root, foldmass, generation-2 trees, bestfit key, cap, f_eff, ADAF/wind.
    Every product below is a ``replace`` of this."""
    base = dict(
        simulation_name=_fid.SIM,
        max_snap=_fid.MAX_SNAP,
        merger_delay_mode=_fid.MERGER_DELAY_MODE,
        fold_subhalo_mass=_fid.FOLD_SUBHALO_MASS,
        halo_mass_def=_fid.HALO_MASS_DEF,
        bestfit_name=_fid.BESTFIT_NAME,
        notes_file=_fid.PAPER_NOTES_FILE or None,
        growth_sum_max=_fid.GROWTH_SUM_MAX,
        madau_feff_correction=_fid.MADAU_FEFF_CORRECTION,
        adaf_eta_crit=_fid.ADAF_ETA_CRIT,
        adaf_mass_budget=_fid.ADAF_MASS_BUDGET,
    )
    base.update(overrides)
    return RunIdentity(**base)


def population_run() -> RunIdentity:
    """The paper's population run: the multinode FULL-CATALOGUE forward run
    (``PAPER_SUBSET_TAG``, weights == 1). ``.forward_run_file(path_out)``."""
    return model_identity(subset_tag=_fid.PAPER_SUBSET_TAG)


def k22_subsample_run() -> RunIdentity:
    """The K22 500k/bin subsample forward run of the same model — the base name of
    the physics-variant twins (``_tau0`` / ``_tau7`` / ``_nomerge`` / ...) and of the
    ERDF-theory figure."""
    return model_identity(subset_tag=K22_SUBSET_TAG)


def highz_fullcat_run() -> RunIdentity:
    """Full catalogue to z ~ 4 (max_snap 51), no subset token."""
    return model_identity(max_snap=HIGHZ_FULLCAT_MAX_SNAP)


def full_history_run(product: dict, cap_token: str = _fid.FH_CAP_TOKEN) -> RunIdentity:
    """A full-history product of the fiducial: ``product`` is one of the ``FH_*``
    selector dicts above (or ``{"max_snap": ..., "selection_tag": ...}``); the cap
    token defaults to the fiducial's clipboost products. ``.full_history_file(path_out)``."""
    return model_identity(max_snap=product["max_snap"], selection_tag=product["selection_tag"],
                          fh_cap_token=cap_token)


def emulator_identity(notes: str = _fid.NOTES_EMULATION) -> RunIdentity:
    """The emulators' and chains' name: the K22 training run's identity with the
    emulation notes token, no bestfit. ``notes=fiducial.NOTES_TRAINING`` gives the
    training file's identity. ``.emulator_file(path_out, "qlf")``,
    ``.mcmc_file(path_out, "qlf+cerdf+corr", mcmc_notes())``."""
    return model_identity(bestfit_name=None, notes_file=notes, subset_tag=K22_SUBSET_TAG)


def mcmc_notes() -> str:
    """Chain notes of the paper posteriors."""
    return _fid.MCMC_NOTES


if __name__ == "__main__":
    for label, ident in [("population run", population_run()),
                         ("K22 subsample run", k22_subsample_run()),
                         ("full catalogue to z~4", highz_fullcat_run()),
                         ("FH single tree", full_history_run(FH_SINGLE_TREE)),
                         ("FH duty cycle", full_history_run(FH_DUTY_CYCLE)),
                         ("FH lightcurves highz", full_history_run(FH_LIGHTCURVES_HIGHZ)),
                         ("emulators / chains", emulator_identity()),
                         ("training file", emulator_identity(_fid.NOTES_TRAINING))]:
        print(f"{label:24s} {ident.name_file}")
