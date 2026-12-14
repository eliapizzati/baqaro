"""
Gate for ``utils.run_identity`` (2026-11-04): the ONE filename grammar reproduces,
byte for byte, every hand-rolled token chain it replaced.

Until this refactor nine modules assembled a run's ``name_file`` inline. The
reference functions below are VERBATIM copies of those chains as they stood on
2026-11-04 (commit 52a0331), frozen here so the gate does not drift with the
implementation. They are exercised over the full matrix of token states.

Four layers (+ 1b, 2026-11-06: the halo-product name chain of the five producers
against ``sim_config.halo_histories_name``, with and without the ``_mdef_{key}`` token):

1. The producers' chains (``main_evolution``, ``main_evolution_full_history``,
   ``main_training``, ``main_evolution_chunked.make_name_file``) against
   ``RunIdentity.name_file`` -- the files a run WRITES.
2. The readers' chains (``load_data_to_plot``, ``main_mcmc`` / ``comparison_config``,
   ``plotting_paper/fiducial_data._build_name_file`` / ``_build_mcmc_name_file``) --
   the files a figure or a fit LOOKS FOR.
3. The env-reading helpers ``sim_config.growth_feff_suffix`` / ``adaf_suffix`` against
   their frozen bodies over an env matrix.
4. The adopted fiducial's products: ``utils.fiducial_paths`` names equal what
   ``plotting_paper/fiducial_data`` resolves (in a subprocess: that module pins
   ``os.environ``), and the files exist on disk where the output tree is mounted.
"""
import itertools
import json
import os
import subprocess
import sys

import pytest

from baqaro.utils.run_identity import (
    RunIdentity, adaf_token, growth_token, model_suffix, fh_cap_token,
)

ERDF = "log_normal_evol_halo_mass"


# ============================================================================
# Frozen copies of the old chains (do not "fix" these -- they ARE the gate)
# ============================================================================
def _old_adaf_suffix(val, budget):
    if budget == "wind" and val <= 0.0:
        raise ValueError
    if val <= 0.0:
        return ""
    return f"_adaf{val:g}" + ("wind" if budget == "wind" else "")


def _old_g_tok(growth_sum_max):
    if growth_sum_max != 50.0:
        if float(growth_sum_max).is_integer():
            return f"_g{int(growth_sum_max)}"
        return f"_g{growth_sum_max:g}"
    return ""


def old_main_evolution(simulation_name, max_snap, fold_subhalo_mass, merger_delay_mode,
                       notes_file, bestfit_name, use_subsample, subset_tag, growth_sum_max,
                       madau_feff_correction, adaf_eta_crit, adaf_mass_budget, _phys_tok, _par_tok):
    name_file = "{}_erdf_{}_maxsnap_{}".format(simulation_name, ERDF, max_snap)
    if fold_subhalo_mass:
        name_file += "_foldmass"
    if merger_delay_mode != "instant_old":
        name_file += "_{}".format(merger_delay_mode)
    if notes_file is not None:
        name_file += "_{}".format(notes_file)
    if bestfit_name:
        name_file += "_bestfit_{}".format(bestfit_name)
    if use_subsample:
        name_file += f"_sub_{subset_tag}"
    name_file += _old_g_tok(growth_sum_max)
    if madau_feff_correction:
        name_file += "_feffcorr"
    name_file += _old_adaf_suffix(adaf_eta_crit, adaf_mass_budget)
    if _phys_tok:
        name_file += _phys_tok
    if _par_tok:
        name_file += _par_tok
    return name_file


def old_full_history(simulation_name, max_snap, fold_subhalo_mass, merger_delay_mode, selection_tag,
                     notes_file, bestfit_name, growth_sum_max, madau_feff_correction, adaf_eta_crit,
                     adaf_mass_budget, fh_cap_mode, fh_cap_f):
    name_file = "{}_erdf_{}_maxsnap_{}".format(simulation_name, ERDF, max_snap)
    if fold_subhalo_mass:
        name_file += "_foldmass"
    if merger_delay_mode != "instant_old":
        name_file += "_{}".format(merger_delay_mode)
    name_file += "_{}".format(selection_tag)
    if notes_file is not None:
        name_file += "_{}".format(notes_file)
    if bestfit_name:
        name_file += "_bestfit_{}".format(bestfit_name)
    name_file += _old_g_tok(growth_sum_max)
    if madau_feff_correction:
        name_file += "_feffcorr"
    name_file += _old_adaf_suffix(adaf_eta_crit, adaf_mass_budget)
    if fh_cap_mode == "clipboost":
        name_file += f"_capcb{fh_cap_f:g}".replace(".", "p")
    return name_file


def old_main_training(simulation_name, max_snap, fold_subhalo_mass, merger_delay_mode, notes_file,
                      use_subsample, subset_tag, growth_sum_max, madau_feff_correction, adaf_eta_crit,
                      adaf_mass_budget):
    name_file = "{}_erdf_{}_maxsnap_{}".format(simulation_name, ERDF, max_snap)
    if fold_subhalo_mass:
        name_file += "_foldmass"
    if merger_delay_mode != "instant_old":
        name_file += "_{}".format(merger_delay_mode)
    if notes_file is not None:
        name_file += "_{}".format(notes_file)
    if use_subsample:
        name_file += f"_sub_{subset_tag}"
    name_file += _old_g_tok(growth_sum_max)
    if madau_feff_correction:
        name_file += "_feffcorr"
    name_file += _old_adaf_suffix(adaf_eta_crit, adaf_mass_budget)
    return name_file


def old_chunked(identity, tag, phys):
    nf = f"{identity['simulation_name']}_erdf_{identity['erdf_model']}_maxsnap_{identity['max_snap']}"
    if identity["fold_subhalo_mass"]:
        nf += "_foldmass"
    if identity["merger_delay_mode"] != "instant_old":
        nf += f"_{identity['merger_delay_mode']}"
    if identity["notes_file"] is not None:
        nf += f"_{identity['notes_file']}"
    if identity["bestfit_name"]:
        nf += f"_bestfit_{identity['bestfit_name']}"
    nf += f"_sub_{tag}"
    g = identity["growth_sum_max"]
    if g != 50.0:
        nf += f"_g{int(g)}" if float(g).is_integer() else f"_g{g:g}"
    if identity["madau_feff_correction"]:
        nf += "_feffcorr"
    nf += _old_adaf_suffix(identity["adaf_eta_crit"], identity["adaf_mass_budget"])
    nf += phys
    return nf


def old_reader(simulation_name, max_snap, fold_subhalo_mass, merger_delay_mode, notes_file,
               bestfit_name, subset_tag, gf_suffix):
    """load_data_to_plot / main_mcmc / comparison_config (bestfit_name None for the
    last two) -- the chain ended with growth_feff_suffix()."""
    name_file = "{}_erdf_{}_maxsnap_{}".format(simulation_name, ERDF, max_snap)
    if fold_subhalo_mass:
        name_file += "_foldmass"
    if merger_delay_mode != "instant_old":
        name_file += "_{}".format(merger_delay_mode)
    if notes_file is not None:
        name_file += "_{}".format(notes_file)
    if bestfit_name:
        name_file += "_bestfit_{}".format(bestfit_name)
    if subset_tag:
        name_file += "_sub_{}".format(subset_tag)
    name_file += gf_suffix
    return name_file


def old_fiducial_data_growth_feff_tokens(d):
    tok = ""
    _g = float(d.get("growth_sum_max", "50.0"))
    if _g != 50.0:
        tok += "_" + (f"g{int(_g)}" if float(_g).is_integer() else f"g{_g:g}")
    if str(d.get("feffcorr", "0")).strip().lower() not in ("0", "", "false", "no", "off"):
        tok += "_feffcorr"
    _a = float(d.get("adaf_eta_crit", "0") or 0.0)
    if _a > 0.0:
        tok += f"_adaf{_a:g}"
        if d.get("adaf_mass_budget", "consistent") == "wind":
            tok += "wind"
    return tok


def old_fiducial_data_build_name_file(d):
    nf = "{}_erdf_{}_maxsnap_{}".format(d["sim"], ERDF, d["max_snap"])
    if d["foldmass"] == "1":
        nf += "_foldmass"
    if d["merger_delay_mode"] != "instant_old":
        nf += "_{}".format(d["merger_delay_mode"])
    if d.get("selection_tag"):
        nf += "_{}".format(d["selection_tag"])
    if d["notes_file"]:
        nf += "_{}".format(d["notes_file"])
    if d["bestfit_name"]:
        nf += "_bestfit_{}".format(d["bestfit_name"])
    if d["subset_tag"]:
        nf += "_sub_{}".format(d["subset_tag"])
    nf += old_fiducial_data_growth_feff_tokens(d)
    if d.get("cap_token"):
        nf += "_{}".format(d["cap_token"])
    return nf


def old_fiducial_data_build_mcmc_name_file(d):
    nf = "{}_erdf_{}_maxsnap_{}".format(d["sim"], ERDF, d["max_snap"])
    if d["foldmass"] == "1":
        nf += "_foldmass"
    if d["merger_delay_mode"] != "instant_old":
        nf += "_{}".format(d["merger_delay_mode"])
    if d["notes_file_emulation"]:
        nf += "_{}".format(d["notes_file_emulation"])
    if d["subset_tag"]:
        nf += "_sub_{}".format(d["subset_tag"])
    return nf + old_fiducial_data_growth_feff_tokens(d)


# ============================================================================
# The matrix
# ============================================================================
SIMS = [("L2800N10080", 144), ("L2800N5040", 78), ("L2800N10080", 40)]
FOLD = [True, False]
# instant_new_v3: a later product generation (any _v<N> tag); it also keeps the mirror's matrix above 10k cases
MODES = ["instant_old", "instant_new", "instant_new_v2", "instant_new_v3", "no_merge"]
NOTES = [None, "adaf003_z0_g6.21_K22", "capval"]
BESTFITS = [None, "qcclfz7_adaf003_K22_v1", "fiducial", "joint_v2_draft"]
SUBSETS = [None, "root144_flatN500000_K22_logM10.0to15.5_seed42_v3", "multinode_root144_v4",
           "root144_flatN500000_K22_logM10.0to15.5_seed42_v3_chunk2of4"]
MODEL = [  # (growth_sum_max, feff, adaf_eta_crit, budget)
    (50.0, False, 0.0, "consistent"), (6.21, True, 0.03, "wind"), (6.21, True, 0.03, "consistent"),
    (4.6, False, 0.0, "consistent"), (7.0, True, 0.1, "consistent"), (50.0, True, 0.0, "consistent"),
    (6.91, False, 0.01, "consistent"),
]
PHYS = ["", "_nomerge", "_radeff_constant_tau0", "_nosampler_fmrg0.5_qmin0.1"]
PAR = ["", "_tau7", "_eta0-0.95_sseed0.2"]


def _cases():
    for (sim, snap), fold, mode, notes, bf, sub, (g, feff, a, bud) in itertools.product(
            SIMS, FOLD, MODES, NOTES, BESTFITS, SUBSETS, MODEL):
        yield sim, snap, fold, mode, notes, bf, sub, g, feff, a, bud


def test_matrix_is_large():
    assert sum(1 for _ in _cases()) > 10_000


def test_producer_main_evolution_chain():
    for sim, snap, fold, mode, notes, bf, sub, g, feff, a, bud in _cases():
        for phys, par in itertools.product(PHYS, PAR):
            old = old_main_evolution(sim, snap, fold, mode, notes, bf, sub is not None, sub, g, feff, a, bud, phys, par)
            new = RunIdentity(simulation_name=sim, max_snap=snap, fold_subhalo_mass=fold, merger_delay_mode=mode,
                              notes_file=notes, bestfit_name=bf, subset_tag=sub, growth_sum_max=g,
                              madau_feff_correction=feff, adaf_eta_crit=a, adaf_mass_budget=bud,
                              physics_suffix=phys, param_override_suffix=par).name_file
            assert new == old, (old, new)


def test_producer_full_history_chain():
    for sim, snap, fold, mode, notes, bf, _sub, g, feff, a, bud in _cases():
        for sel in ("massthr11.5", "firstborn100", "allhalos", "massthr11.2_fine", "trackids6_open"):
            for cap_mode, cap_f in (("freeze", 8.0), ("clipboost", 8.0), ("clipboost", 2.5)):
                old = old_full_history(sim, snap, fold, mode, sel, notes, bf, g, feff, a, bud, cap_mode, cap_f)
                new = RunIdentity(simulation_name=sim, max_snap=snap, fold_subhalo_mass=fold, merger_delay_mode=mode,
                                  selection_tag=sel, notes_file=notes, bestfit_name=bf, growth_sum_max=g,
                                  madau_feff_correction=feff, adaf_eta_crit=a, adaf_mass_budget=bud,
                                  fh_cap_token=fh_cap_token(cap_mode, cap_f)).name_file
                assert new == old, (old, new)


def test_producer_main_training_chain():
    for sim, snap, fold, mode, notes, _bf, sub, g, feff, a, bud in _cases():
        old = old_main_training(sim, snap, fold, mode, notes, sub is not None, sub, g, feff, a, bud)
        new = RunIdentity(simulation_name=sim, max_snap=snap, fold_subhalo_mass=fold, merger_delay_mode=mode,
                          notes_file=notes, subset_tag=sub, growth_sum_max=g, madau_feff_correction=feff,
                          adaf_eta_crit=a, adaf_mass_budget=bud).name_file
        assert new == old, (old, new)


def test_producer_chunked_chain():
    for sim, snap, fold, mode, notes, bf, _sub, g, feff, a, bud in _cases():
        identity = {"simulation_name": sim, "erdf_model": ERDF, "max_snap": snap, "fold_subhalo_mass": fold,
                    "merger_delay_mode": mode, "notes_file": notes, "bestfit_name": bf, "growth_sum_max": g,
                    "madau_feff_correction": feff, "adaf_eta_crit": a, "adaf_mass_budget": bud}
        for tag, phys in (("multinode_root144_v4", ""), ("multinode_root144_v4_chunk03of16", "_nomerge")):
            old = old_chunked(identity, tag, phys)
            new = RunIdentity(simulation_name=sim, max_snap=snap, erdf_model=ERDF, fold_subhalo_mass=fold,
                              merger_delay_mode=mode, notes_file=notes, bestfit_name=bf, subset_tag=tag,
                              growth_sum_max=g, madau_feff_correction=feff, adaf_eta_crit=a,
                              adaf_mass_budget=bud, physics_suffix=phys).name_file
            assert new == old, (old, new)


# ----------------------------------------------------------------------------
# Layer 1b (2026-11-06): the HALO-PRODUCT name. Until this date five producers
# (main_evolution, main_evolution_full_history, main_evolution_chunked,
# main_training, the saver's __main__) assembled `name_file_halos` inline; these
# are their VERBATIM chains (identical up to f-string vs .format), now all routed
# through sim_config.halo_histories_name, which also appends the halo-mass
# definition token the chains never had (default "lastmax" = no token).
# ----------------------------------------------------------------------------
def old_name_file_halos(simulation_name, max_snap, nbound_threshold, halo_filtering_mode,
                        tdyn_fraction_default, fold_subhalo_mass, merger_delay_mode):
    name_file_halos = "{}_maxsnap{}_nboundthresh{}_halofilter_{}_tdynfraction_{}".format(
        simulation_name, max_snap, nbound_threshold, halo_filtering_mode, tdyn_fraction_default
    )
    if fold_subhalo_mass:
        name_file_halos += "_foldmass"
    if merger_delay_mode != "instant_old":
        name_file_halos += "_{}".format(merger_delay_mode)
    return name_file_halos


def test_halo_product_name_chain():
    from baqaro.utils.sim_config import halo_histories_name, HALO_MASS_DEFS
    for (sim, snap), fold, mode in itertools.product(SIMS, FOLD, MODES):
        for thr, filt, tf in ((40, "global", 0.25), (40, "global", 0.2), (100, "local", 0.25)):
            old = old_name_file_halos(sim, snap, thr, filt, tf, fold, mode)
            new = halo_histories_name(snap, thr, filt, tf, simulation_name_=sim,
                                      fold_subhalo_mass_=fold, merger_delay_mode_=mode)
            assert new == old, (old, new)
            assert new == halo_histories_name(snap, thr, filt, tf, simulation_name_=sim,
                                              fold_subhalo_mass_=fold, merger_delay_mode_=mode,
                                              halo_mass_def_="lastmax")
            # the halo tokens of a run identity are the tail of its halo-product name
            ri = RunIdentity(simulation_name=sim, max_snap=snap, fold_subhalo_mass=fold, merger_delay_mode=mode)
            assert new.endswith(ri.halo_tokens)
            for key in HALO_MASS_DEFS:
                if key == "lastmax" or (fold and HALO_MASS_DEFS[key].inclusive):
                    continue
                tagged = halo_histories_name(snap, thr, filt, tf, simulation_name_=sim,
                                             fold_subhalo_mass_=fold, merger_delay_mode_=mode,
                                             halo_mass_def_=key)
                assert tagged == old + f"_mdef_{key}"
                assert tagged.endswith(ri.replace(halo_mass_def=key).halo_tokens)


def test_reader_chains():
    """load_data_to_plot (with bestfit) and main_mcmc / comparison_config (without)."""
    for sim, snap, fold, mode, notes, bf, sub, g, feff, a, bud in _cases():
        gf = _old_g_tok(g) + ("_feffcorr" if feff else "") + _old_adaf_suffix(a, bud)
        assert gf == model_suffix(g, feff, a, bud)
        for bestfit in (bf, None):
            old = old_reader(sim, snap, fold, mode, notes, bestfit, sub, gf)
            new = RunIdentity(simulation_name=sim, max_snap=snap, fold_subhalo_mass=fold, merger_delay_mode=mode,
                              notes_file=notes, bestfit_name=bestfit, subset_tag=sub, growth_sum_max=g,
                              madau_feff_correction=feff, adaf_eta_crit=a, adaf_mass_budget=bud).name_file
            assert new == old, (old, new)


def test_fiducial_data_token_dict_chains():
    """fiducial_data's dict-driven builders (string-valued tokens, "" = none)."""
    for sim, snap, fold, mode, notes, bf, sub, g, feff, a, bud in _cases():
        for sel, cap in (("", ""), ("firstborn100", "capcb8"), ("massthr11.5", "")):
            d = {"sim": sim, "max_snap": str(snap), "foldmass": "1" if fold else "0", "merger_delay_mode": mode,
                 "selection_tag": sel, "notes_file": notes or "", "bestfit_name": bf or "", "subset_tag": sub or "",
                 "growth_sum_max": str(g), "feffcorr": "1" if feff else "0", "adaf_eta_crit": str(a),
                 "adaf_mass_budget": bud, "cap_token": cap}
            assert RunIdentity.from_tokens(d).name_file == old_fiducial_data_build_name_file(d)
            dm = dict(d, notes_file_emulation=(notes or "") + "_smooth")
            tokens = dict(dm, notes_file=dm["notes_file_emulation"], bestfit_name="", selection_tag="", cap_token="")
            assert RunIdentity.from_tokens(tokens).name_file == old_fiducial_data_build_mcmc_name_file(dm)
            # _growth_feff_tokens' replacement: model_suffix from the same dict
            assert RunIdentity.from_tokens(dict(d, sim="x", max_snap=0, merger_delay_mode="instant_old")).model_suffix \
                == old_fiducial_data_growth_feff_tokens(d)


# ============================================================================
# Token helpers and invariants
# ============================================================================
def test_token_helpers():
    assert growth_token(50.0) == "" and growth_token(50) == ""
    assert growth_token(6.21) == "_g6.21" and growth_token(4.6) == "_g4.6" and growth_token(7.0) == "_g7"
    assert adaf_token(0.0) == "" and adaf_token(0.03) == "_adaf0.03" and adaf_token(0.03, "wind") == "_adaf0.03wind"
    assert adaf_token(0.1) == "_adaf0.1" and adaf_token(0.01) == "_adaf0.01"
    with pytest.raises(ValueError):
        adaf_token(0.0, "wind")
    with pytest.raises(ValueError):
        adaf_token(0.03, "advect")
    assert fh_cap_token("freeze", 8) == "" and fh_cap_token("clipboost", 8) == "capcb8"
    assert fh_cap_token("clipboost", 2.5) == "capcb2p5"


def test_fh_rng_token():
    """The full-history engine-seed token (2026-11-13): none at the historical 12345."""
    from baqaro.utils.run_identity import FH_RNG_SEED_DEFAULT, fh_rng_token
    assert FH_RNG_SEED_DEFAULT == 12345
    assert fh_rng_token(12345) == "" and fh_rng_token("12345") == ""
    assert fh_rng_token(1362345) == "rng1362345"
    # the driver appends it to the notes label: the name differs only by that token
    base = RunIdentity(simulation_name="S", max_snap=40, merger_delay_mode="instant_new_v2",
                       selection_tag="massthr11.2", growth_sum_max=6.21)
    seeded = base.replace(notes_file=fh_rng_token(1362345))
    assert seeded.name_file == base.name_file.replace("_massthr11.2", "_massthr11.2_rng1362345")
    # and the driver really draws from it (static check: the script cannot be imported)
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "core_functions"
           / "main_evolution_full_history.py").read_text()
    assert "rng = default_rng(FH_RNG_SEED)" in src and "fh_rng_token(FH_RNG_SEED)" in src
    assert "default_rng(12345)" not in src
    # unset or empty env = the default seed, like the other knobs
    assert 'os.environ.get("BAQARO_FH_RNG_SEED", "").strip() or FH_RNG_SEED_DEFAULT' in src


def test_empty_strings_emit_no_token():
    base = RunIdentity(simulation_name="S", max_snap=1, merger_delay_mode="instant_old", fold_subhalo_mass=False)
    assert base.name_file == f"S_erdf_{ERDF}_maxsnap_1"
    same = base.replace(notes_file="", bestfit_name="", subset_tag="", selection_tag="", fh_cap_token="")
    assert same.name_file == base.name_file
    assert base.replace(subset_tag="t").replace(subset_tag=None).name_file == base.name_file


def test_suffixes_must_be_tokens():
    with pytest.raises(ValueError):
        RunIdentity(simulation_name="S", max_snap=1, merger_delay_mode="x", physics_suffix="nomerge")
    with pytest.raises(ValueError):
        RunIdentity(simulation_name="S", max_snap=1, merger_delay_mode="x", adaf_mass_budget="advect")


def test_product_paths():
    r = RunIdentity(simulation_name="S", max_snap=1, merger_delay_mode="instant_old", fold_subhalo_mass=False)
    n = r.name_file
    assert r.forward_run_file("/o") == f"/o/evolution/bh_evolution_{n}.hdf5"
    assert r.forward_run_log("/o") == f"/o/logs/bh_evolution_{n}.log"
    assert r.full_history_file("/o") == f"/o/evolution/bh_evolution_full_history_{n}.hdf5"
    assert r.merger_catalog_file("/o") == f"/o/evolution/merger_catalog_{n}.hdf5"
    assert r.training_file("/o") == f"/o/training/training_data_emulation_{n}.hdf5"
    assert r.training_file("/o", "_part2") == f"/o/training/training_data_emulation_{n}_part2.hdf5"
    assert r.emulator_file("/o", "qlf") == f"/o/emulators/emulator_qlf_{n}.xz"
    assert r.emulator_file("/o", "qlf", "pca") == f"/o/emulators/pca_qlf_{n}.xz"
    assert r.mcmc_file("/o", "qlf+cerdf+corr") == f"/o/mcmc/mcmc_{n}_qlf+cerdf+corr.h5"
    assert r.mcmc_file("/o", "qlf", "adaf003lfz7_100k") == f"/o/mcmc/mcmc_{n}_qlf_adaf003lfz7_100k.h5"


# ============================================================================
# The env-reading helpers in sim_config (frozen bodies vs the delegating ones)
# ============================================================================
def _old_growth_feff_suffix(env, fid_g, fid_feff, adaf_eta, budget):
    suffix = ""
    g = float(env.get("BAQARO_GROWTH_SUM_MAX", str(fid_g)))
    if g != 50.0:
        suffix += f"_g{int(g)}" if float(g).is_integer() else f"_g{g:g}"
    feff = (env.get("BAQARO_MADAU_FEFF_CORRECTION", "1" if fid_feff else "0")
            .strip().lower() not in ("0", "", "false", "no", "off"))
    if feff:
        suffix += "_feffcorr"
    suffix += _old_adaf_suffix(adaf_eta, budget)
    return suffix


def test_sim_config_growth_feff_suffix_unchanged(monkeypatch):
    from baqaro.utils import sim_config as sc
    for g in (None, "50", "50.0", "6.21", "4.6", "7"):
        for feff in (None, "1", "0", "true", "off", ""):
            for adaf in (None, "0", "0.03", "0.1"):
                for budget in (None, "consistent", "wind"):
                    for var, val in (("BAQARO_GROWTH_SUM_MAX", g), ("BAQARO_MADAU_FEFF_CORRECTION", feff),
                                     ("BAQARO_ADAF_ETA_CRIT", adaf), ("BAQARO_ADAF_MASS_BUDGET", budget)):
                        if val is None:
                            monkeypatch.delenv(var, raising=False)
                        else:
                            monkeypatch.setenv(var, val)
                    try:
                        eta = sc.adaf_eta_crit_from_env()
                        bud = sc.adaf_mass_budget_from_env()
                    except ValueError:
                        continue
                    try:
                        expect = _old_growth_feff_suffix(os.environ, sc.FIDUCIAL_GROWTH_SUM_MAX,
                                                         sc.FIDUCIAL_MADAU_FEFF_CORRECTION, eta, bud)
                    except ValueError:
                        with pytest.raises(ValueError):
                            sc.growth_feff_suffix()
                        continue
                    assert sc.growth_feff_suffix() == expect
                    assert sc.adaf_suffix() == _old_adaf_suffix(eta, bud)


# ============================================================================
# The adopted fiducial: fiducial_paths == fiducial_data, and the files exist
# ============================================================================
_FIDUCIAL_DATA_PROBE = r"""
import json, os, sys
os.environ["BAQARO_HEADLESS"] = "1"
from baqaro.plotting_paper import fiducial_data as fd
print(json.dumps({
    "population": fd.name_file, "variants": fd.name_file_variants, "highz": fd.name_file_highz_fullcat,
    "fh_single_tree": fd.name_file_full_history_fid, "fh_duty": fd.name_file_duty_cycle_fid,
    "fh_lc_highz": fd.name_file_lc_highz_fid, "mcmc": fd.name_file_mcmc, "mcmc_notes": fd.mcmc_notes,
    "path_out": str(fd.path_out), "path_file": fd.path_file,
}))
"""


@pytest.fixture(scope="module")
def fiducial_data_names():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BAQARO_", "SWIFT_"))}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    out = subprocess.run([sys.executable, "-c", _FIDUCIAL_DATA_PROBE], capture_output=True, text=True,
                         env=env, timeout=600)
    if out.returncode != 0:
        pytest.skip(f"fiducial_data not importable here:\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_fiducial_paths_match_fiducial_data(fiducial_data_names):
    from baqaro.utils import fiducial as fid, fiducial_paths as fp
    got = fiducial_data_names
    assert fp.population_run().name_file == got["population"]
    assert fp.k22_subsample_run().name_file == got["variants"]
    assert fp.highz_fullcat_run().name_file == got["highz"]
    assert fp.full_history_run(fp.FH_SINGLE_TREE).name_file == got["fh_single_tree"]
    assert fp.full_history_run(fp.FH_DUTY_CYCLE).name_file == got["fh_duty"]
    assert fp.full_history_run(fp.FH_LIGHTCURVES_HIGHZ).name_file == got["fh_lc_highz"]
    assert fp.emulator_identity().name_file == got["mcmc"]
    assert fp.mcmc_notes() == got["mcmc_notes"] == fid.MCMC_NOTES
    assert fp.population_run().forward_run_file(got["path_out"]) == got["path_file"]


def test_fiducial_products_exist_on_disk(fiducial_data_names):
    from baqaro.utils import fiducial as fid, fiducial_paths as fp
    path_out = fiducial_data_names["path_out"]
    if not os.path.isdir(os.path.join(path_out, "evolution")):
        pytest.skip("output tree not mounted")
    expected = [
        fp.population_run().forward_run_file(path_out),
        fp.k22_subsample_run().forward_run_file(path_out),
        fp.highz_fullcat_run().forward_run_file(path_out),
        fp.full_history_run(fp.FH_SINGLE_TREE).full_history_file(path_out),
        fp.full_history_run(fp.FH_DUTY_CYCLE).full_history_file(path_out),
        fp.full_history_run(fp.FH_LIGHTCURVES_HIGHZ).full_history_file(path_out),
        fp.emulator_identity().emulator_file(path_out, "qlf"),
        fp.emulator_identity().mcmc_file(path_out, "qlf", fp.mcmc_notes()),
        fp.emulator_identity().mcmc_file(path_out, "qlf+cerdf+corr", fp.mcmc_notes()),
    ]
    missing = [p for p in expected if not os.path.exists(p)]
    assert not missing, "fiducial products the grammar names but the disk lacks:\n" + "\n".join(missing)
    assert fid.BESTFIT_NAME in os.path.basename(expected[0])
