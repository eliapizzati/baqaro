"""Gate for the bounded product names of utils/run_identity.py (2026-11-19).

G1  every name whose family fits in NAME_BUDGET is exactly the historical formula (no product renamed);
G2  every product basename is at most NAME_BUDGET bytes, unique per identity, and one identity's family shares a stem;
G3  ``resolve`` finds a legacy (pre-rule) file; the name index and ``explain`` round-trip; the real legacy files on
    disk (IGM only) are found from their identities.
"""
import itertools
import json
import os

import pytest

from baqaro.utils import run_identity as R
from baqaro.utils.run_identity import RunIdentity, NAME_BUDGET, HASH_TAG, fit_name

MODES = ("instant_new", "instant_new_v2", "instant_old", "no_merge_v2")
LONG_NOTES = "a_very_long_free_form_notes_label_x" * 2
NOTES = (None, "v2k22", "k22", "pj_K22_smoke", "adaf003_z0_g6.21_K22_smooth", LONG_NOTES)
SUBSETS = (None, "root144_flatN500000_K22_logM10.0to15.5_seed42_v3",
           "root144_flatN500000_K22_logM10.0to15.5_seed42_v3_chunk3of4",
           "multinode_root144_v4", "multinode_root144_v4_chunk11of16")
BESTFITS = (None, "qcclfz7_adaf003_K22_v1", "fiducial")
PHYS = ("", "_nomerge", "_nomerge_fq0.1g1_qmin0.05_gwloss1")


def _identities():
    for mode, notes, sub, bf, phys, (g, fe, eta, bud) in itertools.product(
            MODES, NOTES, SUBSETS, BESTFITS, PHYS,
            ((50.0, False, 0.0, "consistent"), (6.21, True, 0.03, "wind"), (4.6, True, 0.0, "consistent"))):
        yield RunIdentity(simulation_name="L2800N10080", max_snap=144, merger_delay_mode=mode, notes_file=notes,
                          subset_tag=sub, bestfit_name=bf, physics_suffix=phys, growth_sum_max=g,
                          madau_feff_correction=fe, adaf_eta_crit=eta, adaf_mass_budget=bud)
    for sel, cap in itertools.product(("massthr11.5", "firstborn100", "massthr11.2_fine_boundaries_rng7"),
                                      ("", "capcb8")):
        yield RunIdentity(simulation_name="L2800N10080", max_snap=40, merger_delay_mode="instant_new_v2",
                          selection_tag=sel, notes_file="adaf003_z0_g6.21_K22", bestfit_name="qcclfz7_adaf003_K22_v1",
                          growth_sum_max=6.21, madau_feff_correction=True, adaf_eta_crit=0.03, adaf_mass_budget="wind",
                          fh_cap_token=cap)


IDS = list(_identities())


def _legacy(ri, prefix, tail):
    return prefix + ri.name_file + tail


def _products(ri):
    """(method label, family, legacy prefix, legacy tail, canonical basename) for every product kind."""
    P = "/out"
    fam = ri.forward_family
    rows = [("forward", fam, "bh_evolution_", ".hdf5", ri.forward_run_file(P, resolve=False)),
            ("forward_log", fam, "bh_evolution_", ".log", ri.forward_run_log(P, resolve=False)),
            ("merger_catalog", fam, "merger_catalog_", ".hdf5", ri.merger_catalog_file(P, resolve=False)),
            ("full_history", "full_history", "bh_evolution_full_history_", ".hdf5",
             ri.full_history_file(P, resolve=False)),
            ("full_history_log", "full_history", "bh_evolution_full_history_", ".log",
             ri.full_history_log(P, resolve=False)),
            ("training", "training", "training_data_emulation_", ".hdf5", ri.training_file(P, resolve=False)),
            ("training_part", "training", "training_data_emulation_", "_part2.hdf5",
             ri.training_file(P, "_part2", resolve=False)),
            ("training_log", "training", "training_data_emulation_", ".log", ri.training_log(P, resolve=False))]
    if fam == "multinode":
        rows += [("stats", "multinode", "bh_evolution_stats_", ".hdf5", ri.multinode_stats_file(P, resolve=False)),
                 ("catalog", "multinode", "bh_evolution_catalog_", ".hdf5",
                  ri.multinode_catalog_file(P, resolve=False)),
                 ("chunked_log", "multinode", "bh_evolution_chunked_", ".log", ri.multinode_log(P, resolve=False))]
    for kind, stat, ext in itertools.product(("emulator", "pca"), R.EMULATOR_STATISTICS, (".xz", ".hdf5")):
        rows.append((f"{kind}_{stat}{ext}", "emulator", f"{kind}_{stat}_", ext,
                     ri.emulator_file(P, stat, kind, ext=ext, resolve=False)))
    return [(lab, fam_, pre, tail, os.path.basename(path)) for lab, fam_, pre, tail, path in rows]


def test_g1_names_that_fit_are_the_historical_ones():
    n_kept = n_compacted = 0
    for ri in IDS:
        for lab, fam, pre, tail, got in _products(ri):
            if len(ri.name_file) + R._decoration(fam) <= NAME_BUDGET:
                assert got == _legacy(ri, pre, tail), (lab, ri.name_file)
                n_kept += 1
            else:
                assert got.endswith(HASH_TAG + ri.name_hash + tail) and got.startswith(pre), (lab, got)
                n_compacted += 1
    assert n_kept > 1000 and n_compacted > 1000        # the matrix exercises both branches


LEAF_LIKELIHOODS = (("qlf+cerdf+corr", None), ("qlf+cerdf+corr+" + "a_long_likelihood_label_" * 2, "nt100k"))


def test_g1_leaf_products_that_fit_are_the_historical_ones():
    for ri in IDS[::7]:
        for lik, notes in LEAF_LIKELIHOODS:
            got = os.path.basename(ri.mcmc_file("/o", lik, notes, resolve=False))
            legacy = f"mcmc_{ri.name_file}_{lik}" + (f"_{notes}" if notes else "") + ".h5"
            assert got == legacy if len(legacy) <= NAME_BUDGET else len(got) <= NAME_BUDGET


def test_g2_every_name_is_bounded_and_unique():
    seen = {}
    for ri in IDS:
        for lab, fam, pre, tail, got in _products(ri):
            assert len(got.encode()) <= NAME_BUDGET, (lab, len(got), got)
            key = (lab, got)
            assert seen.setdefault(key, ri.name_file) == ri.name_file, f"two identities share {got}"
        assert len(os.path.basename(ri.mcmc_file("/o", "qlf+cerdf+corr+a_long_likelihood_label_x" * 2, "n" * 30,
                                                 resolve=False)).encode()) <= NAME_BUDGET


def test_g2_family_members_share_one_stem():
    for ri in IDS:
        rows = {lab: got for lab, fam, pre, tail, got in _products(ri)}
        def stem(lab, pre, tail):
            s = rows[lab]
            assert s.startswith(pre) and s.endswith(tail), (lab, s)
            return s[len(pre):len(s) - len(tail)]
        fwd = {stem("forward", "bh_evolution_", ".hdf5"), stem("forward_log", "bh_evolution_", ".log"),
               stem("merger_catalog", "merger_catalog_", ".hdf5")}
        if ri.forward_family == "multinode":
            fwd |= {stem("stats", "bh_evolution_stats_", ".hdf5"), stem("catalog", "bh_evolution_catalog_", ".hdf5"),
                    stem("chunked_log", "bh_evolution_chunked_", ".log")}
        assert len(fwd) == 1, fwd
        trn = {stem("training", "training_data_emulation_", ".hdf5"),
               stem("training_part", "training_data_emulation_", "_part2.hdf5"),
               stem("training_log", "training_data_emulation_", ".log")}
        assert len(trn) == 1, trn
        emu = {stem(f"{k}_{s}{e}", f"{k}_{s}_", e) for k in ("emulator", "pca") for s in R.EMULATOR_STATISTICS
               for e in (".xz", ".hdf5")}
        assert len(emu) == 1, emu


INFORMATIVE_CASES = [("instant_new_v2", LONG_NOTES)]          # (merger mode, notes) of a compacted forward run


def test_compacted_names_keep_the_informative_tokens():
    for mode, notes in INFORMATIVE_CASES:
        ri = RunIdentity(simulation_name="L2800N10080", max_snap=144, merger_delay_mode=mode, notes_file=notes,
                         bestfit_name="qcclfz7_adaf003_K22_v1",
                         subset_tag="root144_flatN500000_K22_logM10.0to15.5_seed42_v3_chunk3of4",
                         growth_sum_max=6.21, madau_feff_correction=True, adaf_eta_crit=0.03, adaf_mass_budget="wind",
                         physics_suffix="_nomerge")
        assert ri.is_compacted(ri.forward_family), mode
        name = os.path.basename(ri.forward_run_file("/o", resolve=False))
        for tok in ("L2800N10080", "maxsnap_144", mode, f"_{notes}_",
                    "qcclfz7_adaf003_K22_v1", "_sub_K22_chunk3of4", "_nomerge", HASH_TAG + ri.name_hash):
            assert tok in name, (tok, name)
        assert "_erdf_" not in name and "flatN500000" not in name


def test_training_path_suffix_is_bounded():
    ri = IDS[0]
    with pytest.raises(ValueError):
        ri.training_file("/o", "_part12345")
    with pytest.raises(ValueError):
        ri.training_file("/o", "part2")


def test_g3_resolve_prefers_existing_files(tmp_path):
    ri = next(r for r in IDS if r.is_compacted(r.forward_family))
    canon = ri.forward_run_file(tmp_path, resolve=False)
    legacy = os.path.join(tmp_path, "evolution", f"bh_evolution_{ri.name_file}.hdf5")
    assert canon != legacy
    assert ri.forward_run_file(tmp_path) == canon                     # nothing on disk: the bounded name
    os.makedirs(os.path.dirname(canon))
    if len(os.path.basename(legacy).encode()) <= R.NAME_MAX:          # a legacy name can only exist if it fits
        open(legacy, "w").close()
        assert ri.forward_run_file(tmp_path) == legacy                # a pre-rule product is found
        assert ri.forward_run_file(tmp_path, resolve=False) == canon
        open(canon, "w").close()
        assert ri.forward_run_file(tmp_path) == canon                 # the bounded one wins when both exist
    short = next(r for r in IDS if not r.is_compacted(r.forward_family))
    assert short.forward_run_file(tmp_path) == os.path.join(tmp_path, "evolution",
                                                            f"bh_evolution_{short.name_file}.hdf5")


def test_g3_register_and_explain(tmp_path):
    ri = next(r for r in IDS if r.is_compacted(r.forward_family))
    rec = ri.register(tmp_path)
    assert rec and os.path.basename(rec) == f"{ri.name_hash}.json"
    assert ri.register(tmp_path) == rec                                # idempotent
    with open(rec) as fh:
        d = json.load(fh)
    assert d["name_file"] == ri.name_file and d["compacted_stems"][ri.forward_family] == ri.stem(ri.forward_family)
    run = ri.forward_run_file(tmp_path, resolve=False)
    out = R.explain(run)
    assert out["hash"] == ri.name_hash and out["index"]["name_file"] == ri.name_file
    short = next(r for r in IDS if not r.is_compacted(r.forward_family) and not r.is_compacted("training")
                 and not r.is_compacted("emulator") and not r.is_compacted("full_history"))
    assert short.register(tmp_path) is None                            # nothing compacted, nothing recorded
    leaf = short.mcmc_file(tmp_path, "q" * 200, resolve=False)        # a compacted LEAF product is recorded
    assert HASH_TAG + short.name_hash in os.path.basename(leaf)
    rec2 = short.register(tmp_path, leaf)
    assert rec2 is not None
    os.makedirs(os.path.dirname(leaf), exist_ok=True)
    open(leaf, "w").close()
    assert R.explain(leaf)["index"]["leaf_products"] == [os.path.basename(leaf)]
    with open(rec) as fh:                                              # a hash collision is refused
        d = json.load(fh)
    d["name_file"] = "something else"
    with open(rec, "w") as fh:
        json.dump(d, fh)
    with pytest.raises(RuntimeError):
        ri.register(tmp_path)


def test_fit_name():
    assert fit_name("cache_", "abc", ".npz") == "cache_abc.npz"
    long = "x_" * 200
    a, b = fit_name("cache_", long, ".npz"), fit_name("cache_", long + "y", ".npz")
    assert len(a) <= NAME_BUDGET and len(b) <= NAME_BUDGET and a != b and a.endswith(".npz")
    with pytest.raises(ValueError):
        fit_name("p" * 230, long, ".npz")


def test_derived_name_is_bounded():
    for ri in IDS[::5]:
        n = ri.derived_name("quasar_bias_model_", "_jumpcut10.npz")
        assert len(n) <= NAME_BUDGET
        if len("quasar_bias_model_" + ri.name_file + "_jumpcut10.npz") <= NAME_BUDGET:
            assert n == "quasar_bias_model_" + ri.name_file + "_jumpcut10.npz"


def test_check_basename():
    assert R.check_basename("/a/" + "x" * 255) == "/a/" + "x" * 255
    with pytest.raises(ValueError):
        R.check_basename("/a/" + "x" * 250, extra=8)


# --- on-disk: the legacy files written before the rule are found from their identities (IGM only) ---
_EV = "/data3/pizzati/projects/swift_qso/output_data/bh_evolution"


@pytest.mark.skipif(not os.path.isdir(os.path.join(_EV, "evolution")), reason="IGM output tree not present")
def test_g3_legacy_products_on_disk_are_resolved():
    common = dict(simulation_name="L2800N10080", max_snap=144, bestfit_name="qcclfz7_adaf003_K22_v1",
                  subset_tag="root144_flatN500000_K22_logM10.0to15.5_seed42_v3", growth_sum_max=6.21,
                  madau_feff_correction=True, adaf_eta_crit=0.03, adaf_mass_budget="wind")
    cases = []
    cases.append(("instant_new_v2", "v2k22", ""))
    for mode, notes, phys in cases:
        ri = RunIdentity(merger_delay_mode=mode, notes_file=notes, physics_suffix=phys, **common)
        legacy = os.path.join(_EV, "evolution", f"bh_evolution_{ri.name_file}.hdf5")
        if not os.path.exists(legacy):
            pytest.skip(f"{os.path.basename(legacy)} not on disk")
        assert ri.forward_run_file(_EV) == legacy, (mode, notes, phys)


def test_sibling_matches_the_identity_for_every_family_member():
    for ri in IDS[::3]:
        run = ri.forward_run_file("/o", resolve=False)
        assert R.sibling(run, "merger_catalog_") == ri.merger_catalog_file("/o", resolve=False)
        assert R.sibling(R.sibling(run, "merger_catalog_"), "bh_evolution_") == run
        if ri.forward_family == "multinode":
            assert R.sibling(run, "bh_evolution_stats_") == ri.multinode_stats_file("/o", resolve=False)
            assert R.sibling(ri.multinode_stats_file("/o", resolve=False), "bh_evolution_") == run
        legacy = f"/o/evolution/bh_evolution_{ri.name_file}.hdf5"           # pre-rule names pair the same way
        assert R.sibling(legacy, "merger_catalog_") == f"/o/evolution/merger_catalog_{ri.name_file}.hdf5"
    with pytest.raises(ValueError):
        R.sibling("/o/evolution/bh_evolution_full_history_x.hdf5", "merger_catalog_")
    with pytest.raises(ValueError):
        R.sibling("/o/training/training_data_emulation_x.hdf5", "merger_catalog_")


def test_param_override_suffix_is_main_evolutions_rule():
    entry = {"log_eta_mean_0": -1.23, "log_eta_mean_evol": 0.84, "std_0": 0.5, "logfseed": -6.4, "sigmaseed": 0.5,
             "logtcoherence": 5.82}
    assert R.param_override_suffix(None, {"BAQARO_LOGTCOHERENCE": "7"}) == ""            # free-form tag: no token
    assert R.param_override_suffix(entry, {}) == ""
    assert R.param_override_suffix(entry, {"BAQARO_LOGTCOHERENCE": "5.82"}) == ""         # equal to the registry
    assert R.param_override_suffix(entry, {"BAQARO_LOGTCOHERENCE": "7"}) == "_tau7"
    assert R.param_override_suffix(entry, {"BAQARO_SIGMASEED": "0.2", "BAQARO_STD_0": "0.3"}) == "_std00.3_sseed0.2"



# --- the family decides its on-disk stem once, on its data members (review 2026-11-19, finding 1) ---
def _long_forward():
    return next(r for r in IDS if r.is_compacted(r.forward_family) and r.forward_family == "forward"
                and len(f"merger_catalog_{r.name_file}.hdf5") <= R.NAME_MAX)


def test_a_leftover_log_does_not_pin_the_family(tmp_path):
    ri = _long_forward()
    os.makedirs(tmp_path / "logs")
    open(os.path.join(tmp_path, "logs", f"bh_evolution_{ri.name_file}.log"), "w").close()   # old log, run deleted
    stem = ri.stem("forward")
    for path, pre in ((ri.forward_run_file(tmp_path), "bh_evolution_"), (ri.forward_run_log(tmp_path), "bh_evolution_"),
                      (ri.merger_catalog_file(tmp_path), "merger_catalog_")):
        assert os.path.basename(path).startswith(pre + stem), path


def test_a_legacy_run_pins_every_member_of_its_family(tmp_path):
    ri = _long_forward()
    os.makedirs(tmp_path / "evolution")
    open(os.path.join(tmp_path, "evolution", f"bh_evolution_{ri.name_file}.hdf5"), "w").close()
    assert ri.forward_run_file(tmp_path).endswith(f"bh_evolution_{ri.name_file}.hdf5")
    assert ri.merger_catalog_file(tmp_path).endswith(f"merger_catalog_{ri.name_file}.hdf5")   # pairs by sibling
    assert ri.forward_run_log(tmp_path).endswith(f"bh_evolution_{ri.name_file}.log")
    assert R.sibling(ri.forward_run_file(tmp_path), "merger_catalog_") == ri.merger_catalog_file(tmp_path)


def test_an_earlier_compaction_is_found_by_its_hash(tmp_path):
    """A product written under another version of the compaction ladder keeps being found (finding 2)."""
    ri = _long_forward()
    os.makedirs(tmp_path / "evolution")
    old = f"L2800N10080_some_older_ladder{R.HASH_TAG}{ri.name_hash}"
    open(os.path.join(tmp_path, "evolution", f"bh_evolution_{old}.hdf5"), "w").close()
    assert os.path.basename(ri.forward_run_file(tmp_path)) == f"bh_evolution_{old}.hdf5"
    assert os.path.basename(ri.merger_catalog_file(tmp_path)) == f"merger_catalog_{old}.hdf5"
    leaf = ri.mcmc_file(tmp_path, "q" * 200, resolve=False)
    os.makedirs(tmp_path / "mcmc")
    older = os.path.join(tmp_path, "mcmc", f"mcmc_L2800N10080_x{R.HASH_TAG}{ri.name_hash}_{'q' * 200}.h5")
    open(older, "w").close()
    assert ri.mcmc_file(tmp_path, "q" * 200) == older and leaf != older


def test_compacted_names_are_frozen():
    """Pinned strings: any change of compact_stem / _short_subset_tag / FAMILIES / NAME_BUDGET shows up here
    (products written under the old form stay reachable through the hash, see the test above)."""
    common = dict(simulation_name="L2800N10080", max_snap=144, bestfit_name="qcclfz7_adaf003_K22_v1",
                  growth_sum_max=6.21, madau_feff_correction=True, adaf_eta_crit=0.03, adaf_mass_budget="wind")
    long_notes = RunIdentity(merger_delay_mode="instant_new_v2", notes_file=LONG_NOTES,
                             subset_tag="root144_flatN500000_K22_logM10.0to15.5_seed42_v3", **common)
    assert os.path.basename(long_notes.forward_run_file("/o", resolve=False)) == (
        "bh_evolution_L2800N10080_maxsnap_144_foldmass_instant_new_v2_a_very_long_free_form_notes_label_x"
        "a_very_long_free_form_notes_label_x_bestfit_qcclfz7_adaf003_K22_v1_sub_K22_g6.21_feffcorr_adaf0.03wind"
        "_h0cb9d611c0.hdf5")


# --- on disk: no existing product is shadowed, every one stays reachable (IGM only) ---
_PREFIX = {"evolution": ("bh_evolution_full_history_", "bh_evolution_stats_", "bh_evolution_catalog_",
                         "merger_catalog_", "bh_evolution_"),
           "training": ("training_data_emulation_",), "emulators": ("emulator_", "pca_")}


@pytest.mark.skipif(not os.path.isdir(os.path.join(_EV, "evolution")), reason="IGM output tree not present")
def test_g1_on_disk_no_product_is_shadowed_by_a_bounded_name():
    """For every product file on disk, the stem it carries is either its own canonical name (fits) or a legacy
    name; in the second case no other file of the directory carries that identity's hash (a bounded twin
    would win over the legacy file and hide it)."""
    n_files = 0
    for sub, prefixes in _PREFIX.items():
        d = os.path.join(_EV, sub)
        names = sorted(os.listdir(d))
        for name in names:
            pre = next((p for p in prefixes if name.startswith(p)), None)
            if pre is None or not name.endswith((".hdf5", ".xz")) or R.parse_name_hash(name):
                continue
            stem = name[len(pre):].rsplit(".", 1)[0]
            if sub == "emulators":
                stem = stem.split("_", 1)[1] if "_" in stem else stem      # drop the statistic
            n_files += 1
            h = R.name_hash(stem)
            twins = [x for x in names if R.parse_name_hash(x) == h]
            assert not twins, (name, twins)
    assert n_files > 100



def test_the_hash_fallback_never_takes_another_product_of_the_identity(tmp_path):
    """A `*` in `{prefix}*_h{hash}{tail}` must not swallow a longer prefix (re-review 2026-11-19, finding 1):
    a multinode chunk written under an earlier compaction has stats / catalog files but no bh_evolution_ run."""
    mn = next(r for r in IDS if r.forward_family == "multinode" and r.is_compacted("multinode")
              and "_chunk" in (r.subset_tag or ""))
    ev = tmp_path / "evolution"
    os.makedirs(ev)
    old = f"L2800N10080_older_ladder{R.HASH_TAG}{mn.name_hash}"
    for pre in ("bh_evolution_stats_", "bh_evolution_catalog_", "merger_catalog_"):
        open(ev / f"{pre}{old}.hdf5", "w").close()
    assert os.path.basename(mn.multinode_stats_file(tmp_path)) == f"bh_evolution_stats_{old}.hdf5"
    assert os.path.basename(mn.multinode_catalog_file(tmp_path)) == f"bh_evolution_catalog_{old}.hdf5"
    assert os.path.basename(mn.merger_catalog_file(tmp_path)) == f"merger_catalog_{old}.hdf5"
    assert os.path.basename(mn.forward_run_file(tmp_path)) == f"bh_evolution_{old}.hdf5"   # same stem, not 'stats_...'
