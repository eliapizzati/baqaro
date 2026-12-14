"""
Gate for the second halo-mass definition (``BAQARO_HALO_MASS_DEF``, 2026-11-06).

The saver reads ONE per-subhalo mass per snapshot into the ``(n_snapshots, n_halos)``
history; until 2026-11-06 that was HBT's ``LastMaxMass`` and three of its properties
were relied on downstream without being named: monotonic along a track, frozen after
death (``M > 0`` == ever resolved: the subsample closure, the chunked resolved mask, the
dead-target merger filter), and the catalogue identity carried by the filename tokens.
A second definition (the nested sum over the ``NestedParentTrackId`` hierarchy, the
user's ``hbt_catalog.nested_sum``) must restore the second property itself and must
flow through the SAME token chain as the merger-mode / generation tag.

Layers:
1. ``nested_sum_snapshot`` on a synthetic hierarchy (duplicate parents, four levels):
   equals a brute-force walk; the Depth and dead-parent asserts fire.
2. ``get_halo_mass_histories`` end to end on synthetic OrderedSubSnap files (merger
   trees stubbed): ``lastmax`` is bit-identical to a frozen copy of the pre-2026-11-06
   loop; raw keys forward-fill death and bridge gaps; ``*_peak`` keys are the running
   maximum; ``nested_peak`` is the running max of the per-snapshot nested sums; the
   empty high-z group is skipped; a non-TrackId-ordered file is refused.
3. Negative rates of a raw definition are kept in the array and become non-accreting
   under the drivers' clip (``np.clip(rate, 0, 1e3)`` then ``log10`` -> -inf).
4. Naming + model identity: token placement in ``halo_histories_name`` and
   ``RunIdentity`` agree over a matrix; ``lastmax`` emits nothing; unknown keys are
   refused; nested + fold is refused in both; ``from_tokens`` round-trips;
   ``bestfit_registry.model_mismatches`` flags a registered (LastMaxMass) fit run
   under another definition.
"""
import itertools
import os

import h5py
import numpy as np
import pytest

from baqaro.core_functions import halo_mass_histories_saver as saver
from baqaro.core_functions.halo_mass_histories_saver import (
    get_halo_mass_histories, nested_sum_snapshot, so_inclusive_snapshot, _read_halo_mass_row,
    get_specific_accretion_rates,
)
from baqaro.utils import sim_config as sc
from baqaro.utils.my_units import halo_mass_units_hbt
from baqaro.utils.run_identity import RunIdentity


# ============================================================================
# 1. nested_sum_snapshot
# ============================================================================
def _brute_nested(mb, par):
    """Per-object inclusive mass by walking every object's ancestor chain."""
    out = np.asarray(mb, dtype=np.float64).copy()
    for i in range(len(mb)):
        p = par[i]
        while p >= 0:
            out[p] += mb[i]
            p = par[p]
    return out


def _depth_from_parent(par):
    d = np.zeros(len(par), dtype=np.int32)
    for i in range(len(par)):
        p, k = par[i], 0
        while p >= 0:
            k += 1
            p = par[p]
        d[i] = k
    return d


def test_nested_sum_matches_brute_force_with_duplicate_parents():
    rng = np.random.default_rng(3)
    n = 400
    par = np.full(n, -1, dtype=np.int64)
    # a forest: object i (> 20) hangs below a random earlier object, so parents repeat
    for i in range(20, n):
        par[i] = rng.integers(0, i) if rng.random() < 0.8 else -1
    dep = _depth_from_parent(par)
    assert dep.max() >= 3
    mb = rng.uniform(1.0, 100.0, n)
    mb[rng.random(n) < 0.0] = 0.0
    got = nested_sum_snapshot(mb, par, dep)
    np.testing.assert_allclose(got, _brute_nested(mb, par), rtol=1e-12)
    # roots: own + everything below; leaves: own mass
    leaves = ~np.isin(np.arange(n), par)
    np.testing.assert_allclose(got[leaves], mb[leaves])


def test_nested_sum_small_example():
    mb = np.array([10.0, 3.0, 2.0, 1.0, 0.5, 7.0])
    par = np.array([-1, 0, 0, 1, 3, -1])
    dep = np.array([0, 1, 1, 2, 3, 0])
    np.testing.assert_allclose(nested_sum_snapshot(mb, par, dep), [16.5, 4.5, 2.0, 1.5, 0.5, 7.0])


def test_nested_sum_no_children_is_identity():
    mb = np.array([1.0, 2.0, 0.0])
    np.testing.assert_array_equal(nested_sum_snapshot(mb, np.full(3, -1), np.zeros(3, int)), mb)


def _brute_so(m200, r200, pos, par, mb, box):
    """Inclusive M200c by walking every object's ancestor chain with periodic distances."""
    out = np.asarray(m200, dtype=np.float64).copy()
    for i in range(len(m200)):
        p = par[i]
        while p >= 0:
            d = pos[i] - pos[p]
            d -= box * np.round(d / box)
            if np.sqrt((d * d).sum()) < r200[p]:
                out[p] += mb[i]
            p = par[p]
    return out


def test_so_inclusive_matches_brute_force_with_periodic_wrap():
    rng = np.random.default_rng(7)
    n, box = 300, 100.0
    par = np.full(n, -1, dtype=np.int64)
    for i in range(10, n):
        par[i] = rng.integers(0, i) if rng.random() < 0.8 else -1
    pos = rng.uniform(0, box, (n, 3))
    # put children near their parents (some across the periodic boundary) so that a good
    # fraction falls inside R200, and some dead ancestors (r200 = 0, m200 = 0)
    for i in range(n):
        if par[i] >= 0:
            pos[i] = (pos[par[i]] + rng.normal(0, 1.5, 3)) % box
    r200 = rng.uniform(0.5, 3.0, n)
    m200 = rng.uniform(1.0, 50.0, n)
    mb = m200 * rng.uniform(1.0, 1.3, n)
    dead = rng.random(n) < 0.1
    r200[dead] = 0.0; m200[dead] = 0.0; mb[dead] = 0.0
    got = so_inclusive_snapshot(m200, r200, pos.astype(np.float32), par, mb, box)
    ref = _brute_so(m200, r200, pos.astype(np.float32).astype(np.float64), par, mb, box)
    np.testing.assert_allclose(got, ref, rtol=1e-10)
    assert np.all(got[dead] == 0)                      # dead ancestors receive nothing
    assert np.any(got > m200 + 1e-9)                   # something was added
    # no children at all: identity
    np.testing.assert_array_equal(so_inclusive_snapshot(m200, r200, pos, np.full(n, -1), mb, box), m200)
    with pytest.raises(RuntimeError, match="beyond the table"):
        so_inclusive_snapshot(m200[:5], r200[:5], pos[:5], np.array([-1, 0, 9, 1, 2]), mb[:5], box)


def test_nested_sum_asserts():
    mb = np.array([10.0, 3.0, 2.0])
    par = np.array([-1, 0, 1])
    with pytest.raises(RuntimeError, match="Depth"):
        nested_sum_snapshot(mb, par, np.array([0, 1, 1]))       # 2 is at depth 2, not 1
    # a parent dead in the same snapshot is tolerated: the child's mass flows through it
    got = nested_sum_snapshot(np.array([10.0, 0.0, 2.0]), par, np.array([0, 1, 2]))
    np.testing.assert_allclose(got, [12.0, 2.0, 2.0])
    with pytest.raises(RuntimeError, match="beyond the table"):
        nested_sum_snapshot(mb, np.array([-1, 0, 7]), np.array([0, 1, 2]))


# ============================================================================
# 2. the saver loop on synthetic catalogues
# ============================================================================
# 5 tracks x 4 snapshots (snapshot 0 has no Subhalos group, like z ~ 30):
#   0  depth-0 root alive throughout, own Mbound grows 100 -> 120 -> 150
#   1  born snap 1 (isolated, 40), nested under 0 from snap 2 (stripped 40 -> 30), dead at snap 3 (0)
#   2  born snap 2 nested under 1 (depth 2, 5), alive at snap 3 nested under 0 (depth 1, 6)
#   3  born snap 1 (20), UNRESOLVED gap at snap 2 (0, still alive later), back at snap 3 (22)
#   4  born snap 3 (8), isolated
# LastMaxMass is the running max of Mbound EXCEPT for track 3's gap, where HBT keeps 20.
SNAP = {
    1: dict(Mbound=[100, 40, 0, 20, 0], parent=[-1, -1, -1, -1, -1], depth=[0, 0, 0, 0, 0],
            LastMaxMass=[100, 40, 0, 20, 0]),
    2: dict(Mbound=[120, 30, 5, 0, 0], parent=[-1, 0, 1, -1, -1], depth=[0, 1, 2, 0, 0],
            LastMaxMass=[120, 40, 5, 20, 0]),
    3: dict(Mbound=[150, 0, 6, 22, 8], parent=[-1, -1, 0, -1, -1], depth=[0, 0, 1, 0, 0],
            LastMaxMass=[150, 40, 6, 22, 8]),
}
N_TRACKS = 5
U = halo_mass_units_hbt


def _write_catalogue(tmp_path, n_rows_per_snap=None, shuffle_track_ids=False):
    tmpl = str(tmp_path / "OrderedSubSnap_{snap_nr:03d}.hdf5")
    with h5py.File(tmpl.format(snap_nr=0), "w") as f:
        f.create_group("Cosmology")        # no Subhalos group at all
    for s, d in SNAP.items():
        n = N_TRACKS if n_rows_per_snap is None else n_rows_per_snap[s]
        with h5py.File(tmpl.format(snap_nr=s), "w") as f:
            g = f.create_group("Subhalos")
            tid = np.arange(n, dtype=np.int64)
            if shuffle_track_ids:
                tid = tid[::-1]
            g["TrackId"] = tid
            g["Mbound"] = np.asarray(d["Mbound"][:n], dtype=np.float32)
            g["LastMaxMass"] = np.asarray(d["LastMaxMass"][:n], dtype=np.float32)
            g["BoundM200Crit"] = np.asarray(d["Mbound"][:n], dtype=np.float32) * np.float32(0.8)
            g["NestedParentTrackId"] = np.asarray(d["parent"][:n], dtype=np.int64)
            g["Depth"] = np.asarray(d["depth"][:n], dtype=np.int32)
            # SO fields: R200 = 1 for everyone alive; positions put track 1 inside 0's sphere,
            # track 2 inside 1's but OUTSIDE 0's at snap 2, and inside 0's at snap 3
            g["BoundR200CritComoving"] = np.where(np.asarray(d["Mbound"][:n]) > 0, 1.0, 0.0).astype(np.float32)
            pos = np.zeros((N_TRACKS, 3)); pos[1] = [0.5, 0, 0]; pos[2] = [1.3, 0, 0] if s == 2 else [0.5, 0.5, 0]
            pos[3] = [50, 50, 50]; pos[4] = [60, 60, 60]
            g["ComovingMostBoundPosition"] = pos[:n]
    return tmpl


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    tmpl = _write_catalogue(tmp_path)
    monkeypatch.setattr(saver, "get_merger_trees",
                        lambda *a, **k: {"track_ids": np.arange(N_TRACKS, dtype=np.int64)})
    return tmpl


def _old_lastmax_loop(path, snapshots, min_snap, max_snap, n):
    """VERBATIM copy of the pre-2026-11-06 read loop (the gate for the default)."""
    halo_masses_all = np.zeros((len(snapshots), n), dtype=np.float32)
    for snap_idx, snap in enumerate(snapshots[min_snap:max_snap + 1]):
        with h5py.File(path.format(snap_nr=snap), rdcc_nbytes=128 * 1024 * 1024, rdcc_nslots=10007) as file:
            if "Subhalos/LastMaxMass" not in file:
                continue
            last_max_masses = file['Subhalos/LastMaxMass'][:] * halo_mass_units_hbt
            halo_masses_all[snap_idx + min_snap, :len(last_max_masses)] = last_max_masses
    return halo_masses_all


def _histories(tmpl, key):
    m, _ = get_halo_mass_histories(tmpl, np.arange(4), 0, 3, merger_delay_mode="instant_new",
                                   halo_mass_def=key)
    return m


def test_lastmax_path_bit_identical_to_old_loop(catalogue):
    new = _histories(catalogue, "lastmax")
    old = _old_lastmax_loop(catalogue, np.arange(4), 0, 3, N_TRACKS)
    assert new.dtype == np.float32 and new.shape == (4, N_TRACKS)
    np.testing.assert_array_equal(new, old)
    assert np.all(new[0] == 0)                       # empty high-z group skipped
    np.testing.assert_allclose(new[3] / U, [150, 40, 6, 22, 8])


def test_default_key_is_lastmax(catalogue):
    m, _ = get_halo_mass_histories(catalogue, np.arange(4), 0, 3, merger_delay_mode="instant_new")
    np.testing.assert_array_equal(m, _histories(catalogue, "lastmax"))


def test_mbound_raw_forward_fills_death_and_bridges_gaps(catalogue):
    m = _histories(catalogue, "mbound") / U
    np.testing.assert_allclose(m[1], [100, 40, 0, 20, 0])
    np.testing.assert_allclose(m[2], [120, 30, 5, 20, 0])    # track 3's gap bridged with 20
    np.testing.assert_allclose(m[3], [150, 30, 6, 22, 8])    # track 1 dead: keeps 30 (stripped), not 40
    # the invariant: ever resolved => positive from then on
    for t in range(N_TRACKS):
        first = np.flatnonzero(m[:, t] > 0)
        if first.size:
            assert np.all(m[first[0]:, t] > 0)


def test_mbound_peak_is_running_max(catalogue):
    m = _histories(catalogue, "mbound_peak") / U
    raw = _histories(catalogue, "mbound") / U
    np.testing.assert_allclose(m, np.maximum.accumulate(raw, axis=0))
    np.testing.assert_allclose(m[3], [150, 40, 6, 22, 8])
    # equals LastMaxMass everywhere HBT's bookkeeping is a plain running max (all but the gap)
    lm = _histories(catalogue, "lastmax") / U
    np.testing.assert_allclose(m[:, [0, 1, 2, 4]], lm[:, [0, 1, 2, 4]])
    np.testing.assert_allclose(m[:, 3], lm[:, 3])          # the gap is bridged by the max too


def test_m200c_keys(catalogue):
    raw = _histories(catalogue, "m200c") / U
    np.testing.assert_allclose(raw[3], np.array([150, 30, 6, 22, 8]) * np.float32(0.8), rtol=1e-6)
    pk = _histories(catalogue, "m200c_peak") / U
    np.testing.assert_allclose(pk, np.maximum.accumulate(raw, axis=0))


def test_nested_keys(catalogue):
    # per-snapshot nested sums by hand
    s1 = np.array([100, 40, 0, 20, 0], float)
    s2 = np.array([120 + 30 + 5, 30 + 5, 5, 0, 0], float)
    s3 = np.array([150 + 6, 0, 6, 22, 8], float)
    raw = _histories(catalogue, "nested") / U
    np.testing.assert_allclose(raw[1], s1)
    np.testing.assert_allclose(raw[2], [155, 35, 5, 20, 0])   # gap bridged
    np.testing.assert_allclose(raw[3], [156, 35, 6, 22, 8])   # dead track 1 keeps 35
    pk = _histories(catalogue, "nested_peak") / U
    np.testing.assert_allclose(pk, np.maximum.accumulate(np.vstack([np.zeros(5), s1, s2, s3]), axis=0)
                               + 0 * pk)
    # root 0: inclusive mass >= own LastMaxMass at every snapshot; isolated 4: identical
    lm = _histories(catalogue, "lastmax") / U
    assert np.all(pk[:, 0] >= lm[:, 0]) and pk[2, 0] > lm[2, 0]
    np.testing.assert_allclose(pk[:, 4], lm[:, 4])


def test_m200c_incl_keys(catalogue, monkeypatch):
    import baqaro.utils.sim_config as _sc
    monkeypatch.setattr(_sc, "boxsize", 100.0)
    raw = _histories(catalogue, "m200c_incl") / U
    # snap 1: nobody nested -> own BoundM200Crit = 0.8 Mbound
    np.testing.assert_allclose(raw[1], np.array([100, 40, 0, 20, 0]) * 0.8, rtol=1e-6)
    # snap 2: 1 inside 0's sphere (+30); 2 inside 1's sphere (+5) but outside 0's; 3 bridged (keeps 16)
    np.testing.assert_allclose(raw[2], [120 * 0.8 + 30, 30 * 0.8 + 5, 5 * 0.8, 20 * 0.8, 0], rtol=1e-6)
    # snap 3: 1 dead (keeps 29); 2 nested under 0 and inside its sphere (+6)
    np.testing.assert_allclose(raw[3], [150 * 0.8 + 6, 30 * 0.8 + 5, 6 * 0.8, 22 * 0.8, 8 * 0.8], rtol=1e-6)
    pk = _histories(catalogue, "m200c_incl_peak") / U
    np.testing.assert_allclose(pk, np.maximum.accumulate(raw, axis=0))
    # the bound-inclusive key: same satellites-within-R200c rule on top of the bound mass
    rb = _histories(catalogue, "mbound_incl") / U
    np.testing.assert_allclose(rb[2], [120 + 30, 30 + 5, 5, 20, 0], rtol=1e-6)
    np.testing.assert_allclose(rb[3], [150 + 6, 35, 6, 22, 8], rtol=1e-6)
    assert sc.is_inclusive_def("mbound_incl_peak")
    with pytest.raises(ValueError, match="fold"):
        RunIdentity(simulation_name="s", max_snap=1, merger_delay_mode="instant_new_v2", halo_mass_def="mbound_incl_peak")


def test_growing_table_rows_are_sliced(tmp_path, monkeypatch):
    """Earlier snapshots have fewer rows than the final table (new tracks spawn later)."""
    tmpl = _write_catalogue(tmp_path, n_rows_per_snap={1: 2, 2: 3, 3: 5})
    monkeypatch.setattr(saver, "get_merger_trees",
                        lambda *a, **k: {"track_ids": np.arange(N_TRACKS, dtype=np.int64)})
    for key in ("lastmax", "mbound", "nested_peak"):
        m = get_halo_mass_histories(tmpl, np.arange(4), 0, 3, halo_mass_def=key)[0] / U
        assert m.shape == (4, N_TRACKS)
        assert np.all(m[1, 2:] == 0) and np.all(m[2, 3:] == 0)


def test_non_trackid_ordered_file_is_refused(tmp_path, monkeypatch):
    tmpl = _write_catalogue(tmp_path, shuffle_track_ids=True)
    monkeypatch.setattr(saver, "get_merger_trees",
                        lambda *a, **k: {"track_ids": np.arange(N_TRACKS, dtype=np.int64)})
    with pytest.raises(RuntimeError, match="TrackId-ordered"):
        get_halo_mass_histories(tmpl, np.arange(4), 0, 3, halo_mass_def="nested_peak")
    # the non-nested keys never look at TrackId (the saver never did)
    get_halo_mass_histories(tmpl, np.arange(4), 0, 3, halo_mass_def="mbound")


def test_read_row_returns_none_without_subhalos(tmp_path):
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        f.create_group("Cosmology")
    with h5py.File(tmp_path / "x.hdf5") as f:
        assert _read_halo_mass_row(f, sc.HALO_MASS_DEFS["lastmax"]) is None
        assert _read_halo_mass_row(f, sc.HALO_MASS_DEFS["nested_peak"]) is None


def test_unknown_key_refused(catalogue):
    with pytest.raises(ValueError, match="unknown halo-mass definition"):
        _histories(catalogue, "m_peak_of_doom")


# ============================================================================
# 3. negative rates of a raw definition
# ============================================================================
def test_negative_rates_kept_and_nonaccreting_under_driver_clip(tmp_path):
    masses = np.array([[10.0, 10.0], [12.0, 8.0], [15.0, 8.0]], dtype=np.float32)   # halo 1 stripped
    src = np.array([-1, 0, 1]);  dts = np.array([0.0, 1.0, 1.0])
    r = get_specific_accretion_rates(masses, src, dts, str(tmp_path / "r.npy"), clipping=False)
    assert r[1, 1] < 0 and r[1, 0] > 0 and r[2, 1] == 0
    # what every driver does with a row of rates (main_evolution.py, NONACCRETING_ZERO_RATE)
    row = np.array(r[1], dtype=np.float64)
    np.clip(row, 0.0, 1e3, out=row)
    with np.errstate(divide="ignore"):
        np.log10(row, out=row)
    assert row[1] == -np.inf and np.isfinite(row[0])     # eta = 10**-inf = 0: frozen BH, L = 0


# ============================================================================
# 4. naming + model identity
# ============================================================================
KEYS = sorted(sc.HALO_MASS_DEFS)
MODES = ["instant_old", "instant_new", "instant_new_v2"]


def test_registry_shape():
    assert sc.HALO_MASS_DEFS["lastmax"] == sc.HaloMassDef("LastMaxMass", False, False)
    assert sc.HALO_MASS_DEFS["nested_peak"] == sc.HaloMassDef("Mbound", True, True)
    assert sc.HALO_MASS_DEFS["m200c_incl_peak"] == sc.HaloMassDef("BoundM200Crit", False, True, so_incl=True)
    assert sc.is_inclusive_def("m200c_incl") and sc.is_inclusive_def("nested") and not sc.is_inclusive_def("m200c_peak")
    assert sc.HALO_MASS_DEF_DEFAULT == "lastmax" and sc.halo_mass_def_token("lastmax") == ""
    assert sc.halo_mass_def_token("nested_peak") == "_mdef_nested_peak"
    assert sc.is_nested_def("nested") and not sc.is_nested_def("mbound_peak")
    assert sc.is_peak_def("m200c_peak") and not sc.is_peak_def("m200c")
    assert sc.canonical_halo_mass_def("") == "lastmax" and sc.canonical_halo_mass_def(None) == "lastmax"
    with pytest.raises(ValueError):
        sc.canonical_halo_mass_def("lastmax_peak")


def test_token_placement_agrees_between_halo_name_and_run_identity():
    for key, mode, fold, snap in itertools.product(KEYS, MODES, (True, False), (40, 71, 144)):
        if fold and sc.HALO_MASS_DEFS[key].inclusive:
            with pytest.raises(ValueError, match="fold"):
                sc.check_fold_for_halo_mass_def(fold, key)
            with pytest.raises(ValueError, match="fold"):
                RunIdentity(simulation_name="L2800N10080", max_snap=snap, merger_delay_mode=mode,
                            fold_subhalo_mass=fold, halo_mass_def=key)
            continue
        name = sc.halo_histories_name(snap, 40, "global", 0.25, simulation_name_="L2800N10080",
                                      fold_subhalo_mass_=fold, merger_delay_mode_=mode, halo_mass_def_=key)
        ri = RunIdentity(simulation_name="L2800N10080", max_snap=snap, merger_delay_mode=mode,
                         fold_subhalo_mass=fold, halo_mass_def=key)
        base = f"L2800N10080_maxsnap{snap}_nboundthresh40_halofilter_global_tdynfraction_0.25"
        assert name == base + ri.halo_tokens
        expected = ("_foldmass" if fold else "") + ("" if mode == "instant_old" else f"_{mode}") \
            + ("" if key == "lastmax" else f"_mdef_{key}")
        assert ri.halo_tokens == expected
        assert ri.name_file.startswith("L2800N10080_erdf_log_normal_evol_halo_mass_maxsnap_" + str(snap) + expected)
        # the default field emits nothing: identical to an identity that does not know the field
        if key == "lastmax":
            assert ri == RunIdentity(simulation_name="L2800N10080", max_snap=snap, merger_delay_mode=mode,
                                     fold_subhalo_mass=fold)


def test_run_identity_rejects_non_bare_keys():
    with pytest.raises(ValueError):
        RunIdentity(simulation_name="s", max_snap=1, merger_delay_mode="instant_new_v2", halo_mass_def="_mdef_nested")
    with pytest.raises(ValueError):
        RunIdentity(simulation_name="s", max_snap=1, merger_delay_mode="instant_new_v2", halo_mass_def="")


def test_from_tokens_round_trip():
    d = {"sim": "L2800N10080", "max_snap": "71", "foldmass": "0", "merger_delay_mode": "instant_new_v2",
         "halo_mass_def": "nested_peak", "bestfit_name": "qcclfz7_adaf003_K22_v1"}
    ri = RunIdentity.from_tokens(d)
    assert ri.halo_mass_def == "nested_peak"
    assert ri.name_file == ("L2800N10080_erdf_log_normal_evol_halo_mass_maxsnap_71_instant_new_v2_mdef_nested_peak"
                            "_bestfit_qcclfz7_adaf003_K22_v1")
    d.pop("halo_mass_def")
    d["foldmass"] = "1"
    assert RunIdentity.from_tokens(d).halo_mass_def == "lastmax"


def test_from_env_reads_sim_config(monkeypatch):
    monkeypatch.setenv("BAQARO_HALO_MASS_DEF", "mbound_peak")
    monkeypatch.setattr(sc, "halo_mass_def", "mbound_peak")
    ri = RunIdentity.from_env(subset_tag="", notes_file="")
    assert ri.halo_mass_def == "mbound_peak" and "_mdef_mbound_peak" in ri.name_file


def test_bestfit_model_field_mismatch():
    from baqaro.core_functions.bestfit_registry import (
        BESTFIT_REGISTRY, MODEL_FIELDS, MODEL_ENV, model_mismatches, check_model_matches_env)
    assert "halo_mass_def" in MODEL_FIELDS and MODEL_ENV["halo_mass_def"] == "BAQARO_HALO_MASS_DEF"
    e = BESTFIT_REGISTRY["qcclfz7_adaf003_K22_v1"]
    ok = dict(adaf_eta_crit=0.03, adaf_mass_budget="wind", merger_delay_mode="instant_new_v2")
    assert model_mismatches(e, **ok) == []
    assert model_mismatches(e, **ok, halo_mass_def="lastmax") == []
    m = model_mismatches(e, **ok, halo_mass_def="nested_peak")
    assert m == [("halo_mass_def", "lastmax", "nested_peak")]
    # an entry with no model dict at all was still fitted on LastMaxMass
    assert model_mismatches({}, **ok, halo_mass_def="nested_peak") == [("halo_mass_def", "lastmax", "nested_peak")]
    with pytest.raises(RuntimeError, match="halo_mass_def"):
        check_model_matches_env("qcclfz7_adaf003_K22_v1", e, **ok, halo_mass_def="nested_peak")
    os.environ["BAQARO_ALLOW_MODEL_MISMATCH"] = "1"
    try:
        assert check_model_matches_env("qcclfz7_adaf003_K22_v1", e, **ok, halo_mass_def="nested_peak") == m
    finally:
        del os.environ["BAQARO_ALLOW_MODEL_MISMATCH"]


def test_fiducial_paths_default_unchanged():
    from baqaro.utils import fiducial, fiducial_paths
    assert fiducial.HALO_MASS_DEF == "lastmax"
    assert "_mdef_" not in fiducial_paths.model_identity().name_file
    assert sc.halo_mass_def_token(fiducial.HALO_MASS_DEF) == ""
