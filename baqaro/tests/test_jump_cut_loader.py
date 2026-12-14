"""The reader-side jump cut (BAQARO_JUMP_CUT): flagged tracks read M_BH = L_bol = 0
from their jump snapshot ONWARD, nothing else changes, and the cut is off by default.
Synthetic run file + list file; sampler-free, always runs."""
import importlib
import os

import h5py
import numpy as np
import pytest


def _reload(monkeypatch, cut, list_path):
    if cut is None:
        monkeypatch.delenv("BAQARO_JUMP_CUT", raising=False)
        monkeypatch.delenv("BAQARO_JUMP_CUT_FILE", raising=False)
    else:
        monkeypatch.setenv("BAQARO_JUMP_CUT", str(cut))
        monkeypatch.setenv("BAQARO_JUMP_CUT_FILE", list_path)
    import baqaro.plotting_common.load_data_to_plot as ldp
    return importlib.reload(ldp)


@pytest.fixture
def synthetic(tmp_path):
    # 3 stored snapshots (numbers 10, 20, 30), 6 halos; subsample ids = even track ids
    snaps = np.array([10, 20, 30]); ids = np.array([0, 2, 4, 6, 8, 10])
    M = np.arange(1, 19, dtype=np.float32).reshape(3, 6) * 1e6
    L = M * 10
    run = tmp_path / "run.hdf5"
    with h5py.File(run, "w") as f:
        f["black_hole_masses_all"] = M; f["Lbols_all"] = L
        f["snapshots"] = snaps; f["redshifts"] = np.array([2.0, 1.0, 0.0])
        g = f.create_group("subset"); g["subset_indices"] = ids; g["weights"] = np.ones(6)
    # track 4 jumps at snapshot 20, track 10 at snapshot 30, track 99 is not in the run
    lst = tmp_path / "jump_cut_X10_test.npz"
    np.savez(lst, track_id=np.array([10, 4, 99]), snap_of_max=np.array([30, 20, 5]),
             z_of_max=np.array([0.0, 1.0, 9.0], dtype=np.float32), threshold=np.float64(10.0))
    return run, lst, M, L


def test_cut_applies_from_the_jump_snapshot_onward(monkeypatch, synthetic):
    run, lst, M, L = synthetic
    ldp = _reload(monkeypatch, 10, str(lst))
    try:
        assert ldp.jump_cut_token() == "_jumpcut10"
        with h5py.File(run, "r") as f:
            loader = ldp.DataLoader(f)
            assert sorted(loader._cut_pos.tolist()) == [2, 5]          # tracks 4 and 10; 99 absent
            m0, m1, m2 = (np.asarray(loader.get_BH_mass(i)) for i in range(3))
            l1 = np.asarray(loader.get_Lbol(1))
        np.testing.assert_array_equal(m0, M[0])                        # snapshot 10: nothing cut yet
        exp1 = M[1].copy(); exp1[2] = 0
        np.testing.assert_array_equal(m1, exp1)                        # snapshot 20: track 4 gone
        exp2 = M[2].copy(); exp2[2] = 0; exp2[5] = 0
        np.testing.assert_array_equal(m2, exp2)                        # snapshot 30: tracks 4 and 10 gone
        assert l1[2] == 0 and l1[3] == L[1, 3]
    finally:
        _reload(monkeypatch, None, None)


def test_mask_helpers_by_snapshot_and_redshift(monkeypatch, synthetic):
    run, lst, M, L = synthetic
    ldp = _reload(monkeypatch, 10, str(lst))
    try:
        ids = np.array([4, 4, 10, 6, 99, 99])
        np.testing.assert_array_equal(
            ldp.jump_cut_mask(ids, snapshot_numbers=np.array([19, 20, 29, 144, 4, 5])),
            [False, True, False, False, False, True])
        # by redshift: cut at or after the jump = z <= z_of_max
        np.testing.assert_array_equal(
            ldp.jump_cut_mask(ids, redshifts=np.array([1.5, 1.0, 0.5, 0.0, 10.0, 9.0])),
            [False, True, False, False, False, True])
        a = np.ones(3); b = np.ones(3)
        ldp.apply_jump_cut([a, b], np.array([0, 4, 10]), 25)
        np.testing.assert_array_equal(a, [1, 0, 1]); np.testing.assert_array_equal(b, [1, 0, 1])
    finally:
        _reload(monkeypatch, None, None)


def test_off_by_default_is_bit_identical(monkeypatch, synthetic):
    run, lst, M, L = synthetic
    ldp = _reload(monkeypatch, None, None)
    assert ldp.jump_cut_threshold is None and ldp.jump_cut_token() == ""
    with h5py.File(run, "r") as f:
        loader = ldp.DataLoader(f)
        assert loader._cut_pos.size == 0
        for i in range(3):
            np.testing.assert_array_equal(loader.get_BH_mass(i), M[i])
    assert not ldp.jump_cut_mask(np.array([4, 10]), snapshot_numbers=144).any()


def test_missing_list_raises(monkeypatch, synthetic, tmp_path):
    run, lst, M, L = synthetic
    ldp = _reload(monkeypatch, 10, str(tmp_path / "absent.npz"))
    try:
        with h5py.File(run, "r") as f, pytest.raises(FileNotFoundError):
            ldp.DataLoader(f)
    finally:
        _reload(monkeypatch, None, None)


def test_wrong_threshold_file_rejected(monkeypatch, synthetic):
    run, lst, M, L = synthetic
    ldp = _reload(monkeypatch, 5, str(lst))      # the list was built for X = 10
    try:
        with h5py.File(run, "r") as f, pytest.raises(ValueError):
            ldp.DataLoader(f)
    finally:
        _reload(monkeypatch, None, None)


def test_halo_rate_patch_provenance_fields(tmp_path):
    """The forward-run drivers record an in-place rate patch (scripts/patch_jump_rates.py) in provenance."""
    import json
    from baqaro.utils.provenance import halo_rate_patch_fields
    assert halo_rate_patch_fields(tmp_path, "halos_v2") == {}          # unpatched generation: nothing
    (tmp_path / "halo_histories").mkdir()
    marker = tmp_path / "halo_histories" / "jump_rate_patch_X10_halos_v2.json"
    marker.write_text(json.dumps({"threshold": 10.0, "rule": "acquired mass", "applied_utc": "2026-10-27T22:00:00Z"}))
    f = halo_rate_patch_fields(tmp_path, "halos_v2")
    assert f["halo_rate_patch"] == marker.name and f["halo_rate_patch_threshold"] == 10.0
    assert f["halo_rate_patch_rule"] == "acquired mass" and f["halo_rate_patch_applied_utc"].startswith("2026-10-27")
    assert halo_rate_patch_fields(tmp_path, "other_halos") == {}        # keyed on the halo product name
    # a product whose rate arrays are symlinks to the patched product's arrays inherits its marker
    hh = tmp_path / "halo_histories"
    (hh / "specific_cold_accretion_rates_halos_v2.npy").write_bytes(b"")
    (hh / "specific_cold_accretion_rates_halos_v2_variant.npy").symlink_to("specific_cold_accretion_rates_halos_v2.npy")
    g = halo_rate_patch_fields(tmp_path, "halos_v2_variant")
    assert g["halo_rate_patch"] == marker.name and g["halo_rate_patch_arrays"] == "halos_v2"
    assert "halo_rate_patch_arrays" not in halo_rate_patch_fields(tmp_path, "halos_v2")   # own marker: no redirect
    (hh / "specific_cold_accretion_rates_unpatched.npy").write_bytes(b"")
    (hh / "specific_cold_accretion_rates_unpatched_variant.npy").symlink_to("specific_cold_accretion_rates_unpatched.npy")
    assert halo_rate_patch_fields(tmp_path, "unpatched_variant") == {}   # target without a marker: nothing
