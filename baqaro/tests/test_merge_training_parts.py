"""Parallel dependent batches: BAQARO_TRAINING_PATH_SUFFIX + BAQARO_SOBOL_START_INDEX
+ merge_training_parts.

A batch that would normally chain `afterok` behind another (both append to one
HDF5) can instead run at the same time into its own file, told its Sobol
indices explicitly, and be folded back in afterwards. The merged file must be
INDISTINGUISHABLE from the chained outcome -- same run_ids (name_file stays in
the hashed config; the suffix is filename-only), same indices, same seeded
outputs -- and the merge must refuse anything inconsistent and never leave the
main file torn. Ends with the real serial + parallel runners doing the whole
workflow across two chunks, through merge AND pool.
"""
import hashlib
import os

import h5py
import numpy as np
import pytest

from baqaro.emulation import run_training_set as rts
from baqaro.emulation.merge_training_parts import (
    MergeError, derive_pairs_from_env, merge_part_into_main,
)
from baqaro.emulation.pool_chunks import pool
from baqaro.emulation.writing_helpers import (
    SOBOL_INDEX_UNKNOWN, STATUS_DONE, append_run_started, init_training_file,
    mark_failed, training_output_paths, write_run_outputs_and_mark_done,
)
from baqaro.emulation.create_parameter_training import (
    create_emulation_parameters_sobol,
)

PARAM_DICT = {"a": [0.0, 1.0], "b": [-2.0, 2.0], "c": [10.0, 20.0]}
D = len(PARAM_DICT)
N_Z, N_LBINS = 3, 4
OUT = {"log_qlfs": (N_Z, N_LBINS)}
SEED = 235423   # the production local-box seed (main_training.rng_training_local)


def _rng():
    return np.random.default_rng(SEED)


def _init(path, out=OUT, param_dict=PARAM_DICT):
    init_training_file(path_file=str(path), param_dict=param_dict, n_z=N_Z, n_lbins=N_LBINS,
                       n_Lthr=1, n_mbins=2, output_datasets=out)


def _row(path, rid, design, sidx, params=None, value=None, status=STATUS_DONE, out_shape=(N_Z, N_LBINS)):
    params = np.full(D, float(sidx), dtype=np.float64) if params is None else params
    r = append_run_started(str(path), rid, params, design, sobol_index=sidx)
    if status == STATUS_DONE:
        v = float(sidx) if value is None else value
        write_run_outputs_and_mark_done(str(path), r, {"log_qlfs": np.full(out_shape, v)})
    elif status == -1:
        mark_failed(str(path), r, RuntimeError("x"))
    return r


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _s(x):
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)


def _snapshot(path):
    """Every runs/ dataset as a dict keyed by run_id (order-insensitive compare)."""
    with h5py.File(path) as f:
        keys = sorted(f["runs"].keys())
        rid = [_s(x) for x in f["runs/run_id"][:]]
        cols = {k: f[f"runs/{k}"][:] for k in keys}
    out = {}
    for i, r in enumerate(rid):
        out[r] = {k: (_s(cols[k][i]) if cols[k].dtype.kind in "OSU" else cols[k][i]) for k in keys
                  if k not in ("t_start", "t_end", "runtime_s")}   # timestamps legitimately differ
    return out


# =============================================================================
# 1. The two knobs
# =============================================================================

def test_output_paths_suffix_is_filename_only():
    pf, pl = training_output_paths("/o", "NAME", "")
    assert pf == "/o/training/training_data_emulation_NAME.hdf5"
    assert pl == "/o/logs/training_data_emulation_NAME.log"
    pf2, pl2 = training_output_paths("/o", "NAME", "_part2")
    assert pf2 == "/o/training/training_data_emulation_NAME_part2.hdf5"
    assert pl2 == "/o/logs/training_data_emulation_NAME_part2.log"
    with pytest.raises(ValueError):
        training_output_paths("/o", "NAME", "part2")      # must start with '_'


def test_start_index_plans_explicit_band(tmp_path, monkeypatch):
    p = tmp_path / "t.h5"
    monkeypatch.setenv("BAQARO_SOBOL_START_INDEX", "8")
    idx, n_skip, cand = rts._resume_plan(str(p), "local_box", 6, append=True, overwrite=False)
    assert idx.tolist() == [8, 9, 10, 11, 12, 13] and n_skip == 0 and np.array_equal(cand, idx)
    # with an existing file: still explicit, and warns on overlap without changing the plan
    _init(p)
    for i in range(10):
        _row(p, f"r{i}", "local_box", i)
    idx, _, _ = rts._resume_plan(str(p), "local_box", 6, append=True, overwrite=False)
    assert idx.tolist() == [8, 9, 10, 11, 12, 13]
    monkeypatch.setenv("BAQARO_SOBOL_START_INDEX", "-1")
    with pytest.raises(ValueError):
        rts._resume_plan(str(p), "local_box", 6, append=True, overwrite=False)


def test_start_index_is_ignored_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("BAQARO_SOBOL_START_INDEX", raising=False)
    p = tmp_path / "t.h5"; _init(p)
    for i in range(4):
        _row(p, f"r{i}", "local_box", i)
    idx, _, _ = rts._resume_plan(str(p), "local_box", 3, append=True, overwrite=False)
    assert idx.tolist() == [4, 5, 6]                       # planned from the file, as before


def test_start_index_does_not_apply_to_other_designs(tmp_path, monkeypatch):
    monkeypatch.setenv("BAQARO_SOBOL_START_INDEX", "8")
    idx, n_skip, cand = rts._resume_plan(str(tmp_path / "t.h5"), "lhs", 3, append=True, overwrite=False)
    assert idx is None and n_skip == 0 and cand.tolist() == [0, 1, 2]


# =============================================================================
# 2. The merge: correctness
# =============================================================================

def _main_and_part(tmp_path, part_idx=range(4, 8), part_design="local_box"):
    main, part = tmp_path / "m.h5", tmp_path / "m_part2.h5"
    _init(main); _init(part)
    for i in range(4):
        _row(main, f"g{i}", "global_sobol", i, value=100 + i)
        _row(main, f"l{i}", "local_box", i)
    for i in part_idx:
        _row(part, f"l{i}", part_design, i)
    return main, part


def test_merge_appends_and_keeps_every_column_aligned(tmp_path):
    main, part = _main_and_part(tmp_path)
    before_part = _snapshot(part)
    st = merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
    assert (st["n_main"], st["n_part"], st["n_total"]) == (8, 4, 12)
    assert st["indices"]["local_box"] == {"n": 8, "min": 0, "max": 7, "contiguous": True, "n_from_part": 4}
    assert st["indices"]["global_sobol"]["n"] == 4 and st["indices"]["global_sobol"]["n_from_part"] == 0
    with h5py.File(main) as f:
        assert f["runs/run_id"].shape[0] == 12
        d = f["runs/design"][:].astype(str); si = f["runs/sobol_index"][:]
        assert np.sort(si[d == "local_box"]).tolist() == list(range(8))
        assert np.sort(si[d == "global_sobol"]).tolist() == list(range(4))
        assert (f["runs/status"][:] == STATUS_DONE).all()
    after = _snapshot(main)
    for rid, row in before_part.items():                   # every part row landed intact, column by column
        for k, v in row.items():
            assert np.array_equal(after[rid][k], v), (rid, k)
    for i in range(4):                                     # outputs encode the index: row alignment is right
        assert np.all(after[f"l{i + 4}"]["log_qlfs"] == float(i + 4))
        assert np.all(after[f"g{i}"]["log_qlfs"] == 100 + i)


def test_merged_equals_chained_outcome(tmp_path):
    """THE property: main+part merged == the same rows written sequentially."""
    chained = tmp_path / "chained.h5"; _init(chained)
    for i in range(8):
        _row(chained, f"l{i}", "local_box", i)
    main, part = _main_and_part(tmp_path)
    merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
    a, b = _snapshot(chained), _snapshot(main)
    local_ids = [f"l{i}" for i in range(8)]
    assert set(local_ids) <= set(b)
    for rid in local_ids:
        for k in a[rid]:
            assert np.array_equal(a[rid][k], b[rid][k]), (rid, k)


def test_merge_purges_incomplete_rows_first(tmp_path):
    main, part = _main_and_part(tmp_path)
    _row(main, "stuck", "local_box", 99, status=0)
    _row(part, "failed", "local_box", 98, status=-1)
    st = merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
    assert st["purged"] == (1, 1) and st["n_total"] == 12
    with h5py.File(main) as f:
        ids = set(f["runs/run_id"][:].astype(str))
    assert "stuck" not in ids and "failed" not in ids


def test_merge_dry_run_does_not_modify(tmp_path):
    main, part = _main_and_part(tmp_path)
    h = _md5(main)
    st = merge_part_into_main(str(main), str(part), design="local_box", dry_run=True, verbose=False)
    assert st["dry_run"] and st["n_total"] == 12
    assert _md5(main) == h


# =============================================================================
# 3. The merge: refusals, every one leaving main byte-identical
# =============================================================================

def _refuses(main, part, match, **kw):
    h = _md5(main)
    with pytest.raises(MergeError, match=match):
        merge_part_into_main(str(main), str(part), verbose=False, **kw)
    assert _md5(main) == h, "main modified on a refused merge"
    assert not os.path.exists(str(main) + ".merging.tmp.hdf5")


def test_refuses_overlapping_run_ids(tmp_path):
    main, part = _main_and_part(tmp_path, part_idx=range(3, 7))      # l3 is in both
    _refuses(main, part, "present in BOTH", design="local_box")


def test_refuses_overlapping_params_under_different_run_id(tmp_path):
    main, part = _main_and_part(tmp_path)
    _row(part, "dup", "local_box", 50, params=np.full(D, 2.0))      # same params as main's l2
    _refuses(main, part, "parameter vector", design="local_box")


def test_refuses_double_merge(tmp_path):
    main, part = _main_and_part(tmp_path)
    merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
    _refuses(main, part, "present in BOTH", design="local_box")


def test_refuses_schema_mismatch(tmp_path):
    main, _ = _main_and_part(tmp_path)
    part = tmp_path / "p.h5"; _init(part, out={"log_qlfs": (N_Z, N_LBINS + 1)})
    _row(part, "x", "local_box", 4, out_shape=(N_Z, N_LBINS + 1))
    _refuses(main, part, "per-row shape", design="local_box")
    part2 = tmp_path / "p2.h5"; _init(part2, param_dict={"a": [0, 1], "b": [-2, 2], "z": [10, 20]})
    _row(part2, "y", "local_box", 4)
    _refuses(main, part2, "param_names", design="local_box")


def test_refuses_noncontiguous_when_expected_allows_otherwise(tmp_path):
    main, part = _main_and_part(tmp_path, part_idx=range(5, 8))       # hole at 4
    _refuses(main, part, "not contiguous", design="local_box")
    st = merge_part_into_main(str(main), str(part), design="local_box",
                              expect_contiguous=False, verbose=False)
    assert st["indices"]["local_box"]["contiguous"] is False and st["n_total"] == 11


def test_contiguity_is_enforced_only_for_designs_the_part_touches(tmp_path):
    """A hole in a design the part does NOT contribute to is reported, never
    enforced (the part cannot be blamed for it); a hole in the part's own
    design is enforced whether `design` names it or is None."""
    main, part = _main_and_part(tmp_path)
    with h5py.File(main, "r+") as f:                                 # punch a hole in GLOBAL
        f["runs/sobol_index"][0] = 40
    for design in ("local_box", None):
        m, pt = _main_and_part(tmp_path / f"d_{design}")
        with h5py.File(m, "r+") as f:
            f["runs/sobol_index"][0] = 40
        st = merge_part_into_main(str(m), str(pt), design=design, verbose=False)
        assert st["indices"]["global_sobol"]["contiguous"] is False  # reported
        assert st["indices"]["local_box"]["contiguous"] is True      # the part's own design is fine
    m, pt = _main_and_part(tmp_path / "own_hole", part_idx=range(5, 8))   # hole at 4 in LOCAL
    _refuses(m, pt, "not contiguous", design=None)


def test_refuses_unknown_index(tmp_path):
    main, part = _main_and_part(tmp_path)
    _row(part, "u", "local_box", SOBOL_INDEX_UNKNOWN)
    _refuses(main, part, "unknown Sobol index", design="local_box")


def test_refuses_pre_column_main(tmp_path):
    main, part = _main_and_part(tmp_path)
    with h5py.File(main, "r+") as f:
        del f["runs/sobol_index"]
    _refuses(main, part, "no runs/sobol_index", design="local_box")


def test_atomic_on_failure_during_replace(tmp_path, monkeypatch):
    main, part = _main_and_part(tmp_path)
    h = _md5(main)
    def boom(*a, **k): raise OSError("disk on fire")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
    assert _md5(main) == h
    assert not os.path.exists(str(main) + ".merging.tmp.hdf5")


# =============================================================================
# 4. Path derivation from env
# =============================================================================

def test_derive_pairs_from_env(monkeypatch):
    monkeypatch.setenv("BAQARO_SOURCE_DIR", "machine_cosma")
    monkeypatch.setenv("BAQARO_USE_SUBSAMPLE", "1")
    monkeypatch.setenv("BAQARO_N_CHUNKS", "2")
    monkeypatch.setenv("BAQARO_NOTES_FILE", "adaf003_z0_g6.21_K22")
    monkeypatch.setenv("BAQARO_TRAINING_PATH_SUFFIX", "_part2")
    pairs = derive_pairs_from_env()
    assert len(pairs) == 2
    for c, (main, part) in enumerate(pairs):
        assert main.endswith(".hdf5") and f"_chunk{c}of2_" in main and "_part2" not in main
        assert part == main[:-5] + "_part2.hdf5"
    monkeypatch.setenv("BAQARO_TRAINING_PATH_SUFFIX", "part2")
    with pytest.raises(SystemExit):
        derive_pairs_from_env()


# =============================================================================
# 5. The REAL runners: two chunks, parallel batches, merge, pool
# =============================================================================

def _fake_model(params, config):
    return {"log_qlfs": np.full((N_Z, N_LBINS), params[0], dtype=np.float64)}


def _config():
    return {"n_z": N_Z, "n_lbins": N_LBINS, "n_Lthr": 1, "n_mbins": 2,
            "output_datasets": OUT, "tag": "merge-test"}


def _run(runner, path, n_new, **kw):
    return runner(path_file=str(path), num_parameters=D, param_dict=PARAM_DICT, config=_config(),
                  n_new=n_new, design="local_box", local_bounds=PARAM_DICT, rng=_rng(), append=True, **kw)


@pytest.fixture(params=["serial", "parallel"])
def runner(request, monkeypatch):
    monkeypatch.setattr(rts, "run_one_model", _fake_model)
    monkeypatch.delenv("BAQARO_SOBOL_START_INDEX", raising=False)
    if request.param == "serial":
        return rts.run_training_batch
    return lambda **kw: rts.run_training_batch_parallel(n_workers=2, **kw)


def test_parallel_batches_merge_and_pool_end_to_end(tmp_path, runner, monkeypatch):
    n = 6
    ref, _ = create_emulation_parameters_sobol(2 * n, D, PARAM_DICT, rng=_rng())
    mains, parts = [], []
    for c in range(2):
        main, part = tmp_path / f"c{c}.h5", tmp_path / f"c{c}_part2.h5"
        monkeypatch.delenv("BAQARO_SOBOL_START_INDEX", raising=False)
        _run(runner, main, n)                                   # "batch 3": local [0, n) into main
        monkeypatch.setenv("BAQARO_SOBOL_START_INDEX", str(n))
        _run(runner, part, n)                                   # "batch 4": local [n, 2n) into its own file
        monkeypatch.delenv("BAQARO_SOBOL_START_INDEX")
        with h5py.File(part) as f:                              # the part is exactly the band it was told
            assert np.sort(f["runs/sobol_index"][:]).tolist() == list(range(n, 2 * n))
        st = merge_part_into_main(str(main), str(part), design="local_box", verbose=False)
        assert st["indices"]["local_box"] == {"n": 2 * n, "min": 0, "max": 2 * n - 1,
                                              "contiguous": True, "n_from_part": n}
        with h5py.File(main) as f:                              # merged == the chained sequence, point by point
            si = f["runs/sobol_index"][:]; prm = f["runs/params"][:]; q = f["runs/log_qlfs"][:]
            order = np.argsort(si)
            assert si[order].tolist() == list(range(2 * n))
            assert np.allclose(prm[order], ref)
            assert np.allclose(q[order][:, 0, 0], ref[:, 0])    # outputs are the seeded function of the params
        mains.append(str(main)); parts.append(str(part))
    combined = tmp_path / "combined.h5"
    pool(mains, str(combined), verbose=False)                   # and the pool consumes the merged files
    with h5py.File(combined) as f:
        st = f["runs/status"][:]
        assert int((st == STATUS_DONE).sum()) == 2 * n and int((st == -1).sum()) == 0
        assert np.sort(f["runs/sobol_index"][:]).tolist() == list(range(2 * n))


def test_part_run_ids_equal_chained_run_ids(tmp_path, runner, monkeypatch):
    """Because the path suffix never enters the config, the part's run_ids are
    exactly those a chained batch would have produced for the same indices."""
    n = 5
    chained = tmp_path / "chained.h5"
    _run(runner, chained, n); _run(runner, chained, n)          # [0, 2n) sequentially
    part = tmp_path / "x_part2.h5"
    monkeypatch.setenv("BAQARO_SOBOL_START_INDEX", str(n))
    _run(runner, part, n)                                       # [n, 2n) alone
    with h5py.File(chained) as f:
        si = f["runs/sobol_index"][:]; rid = f["runs/run_id"][:].astype(str)
        chained_ids = {int(i): r for i, r in zip(si, rid)}
    with h5py.File(part) as f:
        for i, r in zip(f["runs/sobol_index"][:], f["runs/run_id"][:].astype(str)):
            assert chained_ids[int(i)] == r


# ---------------------------------------------------------------------------
# Identity checks added 2026-10-25 (review H3): hashed config and local_box box.
# ---------------------------------------------------------------------------
def test_refuses_different_hashed_config(tmp_path):
    from baqaro.emulation.writing_helpers import write_training_metadata
    main, part = _main_and_part(tmp_path)
    write_training_metadata(str(main), {"rng_seed_bh": 1, "snapshots_to_save": [1, 2]})
    write_training_metadata(str(part), {"rng_seed_bh": 2, "snapshots_to_save": [1, 2]})
    _refuses(main, part, "config_json differs", design="local_box")


def test_config_json_in_only_one_file_is_refused(tmp_path):
    from baqaro.emulation.writing_helpers import write_training_metadata
    main, part = _main_and_part(tmp_path)
    write_training_metadata(str(main), {"rng_seed_bh": 1})
    _refuses(main, part, "config_json present in only one", design="local_box")


def test_same_config_merges(tmp_path):
    from baqaro.emulation.writing_helpers import write_training_metadata
    main, part = _main_and_part(tmp_path)
    for p in (main, part):
        write_training_metadata(str(p), {"rng_seed_bh": 1, "snapshots_to_save": [1, 2]})
    st = merge_part_into_main(str(main), str(part), verbose=False)
    assert st["n_total"] == 12


def test_refuses_different_local_box_unless_allowed(tmp_path):
    from baqaro.emulation.writing_helpers import write_local_bounds, read_local_bounds
    main, part = _main_and_part(tmp_path)
    write_local_bounds(str(main), {"a": [0.0, 1.0], "b": [-1.0, 1.0]})
    write_local_bounds(str(part), {"a": [0.0, 2.0], "b": [-1.0, 1.0]})
    _refuses(main, part, "local_bounds_json differs", design="local_box")
    # allowed: merges and the main file then records BOTH boxes
    merge_part_into_main(str(main), str(part), verbose=False, allow_box_mismatch=True)
    with h5py.File(str(main), "r") as f:
        boxes = read_local_bounds(f)
    assert len(boxes) == 2 and {"a": [0.0, 2.0], "b": [-1.0, 1.0]} in boxes


def test_same_local_box_merges_and_box_recorded_once(tmp_path):
    from baqaro.emulation.writing_helpers import write_local_bounds, read_local_bounds
    main, part = _main_and_part(tmp_path)
    box = {"a": [0.0, 1.0], "b": [-1.0, 1.0]}
    write_local_bounds(str(main), box)
    write_local_bounds(str(main), box)          # idempotent
    write_local_bounds(str(part), box)
    merge_part_into_main(str(main), str(part), verbose=False)
    with h5py.File(str(main), "r") as f:
        assert read_local_bounds(f) == [box]


def test_runner_records_local_box(tmp_path, monkeypatch):
    """run_training_batch with local_bounds writes schema/local_bounds_json."""
    from baqaro.emulation.writing_helpers import read_local_bounds
    from baqaro.emulation import run_training_set as rts
    monkeypatch.setattr(rts, "run_one_model", _fake_model)
    path = tmp_path / "t.h5"
    _init(path)
    bounds = {"a": [0.1, 0.4], "b": [0.0, 0.5], "c": [10.0, 12.0]}
    rts.run_training_batch(path_file=str(path), num_parameters=D, param_dict=PARAM_DICT, config=_config(),
                           n_new=2, design="local_box", rng=_rng(), local_bounds=bounds, append=True,
                           overwrite=False)
    with h5py.File(str(path), "r") as f:
        assert read_local_bounds(f) == [{k: [float(v[0]), float(v[1])] for k, v in bounds.items()}]
