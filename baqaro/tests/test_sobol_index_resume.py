"""Sobol-index bookkeeping + hole-filling resume (runs/sobol_index).

Why: a row lost to a writer timeout / node death / walltime kill used to be
purged on the next batch's resume, and because resume skipped by COUNT
(``n_skip = n_done``) the chunk then generated a DIFFERENT Sobol band from its
siblings -- the loss became permanent and the pooled intersection shrank
(ADAF global set: 3114 of 4096). Now every row records its Sobol index and a
resume regenerates exactly the missing indices.

Covers, in order: the generator (select-by-index == slice), the pure planner,
the file layer (creation, backfill, append, purge alignment, the reader and
its legacy fallback), the writer process (4- and 5-tuple STARTs), the run_id
hash (provably untouched), and the REAL serial + parallel runners end to end
with an injected failure followed by a refill and a targeted top-up.
"""
import os
import pickle
import multiprocessing as mp

import h5py
import numpy as np
import pytest

from baqaro.emulation.create_parameter_training import (
    create_emulation_parameters_sobol,
)
from baqaro.emulation.writing_helpers import (
    SOBOL_INDEX_UNKNOWN, STATUS_DONE, STATUS_FAILED, STATUS_STARTED,
    _CONFIG_EXCLUDE_KEYS, append_run_started, done_sobol_indices,
    init_training_file, make_run_id, mark_failed, plan_sobol_indices,
    purge_incomplete_runs, write_run_outputs_and_mark_done,
)
from baqaro.emulation import run_training_set as rts

PARAM_DICT = {"a": [0.0, 1.0], "b": [-2.0, 2.0], "c": [10.0, 20.0]}
D = len(PARAM_DICT)
N_Z, N_LBINS = 3, 4
OUTPUT_DATASETS = {"log_qlfs": (N_Z, N_LBINS)}
SEED = 847594   # the production global-box seed (main_training.rng_training)


def _rng():
    return np.random.default_rng(SEED)


def _init(path):
    init_training_file(path_file=str(path), param_dict=PARAM_DICT, n_z=N_Z,
                       n_lbins=N_LBINS, n_Lthr=1, n_mbins=2,
                       output_datasets=OUTPUT_DATASETS)


def _draw(n, rng=None):
    pts, _ = create_emulation_parameters_sobol(n, D, PARAM_DICT, rng=rng or _rng())
    return pts


# =============================================================================
# 1. Generator: selecting by index reproduces slicing
# =============================================================================

@pytest.mark.parametrize("indices", [
    np.array([0]),
    np.array([3, 17, 2047, 3469]),            # scattered, non-power-of-2 max
    np.arange(1422, 3470),                    # a contiguous late band
    np.array([5, 1, 9, 0]),                   # unsorted: order must be preserved
])
def test_select_by_indices_equals_slice(indices):
    full = _draw(int(indices.max()) + 1)
    sel, names = create_emulation_parameters_sobol(0, D, PARAM_DICT, rng=_rng(), indices=indices)
    assert names == list(PARAM_DICT)
    assert sel.shape == (len(indices), D)
    assert np.array_equal(sel, full[indices])


def test_select_equals_nskip_for_contiguous_band():
    """indices=[a,b) must be bit-identical to the legacy n_skip=a, n_new=b-a."""
    a, b = 1422, 3470
    legacy, _ = create_emulation_parameters_sobol(b - a, D, PARAM_DICT, rng=_rng(), n_skip=a)
    new, _ = create_emulation_parameters_sobol(0, D, PARAM_DICT, rng=_rng(), indices=np.arange(a, b))
    assert np.array_equal(legacy, new)


def test_legacy_nskip_path_is_untouched():
    """No indices -> exactly the old slice (guards the production sequence)."""
    full = _draw(300)
    legacy, _ = create_emulation_parameters_sobol(100, D, PARAM_DICT, rng=_rng(), n_skip=200)
    assert np.array_equal(legacy, full[200:300])


def test_empty_indices_returns_empty():
    sel, _ = create_emulation_parameters_sobol(0, D, PARAM_DICT, rng=_rng(), indices=np.array([], dtype=int))
    assert sel.shape == (0, D)


@pytest.mark.parametrize("bad", [np.array([-1, 2]), np.array([[1, 2]])])
def test_invalid_indices_raise(bad):
    with pytest.raises(ValueError):
        create_emulation_parameters_sobol(0, D, PARAM_DICT, rng=_rng(), indices=bad)


def test_generator_state_is_consumed_so_one_draw_per_batch():
    """Documents the constraint the planner is built around: a second draw on
    the SAME generator object is a different scramble. A fresh generator with
    the same seed reproduces it."""
    g = _rng()
    first = _draw(50, g)
    second = _draw(50, g)
    assert not np.array_equal(first, second)
    assert np.array_equal(first, _draw(50, _rng()))


# =============================================================================
# 2. Planner: lowest n_new indices not done
# =============================================================================

def test_plan_no_holes_equals_nskip_continuation():
    assert np.array_equal(plan_sobol_indices(np.arange(2048), 2048), np.arange(2048, 4096))


def test_plan_fills_holes_first_then_continues():
    done = np.setdiff1d(np.arange(2048), [5, 100, 2000])
    got = plan_sobol_indices(done, 10)
    assert got.tolist() == [5, 100, 2000, 2048, 2049, 2050, 2051, 2052, 2053, 2054]


def test_plan_returns_exactly_n_new():
    done = np.setdiff1d(np.arange(2048), np.arange(0, 2048, 3))   # 683 holes
    for n in (1, 100, 683, 684, 5000):
        assert plan_sobol_indices(done, n).size == n


def test_plan_from_empty_and_zero():
    assert np.array_equal(plan_sobol_indices([], 4), np.arange(4))
    assert plan_sobol_indices(np.arange(10), 0).size == 0


def test_plan_tolerates_duplicates_and_far_indices():
    done = np.array([0, 0, 1, 1, 10_000_000])
    assert plan_sobol_indices(done, 3).tolist() == [2, 3, 4]


def test_plan_never_returns_a_done_index():
    rng = np.random.default_rng(0)
    for _ in range(50):
        done = np.unique(rng.integers(0, 500, size=rng.integers(0, 400)))
        got = plan_sobol_indices(done, int(rng.integers(1, 300)))
        assert not np.intersect1d(got, done).size
        assert np.array_equal(got, np.sort(got)) and np.unique(got).size == got.size


# =============================================================================
# 3. File layer
# =============================================================================

def test_fresh_file_has_index_column(tmp_path):
    p = tmp_path / "t.h5"; _init(p)
    with h5py.File(p) as f:
        assert f["runs/sobol_index"].shape == (0,)
        assert f["runs/sobol_index"].dtype == np.int64


def test_legacy_file_is_backfilled_with_unknown_not_zero(tmp_path):
    """A file written before the column existed must get -1 for its rows,
    never the HDF5 fill value 0 (which is a valid index)."""
    p = tmp_path / "t.h5"; _init(p)
    with h5py.File(p, "a") as f:
        del f["runs/sobol_index"]                       # simulate a pre-column file
    for i in range(5):                                  # legacy appends: column absent, write skipped
        append_run_started(str(p), f"r{i}", np.zeros(D), "global_sobol", sobol_index=i)
    _init(p)                                            # init on append: backfill
    with h5py.File(p) as f:
        assert f["runs/sobol_index"].shape == (5,)
        assert (f["runs/sobol_index"][:] == SOBOL_INDEX_UNKNOWN).all()
    # and a post-backfill append records a real index
    append_run_started(str(p), "r5", np.zeros(D), "global_sobol", sobol_index=42)
    with h5py.File(p) as f:
        assert f["runs/sobol_index"][:].tolist() == [-1] * 5 + [42]


def test_append_records_index_and_default_is_unknown(tmp_path):
    p = tmp_path / "t.h5"; _init(p)
    append_run_started(str(p), "a", np.zeros(D), "global_sobol", sobol_index=7)
    append_run_started(str(p), "b", np.zeros(D), "global_sobol")
    with h5py.File(p) as f:
        assert f["runs/sobol_index"][:].tolist() == [7, SOBOL_INDEX_UNKNOWN]


def test_purge_keeps_index_aligned_with_rows(tmp_path):
    p = tmp_path / "t.h5"; _init(p)
    rows = {}
    for i in range(6):
        rows[i] = append_run_started(str(p), f"r{i}", np.full(D, i, float), "global_sobol", sobol_index=100 + i)
    for i in (0, 2, 5):
        write_run_outputs_and_mark_done(str(p), rows[i], {"log_qlfs": np.zeros((N_Z, N_LBINS))})
    mark_failed(str(p), rows[1], RuntimeError("x"))     # 3,4 stay STARTED
    assert purge_incomplete_runs(str(p)) == 3
    with h5py.File(p) as f:
        assert f["runs/run_id"][:].astype(str).tolist() == ["r0", "r2", "r5"]
        assert f["runs/sobol_index"][:].tolist() == [100, 102, 105]
        assert (f["runs/params"][:, 0] == [0, 2, 5]).all()


def _file_with(tmp_path, rows):
    """rows: list of (run_id, design, status, sobol_index)."""
    p = tmp_path / "t.h5"; _init(p)
    for rid, design, status, sidx in rows:
        r = append_run_started(str(p), rid, np.zeros(D), design, sobol_index=sidx)
        if status == STATUS_DONE:
            write_run_outputs_and_mark_done(str(p), r, {"log_qlfs": np.zeros((N_Z, N_LBINS))})
        elif status == STATUS_FAILED:
            mark_failed(str(p), r, RuntimeError("x"))
    return p


def test_done_indices_filters_design_and_status(tmp_path):
    p = _file_with(tmp_path, [
        ("a", "global_sobol", STATUS_DONE, 3),
        ("b", "global_sobol", STATUS_DONE, 1),
        ("c", "global_sobol", STATUS_FAILED, 2),     # not done
        ("d", "global_sobol", STATUS_STARTED, 4),    # not done
        ("e", "local_box", STATUS_DONE, 0),          # other design
        ("f", "global_sobol", STATUS_DONE, 3),       # duplicate index
    ])
    assert done_sobol_indices(str(p), "global_sobol").tolist() == [1, 3]
    assert done_sobol_indices(str(p), "local_box").tolist() == [0]
    assert done_sobol_indices(str(p), "nothing").size == 0


def test_done_indices_legacy_fallbacks(tmp_path):
    # file absent -> empty (fresh start), not None
    assert done_sobol_indices(str(tmp_path / "nope.h5"), "global_sobol").size == 0
    # any -1 among DONE rows of the design -> None (count-based continuation)
    p = _file_with(tmp_path, [("a", "global_sobol", STATUS_DONE, 0),
                              ("b", "global_sobol", STATUS_DONE, SOBOL_INDEX_UNKNOWN)])
    assert done_sobol_indices(str(p), "global_sobol") is None
    # a -1 on a NON-done row or another design must not poison it
    p2 = _file_with(tmp_path / "x", [("a", "global_sobol", STATUS_DONE, 0),
                                     ("b", "global_sobol", STATUS_FAILED, SOBOL_INDEX_UNKNOWN),
                                     ("c", "local_box", STATUS_DONE, SOBOL_INDEX_UNKNOWN)])
    assert done_sobol_indices(str(p2), "global_sobol").tolist() == [0]
    # column missing entirely -> None
    with h5py.File(p, "a") as f:
        del f["runs/sobol_index"]
    assert done_sobol_indices(str(p), "global_sobol") is None


# =============================================================================
# 4. Writer process: 4- and 5-tuple STARTs
# =============================================================================

def test_writer_loop_records_index_from_5_tuple_and_unknown_from_4_tuple(tmp_path):
    p = tmp_path / "t.h5"; _init(p)
    ctx = mp.get_context("fork")
    start_q, work_q, from_writer = ctx.Queue(), ctx.Queue(), ctx.Queue()
    w = ctx.Process(target=rts.writer_loop, args=(str(p), start_q, work_q, from_writer), daemon=True)
    w.start()
    try:
        start_q.put(("START", "new", np.zeros(D), "global_sobol", 1234))
        start_q.put(("START", "old", np.zeros(D), "global_sobol"))
        got = {}
        for _ in range(2):
            tag, rid, row = from_writer.get(timeout=30); assert tag == "ROW"; got[rid] = row
        work_q.put(("STOP",))
        w.join(timeout=60); assert w.exitcode == 0
    finally:
        if w.is_alive(): w.terminate()
    with h5py.File(p) as f:
        sidx = f["runs/sobol_index"][:]
        assert sidx[got["new"]] == 1234
        assert sidx[got["old"]] == SOBOL_INDEX_UNKNOWN


# =============================================================================
# 5. The run_id hash is provably untouched
# =============================================================================

def test_run_id_is_independent_of_sobol_index():
    """The index is bookkeeping: neither params nor config carry it, so every
    existing run_id (and dedup against existing files) is unchanged."""
    params = np.array([0.1, 0.2, 0.3])
    config = {"n_z": 3, "model": "x"}
    rid = make_run_id(params, config)
    assert rid == make_run_id(params, dict(config))
    assert "sobol" not in " ".join(config).lower()
    assert not any("sobol" in k for k in _CONFIG_EXCLUDE_KEYS)   # nothing needed there


def test_start_message_grows_by_one_scalar_only():
    """Guards the per-model queue payload: the 5-tuple is the 4-tuple + one int."""
    four = ("START", "a" * 40, np.zeros(6), "global_sobol")
    five = four + (123456,)
    assert len(pickle.dumps(five)) - len(pickle.dumps(four)) < 32


# =============================================================================
# 6. The REAL runners, end to end
# =============================================================================

_FAIL_ENV = "TEST_SOBOL_FAIL_IF_A_BELOW"


def _fake_model(params, config):
    """Deterministic stand-in for run_one_model. Fails on command via env
    (set BEFORE the parallel pool forks, so workers inherit it)."""
    thr = os.environ.get(_FAIL_ENV)
    if thr is not None and params[0] < float(thr):
        raise RuntimeError("injected failure")
    return {"log_qlfs": np.full((N_Z, N_LBINS), params[0], dtype=np.float64)}


def _config():
    return {"n_z": N_Z, "n_lbins": N_LBINS, "n_Lthr": 1, "n_mbins": 2,
            "output_datasets": OUTPUT_DATASETS, "tag": "sobol-index-test"}


def _state(p, design="global_sobol"):
    with h5py.File(p) as f:
        d = f["runs/design"][:].astype(str); s = f["runs/status"][:]
        idx = f["runs/sobol_index"][:]; prm = f["runs/params"][:]
    m = (d == design) & (s == STATUS_DONE)
    return np.sort(idx[m]), {int(i): prm[j] for j, i in enumerate(idx) if m[j]}


def _run(runner, p, n_new, **kw):
    return runner(path_file=str(p), num_parameters=D, param_dict=PARAM_DICT,
                  config=_config(), n_new=n_new, design="global_sobol",
                  rng=_rng(), append=True, **kw)


@pytest.fixture(params=["serial", "parallel"])
def runner(request, monkeypatch):
    monkeypatch.setattr(rts, "run_one_model", _fake_model)
    monkeypatch.delenv(_FAIL_ENV, raising=False)
    if request.param == "serial":
        return rts.run_training_batch
    return lambda **kw: rts.run_training_batch_parallel(n_workers=2, **kw)


def test_runner_records_contiguous_indices_on_a_clean_batch(tmp_path, runner):
    p = tmp_path / "t.h5"
    _run(runner, p, 8)
    done, by_idx = _state(p)
    assert done.tolist() == list(range(8))
    ref = _draw(8)
    for i in range(8):
        assert np.allclose(by_idx[i], ref[i])


def test_runner_refills_lost_rows_then_continues(tmp_path, runner, monkeypatch):
    """The production scenario: batch 1 loses rows, batch 2 fills the holes
    FIRST, and a top-up of exactly the gap closes the prefix."""
    p = tmp_path / "t.h5"
    n = 12
    ref = _draw(3 * n)
    lost = [i for i in range(n) if ref[i, 0] < 0.4]      # the rows batch 1 will lose
    assert 0 < len(lost) < n, "fixture must lose some but not all rows"

    monkeypatch.setenv(_FAIL_ENV, "0.4")
    _run(runner, p, n)                                   # batch 1: injected failures
    done1, _ = _state(p)
    assert done1.tolist() == sorted(set(range(n)) - set(lost))

    monkeypatch.delenv(_FAIL_ENV)
    _run(runner, p, n)                                   # batch 2: holes first, then continue
    done2, by_idx = _state(p)
    expected2 = sorted(set(range(n)) | set(range(n, 2 * n - len(lost))))
    assert done2.tolist() == expected2, "holes were not refilled first"
    assert done2.size == 2 * n - len(lost)               # exactly n new evaluations
    for i in lost:                                       # refilled rows are the RIGHT points
        assert np.allclose(by_idx[i], ref[i])

    _run(runner, p, len(lost))                           # targeted top-up of exactly the gap
    done3, _ = _state(p)
    assert done3.tolist() == list(range(2 * n))          # clean prefix, no over-run


def test_two_chunks_reconverge_and_match_by_index(tmp_path, runner, monkeypatch):
    """Two 'chunks' (separate files, same sequence) where only one loses rows:
    after the same batches + one targeted top-up they hold the SAME index set,
    and params agree index-by-index -- the property pool_chunks relies on."""
    pa, pb = tmp_path / "a.h5", tmp_path / "b.h5"
    n = 10
    ref = _draw(3 * n)
    lost = [i for i in range(n) if ref[i, 0] < 0.35]
    assert lost
    monkeypatch.setenv(_FAIL_ENV, "0.35"); _run(runner, pa, n)   # A loses
    monkeypatch.delenv(_FAIL_ENV);          _run(runner, pb, n)   # B clean
    _run(runner, pa, n); _run(runner, pb, n)                      # batch 2 each
    da, ia = _state(pa); db, ib = _state(pb)
    assert db.tolist() == list(range(2 * n))
    assert da.tolist() == list(range(2 * n - len(lost)))          # contiguous, just shorter
    _run(runner, pa, len(lost))                                   # top-up A alone
    da, ia = _state(pa)
    assert da.tolist() == db.tolist()
    for i in da:
        assert np.allclose(ia[int(i)], ib[int(i)])


def test_legacy_file_keeps_count_based_resume(tmp_path, runner):
    """A pre-column file (all -1) must resume exactly as before: n_skip = n_done."""
    p = tmp_path / "t.h5"
    _run(runner, p, 6)
    with h5py.File(p, "a") as f:                       # age the file: forget its indices
        f["runs/sobol_index"][:] = SOBOL_INDEX_UNKNOWN
    _run(runner, p, 4)                                 # count-based: generates [6, 10)
    with h5py.File(p) as f:
        idx = f["runs/sobol_index"][:]; prm = f["runs/params"][:]; s = f["runs/status"][:]
    assert (s == STATUS_DONE).all() and len(s) == 10
    assert idx[:6].tolist() == [-1] * 6 and idx[6:].tolist() == [6, 7, 8, 9]
    ref = _draw(10)
    assert np.allclose(prm[6:], ref[6:10])


def test_resume_plan_direct(tmp_path):
    p = tmp_path / "t.h5"
    # no file -> nothing to resume from: the legacy slice from 0 (idx None),
    # with the candidate indices still recorded as [0, n_new)
    idx, n_skip, cand = rts._resume_plan(str(p), "global_sobol", 5, append=True, overwrite=False)
    assert idx is None and n_skip == 0 and cand.tolist() == [0, 1, 2, 3, 4]
    # append=False -> legacy slice from 0 regardless of file contents
    _file_with(tmp_path, [("a", "global_sobol", STATUS_DONE, 0)])
    idx, n_skip, cand = rts._resume_plan(str(p), "global_sobol", 3, append=False, overwrite=False)
    assert idx is None and n_skip == 0 and cand.tolist() == [0, 1, 2]
