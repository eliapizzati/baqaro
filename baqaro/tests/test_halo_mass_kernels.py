"""
Gate for ``core_functions.halo_mass_kernels`` (2026-11-10): the fast kernels of the inclusive
halo-mass definitions reproduce the reference implementations BIT FOR BIT.

1. ``so_inclusive_numba`` == ``halo_mass_histories_saver.so_inclusive_snapshot`` (np.array_equal
   on the float64 output) on random forests: duplicate parents, chains up to depth ~10,
   positions straddling the periodic boundary, dead ancestors (r200 = 0), zero-mass children,
   centres exactly on the sphere edge; plus the two error paths.
2. ``read_dataset_parallel`` == ``dset[:]`` on synthetic gzip HDF5 datasets: 1-D float32 and
   int64 with a partial last chunk, (n, 3) float64 (also cast to float32 on the fly), a dataset
   with shuffle (falls back), a contiguous one (falls back), and an empty one.
"""
import os

import h5py
import numpy as np
import pytest

from baqaro.core_functions.halo_mass_histories_saver import so_inclusive_snapshot
from baqaro.core_functions.halo_mass_kernels import read_dataset_parallel, so_inclusive_numba


def _forest(rng, n, box, p_child=0.75, spread=2.0, p_dead=0.1):
    par = np.full(n, -1, dtype=np.int64)
    for i in range(5, n):
        if rng.random() < p_child:
            par[i] = rng.integers(0, i)
    pos = rng.uniform(0, box, (n, 3))
    for i in range(n):
        if par[i] >= 0:
            pos[i] = (pos[par[i]] + rng.normal(0, spread, 3)) % box
    pos = pos.astype(np.float32)
    r200 = rng.uniform(0.3, 4.0, n).astype(np.float32)
    m200 = rng.uniform(0.1, 30.0, n).astype(np.float32)
    mb = (m200 * rng.uniform(1.0, 1.4, n)).astype(np.float32)
    dead = rng.random(n) < p_dead
    r200[dead] = 0
    m200[dead] = 0
    mb[dead] = 0
    return m200, r200, pos, par, mb


@pytest.mark.parametrize("seed", range(6))
def test_so_numba_bit_identical_random(seed):
    rng = np.random.default_rng(seed)
    box = [100.0, 2800.0, 50.0][seed % 3]
    m200, r200, pos, par, mb = _forest(rng, 3000 + 700 * seed, box, spread=[0.5, 2.0, 6.0][seed % 3])
    ref = so_inclusive_snapshot(m200, r200, pos, par, mb, box)
    for nt in ("1", "3", "16"):                     # the range-partitioned scatter at any width
        os.environ["BAQARO_SAVER_NUMBA_THREADS"] = nt
        new = so_inclusive_numba(m200, r200, pos, par, mb, box)
        assert new.dtype == np.float64
        assert np.array_equal(ref, new), nt
    os.environ.pop("BAQARO_SAVER_NUMBA_THREADS")
    assert np.any(new > m200)                       # something was added


def test_so_numba_edge_cases():
    box = 100.0
    # centre exactly on the sphere edge (excluded: strict <), across the periodic boundary
    m200 = np.array([10.0, 1.0, 1.0, 1.0], dtype=np.float32)
    r200 = np.array([2.0, 0.5, 0.5, 0.5], dtype=np.float32)
    pos = np.array([[99.0, 0, 0], [0.5, 0, 0], [0.5, 1.9, 0], [99.0, 2.0, 0]], dtype=np.float32)  # 1: 1.5 across the wrap (in); 2: 2.42 (out); 3: exactly 2.0 (out)
    par = np.array([-1, 0, 0, 0], dtype=np.int64)
    mb = np.array([12.0, 3.0, 5.0, 7.0], dtype=np.float32)
    ref = so_inclusive_snapshot(m200, r200, pos, par, mb, box)
    new = so_inclusive_numba(m200, r200, pos, par, mb, box)
    assert np.array_equal(ref, new)
    assert new[0] == 10.0 + 3.0                     # child 1 wraps inside; 3 sits exactly at 2.0 (out)
    # no children: identity
    assert np.array_equal(so_inclusive_numba(m200, r200, pos, np.full(4, -1), mb, box), m200.astype(np.float64))
    # error paths match the reference
    with pytest.raises(RuntimeError, match="beyond the table"):
        so_inclusive_numba(m200, r200, pos, np.array([-1, 0, 9, 0]), mb, box)
    cyc = np.array([1, 0, -1, -1], dtype=np.int64)
    with pytest.raises(RuntimeError, match="does not terminate"):
        so_inclusive_numba(m200, r200, pos, cyc, mb, box, max_depth=8)
    with pytest.raises(RuntimeError, match="does not terminate"):
        so_inclusive_snapshot(m200, r200, pos, cyc, mb, box, max_depth=8)


def test_parallel_read_bit_identical(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "x.hdf5"
    n = 1_000_003                                   # partial last chunk
    a32 = rng.normal(size=n).astype(np.float32)
    a64i = rng.integers(-1, 10**12, n).astype(np.int64)
    pos = rng.uniform(0, 2800, (n, 3))
    with h5py.File(p, "w") as f:
        f.create_dataset("f32", data=a32, chunks=(65536,), compression="gzip", compression_opts=4)
        f.create_dataset("i64", data=a64i, chunks=(32768,), compression="gzip", compression_opts=4)
        f.create_dataset("pos", data=pos, chunks=(21845, 3), compression="gzip", compression_opts=4)
        f.create_dataset("shuf", data=a32, chunks=(65536,), compression="gzip", shuffle=True)
        f.create_dataset("contig", data=a32)
        f.create_dataset("empty", shape=(0,), dtype=np.float32, maxshape=(None,), chunks=(16,), compression="gzip")
    with h5py.File(p) as f:
        for name in ("f32", "i64", "pos", "shuf", "contig", "empty"):
            for nt in (1, 4, 13):
                got = read_dataset_parallel(f[name], n_threads=nt)
                ref = f[name][:]
                assert got.dtype == ref.dtype and got.shape == ref.shape
                assert np.array_equal(got, ref), (name, nt)
        got = read_dataset_parallel(f["pos"], n_threads=8, out_dtype=np.float32)
        assert got.dtype == np.float32 and np.array_equal(got, f["pos"][:].astype(np.float32))
