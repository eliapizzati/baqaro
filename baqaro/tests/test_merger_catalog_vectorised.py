"""The vectorised binary decomposition (2026-09-06) reproduces the reference walk."""
import time

import numpy as np

from baqaro.core_functions.merger_catalog import (
    _decompose_to_binaries, _decompose_to_binaries_ref,
)


def _sorted_events(ev):
    o = np.lexsort((ev["dest_idx_at_event"], ev["src_idx"]))
    return {k: v[o] for k, v in ev.items()}


def _random_snapshot(rng, n, n_nodes, chain_frac=0.05, multi_frac=0.3):
    """n sources dying into targets; some targets are themselves sources (chains),
    many targets receive several sources. Masses consistent between the two
    roles (a node's source mass equals its target mass) so the reference walk
    and the vectorised version must agree exactly."""
    node_mass = 10 ** rng.uniform(5, 10, n_nodes)
    src = rng.choice(n_nodes, size=n, replace=False)
    pool = np.setdiff1d(np.arange(n_nodes), src)
    dst = rng.choice(pool, size=n, replace=True)
    n_multi = int(multi_frac * n); dst[:n_multi] = rng.choice(pool[: max(1, pool.size // 20)], size=n_multi)
    # chains: point some sources at other sources, acyclic (into a later source in a random order)
    n_chain = int(chain_frac * n)
    perm = rng.permutation(n)
    for j in range(n_chain):
        a = perm[j]; b = perm[rng.integers(j + 1, n)]        # a -> b with b later in perm: acyclic
        dst[a] = src[b]
    return src, dst, node_mass[src], node_mass[dst]


def test_vectorised_matches_reference_random():
    rng = np.random.default_rng(11)
    for n, n_nodes in ((50, 200), (2000, 5000), (20000, 60000)):
        src, dst, ms, md = _random_snapshot(rng, n, n_nodes)
        a = _sorted_events(_decompose_to_binaries_ref(src, dst, ms, md))
        b = _sorted_events(_decompose_to_binaries(src, dst, ms, md))
        assert np.array_equal(a["src_idx"], b["src_idx"]) and np.array_equal(a["dest_idx_at_event"], b["dest_idx_at_event"])
        # rtol 1e-9: the grouped cumulative sums differ from the sequential walk by
        # round-off of order 1e-11 (large running totals subtracted); the catalogue
        # stores float32 (6e-8), so this is far below anything that survives.
        assert np.allclose(a["M1"], b["M1"], rtol=1e-9) and np.allclose(a["M2"], b["M2"], rtol=1e-9)


def test_vectorised_keeps_event_order():
    # order contract: depth descending, then source mass descending
    src = np.array([1, 2, 3, 4]); dst = np.array([2, 5, 5, 5])          # 1 -> 2 -> 5, 3 -> 5, 4 -> 5
    ms = np.array([10.0, 20.0, 30.0, 5.0]); md = np.array([20.0, 100.0, 100.0, 100.0])
    ev = _decompose_to_binaries(src, dst, ms, md)
    assert list(ev["src_idx"]) == [1, 3, 2, 4]                            # depth 1 first, then by mass 30, 20, 5
    assert np.allclose(ev["M1"], [10, 30, 30, 5])                          # 2 carries 20 + 10 from 1
    assert np.allclose(ev["M2"], [20, 100, 130, 160])                      # running mass of 5


def test_vectorised_is_fast():
    rng = np.random.default_rng(3)
    src, dst, ms, md = _random_snapshot(rng, 1_000_000, 3_000_000)
    t0 = time.time(); _decompose_to_binaries(src, dst, ms, md); dt = time.time() - t0
    assert dt < 20.0, f"1M events took {dt:.1f} s"
