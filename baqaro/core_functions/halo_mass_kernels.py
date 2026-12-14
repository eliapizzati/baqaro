"""Fast kernels for the inclusive halo-mass definitions of the saver (2026-11-10).

Both reproduce the reference implementations BIT FOR BIT (gate ``tests/test_halo_mass_kernels.py``;
real-data check ``scripts/halo_mass_def/validate_kernels.py``):

``read_dataset_parallel(dset, n_threads, out_dtype)``
    ``dset[:]`` for a gzip-compressed, axis-0-chunked HDF5 dataset, with the inflation spread
    over a thread pool: the RAW compressed chunks are fetched sequentially
    (``read_direct_chunk``, I/O under h5py's lock) and ``zlib.decompress`` (which releases the
    GIL) runs on many cores. The HBT-HERONS OrderedSubSnap layout is exactly this (gzip 4, no
    shuffle). Anything else falls back to ``dset[:]``. ``out_dtype`` casts each chunk on the
    fly (positions straight to float32, without the float64 full copy).

``so_inclusive_numba(m200, r200, pos, parent, mbound, boxsize)``
    ``halo_mass_histories_saver.so_inclusive_snapshot`` (own BoundM200Crit + the Mbound of
    every nested subhalo whose centre is inside the ancestor's BoundR200Crit, any depth) as a
    numba kernel with the same arithmetic: the periodic distance in float32 in the NumPy
    operation order (computed in parallel, ``BAQARO_SAVER_NUMBA_THREADS`` threads, default 16),
    r200 squared in float64, and the float64 accumulation level by level, serially in child
    order (each chain level summed, then added to the ancestor), which is what
    ``np.bincount`` + ``m += ...`` did.
"""
import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np

DEFAULT_READ_THREADS = int(os.environ.get("BAQARO_SAVER_READ_THREADS", "16"))


# ----------------------------------------------------------------------------- parallel read
def _plain_gzip(dset):
    """True for a chunked dataset whose only filter is deflate, chunked along axis 0 only."""
    if dset.chunks is None or dset.size == 0:
        return False
    plist = dset.id.get_create_plist()
    filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    if filters != [1]:                                       # H5Z_FILTER_DEFLATE
        return False
    return all(c == s for c, s in zip(dset.chunks[1:], dset.shape[1:]))


def read_dataset_parallel(dset, n_threads=None, out_dtype=None):
    """``dset[:]`` (cast to ``out_dtype`` if given) with the gzip inflation on ``n_threads``
    threads. At most ``4 * n_threads`` raw chunks are held in memory at once."""
    out_dtype = np.dtype(out_dtype) if out_dtype is not None else dset.dtype
    if not _plain_gzip(dset):
        return dset[:].astype(out_dtype, copy=False)
    n_threads = n_threads or DEFAULT_READ_THREADS
    shape, dtype, c0 = dset.shape, dset.dtype, dset.chunks[0]
    per_row = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    out = np.empty(shape, dtype=out_dtype)
    flat = out.reshape(shape[0], per_row)
    n_chunks = -(-shape[0] // c0)
    tail = (0,) * (len(shape) - 1)
    dsid = dset.id

    def inflate(k, mask, raw):
        lo = k * c0
        hi = min(lo + c0, shape[0])
        buf = raw if (mask & 1) else zlib.decompress(raw)    # bit 0 set: deflate skipped
        flat[lo:hi] = np.frombuffer(buf, dtype=dtype, count=(hi - lo) * per_row).reshape(hi - lo, per_row)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        pending = []
        for k in range(n_chunks):
            mask, raw = dsid.read_direct_chunk((k * c0,) + tail)
            pending.append(pool.submit(inflate, k, mask, raw))
            if len(pending) >= 4 * n_threads:
                pending.pop(0).result()
        for f in pending:
            f.result()
    return out


# ----------------------------------------------------------------------------- SO-inclusive walk
@numba.njit(cache=True, parallel=True)
def _so_level_distances(act, n_act, cur, pc, pos, parent, r2, boxf, inside, nxt):
    """Phase 1 of a chain level, in parallel: ``inside[j]`` and the next ancestor ``nxt[j]`` for
    every active child (pure per child, so the thread layout cannot change any result)."""
    for j in numba.prange(n_act):
        c = act[j]
        a = cur[c]
        dx = np.float32(pc[c, 0] - pos[a, 0])
        dy = np.float32(pc[c, 1] - pos[a, 1])
        dz = np.float32(pc[c, 2] - pos[a, 2])
        dx = np.float32(dx - np.float32(boxf * np.float32(np.rint(np.float32(dx / boxf)))))
        dy = np.float32(dy - np.float32(boxf * np.float32(np.rint(np.float32(dy / boxf)))))
        dz = np.float32(dz - np.float32(boxf * np.float32(np.rint(np.float32(dz / boxf)))))
        s = np.float32(np.float32(np.float32(dx * dx) + np.float32(dy * dy)) + np.float32(dz * dz))
        inside[j] = 1 if np.float64(s) < r2[a] else 0
        nxt[j] = parent[a]


@numba.njit(cache=True, parallel=True)
def _so_level_scatter(pa, pw, n_p, m, S, n_parts):
    """Phase 2, in parallel and still bit-identical: part t owns the ancestors with index in
    [t*n/n_parts, (t+1)*n/n_parts) and scans ALL of this level's contributions (pa, pw), in child
    order, adding only its own. Each ancestor therefore receives its contributions in exactly the
    order of the serial loop: S[a] = ((0 + w1) + w2) + ..., then m[a] += S[a] (np.bincount, then
    m += ...)."""
    n = m.size
    for t in numba.prange(n_parts):
        lo = (n * t) // n_parts
        hi = (n * (t + 1)) // n_parts
        for i in range(n_p):
            a = pa[i]
            if a >= lo and a < hi:
                S[a] += pw[i]
        for i in range(n_p):
            a = pa[i]
            if a >= lo and a < hi:
                m[a] += S[a]                        # a repeated ancestor adds the reset 0.0
                S[a] = 0.0


@numba.njit(cache=True)
def _so_walk(m, parent, pos, r2, mbound, boxf, max_depth, n_parts):
    """Returns 0 on success, -1 for a parent beyond the table, -2 for a chain that does not end.
    Per level: distances + next ancestor in parallel, the contribution list compacted serially in
    child order (sequential writes), the scatter in parallel by ancestor range, then the active
    list compacted."""
    n = m.size
    n_child = 0
    for i in range(n):
        if parent[i] >= 0:
            n_child += 1
    if n_child == 0:
        return 0
    act = np.empty(n_child, dtype=np.int64)         # active children (positions in the child arrays)
    cur = np.empty(n_child, dtype=np.int64)         # current ancestor of each child
    pc = np.empty((n_child, 3), dtype=np.float32)
    mc = np.empty(n_child, dtype=np.float64)
    k = 0
    for i in range(n):
        p = parent[i]
        if p >= 0:
            act[k] = k
            cur[k] = p
            pc[k, 0] = pos[i, 0]
            pc[k, 1] = pos[i, 1]
            pc[k, 2] = pos[i, 2]
            mc[k] = np.float64(mbound[i])
            k += 1
    S = np.zeros(n, dtype=np.float64)
    inside = np.empty(n_child, dtype=np.uint8)
    nxt = np.empty(n_child, dtype=np.int64)
    pa = np.empty(n_child, dtype=np.int64)
    pw = np.empty(n_child, dtype=np.float64)
    n_act = n_child
    for _level in range(max_depth):
        if n_act == 0:
            return 0
        for j in range(n_act):                      # the beyond-table check of the reference
            if cur[act[j]] >= n:
                return -1
        _so_level_distances(act, n_act, cur, pc, pos, parent, r2, boxf, inside, nxt)
        n_p = 0
        n_next = 0
        for j in range(n_act):                      # sequential: child order preserved
            c = act[j]
            if inside[j]:
                pa[n_p] = cur[c]
                pw[n_p] = mc[c]
                n_p += 1
            cur[c] = nxt[j]
            if nxt[j] >= 0:
                act[n_next] = c
                n_next += 1
        if n_p > 0:
            _so_level_scatter(pa, pw, n_p, m, S, n_parts)
        n_act = n_next
    return -2 if n_act > 0 else 0


def so_inclusive_numba(m200, r200, pos, parent, mbound, boxsize, max_depth=64):
    """Drop-in for ``halo_mass_histories_saver.so_inclusive_snapshot``, same result bit for bit.
    ``pos`` is (n, 3) and is used in float32, as the reference does."""
    threads = int(os.environ.get("BAQARO_SAVER_NUMBA_THREADS", "16"))
    numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    m = np.asarray(m200, dtype=np.float64).copy()
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    parent = np.ascontiguousarray(parent, dtype=np.int64)
    r2 = np.asarray(r200, dtype=np.float32).astype(np.float64) ** 2
    rc = _so_walk(m, parent, pos, r2, np.ascontiguousarray(mbound), np.float32(boxsize), max_depth,
                  numba.get_num_threads())
    if rc == -1:
        raise RuntimeError("NestedParentTrackId beyond the table: row != TrackId?")
    if rc == -2:
        raise RuntimeError("NestedParentTrackId chain does not terminate (cycle or depth > max_depth)")
    return m
