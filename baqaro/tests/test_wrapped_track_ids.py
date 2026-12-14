"""Gates for the 32-bit SinkTrackId wrap of the 10k catalogue (2026-09-05).

HBT-HERONS stores sink targets >= 2^31 as id - 2^32. ``unwrap_track_ids``
restores them; ``classify_orphans`` and ``get_merger_trees`` apply it, and the
forward drivers refuse merger trees that still carry wrapped targets.
"""

import numpy as np
import pytest

from baqaro.core_functions.orphan_classification import (
    unwrap_track_ids, classify_orphans, INT32_WRAP,
)


def test_unwrap_restores_large_ids_and_keeps_minus_one():
    n = 3_000_000_000
    big = np.array([2 ** 31 + 5, 2_999_999_999], dtype=np.int64)
    wrapped = np.array([-1, 7, big[0] - INT32_WRAP, big[1] - INT32_WRAP, 42], dtype=np.int64)
    out, n_w = unwrap_track_ids(wrapped, n, "SinkTrackId")
    assert n_w == 2
    assert out.tolist() == [-1, 7, int(big[0]), int(big[1]), 42]
    clean = np.array([-1, 3, 9], dtype=np.int64)
    same, n0 = unwrap_track_ids(clean, n)
    assert n0 == 0 and same is clean                       # no copy when nothing is wrapped
    with pytest.raises(ValueError):
        unwrap_track_ids(np.array([-5], dtype=np.int64), n_tracks=10)   # -5 + 2^32 is not a valid id


def test_classify_orphans_unwraps_sink_targets():
    n = 6
    sink = np.array([-1, -1, 3 - INT32_WRAP + 0, -1, -1, -1], dtype=np.int64)   # row 2 sinks into 3, stored wrapped
    sink[2] = 3 - INT32_WRAP
    desc = np.array([-1, 4, -1, -1, -1, -1], dtype=np.int64)
    nest = np.full(n, -1, dtype=np.int64)
    death = np.array([-1, 5, 5, -1, -1, -1], dtype=np.int64)
    snap_sink = np.array([-1, -1, 7, -1, -1, -1], dtype=np.int64)
    # n_tracks is tiny here, so the unwrap check must be relaxed: emulate a big box by
    # padding the arrays to a size that admits the unwrapped id.
    cls = classify_orphans("old", sink, desc, nest, death, snap_sink)
    assert cls["target_id"][2] == 3 and cls["sink_mask"][2]
    assert cls["target_id"][1] == 4 and cls["desc_mask"][1]
    assert (cls["target_id"] >= -1).all()
