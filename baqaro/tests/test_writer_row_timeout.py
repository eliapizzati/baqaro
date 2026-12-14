"""ROW-reply waiting honours BAQARO_WRITER_TIMEOUT, not the 1 s poll slice.

Regression for the bug that lost 626 of 2048 training rows in one array task of
the ADAF global run (2026-10-16): `except Exception` around a
`queue.get(timeout=min(remaining, 1.0))` caught the poll's `queue.Empty` and
re-raised it as the fatal "Writer timeout", making the effective deadline 1 s
however large BAQARO_WRITER_TIMEOUT was. Orphaned rows (status=0) were purged by
the next batch's resume, drifting that chunk's Sobol count and permanently
shrinking the pooled intersection.
"""
import queue
import threading
import time

import pytest

from baqaro.emulation.run_training_set import await_row_reply


def test_survives_empty_polls_longer_than_one_second():
    """A reply arriving after ~2 s must be returned, not treated as a timeout."""
    q = queue.Queue()
    threading.Timer(2.0, lambda: q.put(("ROW", "abc", 7))).start()
    t0 = time.time()
    assert await_row_reply(q, "abc", {}, timeout=30.0) == 7
    assert time.time() - t0 >= 2.0          # it really did wait


def test_times_out_only_after_the_real_deadline():
    """With no reply at all it raises, but no sooner than `timeout`."""
    q = queue.Queue()
    t0 = time.time()
    with pytest.raises(RuntimeError, match="Writer timeout"):
        await_row_reply(q, "abc", {}, timeout=2.5)
    assert time.time() - t0 >= 2.5


def test_parks_out_of_order_replies_and_reuses_them():
    """Replies for other run_ids are kept, not dropped, and need no re-wait."""
    q = queue.Queue()
    parked = {}
    q.put(("ROW", "other", 1))
    q.put(("ROW", "mine", 2))
    assert await_row_reply(q, "mine", parked, timeout=5.0) == 2
    assert parked == {"other": 1}
    t0 = time.time()
    assert await_row_reply(q, "other", parked, timeout=5.0) == 1   # from the park
    assert time.time() - t0 < 0.5
    assert parked == {}


def test_unexpected_tag_is_fatal():
    q = queue.Queue()
    q.put(("NOPE", "abc", 0))
    with pytest.raises(RuntimeError, match="Unexpected writer tag"):
        await_row_reply(q, "abc", {}, timeout=5.0)
