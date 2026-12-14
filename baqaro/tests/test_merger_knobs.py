"""Gates for core_functions.merger_knobs (BAQARO_MERGER_FRACTION / _QMIN / _GW_LOSS)."""

import numpy as np
import pytest

from baqaro.core_functions.merger_knobs import (
    apply_merger_knobs, gw_mass_loss_fraction, merger_knob_suffix,
    merger_knobs_active, read_merger_knobs_from_env,
)


def _pairs():
    src = np.array([1e6, 1e7, 1e8, 5e7, 2e6, 0.0], dtype=np.float64)
    dst = np.array([1e8, 1e8, 1e8, 0.0, 2e6, 1e7], dtype=np.float64)   # q = .01, .1, 1, (seed), 1, (no src)
    return src, dst


def test_defaults_are_identity():
    src, dst = _pairs()
    keep, dep, st = apply_merger_knobs(src, dst)
    assert keep.all() and np.array_equal(dep, src)
    assert st["n_binary"] == 4 and st["mass_dropped"] == 0.0 and st["mass_gw_lost"] == 0.0
    assert not merger_knobs_active() and merger_knob_suffix() == ""


def test_qmin_drops_only_minor_binaries():
    src, dst = _pairs()
    keep, dep, st = apply_merger_knobs(src, dst, q_min=0.05)
    # q=0.01 dropped; q=0.1, q=1 kept; the seed deposit (dst=0) and the 0-mass src untouched.
    assert keep.tolist() == [False, True, True, True, True, True]
    assert dep[0] == 0.0 and dep[1] == src[1] and dep[3] == src[3]
    assert st["n_dropped_qmin"] == 1 and st["mass_dropped"] == src[0]


def test_fraction_is_bernoulli_on_binaries_only_and_reproducible():
    rng1 = np.random.default_rng(3); rng2 = np.random.default_rng(3)
    src = np.full(20000, 1e7); dst = np.full(20000, 1e8)
    dst[:1000] = 0.0                                   # seed deposits: never dropped
    keep1, dep1, st1 = apply_merger_knobs(src, dst, fraction=0.3, rng=rng1)
    keep2, _, _ = apply_merger_knobs(src, dst, fraction=0.3, rng=rng2)
    assert np.array_equal(keep1, keep2)
    assert keep1[:1000].all()
    frac = keep1[1000:].mean()
    assert abs(frac - 0.3) < 0.02
    assert st1["n_dropped_fraction"] == int((~keep1).sum())
    with pytest.raises(ValueError):
        apply_merger_knobs(src, dst, fraction=0.3)


def test_gw_loss_matches_tichy_marronetti():
    # equal mass: eta = 1/4 -> 0.2/4 + 0.208/16 = 0.063 of the total mass
    assert abs(gw_mass_loss_fraction(1.0) - 0.063) < 1e-12
    src = np.array([1e8, 1e6]); dst = np.array([1e8, 1e8])
    keep, dep, st = apply_merger_knobs(src, dst, gw_loss=1.0)
    assert keep.all()
    assert abs(dep[0] - (1e8 - 0.063 * 2e8)) < 1e-3
    q = 1e-2; eta = q / (1 + q) ** 2
    expect_loss = (0.2 * eta + 0.208 * eta ** 2) * (1e6 + 1e8)
    assert abs((src[1] - dep[1]) - expect_loss) < 1e-3
    assert abs(st["mass_gw_lost"] - (0.063 * 2e8 + expect_loss)) < 1e-2
    # a scale of 2 doubles it; a seed deposit never loses mass
    _, dep2, _ = apply_merger_knobs(src, dst, gw_loss=2.0)
    assert abs((src[0] - dep2[0]) - 2 * 0.063 * 2e8) < 1e-3
    _, dep3, _ = apply_merger_knobs(np.array([1e7]), np.array([0.0]), gw_loss=1.0)
    assert dep3[0] == 1e7


def test_suffix_and_env(monkeypatch):
    assert merger_knob_suffix(0.5, 0.1, 1.0) == "_fmrg0.5_qmin0.1_gwloss1"
    monkeypatch.setenv("BAQARO_MERGER_FRACTION", "0.25")
    monkeypatch.setenv("BAQARO_MERGER_QMIN", "0.05")
    monkeypatch.setenv("BAQARO_MERGER_GW_LOSS", "1")
    assert tuple(read_merger_knobs_from_env())[:3] == (0.25, 0.05, 1.0)
    assert merger_knobs_active(*read_merger_knobs_from_env())
    monkeypatch.setenv("BAQARO_MERGER_FRACTION", "0")
    with pytest.raises(ValueError):
        read_merger_knobs_from_env()


def test_fq_completion_is_mass_ratio_dependent_and_reproducible():
    from baqaro.core_functions.merger_knobs import (
        apply_merger_knobs, completion_probability_fq, MergerKnobs, merger_knob_suffix, merger_knobs_active,
    )
    q = np.array([0.01, 0.1, 0.3, 1.0])
    f = completion_probability_fq(q, 0.3, 1.0)
    assert np.allclose(f, [1 / 30, 1 / 3, 1.0, 1.0])
    assert np.all(completion_probability_fq(q, 0.0, 1.0) == 1.0)
    # equal-mass pairs always complete, tiny-q pairs almost never
    n = 20000
    src = np.full(n, 1e6); dst = np.concatenate([np.full(n // 2, 1e6), np.full(n // 2, 1e9)])   # q = 1 and 1e-3
    rng = np.random.default_rng(3)
    keep, dep, st = apply_merger_knobs(src, dst, fq=(0.3, 1.0), rng=rng)
    assert keep[: n // 2].all()
    frac_minor = keep[n // 2:].mean()
    assert abs(frac_minor - 1e-3 / 0.3) < 0.01
    assert st["n_dropped_fq"] == int((~keep).sum()) and st["mass_dropped"] == 1e6 * st["n_dropped_fq"]
    keep2, _, _ = apply_merger_knobs(src, dst, fq=(0.3, 1.0), rng=np.random.default_rng(3))
    assert np.array_equal(keep, keep2)
    with pytest.raises(ValueError):
        apply_merger_knobs(src, dst, fq=(0.3, 1.0), rng=None)
    k = MergerKnobs(1.0, 0.0, 0.0, 0.3, 2.0)
    assert k.fq == (0.3, 2.0) and merger_knobs_active(*k) and merger_knob_suffix(*k) == "_fq0.3g2"
    assert MergerKnobs(*(1.0, 0.0, 0.0)) == MergerKnobs()      # 3-tuples still accepted
    assert not merger_knobs_active(*MergerKnobs())


def test_fq_env_round_trip(monkeypatch):
    from baqaro.core_functions.merger_knobs import read_merger_knobs_from_env
    monkeypatch.setenv("BAQARO_MERGER_FQ_Q0", "0.25"); monkeypatch.setenv("BAQARO_MERGER_FQ_GAMMA", "1.5")
    k = read_merger_knobs_from_env()
    assert k.fq == (0.25, 1.5) and k.fraction == 1.0
    monkeypatch.setenv("BAQARO_MERGER_FQ_Q0", "1.5")
    with pytest.raises(ValueError):
        read_merger_knobs_from_env()
