"""The saver's jump rule (BAQARO_RATE_RATIO_MAX / ``jump_correction``): the mass a halo track
gains in a step where LastMaxMass grows by >= X is booked as acquired, not accreted.

Gates: off = the historical formula bit for bit; ``find_jump_tracks`` finds exactly the jump
steps and their acquired mass; on, every window that does not straddle a jump is bit-identical
(all other tracks, and the jump track outside the jump) and the straddling windows equal the
reference formula on the window's acquired-mass-corrected base mass, for all three arrays.
Synthetic (n_snap x n_halo) histories; sampler-free, always runs."""
import os

import numpy as np
import pytest

from baqaro.core_functions.halo_mass_histories_saver import (
    find_jump_tracks, get_accretion_rates, get_specific_accretion_rates,
    get_specific_cold_accretion_rates, get_cold_accretion_fraction)

MASS_UNITS = 1e7


def _histories():
    # 7 snapshots x 6 halos (code units): halo 2 jumps x40 at snapshot 3, halo 4 jumps x12 at
    # snapshot 5 then again x15 at snapshot 6 (two jumps); the rest grow by < x3 per step
    M = np.array([
        [10., 20., 2.5, 50., 3.0, 0.0],
        [12., 24., 2.6, 55., 3.3, 0.0],
        [14., 30., 2.7, 60., 3.6, 7.0],
        [16., 38., 108., 66., 4.0, 8.0],      # halo 2: 2.7 -> 108 (x40)
        [18., 45., 120., 70., 4.4, 9.5],
        [20., 50., 130., 75., 52.8, 11.0],    # halo 4: 4.4 -> 52.8 (x12)
        [22., 55., 140., 80., 792., 12.0],    # halo 4: 52.8 -> 792 (x15)
    ], dtype=np.float32)
    src = np.array([-1, 0, 1, 1, 2, 3, 4])    # windows of 1, 1, 2, 2, 2, 2 snapshots
    dts = np.array([0.0, 0.1, 0.1, 0.25, 0.3, 0.3, 0.3])
    z = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    return M, src, dts, z


def _run_all(M, src, dts, z, tmp_path, jump_correction):
    tag = "on" if jump_correction is not None else "off"
    r = get_accretion_rates(M, src, dts, str(tmp_path / f"rate_{tag}.npy"), jump_correction=jump_correction)
    s = get_specific_accretion_rates(M, src, dts, str(tmp_path / f"spec_{tag}.npy"), jump_correction=jump_correction)
    c = get_specific_cold_accretion_rates(M, src, dts, z, MASS_UNITS, str(tmp_path / f"cold_{tag}.npy"), jump_correction=jump_correction)
    return np.array(r), np.array(s), np.array(c)


def _reference(M, src, dts, z, C=None):
    """The formulae written out plainly (float32 like the saver), with an optional acquired-mass base."""
    n, m = M.shape
    rate = np.zeros((n, m), np.float32); spec = np.zeros_like(rate); cold = np.zeros_like(rate)
    for i in range(n):
        s_, dt = src[i], dts[i]
        if s_ == -1 or dt <= 0:
            continue
        Mc = M[i].astype(np.float32)
        Mp = M[s_].astype(np.float32) if C is None else (M[s_].astype(np.float64) + (C[i] - C[s_])).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate[i] = np.nan_to_num((Mc - Mp) / dt)
            sp = np.where(Mp > 0, (Mc - Mp) / dt / Mp, 0.0).astype(np.float32)
        spec[i] = sp
        cold[i] = (sp * get_cold_accretion_fraction(Mc, z[i], MASS_UNITS)).astype(np.float32)
    return rate, spec, cold


def test_off_is_the_historical_formula(tmp_path):
    M, src, dts, z = _histories()
    got = _run_all(M, src, dts, z, tmp_path, None)
    for g, r in zip(got, _reference(M, src, dts, z)):
        np.testing.assert_allclose(g, r, rtol=3e-7)                # float32 evaluation order


def test_find_jump_tracks():
    M, src, dts, z = _histories()
    ids, C = find_jump_tracks(M, 10.0, chunk=4)                  # chunking across the halo axis
    np.testing.assert_array_equal(ids, [2, 4])
    exp2 = np.array([0, 0, 0, 108 - 2.7, 108 - 2.7, 108 - 2.7, 108 - 2.7])
    exp4 = np.array([0, 0, 0, 0, 0, 52.8 - 4.4, (52.8 - 4.4) + (792 - 52.8)])
    np.testing.assert_allclose(C[:, 0], exp2, rtol=1e-6); np.testing.assert_allclose(C[:, 1], exp4, rtol=1e-6)
    ids_none, C_none = find_jump_tracks(M, 1e6)
    assert ids_none.size == 0 and C_none.shape == (7, 0)


def test_on_changes_only_the_straddling_windows(tmp_path):
    M, src, dts, z = _histories()
    jc = find_jump_tracks(M, 10.0)
    off = _run_all(M, src, dts, z, tmp_path, None)
    on = _run_all(M, src, dts, z, tmp_path, jc)
    ids, C = jc
    full = np.zeros(M.shape); full[:, ids] = C
    ref = _reference(M, src, dts, z, C=full)
    straddle = np.zeros(M.shape, bool)
    for i in range(M.shape[0]):
        if src[i] >= 0:
            straddle[i] = full[i] - full[src[i]] > 0
    assert straddle.sum() == 2 + 2                                 # halo 2: rows 3,4 (windows 1->3, 2->4); halo 4: rows 5,6 (3->5, 4->6)
    for g_on, g_off, r in zip(on, off, ref):
        np.testing.assert_array_equal(g_on[~straddle], g_off[~straddle])    # everything else bit-identical
        np.testing.assert_allclose(g_on[straddle], r[straddle], rtol=3e-7)  # the straddling windows: the corrected formula
    # the corrected windows no longer carry the jump: the acquired mass is out of the growth
    _, spec_on, _ = on
    base3 = 2.6 + (108 - 2.7)                                      # window 1->3: M[1] plus the mass acquired at step 3
    assert spec_on[3, 2] == pytest.approx((108 - base3) / 0.25 / base3, rel=2e-3)   # float32 cancellation             # only the 2.6 -> 2.7 growth is left
    base4 = 2.7 + (108 - 2.7)                                      # window 2->4
    assert spec_on[4, 2] == pytest.approx((120 - base4) / 0.3 / base4, rel=2e-3)              # the later window: real growth only
    base5 = 4.0 + (52.8 - 4.4)                                     # window 3->5 of halo 4: the 4.0 -> 4.4 growth is real
    assert spec_on[5, 4] == pytest.approx((52.8 - base5) / 0.3 / base5, rel=2e-3)
    assert spec_on[6, 4] == 0.0                                    # window 4->6 holds both jumps and nothing else


def test_empty_correction_is_a_no_op(tmp_path):
    M, src, dts, z = _histories()
    jc = (np.zeros(0, np.int64), np.zeros((7, 0)))
    for g, r in zip(_run_all(M, src, dts, z, tmp_path, jc), _run_all(M, src, dts, z, tmp_path, None)):
        np.testing.assert_array_equal(g, r)
