"""
Tests for the four opt-in likelihood corrections in utils/likelihood_fixes.py.
Every one is OFF by default and the default path must stay bit-identical.

  BAQARO_QLF_X_BARYCENTRE      : QLF bin abscissa at the weighted barycentre
  BAQARO_QLF_NONDET_FROM_EDGE  : non-detection band starts at the top bin edge
  BAQARO_QLF_CONTINUOUS_NOBS   : Poisson bins keep the continuous count
  BAQARO_CORR_CROSS_DATA_EDGES : cross-correlation averaged on the data's bins
  BAQARO_LIKELIHOOD_FIXES      : all four at once (individual vars win)

rebin_data and the precompute functions read the switches at call time, so
those tests use monkeypatch; the QLF loader builds its datasets at import, so
that test runs in a subprocess.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from baqaro.utils import likelihood_fixes as LF


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """The audit-era (pre-2026-10-22) likelihood: every switch off. Since the
    2026-10-25 flip the BARE default is the corrected likelihood, so "clean" here
    means BAQARO_LIKELIHOOD_FIXES=0; the bit-identity tests below compare the two."""
    for var in LF.FIX_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(LF.MASTER_VAR, "0")


# ----------------------------------------------------------------------
# switch resolution
# ----------------------------------------------------------------------
def test_master_zero_is_the_audit_era_likelihood():
    assert LF.active() == []


def test_bare_default_is_the_fiducial_likelihood(monkeypatch):
    monkeypatch.delenv(LF.MASTER_VAR)
    assert LF.LIKELIHOOD_FIXES_DEFAULT is True
    assert LF.active() == list(LF.FIX_VARS)
    monkeypatch.setenv(LF.MASTER_VAR, "maybe")
    with pytest.raises(ValueError):
        LF.active()


def test_master_turns_all_on_and_individual_var_wins(monkeypatch):
    monkeypatch.setenv(LF.MASTER_VAR, "1")
    assert LF.active() == list(LF.FIX_VARS)
    monkeypatch.setenv("BAQARO_QLF_CONTINUOUS_NOBS", "0")
    assert "BAQARO_QLF_CONTINUOUS_NOBS" not in LF.active()
    monkeypatch.setenv(LF.MASTER_VAR, "0")
    monkeypatch.setenv("BAQARO_QLF_X_BARYCENTRE", "1")
    assert LF.active() == ["BAQARO_QLF_X_BARYCENTRE"]


def test_bad_value_and_unknown_var_raise(monkeypatch):
    monkeypatch.setenv("BAQARO_QLF_X_BARYCENTRE", "maybe")
    with pytest.raises(ValueError):
        LF.enabled("BAQARO_QLF_X_BARYCENTRE")
    with pytest.raises(KeyError):
        LF.enabled("BAQARO_NOT_A_FIX")


# ----------------------------------------------------------------------
# BAQARO_QLF_X_BARYCENTRE — rebin_data
# ----------------------------------------------------------------------
def _synthetic_qlf():
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(45.0, 47.8, 60))
    y = -5.0 - 1.2 * (x - 45.0) + rng.normal(0, 0.05, x.size)
    e = rng.uniform(0.02, 0.3, x.size)
    return x, y, e


def test_rebin_default_is_bin_centre(monkeypatch):
    from baqaro.obs_data.qlf_obs_data import rebin_data
    x, y, e = _synthetic_qlf()
    xb, yb, eb, wb, cb = rebin_data(x, y, e, 45.0, 48.5, 0.5, return_widths=True,
                                    return_centers=True)
    np.testing.assert_array_equal(xb, cb)
    # The old 4-tuple return is unchanged.
    xb4, yb4, eb4, wb4 = rebin_data(x, y, e, 45.0, 48.5, 0.5, return_widths=True)
    for a, b in ((xb4, xb), (yb4, yb), (eb4, eb), (wb4, wb)):
        np.testing.assert_array_equal(a, b)


def test_rebin_barycentre(monkeypatch):
    from baqaro.obs_data.qlf_obs_data import rebin_data
    x, y, e = _synthetic_qlf()
    ref = rebin_data(x, y, e, 45.0, 48.5, 0.5, return_widths=True, return_centers=True)
    monkeypatch.setenv("BAQARO_QLF_X_BARYCENTRE", "1")
    xb, yb, eb, wb, cb = rebin_data(x, y, e, 45.0, 48.5, 0.5, return_widths=True,
                                    return_centers=True)
    # Values, errors, widths and centres do not move; only the abscissa does.
    for a, b in zip((yb, eb, wb, cb), ref[1:]):
        np.testing.assert_array_equal(a, b)
    w = 1.0 / e ** 2
    for j, (c, width) in enumerate(zip(cb, wb)):
        lo, hi = c - width / 2, c + width / 2
        m = (x >= lo) & ((x < hi) if j < len(cb) - 1 else (x <= hi))
        assert np.isclose(xb[j], np.sum(x[m] * w[m]) / np.sum(w[m]))
        assert lo <= xb[j] <= hi


_LOADER = textwrap.dedent("""
    import numpy as np
    from baqaro.obs_data import qlf_obs_data as Q
    for k, d in sorted(Q.data_qlf_global_sys_err_binned.items()):
        s = Q.data_qlf_global_binned[k]
        print("Z", k, " ".join(f"{v:.12f}" for v in d.x),
              "|", " ".join(f"{v:.12f}" for v in d.x_center),
              "|", " ".join(f"{v:.12f}" for v in d.dlogL),
              "|", int(np.array_equal(d.x, s.x)))
""")


def _run_loader(env_extra):
    env = {k: v for k, v in os.environ.items()
           if k not in LF.FIX_VARS + (LF.MASTER_VAR,)}
    env[LF.MASTER_VAR] = "0"           # audit-era baseline; an individual var in env_extra wins
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", _LOADER], env=env,
                         capture_output=True, text=True, check=True).stdout
    res = {}
    for line in out.splitlines():
        if line.startswith("Z "):
            head, c, w, same = line[2:].split("|")
            k, *xs = head.split()
            res[k] = (np.array(xs, float), np.array(c.split(), float),
                      np.array(w.split(), float), same.strip() == "1")
    return res


def test_loader_barycentre_keeps_centres_and_stays_inside_bins():
    off = _run_loader({})
    on = _run_loader({"BAQARO_QLF_X_BARYCENTRE": "1"})
    assert off.keys() == on.keys() and len(off) >= 7
    for k in off:
        x0, c0, w0, same0 = off[k]
        x1, c1, w1, same1 = on[k]
        np.testing.assert_array_equal(x0, c0)          # default: x is the centre
        np.testing.assert_array_equal(c1, c0)          # centres do not move
        np.testing.assert_array_equal(w1, w0)
        assert np.all(np.abs(x1 - c1) <= w1 / 2 + 1e-9)
        assert same0 and same1                         # stat and sys sets agree
    # The bright-end bias the correction removes: the top full bins' barycentres
    # sit faint of the centre at z = 2-4.
    for k in ("2.0", "3.0", "4.0"):
        x1, c1, _, _ = on[k]
        assert (x1 - c1)[-2] < -0.05


# ----------------------------------------------------------------------
# BAQARO_QLF_NONDET_FROM_EDGE / BAQARO_QLF_CONTINUOUS_NOBS — Poisson precompute
# ----------------------------------------------------------------------
class _FakeEmulator:
    def __init__(self):
        self.axis_data = {"log_bins": np.round(np.arange(44.0, 49.51, 0.05), 6)}


def _qlf_pair():
    from baqaro.obs_data.qlf_obs_data import Qlf_data
    c = np.array([45.75, 46.25, 46.75, 47.25, 47.61])
    w = np.array([0.5, 0.5, 0.5, 0.5, 0.22])
    x = c - np.array([0.0, 0.01, 0.03, 0.07, 0.04])
    y = np.array([-5.8, -6.4, -7.1, -7.9, -8.6])
    e = np.array([0.02, 0.04, 0.09, 0.2, 0.35])
    stat = Qlf_data(x, y, [e, e], "t", dlogL=w, x_center=c)
    full = Qlf_data(x, y, [e, e], "t", systematic_err=0.3, dlogL=w, x_center=c)
    return full, stat, c, w


def test_poisson_default_band_and_integer_counts():
    from baqaro.inference.likelihoods_and_priors import precompute_qlf_inputs_poisson
    full, stat, c, w = _qlf_pair()
    emu = _FakeEmulator()
    cfg = precompute_qlf_inputs_poisson([full], emu, datas_qlf_stat=[stat])["per_z"][0]
    lb = emu.axis_data["log_bins"]
    # The default band is anchored on the brightest bin's CENTRE (x_center), not on
    # max(x): with the barycentre switch on, x sits 0.06-0.12 dex faint of the centre
    # and would otherwise drag the band along (review M5, 2026-10-25). With the switch
    # off production datasets have x == x_center, so this is the historical band.
    cmax = np.max(c)
    assert cmax > np.max(full.x)          # this fake pair has barycentre-like x
    np.testing.assert_array_equal(cfg["nondet_mask"], (lb > cmax + 0.1) & (lb <= cmax + 1.0))
    assert cfg["N_obs"].dtype.kind == "i"


def test_poisson_default_band_ignores_the_barycentre_shift():
    """Moving x (barycentre on) while x_center is fixed leaves the default band unchanged."""
    from baqaro.inference.likelihoods_and_priors import precompute_qlf_inputs_poisson
    from baqaro.obs_data.qlf_obs_data import Qlf_data
    full, stat, c, w = _qlf_pair()
    emu = _FakeEmulator()
    band_shifted = precompute_qlf_inputs_poisson([full], emu, datas_qlf_stat=[stat])["per_z"][0]["nondet_mask"]
    e = np.array([0.02, 0.04, 0.09, 0.2, 0.35])
    stat_c = Qlf_data(c, full.data, [e, e], "t", dlogL=w, x_center=c)
    full_c = Qlf_data(c, full.data, [e, e], "t", systematic_err=0.3, dlogL=w, x_center=c)
    band_centre = precompute_qlf_inputs_poisson([full_c], emu, datas_qlf_stat=[stat_c])["per_z"][0]["nondet_mask"]
    np.testing.assert_array_equal(band_shifted, band_centre)


def test_poisson_nondet_from_edge(monkeypatch):
    from baqaro.inference.likelihoods_and_priors import precompute_qlf_inputs_poisson
    full, stat, c, w = _qlf_pair()
    emu = _FakeEmulator()
    ref = precompute_qlf_inputs_poisson([full], emu, datas_qlf_stat=[stat])["per_z"][0]
    monkeypatch.setenv("BAQARO_QLF_NONDET_FROM_EDGE", "1")
    cfg = precompute_qlf_inputs_poisson([full], emu, datas_qlf_stat=[stat])["per_z"][0]
    lb = emu.axis_data["log_bins"]
    edge = c[-1] + w[-1] / 2
    np.testing.assert_array_equal(cfg["nondet_mask"], (lb > edge) & (lb <= c[-1] + 1.0))
    assert lb[cfg["nondet_mask"]].min() > edge
    # Only the band moves.
    np.testing.assert_array_equal(cfg["N_obs"], ref["N_obs"])
    assert cfg["V_eff_bright"] == ref["V_eff_bright"]
    # A dataset without bin geometry is refused rather than guessed.
    from baqaro.obs_data.qlf_obs_data import Qlf_data
    bare = Qlf_data(full.x, full.data, full.errs, "bare")
    with pytest.raises(ValueError):
        precompute_qlf_inputs_poisson([bare], emu, datas_qlf_stat=[bare])


def test_poisson_continuous_counts_put_the_optimum_on_the_data(monkeypatch):
    from baqaro.inference import likelihoods_and_priors as L
    full, stat, c, w = _qlf_pair()
    emu = _FakeEmulator()
    monkeypatch.setenv("BAQARO_QLF_CONTINUOUS_NOBS", "1")
    cfg = L.precompute_qlf_inputs_poisson([full], emu, datas_qlf_stat=[stat])["per_z"][0]
    lam_data = 10.0 ** cfg["logPhi_data"] * cfg["V_eff"] * cfg["dlogL_data"]
    np.testing.assert_allclose(cfg["N_obs"], lam_data, rtol=1e-12)
    assert cfg["N_obs"].dtype.kind == "f"
    # Cash term N ln(lam) - lam peaks at lam = N, i.e. at the data, per bin.
    for s in (-0.05, 0.05):
        lam = lam_data * 10 ** s
        ll_s = cfg["N_obs"] * np.log(lam) - lam
        ll_0 = cfg["N_obs"] * np.log(lam_data) - lam_data
        assert np.all(ll_s < ll_0)


# ----------------------------------------------------------------------
# BAQARO_CORR_CROSS_DATA_EDGES — precompute_corr_inputs
# ----------------------------------------------------------------------
def _aspire():
    import copy
    from baqaro.obs_data import corr_obs_data as C
    d = copy.copy(C.data_aspire_cov)
    d.redshift, d.corr_type, d.logM_min, d.logM_max = 6.1, "cross", 10.5, 14.0
    return d


def test_cross_edges_default_and_on(monkeypatch):
    from baqaro.inference.likelihoods_and_priors import precompute_corr_inputs
    d = _aspire()
    ref = precompute_corr_inputs([d])[0]
    monkeypatch.setenv("BAQARO_CORR_CROSS_DATA_EDGES", "1")
    new = precompute_corr_inputs([d])[0]
    lo = d.x - d.xerrs[0]
    hi = d.x + d.xerrs[1]
    np.testing.assert_allclose(new["rpbins"], np.concatenate([lo, hi[-1:]]))
    assert len(new["rpbins"]) == len(d.x) + 1
    assert not np.array_equal(ref["rpbins"], new["rpbins"])
    # The model abscissae are the geometric centres = the data's x.
    rp = new["rpbins"]
    np.testing.assert_allclose(10 ** (0.5 * (np.log10(rp[:-1]) + np.log10(rp[1:]))), d.x)
    for k in ("log_m_axis", "rbins", "mf_fit", "triangle_fit"):
        np.testing.assert_array_equal(new[k], ref[k])


def test_auto_datasets_untouched_by_cross_edges(monkeypatch):
    import copy
    from baqaro.inference.likelihoods_and_priors import precompute_corr_inputs
    from baqaro.obs_data import corr_obs_data as C
    d = copy.copy(C.data_ef_ext_restricted)
    d.redshift, d.corr_type, d.logM_min, d.logM_max = 2.5, "auto", 11.5, 14.5
    ref = precompute_corr_inputs([d])[0]
    monkeypatch.setenv("BAQARO_CORR_CROSS_DATA_EDGES", "1")
    new = precompute_corr_inputs([d])[0]
    np.testing.assert_array_equal(new["rpbins"], ref["rpbins"])
