"""
ADAF (radiatively inefficient) luminosity regime — engine + token gates.
=========================================================================

Habouzit+22 (Sec. 2.2, after Churazov+05): below a critical Eddington ratio the
efficiency falls as ``eps_eff = eps * eta / eta_crit``. Since the consistent
budget (2026-10-13) that efficiency enters BOTH the light
(``L = M eta eps_eff/eps0 L_Edd``) and the mass growth (``(1 - eps_eff)``), so
under the regime masses can only grow. Wired into both engines as
``adaf_eta_crit`` (default 0.0 = off) and into the drivers via
``BAQARO_ADAF_ETA_CRIT`` (token ``_adaf{eta}``).

What is locked here:

1. ``adaf_eta_crit=0.0`` is a no-op: masses AND luminosities bit-identical to a
   call that omits the argument (both engines, Branch A and C; Branch B with
   the sampler).
2. With ``adaf_eta_crit=0.1`` and the same seed (same eta draws): no mass
   decreases and some grow, and the Eddington ratio of every object obeys
   ``lambda_on == lambda_off * min(1, eta/eta_crit)``, eta recovered from
   lambda_off (exact for constant eps; a dense inversion of the monotonic
   lambda(eta) under madau+). The full-history engine returns eta_eff, so there
   ``L == M eta_eff eps_eff(eta_eff)/eps0 L_Edd`` is checked exactly. The MEAN
   growth of the table path is locked in tests/test_adaf_growth_consistency.py.
3. The ADAF regime is populated in every case (the test discriminates).
4. Invalid eta_crit values raise, in the engine and in the env parse.
5. The filename token: ``adaf_suffix`` / ``growth_feff_suffix`` emit
   ``_adaf{eta}`` only when on, with the ``:g`` rendering of ``_g{cap}``.

The sampler-free tests always run; the Branch B tests need the sampler npz
(skipped only where the sampler npz is absent; since 2026-10-25 no env gate).
"""
import os

import numpy as np
import pytest

import qhtools.utils.natconst as nc

ETA_CRIT = 0.1
EPS0 = 0.1
CSI = 10.0 ** nc.log_csi
SIZE = 20_000
DT = 0.135
LOG_RATES = np.linspace(-1.0, 1.0, SIZE).astype(np.float32)
PARAMS = {"log_eta_mean_0": -0.8, "log_eta_mean_evol": 0.9, "std_0": 0.5}


def _erdf(seed, var_sigma=False):
    from baqaro.core_functions.erdf_core_functions import Erdf
    if var_sigma:
        return Erdf("log_normal_evol_halo_mass_dd", dict(PARAMS, std_evol=0.1),
                    rng=np.random.default_rng(seed))
    return Erdf("log_normal_evol_halo_mass", PARAMS, rng=np.random.default_rng(seed))


def _m0():
    return (np.full(SIZE, 1e6, dtype=np.float32)
            * (10 ** np.linspace(0, 3, SIZE, dtype=np.float32)))


def _run(engine, tf, n_steps, model, var_sigma=False, seed=11, **extra):
    erdf = _erdf(seed, var_sigma)
    if engine == "fast":
        from baqaro.core_functions.bh_accretion_fast import evolve_BHs_fast
        M, L = evolve_BHs_fast(tf, _m0(), DT, erdf, rad_efficiency=EPS0,
                               rad_efficiency_model=model, n_steps=n_steps,
                               log_halo_rates_array=LOG_RATES, parallelize=False,
                               use_parallel_kernel=False, fw_p_threshold=0.0,
                               growth_max=6.21, **extra)
    else:
        from baqaro.core_functions.bh_accretion import evolve_BHs
        M, L = evolve_BHs(tf, _m0(), DT, erdf, rad_efficiency=EPS0,
                          rad_efficiency_model=model, n_steps=n_steps,
                          log_halo_rates_array=LOG_RATES, parallelize=False,
                          growth_max=6.21, **extra)
    return np.asarray(M, dtype=np.float64).copy(), np.asarray(L, dtype=np.float64).copy()


def _eta_from_lambda(lam, model):
    """Invert lambda = eta * eps(eta)/eps0 (identity for constant eps)."""
    if model == "constant":
        return lam
    from baqaro.core_functions.bh_accretion import get_madau_efficiency_epsilon
    grid = 10 ** np.linspace(-14, 6, 400_001)
    lg = grid * get_madau_efficiency_epsilon(grid, EPS0) / EPS0
    assert np.all(np.diff(lg) > 0), "lambda(eta) must be monotonic for the inversion"
    out = np.zeros_like(lam)
    pos = lam > 0
    out[pos] = 10 ** np.interp(np.log10(lam[pos]), np.log10(lg), np.log10(grid))
    return out


def _check_pair(M_off, L_off, M_on, L_on, model, label):
    # (1 - eps_eff) >= (1 - eps) at every sub-step -> no mass can decrease. 1e-6 of
    # slack: the reference engine forms some default growths in float32 and re-derives
    # mu_eff = log10(10**mu) in float32 on its table path, moving a draw by a few ulps.
    assert np.all(M_on >= M_off * (1 - 1e-6)), f"{label}: ADAF lowered a BH mass"
    assert np.any(M_on > M_off), f"{label}: ADAF grew no BH (test not discriminating)"
    ok = (L_off > 0) & (L_on > 0)
    lam_off = L_off[ok] / (M_off[ok] * CSI)
    lam_on = L_on[ok] / (M_on[ok] * CSI)
    eta = _eta_from_lambda(lam_off, model)
    fac = np.minimum(1.0, eta / ETA_CRIT)
    # The kernels form L from the exact float64 m_new and eta; the mass array is
    # float32, so lambda from L/(M*CSI) carries the 2^-24 ~ 6e-8 rounding of M
    # (constant eps). Under madau+ the grid inversion adds ~3e-7.
    tol = 1e-6 if model == "constant" else 2e-5
    np.testing.assert_allclose(lam_on, lam_off * fac, rtol=tol, atol=0.0,
                               err_msg=f"{label}: lambda_on != lambda_off * min(1, eta/eta_crit)")
    frac = float(np.mean(fac < 1.0))
    assert 0.05 < frac < 0.95, f"{label}: ADAF regime fraction {frac:.3f}, test not discriminating"


# ----------------------------------------------------------------------------
# sampler-free: Branch A (n_steps=3) and Branch C (n_steps=0), both engines
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("engine", ["fast", "reference"])
@pytest.mark.parametrize("n_steps", [3, 0])
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_default_is_noop_and_factor_identity(engine, n_steps, model):
    M_ref, L_ref = _run(engine, None, n_steps, model)                      # argument omitted
    M_off, L_off = _run(engine, None, n_steps, model, adaf_eta_crit=0.0)
    assert np.array_equal(M_ref, M_off) and np.array_equal(L_ref, L_off), \
        f"{engine} n={n_steps} {model}: adaf_eta_crit=0.0 is not a no-op"
    M_on, L_on = _run(engine, None, n_steps, model, adaf_eta_crit=ETA_CRIT)
    _check_pair(M_off, L_off, M_on, L_on, model, f"{engine} n={n_steps} {model}")


@pytest.mark.parametrize("engine", ["fast", "reference"])
def test_fast_prange_and_joblib_paths_agree_with_serial(engine):
    """The parallel code paths of the fast engine carry the same argument."""
    if engine == "reference":
        pytest.skip("fast-engine kernel paths only")
    from baqaro.core_functions.bh_accretion_fast import evolve_BHs_fast
    out = {}
    for mode, kw in (("serial", dict(parallelize=False, use_parallel_kernel=False)),
                     ("prange", dict(parallelize=False, use_parallel_kernel=True)),
                     ("joblib", dict(parallelize=True, num_workers=4, use_parallel_kernel=False))):
        M, L = evolve_BHs_fast(None, _m0(), DT, _erdf(3), rad_efficiency=EPS0,
                               rad_efficiency_model="madau+", n_steps=3,
                               log_halo_rates_array=LOG_RATES, fw_p_threshold=0.0,
                               growth_max=6.21, adaf_eta_crit=ETA_CRIT, **kw)
        out[mode] = (np.asarray(M, dtype=np.float64).copy(), np.asarray(L, dtype=np.float64).copy())
    for mode in ("prange", "joblib"):
        assert np.array_equal(out[mode][0], out["serial"][0]), mode
        assert np.array_equal(out[mode][1], out["serial"][1]), mode


@pytest.mark.parametrize("model", ["constant", "madau+"])
@pytest.mark.parametrize("cap_mode", ["freeze", "clipboost"])
def test_full_history_exact_efficiency_on_returned_eta(model, cap_mode):
    """The full-history engine returns eta_eff, so L == M eta_eff eps_eff/eps0 L_Edd is
    checked exactly per sub-step, including the clipboost-rewritten rows (tight cap)."""
    from baqaro.core_functions.bh_accretion import evolve_BHs_full_history
    n = 2000
    kw = dict(rad_efficiency=EPS0, rad_efficiency_model=model, n_steps=20,
              log_halo_rates_array=LOG_RATES[:n], parallelize=False, growth_max=1.0,
              cap_mode=cap_mode, cap_f=8.0)
    M0 = _m0()[:n]
    from baqaro.core_functions.bh_accretion import effective_efficiency
    Mh0, L0, eta0 = evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), **kw)
    Mh1, L1, eta1 = evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), adaf_eta_crit=ETA_CRIT, **kw)
    assert np.all(Mh1 >= Mh0 * (1 - 1e-12)) and np.any(Mh1 > Mh0), "masses only grow"
    eps1 = effective_efficiency(eta1, EPS0, model, ETA_CRIT)
    expect = np.minimum(Mh1 * eta1 * eps1 / EPS0 * CSI, 1e20)
    np.testing.assert_allclose(L1, expect, rtol=1e-12, atol=0.0)
    assert 0.05 < np.mean((eta1 < ETA_CRIT) & (eta1 > 0)) < 0.95


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_engine_rejects_invalid_eta_crit(bad):
    from baqaro.core_functions.bh_accretion_fast import evolve_BHs_fast
    with pytest.raises(ValueError):
        evolve_BHs_fast(None, _m0(), DT, _erdf(1), rad_efficiency=EPS0,
                        rad_efficiency_model="madau+", n_steps=3,
                        log_halo_rates_array=LOG_RATES, parallelize=False,
                        use_parallel_kernel=False, fw_p_threshold=0.0,
                        adaf_eta_crit=bad)


# ----------------------------------------------------------------------------
# tokens + env parse
# ----------------------------------------------------------------------------
def test_env_parse_and_tokens(monkeypatch):
    from baqaro.utils import sim_config as sc
    # the bare default IS the fiducial (ADAF 0.03, wind budget) since the 2026-10-25 flip
    monkeypatch.delenv("BAQARO_ADAF_ETA_CRIT", raising=False)
    monkeypatch.delenv("BAQARO_ADAF_MASS_BUDGET", raising=False)
    assert sc.adaf_eta_crit_from_env() == sc.FIDUCIAL_ADAF_ETA_CRIT == 0.03
    assert sc.adaf_suffix() == "_adaf0.03wind"
    assert sc.growth_feff_suffix().endswith("_feffcorr_adaf0.03wind")
    # the rest of the test exercises the regime switch with the consistent budget
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "consistent")
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0")
    assert sc.adaf_suffix() == ""
    base = sc.growth_feff_suffix()
    assert "_adaf" not in base

    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0.1")
    assert sc.adaf_eta_crit_from_env() == 0.1
    assert sc.adaf_suffix() == "_adaf0.1"
    assert sc.growth_feff_suffix() == base + "_adaf0.1"      # last token, after _feffcorr
    assert sc.adaf_suffix(0.01) == "_adaf0.01"
    assert sc.adaf_suffix(0.0) == ""

    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0")
    assert sc.adaf_suffix() == "" and sc.growth_feff_suffix() == base
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "")      # empty = unset = the fiducial value
    assert sc.adaf_eta_crit_from_env() == sc.FIDUCIAL_ADAF_ETA_CRIT

    for bad in ("-1", "nan", "inf", "abc"):
        monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", bad)
        with pytest.raises(ValueError):
            sc.adaf_eta_crit_from_env()


def test_chunked_name_file_carries_token(monkeypatch):
    """main_evolution_chunked's identity/name builder puts the token in the same
    slot as main_evolution.py (right after _feffcorr, before physics toggles)."""
    from baqaro.core_functions import main_evolution_chunked as mec
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0")          # the bare default is ADAF on (fiducial)
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "consistent")
    monkeypatch.setenv("BAQARO_BESTFIT_NAME", "")   # explicit none: unset now means the fiducial (2026-11-06)
    for k in ("BAQARO_MERGER_ON", "BAQARO_TAU_COH_ZERO", "BAQARO_FORCE_NO_SAMPLER"):
        monkeypatch.delenv(k, raising=False)
    identity = mec.resolve_identity()
    off = mec.make_name_file(identity, 0, 1)
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0.1")
    identity = mec.resolve_identity()
    on = mec.make_name_file(identity, 0, 1)
    assert "_adaf" not in off
    assert on == off.replace("_feffcorr", "_feffcorr_adaf0.1") if "_feffcorr" in off else on.endswith("_adaf0.1")


# ----------------------------------------------------------------------------
# Branch B (transfer table) — needs the sampler npz
# ----------------------------------------------------------------------------
# The sampler tests are gated by _load_tf() alone: load_3d_sampler defaults to
# machine_igm, so a bare `pytest` runs them wherever the npz exists (2026-10-25;
# the old BAQARO_SOURCE_DIR skipif silently skipped them on IGM).


def _load_tf():
    from baqaro.core_functions.fast_lognormal_sampler import load_3d_sampler
    try:
        return load_3d_sampler("Universal_Lognormal_Sampler_final.npz")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"sampler npz unavailable: {e}")


@pytest.mark.parametrize("engine", ["fast", "reference"])
@pytest.mark.parametrize("var_sigma", [False, True])        # B-1D / B-2D kernels
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_branch_b_factor_identity(engine, var_sigma, model):
    tf = _load_tf()
    M_ref, L_ref = _run(engine, tf, 50, model, var_sigma=var_sigma)
    M_off, L_off = _run(engine, tf, 50, model, var_sigma=var_sigma, adaf_eta_crit=0.0)
    assert np.array_equal(M_ref, M_off) and np.array_equal(L_ref, L_off)
    M_on, L_on = _run(engine, tf, 50, model, var_sigma=var_sigma, adaf_eta_crit=ETA_CRIT)
    _check_pair(M_off, L_off, M_on, L_on, model, f"{engine} B var={var_sigma} {model}")
