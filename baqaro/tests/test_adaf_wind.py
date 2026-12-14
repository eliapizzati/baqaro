"""
ADAF "wind" mass budget (``adaf_mass_budget="wind"`` / ``BAQARO_ADAF_MASS_BUDGET=wind``,
2026-10-24) — engine + token gates.

In the default ("consistent") budget the ADAF efficiency eps_eff = eps * eta/eta_crit
enters both the light and the mass growth, (1 - eps_eff). In the wind budget the
energy not radiated leaves in an outflow: the mass growth is the no-ADAF one and only
the light is dimmed. ``evolve_BHs_fast`` runs the kernels with ADAF off and scales
L_bol by min(1, eta/eta_crit) afterwards, using the same pre-drawn normal for eta.

What is locked here:

1. Masses in wind mode are BIT-IDENTICAL to ``adaf_eta_crit=0`` (same seed), in
   Branch A, C and (with the sampler) B-1D / B-2D, constant eps and madau+.
2. ``L_wind == L_off * min(1, eta/eta_crit)``, eta recovered from lambda_off (exact
   for constant eps; a dense inversion of the monotonic lambda(eta) under madau+),
   and the regime is populated (the test discriminates).
3. The consistent budget grows masses more than the wind budget (it is a different
   model), and the prange / joblib paths equal the serial path.
4. Invalid budgets raise; the token is ``_adaf{eta}wind``; ``wind`` without ADAF
   raises; the producers that do not implement it refuse it.

The sampler-free tests always run; the Branch B tests need the sampler npz.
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


def _run(tf, n_steps, model, var_sigma=False, seed=11, **extra):
    from baqaro.core_functions.bh_accretion_fast import evolve_BHs_fast
    kw = dict(parallelize=False, use_parallel_kernel=False)
    kw.update(extra)
    M, L = evolve_BHs_fast(tf, _m0(), DT, _erdf(seed, var_sigma), rad_efficiency=EPS0,
                           rad_efficiency_model=model, n_steps=n_steps,
                           log_halo_rates_array=LOG_RATES, fw_p_threshold=0.0,
                           growth_max=6.21, **kw)
    return np.asarray(M, dtype=np.float64).copy(), np.asarray(L, dtype=np.float64).copy()


def _eta_from_lambda(lam, model):
    if model == "constant":
        return lam
    from baqaro.core_functions.bh_accretion import get_madau_efficiency_epsilon
    grid = 10 ** np.linspace(-14, 6, 400_001)
    lg = grid * get_madau_efficiency_epsilon(grid, EPS0) / EPS0
    assert np.all(np.diff(lg) > 0)
    out = np.zeros_like(lam)
    pos = lam > 0
    out[pos] = 10 ** np.interp(np.log10(lam[pos]), np.log10(lg), np.log10(grid))
    return out


def _check_wind(tf, n_steps, model, var_sigma=False):
    label = f"n={n_steps} {model} var_sigma={var_sigma}"
    M_off, L_off = _run(tf, n_steps, model, var_sigma, adaf_eta_crit=0.0)
    M_w, L_w = _run(tf, n_steps, model, var_sigma, adaf_eta_crit=ETA_CRIT, adaf_mass_budget="wind")
    M_c, _ = _run(tf, n_steps, model, var_sigma, adaf_eta_crit=ETA_CRIT)
    assert np.array_equal(M_w, M_off), f"{label}: wind-mode masses differ from ADAF off"
    assert np.all(M_c >= M_w * (1 - 1e-6)) and np.any(M_c > M_w), \
        f"{label}: the consistent budget should grow some masses more than the wind budget"
    ok = L_off > 0
    eta = _eta_from_lambda(L_off[ok] / (M_off[ok] * CSI), model)
    fac = np.minimum(1.0, eta / ETA_CRIT)
    tol = 1e-6 if model == "constant" else 2e-5
    np.testing.assert_allclose(L_w[ok], L_off[ok] * fac, rtol=tol, atol=0.0,
                               err_msg=f"{label}: L_wind != L_off * min(1, eta/eta_crit)")
    assert np.all(L_w[~ok] == 0.0)
    frac = float(np.mean(fac < 1.0))
    assert 0.05 < frac < 0.95, f"{label}: ADAF regime fraction {frac:.3f}, not discriminating"


@pytest.mark.parametrize("n_steps", [3, 0])            # Branch A, Branch C
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_wind_masses_unchanged_light_dimmed(n_steps, model):
    _check_wind(None, n_steps, model)


def test_consistent_default_unchanged():
    """adaf_mass_budget defaults to "consistent": omitting it is bit-identical."""
    M1, L1 = _run(None, 3, "madau+", adaf_eta_crit=ETA_CRIT)
    M2, L2 = _run(None, 3, "madau+", adaf_eta_crit=ETA_CRIT, adaf_mass_budget="consistent")
    assert np.array_equal(M1, M2) and np.array_equal(L1, L2)


def test_wind_without_adaf_is_noop():
    M1, L1 = _run(None, 3, "madau+", adaf_eta_crit=0.0)
    M2, L2 = _run(None, 3, "madau+", adaf_eta_crit=0.0, adaf_mass_budget="wind")
    assert np.array_equal(M1, M2) and np.array_equal(L1, L2)


@pytest.mark.parametrize("n_steps", [3, 0])
def test_wind_prange_and_joblib_agree_with_serial(n_steps):
    out = {}
    for mode, kw in (("serial", dict(parallelize=False, use_parallel_kernel=False)),
                     ("prange", dict(parallelize=False, use_parallel_kernel=True)),
                     ("joblib", dict(parallelize=True, num_workers=4, use_parallel_kernel=False))):
        out[mode] = _run(None, n_steps, "madau+", adaf_eta_crit=ETA_CRIT,
                         adaf_mass_budget="wind", **kw)
    for mode in ("prange", "joblib"):
        assert np.array_equal(out[mode][0], out["serial"][0]), mode
        assert np.array_equal(out[mode][1], out["serial"][1]), mode


def test_engine_rejects_unknown_budget():
    with pytest.raises(ValueError):
        _run(None, 3, "madau+", adaf_eta_crit=ETA_CRIT, adaf_mass_budget="outflow")


# ----------------------------------------------------------------------------
# tokens + env parse + refusals
# ----------------------------------------------------------------------------
def test_env_parse_tokens_and_refusal(monkeypatch):
    from baqaro.utils import sim_config as sc
    monkeypatch.delenv("BAQARO_ADAF_MASS_BUDGET", raising=False)
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0.03")
    assert sc.adaf_mass_budget_from_env() == sc.FIDUCIAL_ADAF_MASS_BUDGET == "wind"   # the fiducial (2026-10-25 flip)
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "consistent")
    assert sc.adaf_mass_budget_from_env() == "consistent"
    assert sc.adaf_suffix() == "_adaf0.03"
    base = sc.growth_feff_suffix()
    sc.refuse_adaf_wind("x")                                   # consistent: no-op

    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "wind")
    assert sc.adaf_mass_budget_from_env() == "wind"
    assert sc.adaf_suffix() == "_adaf0.03wind"
    assert sc.growth_feff_suffix() == base + "wind"            # last token
    assert sc.adaf_suffix(0.03, "consistent") == "_adaf0.03"
    with pytest.raises(NotImplementedError):
        sc.refuse_adaf_wind("main_training")

    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0")
    with pytest.raises(ValueError):                            # wind needs ADAF on
        sc.adaf_suffix()
    sc.refuse_adaf_wind("x")                                   # ADAF off: nothing to refuse

    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "outflow")
    with pytest.raises(ValueError):
        sc.adaf_mass_budget_from_env()


def _import_chunked():
    # main_evolution_chunked sets NUMBA_NUM_THREADS at import; leaving it in the env
    # makes a later numba config reload (the sampler load in the Branch B tests)
    # clash with the threads already launched. Restore it.
    prev = os.environ.get("NUMBA_NUM_THREADS")
    from baqaro.core_functions import main_evolution_chunked as mec
    if prev is None:
        os.environ.pop("NUMBA_NUM_THREADS", None)
    else:
        os.environ["NUMBA_NUM_THREADS"] = prev
    return mec


def test_chunked_identity_carries_wind_token(monkeypatch):
    """The multinode driver (ported 2026-10-25) names and runs the wind budget."""
    mec = _import_chunked()
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0.03")
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "wind")
    monkeypatch.setenv("BAQARO_BESTFIT_NAME", "")   # explicit none: unset now means the fiducial (2026-11-06)
    ident = mec.resolve_identity()
    assert ident["adaf_mass_budget"] == "wind"
    nf = mec.make_name_file(ident, chunk_id=0, n_chunks=1)
    assert nf.endswith("_feffcorr_adaf0.03wind") or "_adaf0.03wind" in nf
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "consistent")
    ident_c = mec.resolve_identity()
    nf_c = mec.make_name_file(ident_c, chunk_id=0, n_chunks=1)
    assert nf == nf_c + "wind"


def test_chunked_wind_masses_equal_off_light_dimmed():
    """evolve_chunk under the wind budget: every catalogued BH mass is bit-identical
    to the ADAF-OFF run (same seed, same halos), L_bol <= the off run everywhere and
    strictly below for some object; the consistent budget moves the masses."""
    _import_chunked()   # NUMBA_NUM_THREADS bookkeeping
    from baqaro.tests.test_evolution_chunked import make_sim, _stats_cfg, _run_chunk
    from numpy.random import default_rng

    sim = make_sim()
    # unit specific rates -> log rate 0 -> median eta 10^-0.8 with sigma 0.5, so a
    # fair fraction of the draws sits below eta_crit = 0.3 and growth is ~x1.5 per snap
    sim["cold"] = np.full_like(sim["cold"], 1.0)
    cfg = _stats_cfg()
    snaps = [sim["n_snap"] - 1]

    def run(adaf, budget):
        erdf = _erdf(seed=5)
        erdf.rng = default_rng(123)
        # dt = 0.1 Gyr, tau = 50 Myr -> n_steps = 2 -> Branch A (no table needed)
        _, cat = _run_chunk(sim, chunk_id=0, n_chunks=1, snapshots_to_save=snaps,
                            anchors=snaps, cfg=cfg, accretion_on=True, erdf=erdf,
                            rng_run=default_rng(0), time_step_for_accretion=50.0,
                            rad_efficiency_model="madau+", logfseed=-3.0,
                            adaf_eta_crit=adaf, adaf_mass_budget=budget)
        c = cat[snaps[-1]]
        order = np.argsort(c["track_id"])
        return c["M_BH"][order], c["Lbol"][order]

    m_off, l_off = run(0.0, "consistent")
    m_wind, l_wind = run(0.3, "wind")
    m_con, _ = run(0.3, "consistent")
    assert m_off.size > 0
    np.testing.assert_array_equal(m_wind, m_off)
    assert np.all(l_wind <= l_off * (1 + 1e-6))
    assert np.any(l_wind < l_off * (1 - 1e-6))
    assert not np.array_equal(m_con, m_off)


@pytest.mark.parametrize("model", ["constant", "madau+"])
@pytest.mark.parametrize("cap_mode", ["freeze", "clipboost"])
def test_full_history_wind_masses_equal_off_light_dimmed(model, cap_mode):
    """Full-history engine (ported 2026-10-25): under the wind budget the mass and
    eta_eff histories are bit-identical to ADAF off and every sub-step luminosity is
    L_off * min(1, eta_eff/eta_crit) exactly; the consistent budget moves the masses."""
    from baqaro.core_functions.bh_accretion import evolve_BHs_full_history
    n = 2000
    eta_crit = 0.3
    kw = dict(rad_efficiency=EPS0, rad_efficiency_model=model, n_steps=20,
              log_halo_rates_array=LOG_RATES[:n], parallelize=False, growth_max=1.0,
              cap_mode=cap_mode, cap_f=8.0)
    M0 = _m0()[:n]
    Mh0, L0, eta0 = evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), **kw)
    Mhw, Lw, etaw = evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), adaf_eta_crit=eta_crit,
                                            adaf_mass_budget="wind", **kw)
    Mhc, _, _ = evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), adaf_eta_crit=eta_crit,
                                        adaf_mass_budget="consistent", **kw)
    np.testing.assert_array_equal(Mhw, Mh0)
    np.testing.assert_array_equal(etaw, eta0)
    expect = np.minimum(L0 * np.minimum(1.0, eta0 / eta_crit), 1e20)
    np.testing.assert_allclose(Lw, expect, rtol=1e-12, atol=0.0)
    # the regime must actually bite somewhere and not everywhere (eta0 is the
    # EFFECTIVE eta, small under the tight cap used here)
    assert np.any((eta0 < eta_crit) & (eta0 > 0)) and np.any(eta0 > eta_crit)
    assert not np.array_equal(Mhc, Mh0)
    with pytest.raises(ValueError):
        evolve_BHs_full_history(None, M0.copy(), DT, _erdf(5), adaf_eta_crit=eta_crit,
                                adaf_mass_budget="advect", **kw)


def test_training_run_one_model_wind():
    """run_single_model.run_one_model (ported 2026-10-25): with config["adaf_mass_budget"]
    = "wind" the BHMF rows are bit-identical to ADAF off while the QLF rows are not;
    the consistent budget moves the BHMF."""
    from baqaro.emulation.run_single_model import run_one_model
    from baqaro.tests.test_dead_bh_retirement import _build_config

    def run(**adaf):
        cfg = _build_config()
        cfg.update(accretion_on=True, time_step_for_accretion=50.0,   # dt 0.1 Gyr -> 2 sub-steps
                   rad_efficiency_model="madau+", logfseed=-3.0,
                   halo_specific_cold_accretion_rates_all=np.ones_like(cfg["halo_masses_all"]),
                   bhmf_bins=10.0 ** np.linspace(0.0, 16.0, 1601),   # 0.01 dex
                   qlf_bins=10.0 ** np.linspace(0.0, 20.0, 2001), n_lbins=2000,
                   cerdf_bins=np.linspace(-5.0, 2.0, 1601), qhmf_bins=10.0 ** np.linspace(0.0, 16.0, 1601),
                   n_mbins=1600)
        cfg.update(adaf)
        return run_one_model(np.array([]), cfg)

    # eta_crit above essentially every draw (median eta 0.1): the consistent budget
    # then changes every BH's growth, the wind budget none.
    off = run()
    wind = run(adaf_eta_crit=3.0, adaf_mass_budget="wind")
    con = run(adaf_eta_crit=3.0)
    np.testing.assert_array_equal(wind["log_bhmfs"], off["log_bhmfs"])
    assert not np.array_equal(wind["log_qlfs"], off["log_qlfs"])
    assert not np.array_equal(con["log_bhmfs"], off["log_bhmfs"])


# The DRW lightcurve generator's wind tests live with the generator (2026-11-04),
# which this gate does not import.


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


@pytest.mark.parametrize("var_sigma", [False, True])        # B-1D / B-2D kernels
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_branch_b_wind(var_sigma, model):
    _check_wind(_load_tf(), 50, model, var_sigma=var_sigma)
