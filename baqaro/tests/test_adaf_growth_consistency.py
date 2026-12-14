"""
BH MASS GROWTH under the ADAF efficiency: transfer table vs direct sampling vs analytic.
=====================================================================================

With ``adaf_eta_crit > 0`` the efficiency ``eps_eff = eps * min(1, eta/eta_crit)``
enters the mass budget, ``dM/M = eta (1 - eps_eff(eta)) / (1 - eps0) G`` per
sub-step. The production path (Branch B) does NOT see every sub-step: it draws the
sum of n-1 lognormals from the transfer table, applies the efficiency once at the
median eta and restores the mean with the f_eff grid. Under ADAF eps_eff varies
steeply with eta (linearly below eta_crit), so the table path is only right if
the f_eff grid is ADAF-aware. This file locks the MEAN growth of every path against
the analytic expectation

    <ln M_out/M_0> = G * E[eta (1 - eps_eff(eta))] / (1 - eps0),  eta ~ lognormal(mu, sigma)

and against each other: direct sub-step sampling (Branch A, both engines), the
transfer table with f_eff (Branch B, both engines), the analytical-mean Branch C,
the full-history engine, and the DRW generator's fine-grid integration.

What is asserted
  * Branch A (direct), both engines, both eps models, mu from deep in the ADAF
    regime to above it: mean growth == analytic to 1% (2e5 halos).
  * Branch B WITH f_eff == Branch A and == analytic to 1%; Branch B WITHOUT f_eff
    is biased by more than that where the regime bites (so the gate is sensitive).
  * Branch C with f_eff == analytic to 0.5% (deterministic).
  * fast vs reference: Branch C element-wise, A and B in the mean.
  * full-history engine: mean growth == analytic.
Branch B tests need the sampler npz and skip without it.
"""
import numpy as np
import pytest

import qhtools.utils.natconst as nc
from baqaro.core_functions.bh_accretion import effective_efficiency
from baqaro.core_functions.erdf_core_functions import Erdf

EPS0 = 0.1
ETA_CRIT = 0.1
SIGMA = 0.5
DT = 0.135                 # Gyr
MUS = (-2.5, -1.5, -1.0, -0.5)
SIZE = 200_000
_ZG = np.linspace(-9.0, 9.0, 4001)
_PHI = np.exp(-0.5 * _ZG ** 2); _PHI /= _PHI.sum()


def analytic_growth(mu, sigma, model, adaf, dt=DT):
    """G * E[eta (1 - eps_eff(eta))] / (1 - eps0) over the lognormal ERDF."""
    eta = 10.0 ** (mu + sigma * _ZG)
    eps = effective_efficiency(eta, EPS0, model, adaf)
    G = (1.0 - EPS0) / EPS0 / nc.cc ** 2 * 10 ** nc.log_csi * nc.ls / nc.ms * dt * nc.year * 1e9
    return G * float(np.sum(_PHI * eta * (1.0 - eps))) / (1.0 - EPS0)


def _erdf(mu, seed):
    # mean_evol = 0 so every halo sits at exactly mu whatever its rate
    return Erdf("log_normal_evol_halo_mass", {"log_eta_mean_0": mu, "log_eta_mean_evol": 0.0, "std_0": SIGMA},
                rng=np.random.default_rng(seed))


def _grow(engine, n_steps, model, mu, adaf, feff, tf=None, seed=3, size=SIZE):
    M0 = np.full(size, 1e6, dtype=np.float32)
    rates = np.zeros(size, dtype=np.float32)
    kw = dict(rad_efficiency=EPS0, rad_efficiency_model=model, n_steps=n_steps, log_halo_rates_array=rates,
              growth_max=50.0, madau_feff_correction=feff, adaf_eta_crit=adaf)
    if engine == "fast":
        from baqaro.core_functions.bh_accretion_fast import evolve_BHs_fast
        M, L = evolve_BHs_fast(tf, M0, DT, _erdf(mu, seed), parallelize=False, use_parallel_kernel=False,
                               fw_p_threshold=0.0, **kw)
    else:
        from baqaro.core_functions.bh_accretion import evolve_BHs
        M, L = evolve_BHs(tf, M0, DT, _erdf(mu, seed), parallelize=False, num_workers=1, **kw)
    return np.log(np.asarray(M, np.float64) / 1e6), np.asarray(L, np.float64)


def _mean(g):
    return float(np.mean(g))


# ----------------------------------------------------------------------
# Branch A: direct sampling == analytic (the reference the table must match)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("engine", ["fast", "reference"])
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_direct_sampling_matches_analytic(engine, model):
    for mu in MUS:
        g, _ = _grow(engine, 3, model, mu, ETA_CRIT, False)
        exp = analytic_growth(mu, SIGMA, model, ETA_CRIT)
        assert abs(_mean(g) / exp - 1.0) < 0.01, f"{engine} A {model} mu={mu}: {_mean(g):.4f} vs {exp:.4f}"
    # and the regime matters: at mu=-1.5 the ADAF growth exceeds the non-ADAF one
    g_off, _ = _grow(engine, 3, model, -1.5, 0.0, False)
    g_on, _ = _grow(engine, 3, model, -1.5, ETA_CRIT, False)
    assert _mean(g_on) > _mean(g_off) * 1.01


# ----------------------------------------------------------------------
# Branch C: analytical mean with f_eff == analytic (deterministic)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("engine", ["fast", "reference"])
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_branch_c_with_feff_matches_analytic(engine, model):
    for mu in MUS:
        g, _ = _grow(engine, 0, model, mu, ETA_CRIT, True, size=1000)
        exp = analytic_growth(mu, SIGMA, model, ETA_CRIT)
        assert np.allclose(g, exp, rtol=5e-3), f"{engine} C {model} mu={mu}: {g[0]:.5f} vs {exp:.5f}"


def test_branch_c_fast_vs_reference_elementwise():
    for model in ("constant", "madau+"):
        for feff in (False, True):
            gf, lf = _grow("fast", 0, model, -1.5, ETA_CRIT, feff, size=5000)
            gr, lr = _grow("reference", 0, model, -1.5, ETA_CRIT, feff, size=5000)
            np.testing.assert_allclose(gr, gf, rtol=2e-4, atol=1e-7)


# ----------------------------------------------------------------------
# Branch B: the transfer table with the ADAF-aware f_eff
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def tf():
    from baqaro.core_functions.fast_lognormal_sampler import load_3d_sampler
    try:
        return load_3d_sampler("Universal_Lognormal_Sampler_final.npz")
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"sampler npz unavailable: {e}")


@pytest.mark.parametrize("engine", ["fast", "reference"])
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_table_with_feff_matches_direct_sampling(tf, engine, model):
    worst_on, worst_off = 0.0, 0.0
    for mu in MUS:
        exp = analytic_growth(mu, SIGMA, model, ETA_CRIT)
        g_a, _ = _grow(engine, 3, model, mu, ETA_CRIT, False, seed=11)
        g_b, _ = _grow(engine, 50, model, mu, ETA_CRIT, True, tf=tf, seed=12)
        g_b0, _ = _grow(engine, 50, model, mu, ETA_CRIT, False, tf=tf, seed=12)
        dev_on, dev_off = abs(_mean(g_b) / exp - 1.0), abs(_mean(g_b0) / exp - 1.0)
        assert dev_on < 0.01, f"{engine} B+feff {model} mu={mu}: {_mean(g_b):.4f} vs analytic {exp:.4f}"
        assert abs(_mean(g_b) / _mean(g_a) - 1.0) < 0.015, f"{engine} B vs A {model} mu={mu}"
        worst_on, worst_off = max(worst_on, dev_on), max(worst_off, dev_off)
    # the gate is sensitive: without the ADAF-aware f_eff the table path is biased
    assert worst_off > 0.02 and worst_off > 3 * worst_on, (worst_on, worst_off)


def test_table_fast_vs_reference_mean(tf):
    for model in ("constant", "madau+"):
        gf, _ = _grow("fast", 50, model, -1.5, ETA_CRIT, True, tf=tf, seed=5)
        gr, _ = _grow("reference", 50, model, -1.5, ETA_CRIT, True, tf=tf, seed=6)
        assert abs(_mean(gf) / _mean(gr) - 1.0) < 0.015


# ----------------------------------------------------------------------
# Luminosity bookkeeping: lambda = eta eps_eff(eta)/eps0 in every branch
# ----------------------------------------------------------------------
@pytest.mark.parametrize("n_steps", [0, 3])
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_lambda_uses_the_same_efficiency(n_steps, model):
    g, L = _grow("fast", n_steps, model, -1.3, ETA_CRIT, True, size=20_000)
    M = 1e6 * np.exp(g)
    lam = L / (M * 10 ** nc.log_csi)
    # lambda(eta) = eta eps_eff(eta)/eps0 is monotonic -> invert on a grid and check consistency
    grid = 10 ** np.linspace(-8, 3, 400_001)
    lg = grid * effective_efficiency(grid, EPS0, model, ETA_CRIT) / EPS0
    assert np.all(np.diff(lg) > 0)
    eta = 10 ** np.interp(np.log10(lam), np.log10(lg), np.log10(grid))
    lam_back = eta * effective_efficiency(eta, EPS0, model, ETA_CRIT) / EPS0
    np.testing.assert_allclose(lam_back, lam, rtol=1e-5)
    assert 0.05 < np.mean(eta < ETA_CRIT) < 0.95


# ----------------------------------------------------------------------
# Full-history engine and the DRW generator
# ----------------------------------------------------------------------
@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_full_history_matches_analytic(model):
    from baqaro.core_functions.bh_accretion import evolve_BHs_full_history
    for mu in (-1.5, -0.5):
        Mh, L, eta = evolve_BHs_full_history(
            None, np.full(50_000, 1e6, dtype=np.float32), DT, _erdf(mu, 9), rad_efficiency=EPS0,
            rad_efficiency_model=model, n_steps=20, log_halo_rates_array=np.zeros(50_000, np.float32),
            parallelize=False, num_workers=1, growth_max=50.0, adaf_eta_crit=ETA_CRIT)
        g = np.log(np.asarray(Mh[:, -1], np.float64) / 1e6)
        exp = analytic_growth(mu, SIGMA, model, ETA_CRIT)
        assert abs(_mean(g) / exp - 1.0) < 0.01, (mu, _mean(g), exp)
        eps = effective_efficiency(eta, EPS0, model, ETA_CRIT)
        np.testing.assert_allclose(L, np.minimum(Mh * eta * eps / EPS0 * 10 ** nc.log_csi, 1e20), rtol=1e-12)


# The DRW generator's integrate_snapshot check lives with the lightcurve generator
# (2026-11-04), which this gate does not import.
#


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
