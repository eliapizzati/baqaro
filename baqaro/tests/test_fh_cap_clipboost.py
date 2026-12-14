"""The full-history engine's "clipboost" cap mode.

With the default Option-B cap ("freeze") a BH that exceeds exp(growth_max) in
one snapshot interval grows until the cap and is then frozen (eta = 0,
L_bol = 0). "clipboost" instead clips, in every interval that has a draw above
C = cap_f * eta_c or hits the cap, the draws at C and boosts them by one factor
so the interval's growth equals its Option-B growth
(``bh_accretion.clipboost_ceiling`` / ``clipboost_etas``). What must hold:

  * rows with no draw above C that never hit the cap are bit-identical;
  * the snapshot-END mass of every row is bit-identical to "freeze";
  * modified rows are never frozen, never exceed C, grow monotonically, and
    their growth sums to exactly the Option-B growth;
  * L_bol / L_Edd(M) == eta_eff * eps_eff / eps_base (Eddington consistency);
  * cap_f = 1 gives a constant eta_c, cap_f -> infinity a pure rescaling.
"""
import numpy as np
import pytest
import qhtools.utils.natconst as nc

from baqaro.core_functions.bh_accretion import (
    _growth_per_step,
    clipboost_ceiling,
    clipboost_etas,
    get_madau_efficiency_epsilon,
    process_evolution_full_history,
)
from baqaro.core_functions.erdf_core_functions import Erdf

G = 4.6
GC = 0.03


def _run(cap_mode, model="madau+", cap_f=8.0, n_halos=48, n_steps=200, seed=7):
    erdf = Erdf(model="log_normal_evol_halo_mass",
                params_dict=dict(log_eta_mean_0=-0.5, log_eta_mean_evol=0.85, std_0=0.55),
                rng=np.random.default_rng(seed))
    M0 = np.full(n_halos, 1e6, dtype=np.float32)
    # a spread of halo rates so some rows hit the cap and some do not
    rates = np.linspace(-0.5, 2.0, n_halos).astype(np.float32)
    M, L, eta = process_evolution_full_history(
        None, n_steps, M0.copy(), erdf, GC, 0.1, n_halos, np.random.default_rng(seed),
        rates, model, growth_max=G, cap_mode=cap_mode, cap_f=cap_f)
    return M0, M, L, eta


@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_default_is_freeze(model):
    erdf_kw = dict(model="log_normal_evol_halo_mass",
                   params_dict=dict(log_eta_mean_0=-0.5, log_eta_mean_evol=0.85, std_0=0.55))
    M0 = np.full(16, 1e6, dtype=np.float32)
    rates = np.linspace(0, 2, 16).astype(np.float32)
    out_default = process_evolution_full_history(
        None, 100, M0.copy(), Erdf(**erdf_kw, rng=np.random.default_rng(1)), GC, 0.1, 16,
        np.random.default_rng(1), rates, model, growth_max=G)
    out_freeze = process_evolution_full_history(
        None, 100, M0.copy(), Erdf(**erdf_kw, rng=np.random.default_rng(1)), GC, 0.1, 16,
        np.random.default_rng(1), rates, model, growth_max=G, cap_mode="freeze")
    for a, b in zip(out_default, out_freeze):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_clipboost_keeps_untouched_rows_and_end_masses(model):
    M0, Mf, Lf, ef = _run("freeze", model)
    _, Mc, Lc, ec = _run("clipboost", model)
    C = clipboost_ceiling(ef.shape[1], GC, 0.1, model, G, 8.0)
    capped = np.isclose(Mf[:, -1], M0 * np.exp(G), rtol=1e-12, atol=0)
    spiky = ~capped & (ef.max(axis=1) > C * (1 - 1e-9))   # freeze eta == raw draw on uncapped rows
    untouched = ~capped & (ef.max(axis=1) < C * (1 - 1e-9))
    assert capped.sum() > 0 and spiky.sum() > 0 and untouched.sum() > 0, \
        "setup must contain capped, spiky-uncapped and untouched rows"
    # untouched rows: bit-identical
    np.testing.assert_array_equal(Mc[untouched], Mf[untouched])
    np.testing.assert_array_equal(Lc[untouched], Lf[untouched])
    np.testing.assert_array_equal(ec[untouched], ef[untouched])
    # every row: snapshot-end mass bit-identical
    np.testing.assert_array_equal(Mc[:, -1], Mf[:, -1])
    # modified rows: never frozen, below the ceiling, monotone, growth unchanged
    mod = capped | spiky
    assert np.all(ec[mod] > 0)
    assert np.all(ec[mod] <= C * (1 + 1e-6))
    assert np.all(np.diff(Mc[mod], axis=1) >= 0)
    assert np.all(ef[capped][:, -1] == 0), "freeze mode must actually freeze the capped rows"
    np.testing.assert_allclose(np.log(Mc[mod][:, -1] / M0[mod]), np.log(Mf[mod][:, -1] / M0[mod]), rtol=1e-12)


@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_clipboost_eddington_consistency(model):
    _, Mc, Lc, ec = _run("clipboost", model)
    eps = (get_madau_efficiency_epsilon(ec, 0.1) if model == "madau+" else np.full_like(ec, 0.1))
    np.testing.assert_allclose(Lc, Mc * ec * (eps / 0.1) * 10**nc.log_csi, rtol=1e-10)


@pytest.mark.parametrize("model", ["constant", "madau+"])
@pytest.mark.parametrize("cap_f", [1.0, 2.0, 8.0])
def test_clipboost_etas_sums_to_cap_and_respects_ceiling(model, cap_f):
    rng = np.random.default_rng(3)
    n_steps = 60
    raw = 10 ** (0.8 + 0.5 * rng.standard_normal((20, n_steps)))
    assert np.all(_growth_per_step(raw, GC, 0.1, model).sum(1) > G)
    C = clipboost_ceiling(n_steps, GC, 0.1, model, G, cap_f)
    new = clipboost_etas(raw, GC, 0.1, model, G, C)
    np.testing.assert_allclose(_growth_per_step(new, GC, 0.1, model).sum(1), G, rtol=1e-10)
    # eta_c from its definition, n * dg(eta_c) = G
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if n_steps * _growth_per_step(mid, GC, 0.1, model) < G else (lo, mid)
    eta_c = hi
    assert np.all(new <= cap_f * eta_c * (1 + 1e-9))
    if model == "constant":
        np.testing.assert_allclose(eta_c, G / (n_steps * GC), rtol=1e-9)
    if cap_f == 1.0:
        np.testing.assert_allclose(new, eta_c, rtol=1e-8)


def test_clipboost_large_f_is_a_pure_rescaling():
    rng = np.random.default_rng(5)
    raw = 10 ** (0.8 + 0.5 * rng.standard_normal((10, 50)))
    new = clipboost_etas(raw, GC, 0.1, "madau+", G, clipboost_ceiling(50, GC, 0.1, "madau+", G, 1e9))
    ratio = new / raw
    np.testing.assert_allclose(ratio, np.broadcast_to(ratio[:, :1], ratio.shape), rtol=1e-10)


def test_invalid_options_raise():
    with pytest.raises(ValueError):
        clipboost_ceiling(5, GC, 0.1, "constant", G, cap_f=0.5)
    with pytest.raises(ValueError):
        _run("drop")


@pytest.mark.parametrize("model", ["constant", "madau+"])
def test_clipboost_etas_below_cap_target(model):
    """An interval that does NOT hit the cap but has a spike: the spike is clipped
    and the rest boosted so the growth is unchanged (target < growth_max)."""
    rng = np.random.default_rng(11)
    n_steps = 60
    C = clipboost_ceiling(n_steps, GC, 0.1, model, G, 8.0)
    raw = 10 ** (-0.5 + 0.5 * rng.standard_normal((8, n_steps)))
    raw[:, 17] = 2.5 * C                                 # one draw above the ceiling per row
    target = _growth_per_step(raw, GC, 0.1, model).sum(1)
    assert np.all(target < G), "the interval must stay below the cap"
    new = clipboost_etas(raw, GC, 0.1, model, target, C)
    np.testing.assert_allclose(_growth_per_step(new, GC, 0.1, model).sum(1), target, rtol=1e-10)
    assert np.all(new <= C * (1 + 1e-9))
    assert np.all(new[:, 17] == pytest.approx(C))      # the spike sits at the ceiling
    assert np.all(new[:, :17] >= np.minimum(raw[:, :17], C) * (1 - 1e-12))   # boosted up to the ceiling
