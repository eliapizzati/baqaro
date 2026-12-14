"""Registry ``model`` field (2026-10-25): the physics a best fit was fitted under, and
the drivers' refusal to evolve it under a different model.

Every ADAF key must carry one; `check_model_matches_env` raises on a mismatch unless
BAQARO_ALLOW_MODEL_MISMATCH=1; keys without the field (the pre-ADAF fiducials) are
never checked; the multinode driver's `resolve_identity` runs the check.
"""
import os

import pytest

from baqaro.core_functions.bestfit_registry import (
    BESTFIT_REGISTRY, check_model_matches_env, model_mismatches)

WIND_FID = "qcclfz7_adaf003_K22_v1"


def test_every_adaf_key_has_a_model_field():
    from baqaro.utils.sim_config import split_merger_delay_mode
    for k, e in BESTFIT_REGISTRY.items():
        if "adaf" in k:
            assert "model" in e, k
            assert e["model"]["adaf_eta_crit"] == 0.03, k
            # every ADAF fit is on the generation-2 trees (the model identity model_mismatches checks); a key
            # may record another merger-timing FAMILY of that generation as the merger timing it is run with
            assert split_merger_delay_mode(e["model"]["merger_delay_mode"])[1] == 2, k
    assert BESTFIT_REGISTRY[WIND_FID]["model"]["adaf_mass_budget"] == "wind"
    assert "model" not in BESTFIT_REGISTRY["qcc_ck22final_v1"]


def test_match_passes_and_mismatch_raises(monkeypatch):
    monkeypatch.delenv("BAQARO_ALLOW_MODEL_MISMATCH", raising=False)
    e = BESTFIT_REGISTRY[WIND_FID]
    ok = dict(adaf_eta_crit=0.03, adaf_mass_budget="wind", merger_delay_mode="instant_new_v2")
    assert check_model_matches_env(WIND_FID, e, **ok) == []
    for bad in (dict(ok, adaf_eta_crit=0.0), dict(ok, adaf_mass_budget="consistent"),
                dict(ok, merger_delay_mode="instant_new")):
        with pytest.raises(RuntimeError):
            check_model_matches_env(WIND_FID, e, **bad)
    # a merger-timing VARIANT on the same tree generation is allowed; another generation is not
    assert check_model_matches_env(WIND_FID, e, **dict(ok, merger_delay_mode="no_merge_v2")) == []
    with pytest.raises(RuntimeError):
        check_model_matches_env(WIND_FID, e, **dict(ok, merger_delay_mode="no_merge"))
    # ADAF off: the budget is irrelevant and only eta_crit is reported
    m = model_mismatches(e, adaf_eta_crit=0.0, adaf_mass_budget="consistent", merger_delay_mode="instant_new_v2")
    assert [f for f, _, _ in m] == ["adaf_eta_crit"]
    # the consistent-budget twin of the wind fiducial IS allowed with the escape hatch
    monkeypatch.setenv("BAQARO_ALLOW_MODEL_MISMATCH", "1")
    assert check_model_matches_env(WIND_FID, e, **dict(ok, adaf_mass_budget="consistent")) != []


def test_entries_without_model_are_not_checked():
    e = BESTFIT_REGISTRY["qcc_ck22final_v1"]
    assert check_model_matches_env("qcc_ck22final_v1", e, adaf_eta_crit=0.5, adaf_mass_budget="wind",
                                   merger_delay_mode="whatever") == []


def test_chunked_identity_runs_the_check(monkeypatch):
    prev = os.environ.get("NUMBA_NUM_THREADS")
    from baqaro.core_functions import main_evolution_chunked as mec
    if prev is None:
        os.environ.pop("NUMBA_NUM_THREADS", None)
    else:
        os.environ["NUMBA_NUM_THREADS"] = prev
    monkeypatch.delenv("BAQARO_ALLOW_MODEL_MISMATCH", raising=False)
    monkeypatch.setenv("BAQARO_BESTFIT_NAME", WIND_FID)
    monkeypatch.setenv("BAQARO_MERGER_DELAY_MODE", "instant_new_v2")
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0.03")
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "wind")
    from baqaro.utils import sim_config
    monkeypatch.setattr(sim_config, "merger_delay_mode", "instant_new_v2")
    ident = mec.resolve_identity()
    assert ident["adaf_mass_budget"] == "wind"
    assert mec.make_name_file(ident, 0, 1).endswith("_feffcorr_adaf0.03wind")
    monkeypatch.setenv("BAQARO_ADAF_MASS_BUDGET", "consistent")
    with pytest.raises(RuntimeError):
        mec.resolve_identity()
    monkeypatch.setenv("BAQARO_ADAF_ETA_CRIT", "0")
    with pytest.raises(RuntimeError):
        mec.resolve_identity()
