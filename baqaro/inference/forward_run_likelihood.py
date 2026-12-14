"""
-2 ln L of the fit data on FORWARD RUNS, without the emulator.

Bins each forward-run HDF5 (``main_evolution`` output, HT-weighted subsample)
into the emulator's summary statistics with the training-schema bins (QLF,
cumulative cERDF, QHMF; the same histograms as ``emulation/run_single_model``),
then evaluates the fiducial likelihood terms through the ``*_from_prediction``
entry points of ``likelihoods_and_priors``: Poisson/Gaussian QLF, per-object
cERDF divided by its temperature, clustering (wp/rp at z=2.5 and 4, the z=6.1
cross). The data setup follows ``main_mcmc`` with the default environment.

Meant for COMPARING runs that differ in one model ingredient at fixed
parameters (e.g. merger timing): the absolute numbers carry subsample shot
noise that the emulator smooths away, but the noise is common to runs that
share the subset and the seed, so the differences are what to read. All runs
are put on one redshift axis (the schema snapshots every run stored), and
cERDF cells that are empty in ANY run are dropped from every run, so each
term is evaluated on the same data for all of them. Each statistic is
reported raw (empty bins floored at -10) and after the Savitzky-Golay
smoothing the emulator targets carry (``emulation/sg_smoothing``).

Run from the repo root::

    python -m baqaro.inference.forward_run_likelihood RUN_A.hdf5 RUN_B.hdf5 ... \\
        [--schema TRAINING.hdf5] [--halo-cache SUBSET__halo_masses.npy] [--out table.txt]

The first run is the reference for the differences. Each run's halo masses
come from the subset cache named after its subset source
(``BAQARO_SUBSET_FROM_MODE`` in its provenance, else its own merger mode),
whose subset indices are checked against the run's; ``--halo-cache`` forces one
cache for all runs. Binned statistics are cached per run (``--cache-dir``), so
re-evaluating the likelihood costs seconds. The QLF term is also broken down
per redshift into its Gaussian, Poisson and non-detection parts (the last is
the penalty for model quasars brighter than any observed one: in a single
forward run it is set by a handful of rare objects, so it is the noisiest part).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from types import SimpleNamespace

import h5py
import numpy as np

import qhtools.utils.natconst as nc
from qhtools.utils import my_utils

from baqaro.utils.my_dir import get_output_path
from baqaro.utils.run_identity import RunIdentity
from baqaro.inference import likelihoods_and_priors as L
from baqaro.emulation.sg_smoothing import SG_PARAMS_BY_QUANTITY, smooth_function_rows

FLOOR = -10.0
CERDF_TEMP = float(os.environ.get("BAQARO_CERDF_TEMP", "5000"))
#: The training set whose schema (snapshots, bins, normalisations) the runs are binned on: the
#: ck22final K22 training file (an existing product, pinned). Only its schema/config_json is read,
#: which every production training set of the z = 0 schema shares.
DEFAULT_SCHEMA_IDENTITY = RunIdentity(simulation_name="L2800N10080", max_snap=144, merger_delay_mode="instant_new",
                                      notes_file="clean_z0_g6.21_K22_final",
                                      subset_tag="root144_flatN500000_K22_logM10.0to15.5_seed42_v3",
                                      growth_sum_max=6.21, madau_feff_correction=True)
#: its basename (kept for callers that join it to ``{path_out}/training``); the name fits the bound,
#: so it is the historical one
DEFAULT_SCHEMA = os.path.basename(DEFAULT_SCHEMA_IDENTITY.training_file("", resolve=False))


def default_schema_path(path_out):
    """The default schema's training file under ``path_out`` (resolved like every product path)."""
    return DEFAULT_SCHEMA_IDENTITY.training_file(str(path_out))


# ----------------------------------------------------------------------------
# Forward run -> emulator-format statistics
# ----------------------------------------------------------------------------

def load_schema(path):
    with h5py.File(path, "r") as f:
        sch = json.loads(np.asarray(f["schema/config_json"]).item())
    out = dict(snaps=np.asarray(sch["snapshots_to_save"], int), redshifts=np.asarray(sch["redshifts"], float),
               qbins=np.asarray(sch["qlf_bins"]), qn=float(sch["qlf_normalization"]), Lc=np.asarray(sch["log_lbins"]),
               cbins=np.asarray(sch["cerdf_bins"]), cn=float(sch["cerdf_normalization"]), Ec=np.asarray(sch["log_bins_cerdf"]),
               hbins=np.asarray(sch["qhmf_bins"]), hn=float(sch["qhmf_normalization"]), Hc=np.asarray(sch["log_mbins_qhmf"]),
               Lthr=np.asarray(sch["log_L_thresholds"]), MU=float(sch["mass_units"]))
    out["Lcuts"] = 10 ** np.array([my_utils.to_solar(t) for t in out["Lthr"]])
    return out


def stored_snapshots(path):
    with h5py.File(path, "r") as f:
        return (np.asarray(f["snapshots"][...], int) if "snapshots" in f
                else np.arange(f["Lbols_all"].shape[0]))


def _log(c):
    with np.errstate(divide="ignore"):
        return np.where(c > 0, np.log10(c), -np.inf)


def bin_run_cached(path, sch, snaps, halo_path, cache_dir):
    """``bin_run`` with an on-disk cache keyed by run name, snapshots and halo cache."""
    key = f"{os.path.splitext(os.path.basename(path))[0]}__s{'-'.join(str(int(s)) for s in snaps)}.npz"
    # Already bounded (<= 200 bytes, else a 142-byte head + sha1 of the whole key), so it is kept
    # rather than moved to utils.run_identity.fit_name, which would rename every existing cache.
    if len(key) > 200:          # filesystem limit is 255 bytes; long merger-mode names exceed it
        import hashlib
        key = f"{key[:120]}__{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"
    cp = os.path.join(cache_dir, key) if cache_dir else None
    if cp and os.path.exists(cp):
        d = np.load(cp)
        if str(d["halo_path"]) == halo_path and os.path.getmtime(cp) > os.path.getmtime(path):
            return d["dq"], d["dc"], d["dh"]
    out = bin_run(path, sch, snaps, np.load(halo_path, mmap_mode="r"))
    if cp:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cp, dq=out[0], dc=out[1], dh=out[2], snaps=snaps, halo_path=halo_path)
    return out


def bin_run(path, sch, snaps, halo_cache):
    """``(dq[nz, nL], dc[nz, nLthr, nEta], dh[nz, nLthr, nM])`` on ``snaps``."""
    nz, nL, nT, nE, nM = len(snaps), len(sch["Lc"]), len(sch["Lthr"]), len(sch["Ec"]), len(sch["Hc"])
    dq = np.full((nz, nL), -np.inf); dc = np.full((nz, nT, nE), -np.inf); dh = np.full((nz, nT, nM), -np.inf)
    csi = 10 ** nc.log_csi
    with h5py.File(path, "r") as f:
        rows = {int(s): i for i, s in enumerate(stored_snapshots(path))}
        w = np.asarray(f["subset/weights"], dtype=np.float64)
        for iz, s in enumerate(snaps):
            r = rows[int(s)]
            Lb = np.asarray(f["Lbols_all"][r], dtype=np.float64)          # Lsun (main_evolution saves solar units)
            bh = np.asarray(f["black_hole_masses_all"][r], dtype=np.float64)
            c, _ = np.histogram(Lb, sch["qbins"], weights=w); dq[iz] = _log(c * sch["qn"])
            above = Lb > sch["Lcuts"][0]
            la, ma, wa = Lb[above], bh[above], w[above]
            ea = np.zeros_like(la); ok = ma > 0; ea[ok] = (la[ok] / ma[ok]) / csi
            ha = np.asarray(halo_cache[int(s)], dtype=np.float64)[above] * sch["MU"]
            for j, cut in enumerate(sch["Lcuts"]):
                sel = slice(None) if j == 0 else (la > cut)
                ce, _ = np.histogram(ea[sel], sch["cbins"], weights=wa[sel]); dc[iz, j] = _log(ce * sch["cn"])
                ch, _ = np.histogram(ha[sel], sch["hbins"], weights=wa[sel]); dh[iz, j] = _log(ch * sch["hn"])
    return dq, dc, dh


def preprocess(arr, quantity, smooth):
    a = np.where(np.isfinite(arr), arr, FLOOR)
    if smooth:
        win, poly = SG_PARAMS_BY_QUANTITY[quantity]
        a = smooth_function_rows(a, win, poly, floor=FLOOR + 0.5)
    return a


# ----------------------------------------------------------------------------
# Data + likelihood configs (main_mcmc defaults)
# ----------------------------------------------------------------------------

def build_configs(zs, sch):
    from baqaro.obs_data.qlf_obs_data import (
        data_qlf_global_sys_err_binned as DS, data_qlf_global_binned as DB)
    from baqaro.obs_data.qso_obs_data_setup import redshifts_data, logL_Bols_data, logM_BHs_data
    from baqaro.obs_data import corr_obs_data as C

    # QLF: nearest obs key within 0.4, unique, z=7 masked (main_mcmc).
    keys = list(DS.keys()); zav = np.array([float(k) for k in keys]); matched = []
    for i, tz in enumerate(zs):
        j = int(np.argmin(np.abs(zav - tz)))
        ok = abs(zav[j] - tz) <= 0.4 and int(np.argmin(np.abs(zs - zav[j]))) == i and abs(zav[j] - 7.0) > 0.1
        matched.append(keys[j] if ok else None)
    ds = [DS[k] if k else None for k in matched]; db = [DB[k] if k else None for k in matched]
    qlf_ax = SimpleNamespace(axis_data={"redshift": zs, "log_bins": sch["Lc"]})
    qlf_cfg = L.precompute_qlf_inputs_poisson(ds, qlf_ax, datas_qlf_stat=db)

    # cERDF per object (main_mcmc masks).
    log_etas = my_utils.to_solar(logL_Bols_data) - logM_BHs_data - nc.log_csi
    thr = sch["Lthr"]
    mask = (logL_Bols_data >= thr[0]) & (redshifts_data >= zs.min() - 0.5) & (redshifts_data <= zs.max() + 0.5)
    mask &= (logL_Bols_data >= 46.0) & (logL_Bols_data <= 48.5) & (redshifts_data >= 0.5) & (redshifts_data <= 6.5)
    cerdf_ax = SimpleNamespace(axis_data={"redshift": zs, "log_L_threshold": thr, "log_bins": sch["Ec"]})
    cerdf_in = (redshifts_data[mask], logL_Bols_data[mask], log_etas[mask])

    # Clustering (main_mcmc defaults; nearest z within 0.5, unique).
    d25, d4, d6 = C.data_ef_ext_restricted, C.data_shen_highz_allfields_err2, C.data_aspire_cov
    d25.redshift, d25.corr_type, d25.logM_min, d25.logM_max = 2.5, "auto", 11.5, 14.5
    d4.redshift, d4.corr_type, d4.logM_min, d4.logM_max = 4.0, "auto", 11.5, 14.5
    d6.redshift, d6.corr_type, d6.logM_min, d6.logM_max = 6.1, "cross", 10.5, 14.0
    cds = {2.5: d25, 4.0: d4, 6.1: d6}; datas_corr = []
    for tz in zs:
        bk = min(cds, key=lambda z: abs(z - tz)); uniq = np.isclose(min(zs, key=lambda t: abs(t - bk)), tz)
        datas_corr.append(cds[bk] if (abs(bk - tz) < 0.5 and uniq) else None)
    qhmf_ax = SimpleNamespace(axis_data={"redshift": zs, "log_L_threshold": thr, "log_bins": sch["Hc"]})
    pre_corr = L.precompute_corr_inputs(datas_corr)
    return dict(qlf_cfg=qlf_cfg, qlf_matched=matched, cerdf_ax=cerdf_ax, cerdf_in=cerdf_in,
                datas_corr=datas_corr, qhmf_ax=qhmf_ax, pre_corr=pre_corr)


def _empty_cerdf_groups(cfg, dc):
    k = cfg["unique_keys"]; r, lo, hi = k[:, 0].astype(int), k[:, 1].astype(int), k[:, 2].astype(int)
    diff = np.clip(10 ** dc[r, lo, :] - 10 ** dc[r, hi, :], 0.0, None)
    return np.trapezoid(diff, cfg["log_bins"], axis=1) <= 0


def cerdf_config_common(setup, dcs):
    """Per-object cERDF config with the QSOs of cells empty in ANY run removed."""
    z, lb, le = setup["cerdf_in"]
    cfg = L.precompute_cerdf_inputs(z, lb, le, setup["cerdf_ax"])
    bad = np.zeros(len(cfg["unique_keys"]), dtype=bool)
    for dc in dcs:
        bad |= _empty_cerdf_groups(cfg, dc)
    if not bad.any():
        return cfg, 0, 0
    keep = ~bad[cfg["inverse"]]
    cfg2 = L.precompute_cerdf_inputs(z[keep], lb[keep], le[keep], setup["cerdf_ax"])
    return cfg2, int(bad.sum()), int((~keep).sum())


def terms(setup, cerdf_cfg, dq, dc, dh):
    m2q = -2.0 * L._log_likelihood_qlf_poisson_from_prediction(dq, setup["qlf_cfg"])
    m2c = -2.0 * L.log_likelihood_cerdf_from_prediction(dc, cerdf_cfg) / CERDF_TEMP
    m2r = -2.0 * L.log_likelihood_corr_from_prediction(dh, setup["datas_corr"], setup["qhmf_ax"], setup["pre_corr"])
    return float(m2q), float(m2c), float(m2r)


def qlf_breakdown(qlf_cfg, dq):
    """-2 ln L of the QLF per matched redshift, split into the Gaussian, Poisson
    and non-detection parts (the same algebra as
    ``_log_likelihood_qlf_poisson_from_prediction``; checked against it)."""
    from scipy.special import gammaln
    out = {}
    for i, zc in enumerate(qlf_cfg["per_z"]):
        if zc is None:
            continue
        w = qlf_cfg["weights"][i]
        lm = np.interp(zc["x_data"], qlf_cfg["log_bins"], dq[i])
        g = ~zc["is_poisson"]; pm = zc["is_poisson"]
        gauss = -0.5 * np.sum(((lm[g] - zc["logPhi_data"][g]) / zc["sigma_logPhi"][g]) ** 2) if g.any() else 0.0
        pois = 0.0
        if pm.any():
            lam = np.maximum(10.0 ** lm[pm] * zc["V_eff"][pm] * zc["dlogL_data"], 1e-30); N = zc["N_obs"][pm]
            pois = np.sum(N * np.log(lam) - lam - gammaln(N + 1))
        nd = 0.0
        if zc["nondet_mask"].any():
            nd = -np.sum(10.0 ** dq[i, zc["nondet_mask"]] * zc["V_eff_bright"] * zc["dlogL_emul"])
        out[i] = tuple(-2.0 * w * v for v in (gauss, pois, nd))
    return out


# ----------------------------------------------------------------------------

def _default_halo_cache(run):
    with h5py.File(run, "r") as f:
        prov = f["provenance"].attrs
        env = json.loads(prov["swift_env_json"]) if "swift_env_json" in prov else {}
        mode = env.get("BAQARO_SUBSET_FROM_MODE") or str(prov["merger_delay_mode"])
        tag = str(prov["subset_tag"])
    pat = os.path.join(get_output_path(source=os.environ.get("BAQARO_SOURCE_DIR", "machine_igm")), "halo_subsets",
                       f"subset_*_foldmass_{mode}_{tag}__halo_masses.npy")
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise SystemExit(f"halo cache pattern {pat} matched {len(hits)} files; pass --halo-cache")
    return hits[0]


_SUBSET_OK = {}


def _check_subset(run, halo_cache_path):
    """The run's subset indices must equal the halo cache's (column order)."""
    idx_path = halo_cache_path.replace("__halo_masses.npy", ".npz")
    if not os.path.exists(idx_path):
        raise SystemExit(f"no subset file next to the halo cache: {idx_path}")
    if idx_path not in _SUBSET_OK:
        # tree_subsample.save_subset stores the full-N mask; the run stores the indices.
        _SUBSET_OK[idx_path] = np.flatnonzero(np.load(idx_path)["subset_mask"])
    ref = _SUBSET_OK[idx_path]
    with h5py.File(run, "r") as f:
        idx = np.asarray(f["subset/subset_indices"][...])
    if idx.shape != ref.shape or not np.array_equal(idx, ref):
        raise SystemExit(f"{os.path.basename(run)}: subset differs from the halo cache's ({idx_path})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--schema", default=None)
    ap.add_argument("--halo-cache", default=None)
    ap.add_argument("--labels", default=None, help="comma-separated short labels for the runs")
    ap.add_argument("--out", default=None, help="also write the table here")
    ap.add_argument("--cache-dir", default=os.path.join(os.getcwd(), "plots", "fit_check_delays", "cache"))
    ap.add_argument("--workers", type=int, default=4, help="runs binned in parallel")
    args = ap.parse_args(argv)
    t0 = time.time()
    out_root = get_output_path(source=os.environ.get("BAQARO_SOURCE_DIR", "machine_igm"))
    sch = load_schema(args.schema or default_schema_path(out_root))
    common = set(sch["snaps"].tolist())
    for r in args.runs:
        common &= set(stored_snapshots(r).tolist())
    snaps = np.array(sorted(common)); zs = sch["redshifts"][snaps]
    print(f"[axis] {len(snaps)} common snapshots, z = {np.round(zs, 2).tolist()}", flush=True)
    halo_paths = [args.halo_cache or _default_halo_cache(r) for r in args.runs]
    for r, hp in zip(args.runs, halo_paths):
        _check_subset(r, hp)
        print(f"[halo] {os.path.basename(r)[:60]}... -> {os.path.basename(hp)}", flush=True)
    _SUBSET_OK.clear()

    setup = build_configs(zs, sch)
    print(f"[qlf] matched obs keys: {[(round(float(z), 2), k) for z, k in zip(zs, setup['qlf_matched']) if k]}", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    t = time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(args.runs)))) as ex:
        stats = list(ex.map(bin_run_cached, args.runs, [sch] * len(args.runs), [snaps] * len(args.runs),
                            halo_paths, [args.cache_dir] * len(args.runs)))
    print(f"[bin] {len(args.runs)} runs binned (or read from {args.cache_dir})  [{time.time() - t:.0f} s]", flush=True)

    labels = args.labels.split(",") if args.labels else [os.path.basename(r) for r in args.runs]
    lines = []
    for smooth in (False, True):
        pre = [tuple(preprocess(a, q, smooth) for a, q in zip(s, ("qlf", "cerdf", "qhmf"))) for s in stats]
        cfg, n_cells, n_qso = cerdf_config_common(setup, [p[1] for p in pre])
        res = [terms(setup, cfg, *p) for p in pre]
        head = (f"=== {'SG-smoothed' if smooth else 'raw (empty bins floored at -10)'}: -2 ln L per term "
                f"(cERDF / T={CERDF_TEMP:g}; {n_cells} empty cERDF cells -> {n_qso:,d} QSOs dropped from every run) ===")
        lines += ["", head, f"{'run':>40s} {'QLF':>9s} {'cERDF/T':>9s} {'corr':>9s} {'total':>9s}   "
                            f"{'dQLF':>7s} {'dcERDF':>7s} {'dcorr':>7s} {'dtotal':>7s}"]
        b = res[0]
        for lab, t3 in zip(labels, res):
            tot, btot = sum(t3), sum(b)
            lines.append(f"{lab[-40:]:>40s} {t3[0]:9.3f} {t3[1]:9.3f} {t3[2]:9.3f} {tot:9.3f}   "
                         f"{t3[0] - b[0]:+7.2f} {t3[1] - b[1]:+7.2f} {t3[2] - b[2]:+7.2f} {tot - btot:+7.2f}")
        # QLF per redshift, split into Gaussian / Poisson / non-detection, as differences to the first run
        bds = [qlf_breakdown(setup["qlf_cfg"], p[0]) for p in pre]
        for bd, t3 in zip(bds, res):
            assert abs(sum(sum(v) for v in bd.values()) - t3[0]) < 1e-6 * max(1.0, abs(t3[0])), "QLF breakdown != total"
        zi = sorted(bds[0])
        lines += ["", "  QLF per z, minus the first run: d(Gaussian) / d(Poisson) / d(non-detection beyond the brightest data)",
                  f"{'run':>40s} " + " ".join(f"{'z=' + setup['qlf_matched'][i]:>20s}" for i in zi)]
        for lab, bd in zip(labels, bds):
            lines.append(f"{lab[-40:]:>40s} " + " ".join(
                f"{bd[i][0] - bds[0][i][0]:+6.1f}/{bd[i][1] - bds[0][i][1]:+5.1f}/{bd[i][2] - bds[0][i][2]:+6.1f}" for i in zi))
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w") as fh:
            fh.write("\n".join(["forward-run likelihood, runs:"] + [f"  {l}: {r}" for l, r in zip(labels, args.runs)]
                               + [f"axis z: {np.round(zs, 3).tolist()}"]
                               + [f"halo cache ({l}): {os.path.basename(h)}" for l, h in zip(labels, halo_paths)] + lines) + "\n")
        print(f"[wrote] {args.out}")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
