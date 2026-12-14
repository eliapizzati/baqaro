#!/usr/bin/env python
"""Posterior percentiles of the four emulated statistics, for the data release.

Draws sets of parameters from the main chain of the fit (luminosity function +
Eddington ratios + clustering), evaluates the four emulators at each of them,
and stores the 16th, 50th and 84th percentiles together with the emulator
prediction at the best fit. It reads only files of the release and needs only
numpy and h5py, so you can rerun it, for example with another chain or with
other percentiles.

The result is on the grid of the emulators (17 redshifts), not on the 41
redshifts of ``summary_statistics.hdf5``, which holds the model run at the
best fit.

    python make_posterior_percentiles.py --release /path/to/the/downloaded/files
"""

import argparse
import datetime
import os
import sys

import h5py
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                       # the release root, when shipped
sys.path[:0] = [_HERE, _ROOT]
from predict import load, predict            # noqa: E402

QUANTITIES = ("qlf", "bhmf", "cerdf", "qhmf")
PERCENTILES = (16.0, 50.0, 84.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=_ROOT, help="folder with the downloaded files")
    ap.add_argument("--n-draws", type=int, default=2000)
    ap.add_argument("--burn-in", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.release
    if not os.path.exists(os.path.join(root, "emulator_qlf.hdf5")):
        sys.exit(f"the files of the release are not in {root}: pass --release")
    chain_rel = "chain_qlf_cerdf_corr.hdf5"
    out = args.out or "posterior_percentiles_new.hdf5"

    with h5py.File(os.path.join(root, chain_rel), "r") as f:
        chain = f["mcmc/chain"][args.burn_in:]
        names = [str(n) for n in f.attrs["param_names"]]
        bestfit_name = str(f.attrs["bestfit_name"])
    flat = chain.reshape(-1, chain.shape[-1])
    rng = np.random.default_rng(args.seed)
    draws = flat[rng.choice(len(flat), size=args.n_draws, replace=False)]

    with h5py.File(os.path.join(root, "summary_statistics.hdf5"), "r") as f:
        best = np.array([float(f["provenance"].attrs[n]) for n in names])

    with h5py.File(out, "w") as g:
        g.attrs["description"] = (
            "16th/50th/84th percentiles of the four emulated statistics over "
            f"{args.n_draws} draws of the posterior of the main fit (luminosity function + "
            "Eddington ratios + clustering), and the emulator prediction at the best fit. All "
            "values are log10 of the statistic in Mpc^-3 dex^-1, on the "
            "emulator grids (axes/). The bands carry the parameter uncertainty "
            "only, not the emulator error. Values below about -9.5 are empty "
            "bins.")
        g.attrs["chain"] = chain_rel
        g.attrs["burn_in_steps"] = args.burn_in
        g.attrs["n_draws"] = args.n_draws
        g.attrs["seed"] = args.seed
        g.attrs["bestfit_name"] = bestfit_name
        g.attrs["param_names"] = np.array(names, dtype=h5py.string_dtype())
        g.attrs["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        g.create_dataset("percentiles", data=np.array(PERCENTILES))
        g.create_dataset("bestfit_parameters", data=best)
        g.create_dataset("posterior_draws", data=draws)
        for q in QUANTITIES:
            emu = load(os.path.join(root, f"emulator_{q}.hdf5"))
            assert emu.param_names == names, (q, emu.param_names)
            ys = np.concatenate([predict(emu, draws[i:i + 100])
                                 for i in range(0, len(draws), 100)])
            band = np.percentile(ys, PERCENTILES, axis=0)
            grp = g.create_group(q)
            grp.attrs["floor_value"] = emu.floor_value
            grp.create_dataset("log_p16", data=band[0].astype("f4"), compression="gzip")
            grp.create_dataset("log_p50", data=band[1].astype("f4"), compression="gzip")
            grp.create_dataset("log_p84", data=band[2].astype("f4"), compression="gzip")
            grp.create_dataset("log_bestfit", data=predict(emu, best)[0].astype("f4"),
                               compression="gzip")
            ax = grp.create_group("axes")
            for k, v in emu.axes.items():
                ax.create_dataset(k, data=v)
            print(f"  {q:6s} {band.shape[1:]}  median band width "
                  f"{np.median((band[2] - band[0])[band[1] > emu.floor_value + 0.5]):.3f} dex")
    print(f"wrote {out}  ({os.path.getsize(out) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
