#!/usr/bin/env python
"""Evaluate a published emulator. Requires only numpy and h5py.

This is the reference implementation that ships with the data release. It has no
dependency on the modelling code, on scikit-learn, or on george — the emulator
files are plain arrays, and everything below is the arithmetic that turns them
into a prediction.

    from predict import load, predict

    emu = load("emulator_qlf.hdf5")
    print(emu.param_names)          # the 6 parameters, in order
    print(emu.param_ranges)         # the box the emulator is valid in
    y = predict(emu, [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323])
    #  y[0] has shape (n_redshift, n_bins); grids are in emu.axes

Command line::

    python predict.py emulator_qlf.hdf5 -1.230071 0.839931 0.496464 5.824241 -6.376841 0.496323

THE MODEL
---------
Each emulator is a Gaussian process on the PCA weights of the statistic. For a
parameter vector X the prediction is

    xs   = (X - scaler_mean) / scaler_scale          standardise the inputs
    K*   = amp_i * matern(|xs - X_train|; metric_i)  covariance to the training set
    w_i  = gp_mean_i + K* @ alpha_i                  PCA weight for component i
    flat = w @ pca_components + pca_mean             back to the data basis
    out  = flat.reshape(output_shape) + floor_value

``alpha`` is the precomputed GP solution K^-1 (y - mean), so no linear system is
solved at prediction time and the training covariance never has to be shipped.

Predictions are log10 of the statistic; ``floor_value`` is the value used for
empty bins during training.
"""

import sys
import types

import h5py
import numpy as np

__all__ = ["load", "predict", "matern"]


def matern(r2, kind):
    """Matern covariance from the SQUARED scaled distance."""
    r = np.sqrt(np.maximum(r2, 0.0))
    if kind == "matern12":
        return np.exp(-r)
    if kind == "matern32":
        a = np.sqrt(3.0) * r
        return (1.0 + a) * np.exp(-a)
    if kind == "matern52":
        a = np.sqrt(5.0) * r
        return (1.0 + a + a * a / 3.0) * np.exp(-a)
    raise ValueError(f"unknown kernel type {kind!r}")


def load(path):
    """Read an emulator file into a simple namespace of arrays."""
    e = types.SimpleNamespace()
    with h5py.File(path, "r") as f:
        for k in ("X_train", "alpha", "kernel_amplitude", "kernel_metric",
                  "gp_mean", "scaler_mean", "scaler_scale",
                  "pca_components", "pca_mean"):
            setattr(e, k, f[k][:])
        e.param_ranges = f["param_ranges"][:] if "param_ranges" in f else None
        e.axes = {k: f["axes"][k][:] for k in f["axes"]} if "axes" in f else {}
        e.quantity = f.attrs["quantity"]
        e.kernel_type = f.attrs["kernel_type"]
        e.floor_value = float(f.attrs["floor_value"])
        e.output_shape = tuple(int(v) for v in f.attrs["output_shape"])
        e.param_names = [str(p) for p in f.attrs["param_names"]]
        e.provenance = dict(f["provenance"].attrs) if "provenance" in f else {}
    return e


def predict(emu, X, check_bounds=True):
    """Emulated statistic at parameters ``X``, shape (n, *emu.output_shape).

    ``X`` is (n, n_params) or a single (n_params,) vector, in PHYSICAL units and
    in ``emu.param_names`` order.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != len(emu.param_names):
        raise ValueError(f"expected {len(emu.param_names)} parameters "
                         f"({', '.join(emu.param_names)}), got {X.shape[1]}")
    if check_bounds and emu.param_ranges is not None:
        lo, hi = emu.param_ranges[:, 0], emu.param_ranges[:, 1]
        bad = np.any((X < lo) | (X > hi), axis=1)
        if bad.any():
            # A GP extrapolates poorly and silently; warn rather than pretend.
            sys.stderr.write(
                f"warning: {int(bad.sum())} of {len(X)} parameter vectors lie "
                f"outside the training box; the emulator is not calibrated there\n")

    xs = (X - emu.scaler_mean) / emu.scaler_scale
    n_comp = emu.alpha.shape[0]
    w = np.empty((xs.shape[0], n_comp))
    for i in range(n_comp):
        d = xs[:, None, :] - emu.X_train[None, :, :]
        r2 = np.sum(d * d / emu.kernel_metric[i], axis=-1)
        w[:, i] = emu.gp_mean[i] + emu.kernel_amplitude[i] * matern(r2, emu.kernel_type) @ emu.alpha[i]

    flat = w @ emu.pca_components + emu.pca_mean
    return flat.reshape((-1, *emu.output_shape)) + emu.floor_value


def _main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    emu = load(argv[1])
    theta = [float(v) for v in argv[2:]]
    y = predict(emu, theta)
    print(f"quantity     : {emu.quantity}")
    print(f"parameters   : {dict(zip(emu.param_names, theta))}")
    print(f"output shape : {y.shape[1:]}  axes: {', '.join(emu.axes)}")
    if "redshift" in emu.axes:
        zs = emu.axes["redshift"]
        iz = int(np.argmin(np.abs(zs - 6.0)))
        key = "log_bins" if "log_bins" in emu.axes else list(emu.axes)[-1]
        print(f"\nlog10 {emu.quantity} at z = {zs[iz]:.2f}:")
        for j in range(0, y.shape[-1], max(1, y.shape[-1] // 7)):
            print(f"   x = {emu.axes[key][j]:7.3f}   {y[0][iz].ravel()[j]:8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
