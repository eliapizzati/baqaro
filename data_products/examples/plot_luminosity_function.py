"""Quasar luminosity function: best-fitting model and its 1-sigma uncertainty.

    python plot_luminosity_function.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
redshifts = [0.5, 2.0, 4.0, 6.14]

# the model itself (41 redshifts)
with h5py.File(f"{data}/summary_statistics.hdf5", "r") as f:
    z_model = f["redshifts_saved"][:]
    logL = f["log_lbins"][:]                  # log10 L_bol [erg/s]
    qlf = f["log_qlfs"][:]                    # log10 Phi [Mpc^-3 dex^-1]

# the uncertainty from the fit (17 redshifts)
with h5py.File(f"{data}/posterior_percentiles.hdf5", "r") as f:
    z_band = f["qlf/axes/redshift"][:]
    logL_band = f["qlf/axes/log_bins"][:]
    low, high = f["qlf/log_p16"][:], f["qlf/log_p84"][:]

fig, ax = plt.subplots(figsize=(6, 4.5))
for z, color in zip(redshifts, plt.cm.viridis(np.linspace(0, 0.9, len(redshifts)))):
    i = np.argmin(abs(z_model - z))
    j = np.argmin(abs(z_band - z))
    ok = low[j] > -9.5                        # below this the bins are empty
    ax.fill_between(logL_band[ok], low[j][ok], high[j][ok], color=color, alpha=0.3)
    ax.plot(logL, qlf[i], color=color, label=f"z = {z_model[i]:.1f}")
ax.set(xlabel=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]",
       ylabel=r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]", ylim=(-9.5, -3))
ax.legend()
fig.savefig("luminosity_function.png", dpi=150, bbox_inches="tight")
