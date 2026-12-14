"""Eddington ratios: the distribution for bright quasars, and the typical value
of all accreting black holes as a function of redshift.

    python plot_eddington_ratios.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
redshifts = [0.5, 2.0, 4.0, 6.14]
log_L_min = 46.0                              # quasars brighter than this [erg/s]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# left: distribution of the Eddington ratio of quasars above log_L_min
with h5py.File(f"{data}/summary_statistics.hdf5", "r") as f:
    z_model = f["redshifts_saved"][:]
    log_lambda = f["log_etabins"][:]
    k = np.argmin(abs(f["log_L_threshold"][:] - log_L_min))
    cerdf = 10.0 ** f["log_cerdfs"][:, k, :]  # number density per dex; empty bins become 0
for z, color in zip(redshifts, plt.cm.viridis(np.linspace(0, 0.9, len(redshifts)))):
    i = np.argmin(abs(z_model - z))
    width = log_lambda[1] - log_lambda[0]
    ax1.plot(log_lambda, cerdf[i] / (cerdf[i].sum() * width), color=color,
             label=f"z = {z_model[i]:.1f}")
ax1.set(xlabel=r"$\log_{10} \lambda_{\rm Edd}$", ylabel="probability density",
        title=rf"quasars with $L_{{\rm bol}} > 10^{{{log_L_min:g}}}$ erg s$^{{-1}}$", xlim=(-3, 1))
ax1.legend()

# right: median and 16-84% range versus redshift, for two populations
with h5py.File(f"{data}/accretion_rate_distribution.hdf5", "r") as f:
    z = f["redshift"][:]
    for group, label, color in [("accreting", "all accreting black holes", "C0"),
                                ("bright_quasars", r"quasars above $10^{44}$ erg s$^{-1}$", "C1")]:
        p = f[f"{group}/lambda_Edd/pct"][:]   # columns: 5, 16, 25, 50, 75, 84, 95 %
        ax2.fill_between(z, p[:, 1], p[:, 5], color=color, alpha=0.25)
        ax2.plot(z, p[:, 3], color=color, label=label)
ax2.set(xlabel="redshift", ylabel=r"$\lambda_{\rm Edd}$ (median and 16-84%)", yscale="log")
ax2.legend()
fig.savefig("eddington_ratios.png", dpi=150, bbox_inches="tight")
