"""Quasar luminosity function of the model compared with observations
(as in the luminosity-function figure of the paper).

    python paper_figures/luminosity_function.py [DATA_FOLDER]
"""
import pathlib
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent

model = h5py.File(data / "summary_statistics.hdf5", "r")
bands = h5py.File(data / "posterior_percentiles.hdf5", "r")
obs = h5py.File(data / "observations.hdf5", "r")["luminosity_function"]
z_model, z_band = model["redshifts_saved"][:], bands["qlf/axes/redshift"][:]

fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True, constrained_layout=True)
for ax, name, color in zip(axes.flat, obs, plt.cm.viridis(np.linspace(0, 0.9, len(obs)))):
    g = obs[name]
    z = g.attrs["redshift"]
    # observations: all points of the compilation (faint) and the binned points used in the fit
    ax.errorbar(g["log_L_bol"][:], g["log_phi"][:], yerr=[g["err_down"][:], g["err_up"][:]],
                fmt=".", color="0.6", alpha=0.5, zorder=1)
    ax.errorbar(g["fitted/log_L_bol"][:], g["fitted/log_phi"][:],
                yerr=[g["fitted/err_down"][:], g["fitted/err_up"][:]], fmt="o", color="k", ms=4, zorder=3)
    ax.axvspan(43, g.attrs["log_L_bol_min_fit"], color="0.92", zorder=0)     # not used in the fit
    # model: best fit, and the 1-sigma band of the fit
    j = np.argmin(abs(z_band - z))
    low, high = bands["qlf/log_p16"][j], bands["qlf/log_p84"][j]
    ok = low > -9.5                           # below this the bins are empty
    ax.fill_between(bands["qlf/axes/log_bins"][:][ok], low[ok], high[ok], color=color, alpha=0.4, zorder=2)
    ax.plot(model["log_lbins"][:], model["log_qlfs"][np.argmin(abs(z_model - z))], color=color, lw=2, zorder=4)
    ax.text(0.95, 0.92, f"z = {z:g}", transform=ax.transAxes, ha="right", color=color, fontsize=13)
ax = axes.flat[-1]
ax.plot([], [], "k", lw=2, label="model (best fit)")
ax.fill_between([], [], [], color="0.5", alpha=0.4, label=r"model (1$\sigma$)")
ax.errorbar([], [], yerr=[], fmt="o", color="k", ms=4, label="data used in the fit")
ax.errorbar([], [], yerr=[], fmt=".", color="0.6", label="Shen et al. (2020) compilation")
ax.legend(loc="center", frameon=False)
ax.axis("off")
axes[0, 0].set(xlim=(43.5, 48.7), ylim=(-9.8, -2.5))
fig.supxlabel(r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]")
fig.supylabel(r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]")
fig.savefig("paper_luminosity_function.png", dpi=150)
