"""Eddington ratio distribution of quasars in bins of luminosity and redshift,
compared with the SDSS quasars (as in the Eddington-ratio figure of the paper).

    python paper_figures/eddington_ratios.py [DATA_FOLDER]
"""
import pathlib
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent
scatter = 0.3                                 # error of the measured Eddington ratios [dex]

model = h5py.File(data / "summary_statistics.hdf5", "r")
obs = h5py.File(data / "observations.hdf5", "r")["eddington_ratios"]
z_model, thresholds = model["redshifts_saved"][:], model["log_L_threshold"][:]
x = model["log_etabins"][:]                   # log10 lambda_Edd of the model
dx = x[1] - x[0]
kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) / scatter) ** 2)     # to add the measurement error
edges, L_edges = obs["log_lambda_edges"][:], obs["log_L_bol_edges"][:]

fig, axes = plt.subplots(len(L_edges) - 1, len(obs["redshift"]), figsize=(14, 8), sharex=True, sharey=True,
                         constrained_layout=True)
for i, z in enumerate(obs["redshift"][:]):
    color = plt.cm.viridis(i / 6)
    cerdf = 10.0 ** model["log_cerdfs"][np.argmin(abs(z_model - z))]     # (threshold, lambda), above a luminosity
    for j, ax in enumerate(axes[:, i]):
        # model: quasars in the luminosity bin = above its lower edge minus above its upper edge
        k1, k2 = (np.argmin(abs(thresholds - L)) for L in L_edges[j:j + 2])
        p = kernel @ (cerdf[k1] - cerdf[k2])
        ax.plot(x, p / (p.sum() * dx), color=color, lw=2, label="model")
        # observations
        counts = obs["counts"][i, j]
        if counts.sum() > 3:
            ax.stairs(counts / (counts.sum() * np.diff(edges)), edges, color=color, alpha=0.5, lw=2,
                      label="SDSS quasars")
        if j == 0:
            ax.set_title(f"z = {z:g}")
        if i == 0:
            ax.set_ylabel(rf"$10^{{{L_edges[j]:g}}}$ to $10^{{{L_edges[j + 1]:g}}}$" + "\n" + r"erg s$^{-1}$")
axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
axes[0, 0].set(xlim=(-2.8, 1.2), ylim=(0, 1.9))
fig.supxlabel(r"$\log_{10} \lambda_{\rm Edd}$")
fig.supylabel("probability density")
fig.savefig("paper_eddington_ratios.png", dpi=150)
