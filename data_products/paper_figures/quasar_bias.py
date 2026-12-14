"""Bias of quasars versus redshift in the model, compared with measurements
(as in the quasar-bias figure of the paper).

    python paper_figures/quasar_bias.py [DATA_FOLDER]
"""
import pathlib
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent

model = h5py.File(data / "summary_statistics.hdf5", "r")["clustering/bias"]
obs = h5py.File(data / "observations.hdf5", "r")["bias"]
norm = plt.Normalize(45.5, 48.0)              # colour: log10 of the bolometric luminosity

fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
for i in range(len(model["bias"])):           # the model, in four luminosity bins
    centre = 0.5 * (model["log_L_bol_min"][i] + model["log_L_bol_max"][i])
    ax.plot(model["redshift"][:], model["bias"][i], color=plt.cm.plasma(norm(centre)), lw=2.5)
z, b, err, logL = (obs[k][:] for k in ("redshift", "bias", "err", "log_L_bol"))
limit = obs["upper_limit"][:]
ax.errorbar(z[~limit], b[~limit], yerr=err[~limit], fmt="none", ecolor="0.4", lw=1, zorder=2)
points = ax.scatter(z, b, c=logL, cmap="plasma", norm=norm, edgecolor="k", s=35, zorder=3,
                    marker="o")
ax.plot(z[limit], b[limit] * 0.9, "v", color="0.4", ms=5, zorder=2)             # upper limits
fig.colorbar(points, ax=ax, label=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]")
ax.plot([], [], "k", lw=2.5, label="model")
ax.scatter([], [], c="w", edgecolor="k", s=35, label="measurements (see observations.hdf5)")
ax.set(xlabel="redshift", ylabel="quasar bias", xlim=(0, 7.5), ylim=(0.5, 22))
ax.legend(frameon=False, loc="upper left")
print("references:", sorted(set(r.decode() for r in obs["reference"][:])))
fig.savefig("paper_quasar_bias.png", dpi=150)
