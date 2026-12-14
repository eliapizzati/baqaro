"""Clustering of quasars in the model compared with observations
(as in the clustering figure of the paper).

    python paper_figures/clustering.py [DATA_FOLDER]
"""
import pathlib
import sys
import h5py
import matplotlib.pyplot as plt

data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent

model = h5py.File(data / "summary_statistics.hdf5", "r")["clustering"]
obs = h5py.File(data / "observations.hdf5", "r")["clustering"]
panels = [("z2.5", ["z2.5"], "z = 2.5, quasars", "C0"),
          ("z4.0", ["z4.0"], "z = 4, quasars", "C2"),
          ("z6.1", ["z6.1_aspire", "z6.1_eiger"], "z = 6.1, quasars and galaxies", "C1")]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
for ax, (name, datasets, title, color) in zip(axes, panels):
    g = model[name]
    r = g["r_p"][:] if "r_p" in g else g["r"][:]                # comoving Mpc
    ax.plot(r, g["halo_model"][:], color=color, lw=2, label="model (from the host halo masses)")
    ax.plot(r, g["direct"][:], color=color, lw=2, ls="--", label="model (measured in the simulation box)")
    for dataset, marker in zip(datasets, ["o", "s"]):
        d = obs[dataset]
        ax.errorbar(d["r"][:], d["value"][:], yerr=d["err"][:], fmt=marker, color="k", ms=4, capsize=2,
                    mfc="k" if marker == "o" else "none", label=d.attrs["label"])
    ax.set(xscale="log", yscale="log", xlabel="projected separation [comoving Mpc]", title=title, ylim=(0.1, 2e3))
    ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel(r"$w_p(r_p)/r_p$")
axes[2].set_ylabel("cross-correlation function")
fig.savefig("paper_clustering.png", dpi=150)
