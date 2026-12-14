"""Clustering of quasars in the best-fitting model: correlation functions at
three redshifts and the quasar bias versus redshift.

    python plot_clustering.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt

data = sys.argv[1] if len(sys.argv) > 1 else "."

fig, axes = plt.subplots(1, 4, figsize=(17, 4))
with h5py.File(f"{data}/summary_statistics.hdf5", "r") as stats:
    f = stats["clustering"]
    for ax, name in zip(axes, ["z2.5", "z4.0", "z6.1"]):
        g = f[name]
        r = g["r_p"][:] if "r_p" in g else g["r"][:]     # comoving Mpc
        ax.plot(r, g["halo_model"][:], "k", label="from the host halo masses")
        ax.plot(r, g["direct"][:], "k--", label="measured in the simulation box")
        ylabel = r"$w_p(r_p)/r_p$" if "r_p" in g else "quasar-galaxy cross-correlation"
        ax.set(xscale="log", yscale="log", xlabel="projected separation [comoving Mpc]", ylabel=ylabel,
               title=f"z = {name[1:]}")
    axes[0].legend()

    g = f["bias"]
    z = g["redshift"][:]
    for i, color in enumerate(["C0", "C2", "C1", "C3"]):
        axes[3].plot(z, g["bias"][i], color=color,
                     label=rf"$10^{{{g['log_L_bol_min'][i]:g}}}$ to $10^{{{g['log_L_bol_max'][i]:g}}}$ erg s$^{{-1}}$")
    axes[3].set(xlabel="redshift", ylabel="quasar bias", yscale="log", title="bias in luminosity bins")
    axes[3].legend(fontsize=8)
fig.tight_layout()
fig.savefig("clustering.png", dpi=150, bbox_inches="tight")
