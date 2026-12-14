"""Black hole mass function at several redshifts.

    python plot_mass_function.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
redshifts = [0.0, 1.0, 2.0, 4.0, 6.14]

with h5py.File(f"{data}/summary_statistics.hdf5", "r") as f:
    z_model = f["redshifts_saved"][:]
    logM = f["log_mbins_bhmf"][:]             # log10 M_BH [Msun]
    bhmf = f["log_bhmfs"][:]                  # log10 Phi [Mpc^-3 dex^-1]

fig, ax = plt.subplots(figsize=(6, 4.5))
for z, color in zip(redshifts, plt.cm.viridis(np.linspace(0, 0.9, len(redshifts)))):
    i = np.argmin(abs(z_model - z))
    ax.plot(logM, bhmf[i], color=color, label=f"z = {z_model[i]:.1f}")
ax.set(xlabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]",
       ylabel=r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]", ylim=(-9.5, -1.5))
ax.legend()
fig.savefig("mass_function.png", dpi=150, bbox_inches="tight")
