"""Quasars in the catalogue at one redshift: black hole mass versus halo mass,
and the luminosity function counted directly from the catalogue.

    python plot_catalogue_quasars.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
name = "z02.00"                               # part of the file name: redshift 2
volume = 2800.0 ** 3                          # volume of the simulation [Mpc^3]

with h5py.File(f"{data}/catalogue_{name}.hdf5", "r") as f:
    L = f["L_bol_Lsun"][:].astype(float) * 3.826e33                  # erg/s
    quasar = L > 1e44                         # the catalogue is complete above this
    logL = np.log10(L[quasar])
    logM_bh = np.log10(f["M_BH"][:][quasar])
    logM_halo = np.log10(f["M_halo"][:][quasar])
print(quasar.sum(), "quasars at z =", float(name[1:]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.hexbin(logM_halo, logM_bh, bins="log", gridsize=70, cmap="magma", mincnt=1)
ax1.set(xlabel=r"$\log_{10} M_{\rm halo}$ [M$_\odot$]", ylabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]",
        title=r"quasars above $10^{44}$ erg s$^{-1}$")

# luminosity function from the catalogue, compared with the released one
edges = np.arange(44.0, 48.6, 0.25)
counts, _ = np.histogram(logL, bins=edges)
centres = 0.5 * (edges[1:] + edges[:-1])
ax2.plot(centres, np.log10(np.maximum(counts, 0.1) / volume / 0.25), "o", label="from the catalogue")
with h5py.File(f"{data}/summary_statistics.hdf5", "r") as f:
    i = np.argmin(abs(f["redshifts_saved"][:] - float(name[1:])))
    ax2.plot(f["log_lbins"][:], f["log_qlfs"][i], "k", label="summary_statistics.hdf5")
ax2.set(xlabel=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]",
        ylabel=r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]", ylim=(-9.5, -3.5))
ax2.legend()
fig.savefig("catalogue_quasars.png", dpi=150, bbox_inches="tight")
