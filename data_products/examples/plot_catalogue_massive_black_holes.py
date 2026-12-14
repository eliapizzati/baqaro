"""Massive black holes in the catalogue at one redshift: black hole mass versus
halo mass, and the fraction that shine as quasars.

    python plot_catalogue_massive_black_holes.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
name = "z02.00"                               # part of the file name: redshift 2

with h5py.File(f"{data}/catalogue_{name}.hdf5", "r") as f:
    M_bh = f["M_BH"][:]
    massive = M_bh > 10 ** 7.0                # the catalogue is complete above this
    logM_bh = np.log10(M_bh[massive])
    logM_halo = np.log10(f["M_halo"][:][massive])
    L = f["L_bol_Lsun"][:][massive].astype(float) * 3.826e33         # erg/s, 0 if not accreting
print(massive.sum(), "massive black holes at z =", float(name[1:]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.hexbin(logM_halo, logM_bh, bins="log", gridsize=70, cmap="magma", mincnt=1)
ax1.set(xlabel=r"$\log_{10} M_{\rm halo}$ [M$_\odot$]", ylabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]",
        title=r"all black holes above $10^{7}$ M$_\odot$")

edges = np.arange(7.0, 10.6, 0.25)
centres = 0.5 * (edges[1:] + edges[:-1])
total, _ = np.histogram(logM_bh, bins=edges)
for log_L_min, color in [(44, "C0"), (45, "C1"), (46, "C3")]:
    bright, _ = np.histogram(logM_bh[L > 10.0 ** log_L_min], bins=edges)
    ax2.plot(centres, bright / np.maximum(total, 1), color=color,
             label=rf"$L_{{\rm bol}} > 10^{{{log_L_min}}}$ erg s$^{{-1}}$")
ax2.set(xlabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]", ylabel="fraction of black holes",
        yscale="log", ylim=(1e-4, 1))
ax2.legend()
fig.savefig("catalogue_massive_black_holes.png", dpi=150, bbox_inches="tight")
