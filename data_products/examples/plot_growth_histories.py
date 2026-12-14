"""Growth histories: mass and luminosity through time for the five most massive
black holes at z = 0 in the first growth-history file.

    python plot_growth_histories.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."

with h5py.File(f"{data}/firstborn100_fine_history.hdf5", "r") as f:
    final_mass = f["black_hole_masses_all"][-1]          # masses at the last snapshot (z = 0)
    chosen = np.sort(np.argsort(final_mass)[-5:])        # the five most massive
    t = f["full_history/times_full_history"][:]          # cosmic time [Gyr]
    # read one black hole at a time (reading by time step is very slow)
    mass = [f["full_history/black_hole_masses_full_history"][:, j] for j in chosen]
    lum = [f["full_history/Lbols_full_history"][:, j].astype(float) * 3.828e33 for j in chosen]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
for m, color in zip(mass, plt.cm.viridis(np.linspace(0, 0.9, 5))):
    alive = m > 0                                        # zero before the black hole forms
    ax1.plot(t[alive], m[alive], color=color)
ax1.set(ylabel=r"$M_{\rm BH}$ [M$_\odot$]", yscale="log")

# lightcurve of the first one, zoomed on 200 Myr around its brightest moment
L = lum[0]
peak = t[np.argmax(L)]
zoom = (t > peak - 0.1) & (t < peak + 0.1)
ax2.plot(t[zoom], np.maximum(L[zoom], 1e40), color="k", lw=0.8)
ax2.set(xlabel="cosmic time [Gyr]", ylabel=r"$L_{\rm bol}$ [erg s$^{-1}$]", yscale="log",
        ylim=(1e42, None))
ax1.set_xlabel("cosmic time [Gyr]")
ax2.set_title("lightcurve of one of them around its brightest moment", fontsize=10)
fig.tight_layout()
fig.savefig("growth_histories.png", dpi=150, bbox_inches="tight")
