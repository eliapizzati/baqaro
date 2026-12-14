"""Positions: where the bright quasars are in a thin slice of the simulation box.

    python plot_catalogue_positions.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt

data = sys.argv[1] if len(sys.argv) > 1 else "."
name = "z02.00"                               # part of the file name: redshift 2

with h5py.File(f"{data}/catalogue_{name}.hdf5", "r") as f:
    L = f["L_bol_Lsun"][:].astype(float) * 3.826e33                  # erg/s
    x, y, z = f["x"][:], f["y"][:], f["z"][:]                        # comoving Mpc, 0 to 2800

in_slice = z < 50                             # a slice 50 Mpc thick
faint = in_slice & (L > 1e45)
bright = in_slice & (L > 1e46)

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(x[faint], y[faint], ",", color="0.6")
ax.plot(x[bright], y[bright], ".", color="C3", ms=3,
        label=r"$L_{\rm bol} > 10^{46}$ erg s$^{-1}$")
ax.set(xlabel="x [comoving Mpc]", ylabel="y [comoving Mpc]", xlim=(0, 2800), ylim=(0, 2800),
       aspect="equal", title=r"quasars above $10^{45}$ erg s$^{-1}$ in a 50 Mpc slice, z = 2")
ax.legend(loc="upper right")
fig.savefig("catalogue_positions.png", dpi=150, bbox_inches="tight")
