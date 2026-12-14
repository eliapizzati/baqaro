"""Use the emulator to see how the luminosity function changes with one parameter.

    python plot_emulator.py [DATA_FOLDER]
"""
import sys
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, data)
from predict import load, predict

best_fit = [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323]
parameter = "std_0"                           # the scatter of the accretion rate
values = [0.3, 0.4, 0.5, 0.6, 0.7]
redshift = 2.0

emu = load(f"{data}/emulator_qlf.hdf5")
print("parameters:", emu.param_names)
print("valid ranges:", emu.param_ranges)
p = emu.param_names.index(parameter)
iz = np.argmin(abs(emu.axes["redshift"] - redshift))
logL = emu.axes["log_bins"]

fig, ax = plt.subplots(figsize=(6, 4.5))
for value, color in zip(values, plt.cm.plasma(np.linspace(0, 0.85, len(values)))):
    theta = list(best_fit)
    theta[p] = value
    qlf = predict(emu, theta)[0][iz]
    ok = qlf > -9.5                           # below this the bins are empty
    ax.plot(logL[ok], qlf[ok], color=color, label=f"{parameter} = {value}")
ax.set(xlabel=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]",
       ylabel=r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]",
       title=f"z = {emu.axes['redshift'][iz]:.1f}")
ax.legend()
fig.savefig("emulator.png", dpi=150, bbox_inches="tight")
