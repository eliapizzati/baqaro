"""Use the emulator to see how the luminosity function responds to each of the
six model parameters, varied one at a time over its valid range.

    python plot_emulator.py [DATA_FOLDER]
"""
import sys
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, data)
from predict import load, predict

best_fit = [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323]
labels = [r"$\log \eta_{\rm av,0}$", r"$\eta_{\rm av,slope}$", r"$\sigma_{\rm acc}$ [dex]",
          r"$\log (\tau_{\rm coherence}$/yr)", r"$\log M_{\rm seed} - 10.5$", r"$\sigma_{\rm seed}$ [dex]"]
redshift = 2.0

emu = load(f"{data}/emulator_qlf.hdf5")
print("parameters:", emu.param_names)
print("valid ranges:", emu.param_ranges)
iz = np.argmin(abs(emu.axes["redshift"] - redshift))
logL = emu.axes["log_bins"]
reference = predict(emu, best_fit)[0][iz]

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, constrained_layout=True)
for p, ax in enumerate(axes.flat):
    low, high = emu.param_ranges[p]           # the emulator is valid only inside this range
    values = np.linspace(low, high, 8)
    norm = plt.Normalize(low, high)
    for value in values:
        theta = list(best_fit)
        theta[p] = value
        ax.plot(logL, predict(emu, theta)[0][iz], color=plt.cm.coolwarm(norm(value)))
    ax.plot(logL, reference, "k--", lw=2, label="best fit")
    fig.colorbar(plt.cm.ScalarMappable(norm, "coolwarm"), ax=ax, pad=0.02)
    ax.set_title(labels[p])
    ax.set_ylim(-9.5, -3)                     # below -9.5 the bins are empty
for ax in axes[1]:
    ax.set_xlabel(r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]")
axes[0, 0].legend(loc="lower left")
fig.suptitle(f"Quasar luminosity function at z = {emu.axes['redshift'][iz]:.1f}, "
             "changing one parameter at a time")
fig.savefig("emulator.png", dpi=150, bbox_inches="tight")
