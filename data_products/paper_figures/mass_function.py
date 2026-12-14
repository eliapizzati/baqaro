"""Black hole mass function of the model at z = 0 compared with estimates for
the local Universe (as in the local-relations figure of the paper).

    python paper_figures/mass_function.py [DATA_FOLDER]
"""
import pathlib
import sys
import h5py
import matplotlib.pyplot as plt

data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent

model = h5py.File(data / "summary_statistics.hdf5", "r")
obs = h5py.File(data / "observations.hdf5", "r")["mass_function_local"]

fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
for name, color in zip(obs, ["C7", "C1", "C2", "C0", "C8"]):
    g = obs[name]
    ax.fill_between(g["log_M_BH"][:], g["log_phi_low"][:], g["log_phi_high"][:], color=color, alpha=0.35,
                    label=g.attrs["label"])
ax.plot(model["log_mbins_bhmf"][:], model["log_bhmfs"][-1], color="indigo", lw=2.5,
        label=f"model, z = {model['redshifts_saved'][-1]:g}")       # the last redshift is z = 0
ax.set(xlabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]", ylabel=r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]",
       xlim=(7, 11), ylim=(-7.5, -1.5))
ax.legend(frameon=False, loc="lower left")
fig.savefig("paper_mass_function.png", dpi=150)
