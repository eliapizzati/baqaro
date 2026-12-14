"""Posterior distribution of the six model parameters from the main chain.

    python plot_posterior.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
labels = [r"$\log \eta_{\rm av,0}$", r"$\eta_{\rm av,slope}$", r"$\sigma_{\rm acc}$",
          r"$\log \tau_{\rm coherence}$", r"$\log M_{\rm seed}$", r"$\sigma_{\rm seed}$"]

with h5py.File(f"{data}/chain_qlf_cerdf_corr.hdf5", "r") as f:
    names = list(f.attrs["param_names"])
    chain = f["mcmc/chain"][20000::100]       # drop the burn-in, keep one step in 100
samples = chain.reshape(-1, 6)
samples[:, names.index("logfseed")] += 10.5   # seed mass in a 10^10.5 Msun halo

print("median and 16-84% range of each parameter (the seed mass as log10 M_seed):")
for name, column in zip(names, samples.T):
    low, median, high = np.percentile(column, [16, 50, 84])
    name = "log M_seed" if name == "logfseed" else name
    print(f"{name:18s} {median:7.3f}  +{high - median:.3f}  -{median - low:.3f}")

fig, axes = plt.subplots(6, 6, figsize=(11, 11))
for i in range(6):
    for j in range(6):
        ax = axes[i, j]
        if j > i:
            ax.axis("off")
            continue
        if i == j:
            ax.hist(samples[:, i], bins=40, histtype="step", color="k")
            ax.set_yticks([])
        else:
            ax.hist2d(samples[:, j], samples[:, i], bins=40, cmap="Blues")
            if j > 0:
                ax.set_yticklabels([])
        if i < 5:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(labels[j])
        if j == 0 and i > 0:
            ax.set_ylabel(labels[i])
fig.subplots_adjust(wspace=0.08, hspace=0.08)
fig.savefig("posterior.png", dpi=130, bbox_inches="tight")
