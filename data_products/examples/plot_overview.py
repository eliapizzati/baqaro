"""Overview of the release: one panel for each kind of file.

    python plot_overview.py [DATA_FOLDER]
"""
import sys
import h5py
import matplotlib.pyplot as plt
import numpy as np

data = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, data)
from predict import load, predict

L_SUN = 3.828e33                              # erg/s
volume = 2800.0 ** 3                          # volume of the simulation [Mpc^3]
catalogues = {0.5: "z00.50", 2.0: "z02.00", 3.94: "z03.94", 6.14: "z06.14"}
colors = dict(zip(catalogues, plt.cm.viridis(np.linspace(0, 0.9, 4))))
best_fit = [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323]
phi_label = r"$\log_{10} \Phi$ [Mpc$^{-3}$ dex$^{-1}$]"

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 11,
                     "legend.frameon": False})
fig = plt.figure(figsize=(18, 16.5), constrained_layout=True)
grid = fig.add_gridspec(3, 3)


def panel(cell, title, source):
    ax = fig.add_subplot(cell)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_title(source, loc="right", fontsize=10, color="0.4", family="monospace")
    return ax


# 1-3. the model predictions at 41 redshifts
stats = h5py.File(f"{data}/summary_statistics.hdf5", "r")
bands = h5py.File(f"{data}/posterior_bands.hdf5", "r")
z_model = stats["redshifts_saved"][:]
ax1 = panel(grid[0, 0], "Quasar luminosity function", "summary_statistics")
ax2 = panel(grid[0, 1], "Black hole mass function", "summary_statistics")
ax3 = panel(grid[0, 2], "Eddington ratios of quasars", "summary_statistics")
k = np.argmin(abs(stats["log_L_threshold"][:] - 46.0))
log_lambda = stats["log_etabins"][:]
edges = np.arange(44.0, 48.6, 0.25)
for z, color in colors.items():
    i = np.argmin(abs(z_model - z))
    j = np.argmin(abs(bands["qlf/axes/redshift"][:] - z))
    low, high = bands["qlf/log_p16"][j], bands["qlf/log_p84"][j]
    ok = low > -9.5                           # below this the bins are empty
    ax1.fill_between(bands["qlf/axes/log_bins"][:][ok], low[ok], high[ok], color=color, alpha=0.3)
    ax1.plot(stats["log_lbins"][:], stats["log_qlfs"][i], color=color, label=f"z = {z_model[i]:.1f}")
    with h5py.File(f"{data}/catalogue_{catalogues[z]}.hdf5", "r") as f:      # counted from the catalogue
        L = f["L_bol_Lsun"][:]
        counts, _ = np.histogram(np.log10(L[L > 0]) + np.log10(L_SUN), bins=edges)
    ax1.plot(edges[:-1] + 0.125, np.log10(np.maximum(counts, 0.1) / volume / 0.25), "o", color=color, ms=4)
    ax2.plot(stats["log_mbins_bhmf"][:], stats["log_bhmfs"][i], color=color)
    cerdf = 10.0 ** stats["log_cerdfs"][i, k]
    ax3.plot(log_lambda, cerdf / (cerdf.sum() * (log_lambda[1] - log_lambda[0])), color=color)
ax1.plot([], [], "o", color="0.4", ms=4, label="catalogue")
ax1.fill_between([], [], [], color="0.4", alpha=0.3, label=r"1$\sigma$ (posterior_bands)")
ax1.set(xlabel=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]", ylabel=phi_label, ylim=(-9.5, -3))
ax1.legend()
ax2.set(xlabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]", ylabel=phi_label, ylim=(-9.5, -1.5))
ax3.set(xlabel=r"$\log_{10} \lambda_{\rm Edd}$", ylabel="probability density", xlim=(-3, 1))
ax3.text(0.04, 0.93, r"$L_{\rm bol} > 10^{46}$ erg s$^{-1}$", transform=ax3.transAxes)

# 4. clustering
ax = panel(grid[1, 0], "Quasar bias", "clustering")
with h5py.File(f"{data}/clustering.hdf5", "r") as f:
    g = f["bias"]
    for i, color in enumerate(plt.cm.plasma(np.linspace(0, 0.8, 4))):
        ax.plot(g["redshift"][:], g["bias"][i], color=color,
                label=rf"$10^{{{g['log_L_bol_min'][i]:g}}}$ to $10^{{{g['log_L_bol_max'][i]:g}}}$ erg s$^{{-1}}$")
ax.set(xlabel="redshift", ylabel="bias", yscale="log")
ax.legend()

# 5. emulator: the luminosity function at z = 2 for other values of one parameter
ax = panel(grid[1, 1], r"Changing the scatter $\sigma_{\rm acc}$ (z = 2)", "emulator_qlf")
emu = load(f"{data}/emulator_qlf.hdf5")
iz = np.argmin(abs(emu.axes["redshift"] - 2.0))
for value, color in zip([0.3, 0.4, 0.5, 0.6, 0.7], plt.cm.coolwarm(np.linspace(0, 1, 5))):
    theta = list(best_fit)
    theta[2] = value
    ax.plot(emu.axes["log_bins"], predict(emu, theta)[0][iz], color=color, label=f"{value}")
ax.set(xlabel=r"$\log_{10} L_{\rm bol}$ [erg s$^{-1}$]", ylabel=phi_label, ylim=(-9.5, -2))
ax.legend(title=r"$\sigma_{\rm acc}$ [dex]", ncol=2)

# 6. posterior of the six parameters
labels = [r"$\log \eta_{\rm av,0}$", r"$\eta_{\rm av,slope}$", r"$\sigma_{\rm acc}$",
          r"$\log \tau_{\rm coherence}$", r"$\log M_{\rm seed}$", r"$\sigma_{\rm seed}$"]
with h5py.File(f"{data}/chain_qlf_cerdf_corr.hdf5", "r") as f:
    samples = f["mcmc/chain"][20000::100].reshape(-1, 6)       # drop the burn-in
samples[:, 4] += 10.5                         # seed mass in a 10^10.5 Msun halo
sub = grid[1, 2].subgridspec(3, 2)
for p in range(6):
    ax = fig.add_subplot(sub[p // 2, p % 2])
    low, median, high = np.percentile(samples[:, p], [16, 50, 84])
    ax.hist(samples[:, p], bins=50, range=np.percentile(samples[:, p], [0.5, 99.5]), color="C0", alpha=0.7)
    ax.axvline(median, color="k")
    ax.set_yticks([])
    ax.set_xlabel(f"{labels[p]} = ${median:.2f}^{{+{high - median:.2f}}}_{{-{median - low:.2f}}}$")
    if p == 0:
        ax.set_title("Fitted parameters", loc="left", fontweight="bold")
    if p == 1:
        ax.set_title("chain_qlf_cerdf_corr", loc="right", fontsize=10, color="0.4", family="monospace")

# 7-8. catalogue at z = 2: black hole versus halo mass, and positions
with h5py.File(f"{data}/catalogue_z02.00.hdf5", "r") as f:
    L = f["L_bol_Lsun"][:].astype(float) * L_SUN
    M_bh, M_halo = f["M_BH"][:], f["M_halo"][:]
    x, y, z = f["x"][:], f["y"][:], f["z"][:]
ax = panel(grid[2, 0], "Quasars at z = 2", "catalogue_z02.00")
quasar = L > 1e44
ax.hexbin(np.log10(M_halo[quasar]), np.log10(M_bh[quasar]), bins="log", gridsize=70, cmap="magma", mincnt=1)
ax.set(xlabel=r"$\log_{10} M_{\rm halo}$ [M$_\odot$]", ylabel=r"$\log_{10} M_{\rm BH}$ [M$_\odot$]")
ax = panel(grid[2, 1], "Positions (slice of 30 Mpc)", "catalogue_z02.00")
near = (x < 600) & (y < 600) & (z < 30)
ax.plot(x[near], y[near], ".", color="0.6", ms=1.5, label="all entries")
bright = near & (L > 1e46)
ax.plot(x[bright], y[bright], ".", color="C3", ms=7, label=r"$L_{\rm bol} > 10^{46}$ erg s$^{-1}$")
ax.set(xlabel="x [comoving Mpc]", ylabel="y [comoving Mpc]", xlim=(0, 600), ylim=(0, 600), aspect="equal")
ax.legend(loc="upper right", frameon=True, markerscale=3)

# 9. growth histories: mass of five black holes, and the lightcurve of one of them
sub = grid[2, 2].subgridspec(2, 1)
ax_m, ax_l = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
with h5py.File(f"{data}/firstborn100_fine_history.hdf5", "r") as f:
    chosen = np.sort(np.argsort(f["black_hole_masses_all"][-1])[-5:])        # most massive at z = 0
    t = f["full_history/times_full_history"][:]                              # cosmic time [Gyr]
    for j, color in zip(chosen, plt.cm.viridis(np.linspace(0, 0.9, 5))):     # one black hole at a time
        m = f["full_history/black_hole_masses_full_history"][:, j]
        ax_m.plot(t[m > 0], m[m > 0], color=color)
    lum = f["full_history/Lbols_full_history"][:, chosen[0]].astype(float) * L_SUN
peak = t[np.argmax(lum)]
zoom = abs(t - peak) < 0.1
ax_l.plot((t[zoom] - peak) * 1e3, np.maximum(lum[zoom], 1e40), "k", lw=0.8)
ax_m.set(xlabel="cosmic time [Gyr]", ylabel=r"$M_{\rm BH}$ [M$_\odot$]", yscale="log")
ax_m.set_title("Growth histories", loc="left", fontweight="bold")
ax_m.set_title("firstborn100_fine_history", loc="right", fontsize=10, color="0.4", family="monospace")
ax_l.set(xlabel="time around the brightest moment [Myr]", ylabel=r"$L_{\rm bol}$ [erg s$^{-1}$]",
         yscale="log", ylim=(1e42, None))

fig.savefig("overview.png", dpi=130, bbox_inches="tight")
