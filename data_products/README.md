# BAQARO data products (small files)

The small files of the BAQARO data release (Pizzati, Hennawi & Schaye 2026,
MNRAS, [doi:10.1093/mnras/stag2348](https://doi.org/10.1093/mnras/stag2348)),
kept here so that you can use them without downloading anything else. They are
identical to the ones on Zenodo,
[doi:10.5281/zenodo.25164939](https://doi.org/10.5281/zenodo.25164939), where
you also find the large files: the MCMC chains, the catalogue of quasars and
massive black holes, and the growth histories of individual black holes. The
README of the Zenodo record describes every file in detail; a copy is in
[`DATA_RELEASE.md`](DATA_RELEASE.md).

You need only `numpy` and `h5py` to read them (plus `matplotlib` for the
examples), nothing from this repository.

| file | what it is |
|---|---|
| `summary_statistics.hdf5` | The predictions of the best-fitting model: quasar luminosity function, black hole mass function, Eddington ratio distribution and host halo mass function of quasars at 41 redshifts (z = 8.7 to 0), and the clustering of quasars (group `clustering`: bias versus redshift, correlation functions at z = 2.5, 4 and 6.1) |
| `posterior_percentiles.hdf5` | The 16th, 50th and 84th percentiles of the same four predictions over the fit, that is, their 1σ uncertainty (17 redshifts, z = 7.3 to 0) |
| `accretion_rate_distribution.hdf5` | How all black holes accrete, not only quasars: mean and percentiles, versus redshift, of the Eddington ratio (of the luminosity and of the mass accretion rate) and of the gas supply of the subhalo |
| `emulator_qlf.hdf5`, `emulator_bhmf.hdf5`, `emulator_cerdf.hdf5`, `emulator_qhmf.hdf5`, `predict.py` | Emulators: the four predictions for any choice of the model parameters, in milliseconds |
| `observations.hdf5` | The measurements the paper compares the model with: quasar luminosity functions, clustering, quasar bias, Eddington ratios of SDSS quasars, local black hole mass functions |
| `paper_figures/` | Scripts that redraw five comparison figures of the paper from the files above, and the figures they make |
| `examples/` | Short plotting scripts for the model files, one figure each |

## Quick start

```python
import h5py
f = h5py.File("summary_statistics.hdf5", "r")
z    = f["redshifts_saved"][:]     # 41 redshifts, from 8.7 down to 0
logL = f["log_lbins"][:]           # log10 of L_bol in erg/s
qlf  = f["log_qlfs"][:]            # log10 of the luminosity function, shape (41, 40)
```

To get the luminosity function for other model parameters:

```python
from predict import load, predict
emu = load("emulator_qlf.hdf5")
print(emu.param_names, emu.param_ranges)      # the six parameters and their valid ranges
qlf = predict(emu, [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323])[0]   # (17, 40)
```

The vector above is the best fit of the paper. To make a figure, run for
example

```bash
python examples/plot_luminosity_function.py
```

from this folder. The examples that read the catalogue, the chains or the
growth histories need those files from Zenodo in the same folder.

## Reproducing figures of the paper

The scripts in `paper_figures/` compare the best-fitting model with the
observations, as in the paper. They read only files of this folder:

```bash
python paper_figures/luminosity_function.py
```

| script | figure | model from | observations |
|---|---|---|---|
| `luminosity_function.py` | quasar luminosity function at z = 0.2 to 6 | `summary_statistics`, `posterior_percentiles` | Shen et al. (2020) compilation |
| `eddington_ratios.py` | Eddington ratio distribution of quasars in bins of luminosity and redshift | `summary_statistics` | SDSS quasars (Wu & Shen 2022) |
| `clustering.py` | quasar correlation functions at z = 2.5, 4 and 6.1 | `summary_statistics` | Eftekharzadeh et al. (2015), Shen et al. (2007), ASPIRE, EIGER |
| `quasar_bias.py` | quasar bias versus redshift | `summary_statistics` | compilation of measurements |
| `mass_function.py` | black hole mass function at z = 0 | `summary_statistics` | five estimates for the local Universe |

Each script writes its figure in the folder you run it from; the figures
they make are also in `paper_figures/figures/`. They show the same model and
data as the paper, with a simpler layout.

`observations.hdf5` holds published results of other authors, collected here
for convenience. Each group has a `content` attribute that describes it and a
`reference` attribute: if you use these measurements, cite the original papers.
The same data, with the code that prepares them for the fit, are in
[`baqaro/obs_data/`](../baqaro/obs_data/).

## Good to know

- All predictions are base-10 logarithms of number densities in Mpc⁻³ dex⁻¹.
  Lengths are comoving and without factors of h, masses are in M☉, and
  luminosities are bolometric, in erg/s.
- Empty bins are `-inf` in `summary_statistics.hdf5`. In the emulators and in
  `posterior_percentiles.hdf5`, values below about −9.5 correspond to empty bins.
- `summary_statistics.hdf5` is the model itself, run on the whole simulation
  with the best-fitting parameters. The emulators are a fast approximation of
  it for other parameters: at the best fit they agree with the model run to
  about 0.03 dex in the luminosity and mass functions, in the bins that hold
  more than 1000 objects, and they are less accurate where objects are few.
- The emulators are only valid inside `emu.param_ranges`.

## Licence and citation

The model files are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the code in this
repository is MIT). `observations.hdf5` is not ours to license: it collects
published measurements, to be cited from the original papers. If you use the
model files, please cite the paper above and the Zenodo record. They are derived from the FLAMINGO simulations: please also cite Schaye
et al. (2023), Kugel et al. (2023) and Helly et al. (2026), and include the
acknowledgement text given at
<https://dataweb.cosma.dur.ac.uk:8443/flamingo/acknowledgements.html>.
