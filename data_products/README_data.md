# BAQARO data products (small files)

The small files of the BAQARO data release (Pizzati, Hennawi & Schaye 2026,
MNRAS, [doi:10.1093/mnras/stag2348](https://doi.org/10.1093/mnras/stag2348)),
kept here so that you can use them without downloading anything else. They are
identical to the ones on Zenodo,
[doi:10.5281/zenodo.25164939](https://doi.org/10.5281/zenodo.25164939), where
you also find the large files: the MCMC chains, the catalogue of quasars and
massive black holes, and the growth histories of individual black holes. The
README of the Zenodo record describes every file in detail.

You need only `numpy` and `h5py` to read them (plus `matplotlib` for the
examples), nothing from this repository.

| file | what it is |
|---|---|
| `summary_statistics.hdf5` | The predictions of the best-fitting model at 41 redshifts (z = 8.7 to 0): quasar luminosity function, black hole mass function, Eddington ratio distribution, host halo mass function |
| `posterior_bands.hdf5` | The 1σ uncertainty of the same four predictions (17 redshifts, z = 7.3 to 0) |
| `clustering.hdf5` | Clustering of quasars in the model: correlation functions at z = 2.5, 4 and 6.1, and the quasar bias versus redshift |
| `distribution_moments.hdf5` | Mean and percentiles of the Eddington ratio versus redshift, for all black holes |
| `emulator_qlf.hdf5`, `emulator_bhmf.hdf5`, `emulator_cerdf.hdf5`, `emulator_qhmf.hdf5`, `predict.py` | Emulators: the four predictions for any choice of the model parameters, in milliseconds |
| `examples/` | Short plotting scripts, one figure each |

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

## Good to know

- All predictions are base-10 logarithms of number densities in Mpc⁻³ dex⁻¹.
  Lengths are comoving and without factors of h, masses are in M☉, and
  luminosities are bolometric.
- Empty bins are `-inf` in `summary_statistics.hdf5`. In the emulators and in
  `posterior_bands.hdf5`, values below about −9.5 correspond to empty bins.
- The emulators are only valid inside `emu.param_ranges`.
- The observational data the model is compared with in the paper are in
  [`baqaro/obs_data/`](../baqaro/obs_data/).

## Licence and citation

These files are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the code in this
repository is MIT). If you use them, please cite the paper above and the Zenodo
record. They are derived from the FLAMINGO simulations: please also cite Schaye
et al. (2023), Kugel et al. (2023) and Helly et al. (2026), and include the
acknowledgement text given at
<https://dataweb.cosma.dur.ac.uk:8443/flamingo/acknowledgements.html>.
