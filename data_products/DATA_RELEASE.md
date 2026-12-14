# BAQARO data release 1

Data products of BAQARO, a semi-empirical model of supermassive black hole
growth and quasar activity (Pizzati, Hennawi & Schaye 2026, MNRAS,
[doi:10.1093/mnras/stag2348](https://doi.org/10.1093/mnras/stag2348),
[arXiv:2609.12061](https://arxiv.org/abs/2609.12061)).

The model places a black hole in every dark matter subhalo of the FLAMINGO-10k
simulation (a 2.8 Gpc box) and grows it along the subhalo's merger tree, from
z = 30 to z = 0. A subhalo is either a halo of its own or a smaller one that
orbits inside a larger halo. Wherever a "halo mass" appears below, it is the
mass of the subhalo that hosts the black hole (the highest mass it ever
reached). Everything in this release comes from the best-fitting model of the
paper.

Code: <https://github.com/eliapizzati/baqaro>.
Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## What you can download

All files sit in one folder. Download only the ones you need. You need only
`numpy` and `h5py` to read them (plus `matplotlib` for the example scripts).
There are three kinds of files.

**1. The best-fitting model.** The output of the model itself, run on the whole
simulation with the best-fitting parameters of the paper.

| file | size | what it is |
|---|---|---|
| `summary_statistics.hdf5` | 0.3 MB | The predictions of the model: quasar luminosity function, black hole mass function, Eddington ratio distribution of quasars and host halo mass function of quasars at 41 redshifts, and the clustering of quasars (bias versus redshift, correlation functions at z = 2.5, 4 and 6.1) |
| `accretion_rate_distribution.hdf5` | 0.1 MB | How all black holes accrete, not only quasars: mean and percentiles, versus redshift, of the Eddington ratio (of the luminosity and of the mass accretion rate) and of the gas supply of the subhalo |
| `catalogue_z*.hdf5` (21 files) | 13.8 GB | Catalogue of black holes at 21 redshifts, with their positions: all quasars brighter than 10⁴⁴ erg/s and all black holes more massive than 10⁷ M☉ |
| `firstborn100_fine_history.hdf5` | 0.3 GB | Complete growth histories, from z = 30 to z = 0, of the black holes in the 100 earliest-forming subhalos |
| `massive_halos_logM11.5_fine_to_z5.9.hdf5` | 19 GB | Complete growth histories, from z = 30 to z = 5.9, of the black holes in all subhalos more massive than 10^11.5 M☉ at z = 5.9 |
| `massive_halos_logM13.5_fine_to_z2.0.hdf5` | 1.3 GB | Growth histories, from z = 30 to z = 2, of the black holes in all subhalos more massive than 10^13.5 M☉ at z = 2 |

**2. Emulators.** A fast approximation of the model for other values of its
parameters. An emulator is not a run of the model (see the quick start below).

| file | size | what it is |
|---|---|---|
| `emulator_qlf.hdf5`, `emulator_bhmf.hdf5`, `emulator_cerdf.hdf5`, `emulator_qhmf.hdf5`, `predict.py` | 8 MB | The four predictions of `summary_statistics.hdf5` for any choice of the six model parameters, in milliseconds |

**3. The fit to the observations.**

| file | size | what it is |
|---|---|---|
| `chain_*.hdf5` (4 files) | 70 to 110 MB each | MCMC chains: the values of the six parameters allowed by the observations |
| `posterior_percentiles.hdf5` | 0.5 MB | The 16th, 50th and 84th percentiles of the four predictions over the main chain, that is, their 1σ uncertainty |

And two more files: `examples.zip` (2.7 MB), with example scripts and the
figures they make, and `MANIFEST.json`, with the size and checksum of every
file.

## Quick start

**The best-fitting model.** What the model predicts is in
`summary_statistics.hdf5`. These numbers come from the model itself, run on the
whole simulation:

```python
import h5py
f = h5py.File("summary_statistics.hdf5", "r")
z    = f["redshifts_saved"][:]     # 41 redshifts, from 8.7 down to 0
logL = f["log_lbins"][:]           # log10 of L_bol in erg/s
qlf  = f["log_qlfs"][:]            # log10 of the luminosity function, shape (41, 40)
```

The individual black holes of the same run are in the catalogue, one file per
redshift:

```python
f = h5py.File("catalogue_z02.00.hdf5", "r")          # redshift 2
M_BH  = f["M_BH"][:]                                 # black hole masses in M_sun
x, y, z = f["x"][:], f["y"][:], f["z"][:]            # positions in comoving Mpc
```

**Other values of the parameters.** Running the model takes hours on a large
machine, so it was run in full only for the best-fitting parameters. To see
what it predicts for other parameters, use the emulators. An emulator
interpolates between thousands of runs of the model, made with different
parameters, and returns the same four predictions in milliseconds.
It is an approximation: for the best-fitting model, use the files above.

```python
from predict import load, predict
emu = load("emulator_qlf.hdf5")
theta = [-1.23, 0.84, 0.50, 5.82, -6.38, 0.50]       # the six parameters (see the next section)
qlf = predict(emu, theta)[0]                         # shape (17 redshifts, 40 luminosities)
z, logL = emu.axes["redshift"], emu.axes["log_bins"]
```

## The model parameters

The model has six free parameters. The values below are the best fit of the
paper, obtained from a joint fit to the quasar luminosity function, the
Eddington ratio distribution of quasars and quasar clustering.

| name in the files | symbol in the paper | best fit | meaning |
|---|---|---|---|
| `log_eta_mean_0` | log η_av,0 | −1.230 | typical accretion rate (in Eddington units) of a black hole whose subhalo gains gas at a specific rate of 1 Gyr⁻¹ |
| `log_eta_mean_evol` | η_av,slope | 0.840 | how fast the typical accretion rate rises with the gas supply of the subhalo (power-law index) |
| `std_0` | σ_acc | 0.496 | scatter of the accretion rate around the typical value, in dex |
| `logtcoherence` | log τ_coherence | 5.824 | log₁₀ of the time (in years) over which the accretion rate stays constant |
| `logfseed` | log M_seed − 10.5 | −6.377 | log₁₀ of the ratio between the seed black hole mass and the halo mass. For a 10^10.5 M☉ subhalo the seed is 10^4.12 M☉, the value quoted in the paper |
| `sigmaseed` | σ_seed | 0.496 | scatter of the seed mass, in dex |

Parameters are always given in this order. The exact values are stored in
`posterior_percentiles.hdf5` (`bestfit_parameters`).

## The files in detail

### Model predictions: `summary_statistics.hdf5`

Four quantities at 41 redshifts between z = 8.7 and z = 0. All values are
base-10 logarithms of number densities in Mpc⁻³ dex⁻¹.

| dataset | quantity | axes |
|---|---|---|
| `log_qlfs` | quasar luminosity function | redshift, luminosity (`log_lbins`) |
| `log_bhmfs` | mass function of all black holes | redshift, black hole mass (`log_mbins_bhmf`) |
| `log_cerdfs` | Eddington ratio distribution of quasars | redshift, luminosity threshold (`log_L_threshold`), Eddington ratio (`log_etabins`) |
| `log_qhmfs` | host halo mass function of quasars | redshift, luminosity threshold (`log_L_threshold`), halo mass (`log_mbins_qhmf`) |

The redshifts are in `redshifts_saved`, from high to low. The last two
quantities are given for all quasars above each of 21 luminosity thresholds.
They are number densities, not normalised distributions: divide by their sum
if you want a shape. Empty bins are `-inf`. The axes give the centres of the
bins, as base-10 logarithms (luminosities in erg/s, masses in M☉).
`log_etabins` is the Eddington ratio of the luminosity (`lambda_Edd` in the
catalogue).

The same file has the clustering of the quasars, in the group `clustering`.
Lengths are in comoving Mpc.

| group | quantity | quasars |
|---|---|---|
| `clustering/bias` | bias of quasars (`bias`) versus `redshift` (27 values between z = 0 and 7) | in four luminosity bins, from `log_L_bol_min` to `log_L_bol_max` (erg/s) |
| `clustering/z2.5`, `clustering/z4.0` | projected correlation function of quasars divided by the separation, w_p(r_p)/r_p, on the separations `r_p` | brighter than the limit of the observed samples (stored in `log_L_bol_min_erg_s`) |
| `clustering/z6.1` | cross-correlation function of quasars and galaxies, averaged in cylindrical shells: projected separation between the values of `r_edges` (centres in `r`), and less than 10 Mpc along the line of sight | brighter than 10^46.5 erg/s; galaxies are subhalos above 10^10.75 M☉ |

The correlation functions are given at the three redshifts where the model is
compared with observations, and each is given twice: `halo_model` is computed
from the host halo masses of the quasars (this is what the fit uses), and
`direct` is measured from the positions of the quasars in the simulation box.
The two agree on large scales; `direct` is noisy where there are few quasars
(z = 4) and is the more accurate one on small scales. The projected functions
are integrated along the line of sight up to the limit of the observed samples
(`line_of_sight_limit_Mpc`). `xi_direct` is the three-dimensional correlation
function measured in the box, at the separations `xi_direct_r`; it is −1 where
no pair was found. The bias is `nan` where a luminosity bin has too few
quasars (the brightest bin at z < 0.3 and at z = 7).

```python
f = h5py.File("summary_statistics.hdf5", "r")
b   = f["clustering/bias/bias"][:]                 # shape (4 luminosity bins, 27 redshifts)
r_p = f["clustering/z2.5/r_p"][:]                  # comoving Mpc
wp  = f["clustering/z2.5/halo_model"][:] * r_p     # w_p(r_p) in comoving Mpc
```

### Accretion of all black holes: `accretion_rate_distribution.hdf5`

`summary_statistics.hdf5` has the Eddington ratio distribution of quasars
only. This file describes how the whole population accretes, including the
black holes that are too faint to be quasars. It gives the mean and seven
percentiles (5, 16, 25, 50, 75, 84, 95) of three quantities at the same 41
redshifts (here stored from low to high redshift):

| group | quantity |
|---|---|
| `lambda_Edd` | Eddington ratio of the luminosity, L_bol / L_Edd |
| `eta_acc` | Eddington ratio of the mass accretion rate (the quantity the model parameters describe) |
| `sSAR_cold` | specific rate at which the host subhalo gains cold gas, in Gyr⁻¹ |

for three populations: all black holes (`all_bh`), those that are accreting
(`accreting`) and quasars above 10⁴⁴ erg/s (`bright_quasars`).

```python
f = h5py.File("accretion_rate_distribution.hdf5", "r")
z      = f["redshift"][:]
median = f["accreting/lambda_Edd/pct"][:, 3]      # column 3 is the 50th percentile
rate   = f["accreting/eta_acc/mean"][:]           # mean accretion rate in Eddington units
active = f["accreting/fraction_of_all_bh"][:]     # fraction of black holes that accrete
```

Many black holes are not accreting at a given time (about three in four at
z = 0, about half at z > 4), so a percentile of `all_bh` can be exactly zero.

### Emulators: `emulator_*.hdf5` and `predict.py`

The emulators approximate the four predictions of the model for any value of
the six parameters, in milliseconds. There is one emulator per quantity, on 17
redshifts between z = 7.3 and z = 0.

```python
from predict import load, predict
emu = load("emulator_bhmf.hdf5")
print(emu.param_names)       # the six parameters, in order
print(emu.param_ranges)      # the range each parameter can take
y = predict(emu, [-1.230071, 0.839931, 0.496464, 5.824241, -6.376841, 0.496323])[0]
print(emu.axes["redshift"], emu.axes["log_bins"])
```

Three things to keep in mind:

- The emulators are only valid inside `emu.param_ranges`: outside that range
  they still return numbers, but these are not reliable.
- Predictions below about −9.5 correspond to empty bins and should be ignored.
- The emulators are an approximation. At the best fit they agree with the
  model run to about 0.03 dex in the luminosity and mass functions, in the
  bins that hold more than 1000 objects. They are less accurate in bins with
  few objects (the bright end, mostly at z < 0.5), where they can be off by a
  few tenths of a dex.

### Fits: `chain_*.hdf5` and `posterior_percentiles.hdf5`

There are four chains, one for each combination of data used in the fit:

| file | data used |
|---|---|
| `chain_qlf_cerdf_corr.hdf5` | luminosity function + Eddington ratios + clustering (**the fit of the paper**) |
| `chain_qlf_cerdf.hdf5` | luminosity function + Eddington ratios |
| `chain_qlf_corr.hdf5` | luminosity function + clustering |
| `chain_qlf.hdf5` | luminosity function only |

```python
f = h5py.File("chain_qlf_cerdf_corr.hdf5", "r")
chain = f["mcmc/chain"][20000:]            # (steps, 50 walkers, 6 parameters)
names = list(f.attrs["param_names"])
```

The files are in the `emcee` format, so `emcee.backends.HDFBackend` reads them
too. Each chain has 100,000 steps: discard the first 20,000 as burn-in. What
is left is about 200 autocorrelation times long for the two chains that use
the Eddington ratios, and about 30 for the other two, whose parameters are
much less constrained.

`posterior_percentiles.hdf5` saves you the work of propagating the chain to the
predictions. For each of the four quantities it gives the 16th, 50th and 84th
percentiles over 2000 samples of the main chain, and the prediction at the best
fit. It is computed with the emulators, so it is on the emulator grid (17
redshifts) and does not include the error of the emulators themselves.

```python
f = h5py.File("posterior_percentiles.hdf5", "r")
z    = f["qlf/axes/redshift"][:]
logL = f["qlf/axes/log_bins"][:]
low, median, high = (f[f"qlf/log_p{p}"][:] for p in (16, 50, 84))
```

### Catalogue: `catalogue_z*.hdf5`

One file for each of 21 redshifts: about every 0.5 from z = 0 to 5.4 (0, 0.5,
1, 1.5, 2, 2.5, 3, 3.5, 3.9, 4.5, 5.0, 5.4) and, from z = 5.9 up, all the
redshifts saved by the model (5.9, 6.1, 6.4, 6.7, 7.0, 7.3, 7.6, 8.0, 8.7).
The redshift is in the file name (`catalogue_z02.00.hdf5` is z = 2) and in the
file itself (`f.attrs["redshift"]`).

Each file lists every black hole that, at that redshift, is

- brighter than L_bol = 10⁴⁴ erg/s (a quasar), or
- more massive than 10⁷ M☉, whether it is accreting or not.

The catalogue is complete for both selections: 498 million entries in total,
of which 124 million are quasars and 453 million are massive black holes (78
million are both). Every quasar brighter than 10⁴⁶ erg/s has a black hole
above 10⁷ M☉; fainter quasars can be powered by lighter black holes, down to
about 10^5.5 M☉.

| column | unit | description |
|---|---|---|
| `M_BH` | M☉ | black hole mass |
| `L_bol_Lsun` | L☉ | bolometric luminosity. Multiply by 3.826 × 10³³ to get erg/s. Zero if the black hole is not accreting |
| `M_halo` | M☉ | mass of the host subhalo (the highest mass it ever reached) |
| `x`, `y`, `z` | Mpc | comoving position in the simulation box, from 0 to 2800 Mpc (the box is periodic) |
| `lambda_Edd` | | Eddington ratio of the luminosity, L_bol / L_Edd. It equals `L_bol_Lsun / (3.264e4 * M_BH)` |
| `eta_acc` | | Eddington ratio of the mass accretion rate. This is the quantity the model parameters describe; it differs from `lambda_Edd` because the radiative efficiency depends on the accretion rate |
| `sSAR_cold` | Gyr⁻¹ | specific rate at which the host subhalo gains cold gas |
| `track_id` | | identifier of the subhalo, the same at all redshifts |

```python
f = h5py.File("catalogue_z02.00.hdf5", "r")
M_BH  = f["M_BH"][:]
L_bol = f["L_bol_Lsun"][:].astype(float) * 3.826e33      # erg/s
quasars = L_bol > 1e44                                   # select the quasars
massive = M_BH > 1e7                                     # or the massive black holes
```

Two things to keep in mind:

- The selection is applied separately at each redshift. A black hole appears
  only in the files where it passes one of the two cuts, so the catalogue gives
  you the population at each redshift but not the full history of a single
  object. The growth histories below are made for that.
- Black holes that are both fainter than 10⁴⁴ erg/s and lighter than
  10⁷ M☉ are not in the catalogue. Their mass function is in
  `summary_statistics.hdf5` (`log_bhmfs`).

### Growth histories

These three files follow individual black holes through time, on a fine time
grid (steps of about 0.67 Myr). The first two also contain all the black holes
that merged into them.

| file | content |
|---|---|
| `firstborn100_fine_history.hdf5` | the 100 subhalos that formed first in the simulation and everything that merged into them, followed from z = 30 to z = 0: 26,768 subhalos, 17,845 of which host a black hole |
| `massive_halos_logM11.5_fine_to_z5.9.hdf5` | every subhalo above 10^11.5 M☉ at z = 5.9 (1.9 million) and everything that merged into them, followed from z = 30 to z = 5.9: 4.65 million subhalos, 3.27 million of which host a black hole |
| `massive_halos_logM13.5_fine_to_z2.0.hdf5` | every subhalo above 10^13.5 M☉ at z = 2 (31,658), followed from z = 30 to z = 2. These are the most massive subhalos at that redshift; their black holes have a median mass of 10^8.9 M☉. Only the black hole of each of these subhalos is kept, not the ones that merged into it |

Each column of the arrays is one subhalo. Subhalos that never host a black
hole are kept, with zeros everywhere. The three files have the same layout, so
the same code reads all of them.

```python
f = h5py.File("firstborn100_fine_history.hdf5", "r")
t   = f["full_history/times_full_history"][:]                  # cosmic time in Gyr
m   = f["full_history/black_hole_masses_full_history"][:, j]   # mass of black hole j, in M_sun
L   = f["full_history/Lbols_full_history"][:, j]               # luminosity, in L_sun
eta = f["full_history/etas_full_history"][:, j]                # accretion rate, in Eddington units
```

- Always read one black hole (or a range of them) at a time, as above. Reading
  one time step for all black holes is very slow.
- Values are zero before a black hole forms and after it merges into another
  one. The luminosity is also zero when the black hole is not accreting.
- When another black hole merges into the one you are following, its mass is
  added to the mass history at that time. This is also the case in the z = 2
  file, where the merging black holes themselves are not stored.
- The same quantities at the snapshots of the simulation are in
  `black_hole_masses_all`, `Lbols_all` and `halo_masses_all` (one row per
  snapshot; times in `ages_of_the_universe`, redshifts in `redshifts`). A
  merger or a new black hole appears there at its snapshot, and on the fine
  grid one step later. For this reason the fine grid does not contain what
  happens at the very last snapshot: use the snapshot arrays for the final
  masses.

The group `merger_trees` describes each column:

| dataset | meaning |
|---|---|
| `track_ids_original` | identifier of the subhalo in the simulation (the `track_id` of the catalogue) |
| `snapshot_indexes_of_birth` | snapshot at which its black hole forms; −1 if it never hosts one |
| `snapshot_indexes_of_death` | first snapshot at which the black hole is gone because it has merged; −1 if it survives |
| `merger_track_ids` | column of the black hole it merges into; −1 if there is none in the file |

Three things to keep in mind:

- **These are separate runs of the model.** The histories were computed on the
  same subhalos as the catalogue, but with different random numbers. The black
  holes have the same statistical properties as those of the catalogue, but an
  individual black hole does not have the same mass and luminosity in the two
  (the masses typically differ by a factor of a few).
- **Subhalo masses in the z = 5.9 file.** `massive_halos_logM11.5_fine_to_z5.9.hdf5`
  was computed from a version of the subhalo catalogue that stops at z = 5.9.
  For about one subhalo in seven its masses are higher than in the catalogue
  files, by up to 35 per cent. In the other two files the subhalo masses agree
  with the catalogue to better than 1 per cent.
- Of the 100 earliest-forming subhalos, 68 survive to z = 0. The others merge
  before that into subhalos that are not in the file.

### Examples: `examples.zip`

Short scripts, each of which reads the files above and makes one figure. The
zip also contains the figures, so you can see what to expect. Unzip it in the
folder with the data (this creates `examples/`) and run, for example:

```bash
python examples/plot_luminosity_function.py
```

| script | what it shows | files it reads |
|---|---|---|
| `plot_overview.py` | an overview of the release, with one panel for each kind of file | a bit of everything: the small files, the catalogue at z = 0.5, 2, 3.9 and 6.1, the main chain and the first growth-history file |
| `plot_luminosity_function.py` | quasar luminosity function with its uncertainty | summary statistics, posterior percentiles |
| `plot_mass_function.py` | black hole mass function | summary statistics |
| `plot_eddington_ratios.py` | Eddington ratio distributions and their evolution | summary statistics, accretion rate distribution |
| `plot_clustering.py` | correlation functions and bias of quasars | summary statistics |
| `plot_emulator.py` | how the luminosity function responds to each of the six parameters | emulator |
| `plot_posterior.py` | constraints on the six parameters | main chain |
| `plot_catalogue_quasars.py` | black hole versus halo mass of quasars at z = 2 | catalogue |
| `plot_catalogue_massive_black_holes.py` | massive black holes at z = 2 and the fraction that are quasars | catalogue |
| `plot_catalogue_positions.py` | where the quasars are in a slice of the simulation box | catalogue |
| `plot_growth_histories.py` | mass growth and lightcurve of individual black holes | growth histories |
| `make_posterior_percentiles.py` | how `posterior_percentiles.hdf5` was made | main chain, emulators |

The plotting scripts are short (about 40 lines, except the overview) and are
meant as a starting point for your own.

## Good to know

- **Units.** Masses are in M☉. Lengths are comoving and without factors of h.
  Number densities are in Mpc⁻³ dex⁻¹. Times are in Gyr. Luminosities are
  bolometric: in erg/s in the predictions, and in L☉ = 3.826 × 10³³ erg/s in
  the catalogue and in the growth histories. The cosmology is the one of
  FLAMINGO (Ω_m = 0.306, h = 0.681).
- **Luminosities below 3% of Eddington.** When a black hole accretes at less
  than 3% of the Eddington rate, the model makes it fainter than a standard
  accretion disc would be (see the paper). This is already included in all
  luminosities.
- **A few subhalos were removed.** About one subhalo in two million has a
  faulty mass history in the simulation catalogue: its mass jumps by more than a factor of
  ten between two consecutive snapshots. This is a tracking error, not real
  growth, and it makes the black hole grow to an unphysical mass. We removed
  these black holes from all files, starting from the snapshot of the jump.
  This changes only the few brightest and most massive bins at z < 2. The one
  exception is `accretion_rate_distribution.hdf5`, where they are still
  counted: they are a few hundred objects and change its values by less than
  0.1 per cent.
- **Checking a download.** `MANIFEST.json` lists the size and sha256 checksum
  of every file.

## What is not included

Some products are too large to host here. They are available on request:
please contact us.

- **The complete catalogue.** The catalogue here is limited to bright or
  massive black holes at 21 redshifts. The complete output of the model has
  the mass and luminosity of the black hole in each of the 2.3 billion subhalos
  of the simulation, at 41 redshifts (the ones of `summary_statistics.hdf5`).
  It is 782 GB.
- **Growth histories of more objects.** The catalogue gives black holes at
  fixed redshifts only. The full history on the fine time grid (0.67 Myr) is
  included here for three samples. For the whole simulation it would be far
  larger than the complete catalogue, so it does not exist as a file, but we
  can produce it for other samples of subhalos (for example a different mass or
  redshift selection).

## How to cite

If you use these data, please cite the paper

> Pizzati, E., Hennawi, J. F., & Schaye, J. (2026), *BAQARO: Tracing Stochastic
> Black Hole Growth Histories and Quasar Lightcurves in a Cosmological Context*,
> MNRAS, doi:10.1093/mnras/stag2348

and this record, [doi:10.5281/zenodo.25164939](https://doi.org/10.5281/zenodo.25164939).

The data are derived from the FLAMINGO simulations. Please also cite Schaye et
al. (2023), Kugel et al. (2023) and Helly et al. (2026), and include the
acknowledgement text given at
<https://dataweb.cosma.dur.ac.uk:8443/flamingo/acknowledgements.html>
