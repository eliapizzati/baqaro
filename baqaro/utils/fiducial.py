"""The adopted fiducial, in ONE place.

Every constant here is a plain literal. This module deliberately reads **no**
environment variables and imports nothing from the package, which is what makes
it safe to import at any point — in particular *before*
``plotting_paper/fiducial_data.py`` pins ``os.environ``. Importing
``utils.sim_config`` there instead would bind its env-derived aliases
(``simulation_name``, ``max_snap``, …) to the ambient environment rather than
the pinned one, which is the ordering trap that module exists to avoid.

Consumers
---------
``utils.sim_config``
    Re-exports these as its ``FIDUCIAL_*`` names, which the pipeline entry
    points use for their zero-env defaults.
``plotting_paper.fiducial_data``
    Builds ``PAPER_FIDUCIAL`` from them, so the paper figures and the pipeline
    cannot disagree about what the fiducial is.

Moving the fiducial
-------------------
Change the values here and nowhere else. They previously lived in two places —
``sim_config``'s ``FIDUCIAL_*`` block and ``fiducial_data``'s ``PAPER_FIDUCIAL``
dict — which restated the same bestfit name, growth cap and f_eff flag as
separate literals and could therefore drift apart.

A repoint is deliberately a CODE change, not a filesystem one: it shows up in
``git diff``, and every output filename still carries the full token chain, so a
figure or log always says which model produced it. (There is a human-facing
``evolution/fiducial/`` symlink tree on disk with short names; nothing in the
code reads it, by design.)
"""

#: Simulation the fiducial was run on.
SIM = "L2800N10080"

#: Root snapshot: 144 == z=0.
MAX_SNAP = 144

#: Halo-data variant selectors (part of every halo-history filename).
FOLD_SUBHALO_MASS = True
MERGER_DELAY_MODE = "instant_new_v2"   # generation 2 (SinkTrackId repaired), since the 2026-10-25 flip
#: Halo-mass definition of the halo-history arrays (``sim_config.HALO_MASS_DEFS``).
#: "lastmax" = HBT's ``LastMaxMass`` (peak bound mass), the only definition until
#: 2026-11-06 and the one every fit was made under; it emits NO filename token.
HALO_MASS_DEF = "lastmax"

#: Registry key of the adopted best-fit parameter set. Forward-run outputs carry
#: it as the ``_bestfit_<name>`` filename token.
BESTFIT_NAME = "qcclfz7_adaf003_K22_v1"   # the "lfz7 wind" fiducial (2026-10-25)

#: Per-snapshot growth-sum cap. 50.0 disables the cap (and drops the ``_g``
#: token); anything else is a model change requiring re-DE + re-MCMC.
GROWTH_SUM_MAX = 6.21

#: Madau effective-efficiency correction -> ``_feffcorr`` token.
MADAU_FEFF_CORRECTION = True

#: Radiatively inefficient (ADAF) luminosity regime, Habouzit+22 after
#: Churazov+05: eps_eff = eps * min(1, eta/eta_crit) in BOTH the light and the
#: mass budget (consistent budget, 2026-10-13). 0.0 = off (no token); any
#: non-zero value is a model change (re-DE + re-MCMC) and emits ``_adaf{eta}``.
#: ON in the adopted fiducial since the 2026-10-25 flip (eta_crit = 0.03, wind budget).
ADAF_ETA_CRIT = 0.03

#: The value to use WHEN the regime is on (2026-10-16): the Merloni & Heinz 2008 /
#: TRINITY knee, lambda_crit = 0.03, in the same Mdot_Edd = L_Edd/(0.1 c^2)
#: convention as ``eta``. Habouzit+22's 0.1 is the top of the 0.01-0.1 range
#: Churazov+05 quote and puts the knee at the median SDSS quasar; theory, XRB
#: state transitions and AGN demographics put it at 0.01-0.03.
ADAF_ETA_CRIT_ADOPTED = 0.03

#: Where the energy not radiated in the ADAF regime goes (2026-10-24):
#: "consistent" = advected into the BH, eps_eff in the mass budget (the ADAF runs
#: so far); "wind" = carried off by an outflow, mass growth as without ADAF and
#: only the light dimmed. Non-default -> ``wind`` appended to the ``_adaf{eta}`` token.
ADAF_MASS_BUDGET = "wind"   # the adopted budget (2026-10-25)

#: Savitzky-Golay pre-smoothing of the training curves.
SMOOTH_TRAINING = True

#: Notes tokens for the training HDF5 and the emulator ``.xz``.
NOTES_TRAINING = "adaf003_z0_g6.21_K22"
NOTES_EMULATION = "adaf003_z0_g6.21_K22_smooth"

#: Chain notes of the paper posteriors (4 x 100k, corrected likelihood + z=7).
MCMC_NOTES = "adaf003lfz7_100k"

#: Full-history products of the fiducial are clipboost f=8 (`_capcb8` token).
FH_CAP_TOKEN = "capcb8"

#: The likelihood the fiducial was fitted with (2026-10-25): the four corrections of
#: utils/likelihood_fixes.py ON (BAQARO_LIKELIHOOD_FIXES=0 restores the audit-era
#: likelihood) and the z=7 QLF (Matsuoka+23 at +0.9 dex) IN the fit
#: (BAQARO_QLF_INCLUDE_Z7=0 masks it again).
LIKELIHOOD_FIXES_DEFAULT = True
QLF_INCLUDE_Z7_DEFAULT = True

#: Subset tag of the run the PAPER population figures use. This is the multinode
#: FULL-CATALOGUE run (all 2.255e9 halos, weights == 1, no shot noise) — NOT the
#: stratified subsample, which needs its inverse-probability weights applied and
#: is meant to be differenced against its own baseline rather than read alone.
PAPER_SUBSET_TAG = "multinode_root144_v4"

#: Notes token on the paper's forward run (empty: the filename normalisation
#: dropped the redundant `_ck22final_` token).
PAPER_NOTES_FILE = ""
