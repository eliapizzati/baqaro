"""The run identity and the ONE grammar for every product filename.

Until 2026-11-04 the token chain of a run's ``name_file`` was assembled by hand in
nine places (``main_evolution``, ``main_evolution_full_history``,
``main_evolution_chunked``, ``main_training``, ``main_emulation``, ``main_mcmc``,
``inference/comparison_config``, ``plotting_common/load_data_to_plot`` and
``plotting_paper/fiducial_data``), each reproducing the same order from memory —
and on two occasions a copy disagreed with the
producer and a reader looked for a file that was never written. This module holds
the grammar once; every one of those sites builds a :class:`RunIdentity` and asks it
for the name.

Pure by design: no environment reads, no package imports beyond the standard
library (so ``plotting_paper/fiducial_data`` can import it before pinning
``os.environ``, like ``utils.fiducial``). The environment-resolving constructor
:meth:`RunIdentity.from_env` imports the resolvers lazily.

The grammar
-----------
::

    {sim}_erdf_{erdf_model}_maxsnap_{max_snap}
        [_foldmass]                 fold_subhalo_mass
        [_{merger_delay_mode}]      when != "instant_old" (incl. a _v<N> generation tag)
        [_mdef_{halo_mass_def}]     halo-mass definition when != "lastmax" (2026-11-06)
        [_{selection_tag}]          full-history runs only (massthr11.5, firstborn100, ...)
        [_{notes_file}]             free-form launch label; "" and None mean no token
        [_bestfit_{bestfit_name}]   forward runs only (never training/emulators/chains)
        [_sub_{subset_tag}]         stratified subsample / multinode partition tag
        [_g{cap}]                   growth_sum_max != 50 (g6.21; integers as g4)
        [_feffcorr]                 madau f_eff correction on
        [_adaf{eta}[wind]]          ADAF regime on (+ the wind mass budget)
        [physics toggles]           _nomerge / _radeff_x / _tau0 / _nosampler / merger knobs
        [param overrides]           _tau7-style tokens of a registered bestfit moved off its value
        [_{fh_cap_token}]           full-history cap mode (capcb8)

Product files prefix the name: ``bh_evolution_{name}.hdf5``,
``bh_evolution_full_history_{name}.hdf5``, ``training_data_emulation_{name}.hdf5``,
``emulator_{stat}_{name}.xz``, ``mcmc_{name}_{likelihoods}[_{mcmc_notes}].h5``,
``merger_catalog_{name}.hdf5``; see the ``*_file`` methods.

Historical note: the ``_6d`` token ("6 free parameters") was dropped on 2026-08-25
and every on-disk product renamed; no name carries it.

Bounded filenames (2026-11-19)
------------------------------
Filesystems refuse a filename over 255 bytes, and the grammar above is open-ended. Every
product is therefore written under a basename of at most :data:`NAME_BUDGET` = 240 bytes
(15 bytes of margin for ``.partial`` / ``.tmp.npz``-style suffixes):

* if the FULL basename of every member of the product's family (the decorations one
  identity is written under: a forward run's ``bh_evolution_`` + ``.log`` + ``merger_catalog_``,
  for instance) fits, it is exactly the historical name -- no product made before this rule
  changes its name;
* otherwise the whole family is written under ``{prefix}{compact stem}_h{hash}{tail}``,
  where the hash is the first :data:`HASH_LEN` hex digits of sha256(``name_file``) and the
  compact stem keeps the informative tokens (simulation, max_snap, merger mode, notes,
  bestfit, subset short form, model and physics tokens) and drops or shortens the rest
  (the default ERDF model, the subset tag's body, then ``_foldmass``, then the model tokens).
  Two identities never share a name; one identity's family members share one stem.

``name_file`` is unchanged: it is the identity, written into every product's provenance and,
for compacted names, into ``{path_out}/run_name_index/{hash}.json`` (:meth:`RunIdentity.register`);
``python -m baqaro.utils.run_identity explain <file>`` prints the identity of any
product. The ``*_file`` methods RESOLVE by default, once per family (:meth:`RunIdentity.disk_stem`): the
family's data files decide (logs never do) between the bounded stem, the historical full name (the
products of 2026 whose family is over 240 bytes) and any earlier compaction carrying this identity's
hash; every member then uses that stem. Readers, appends and overwrite guards keep finding legacy
files, and a later change of the compaction ladder orphans nothing.
"""
from __future__ import annotations

import dataclasses
import glob as _glob
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Optional

ERDF_MODEL_DEFAULT = "log_normal_evol_halo_mass"
GROWTH_CAP_OFF = 50.0          # the legacy safety clamp: never bites, emits no token
ADAF_BUDGETS = ("consistent", "wind")

NAME_MAX = 255                 # bytes, the filesystem limit (ext4, xfs, lustre, nfs)
NAME_BUDGET = 240              # bytes for a product basename: 15 below NAME_MAX for temporary suffixes
HASH_LEN = 10                  # hex digits of sha256(name_file) in a compacted name
HASH_TAG = "_h"
INDEX_DIR = "run_name_index"   # {path_out}/run_name_index/{hash}.json, one record per compacted identity
TRAINING_PATH_SUFFIX_MAX = 8   # bytes of BAQARO_TRAINING_PATH_SUFFIX ("_part2", ...) the training family allows for
EMULATOR_STATISTICS = ("qlf", "bhmf", "cerdf", "qhmf")

__all__ = [
    "RunIdentity", "ERDF_MODEL_DEFAULT", "GROWTH_CAP_OFF",
    "growth_token", "adaf_token", "model_suffix", "fh_cap_token", "fh_rng_token",
    "NAME_MAX", "NAME_BUDGET", "HASH_LEN", "name_hash", "parse_name_hash", "fit_name", "check_basename",
    "sibling", "param_override_suffix",
]


# ---------------------------------------------------------------------------
# Token helpers (pure functions of the model options, shared with sim_config)
# ---------------------------------------------------------------------------
def growth_token(growth_sum_max) -> str:
    """``_g{cap}`` for a growth cap, ``""`` when the cap is off (50.0).

    4.6 -> ``_g4.6``, 6.21 -> ``_g6.21``, 7.0 -> ``_g7`` (integers render compact).
    """
    g = float(growth_sum_max)
    if g == GROWTH_CAP_OFF:
        return ""
    return f"_g{int(g)}" if g.is_integer() else f"_g{g:g}"


def adaf_token(adaf_eta_crit, adaf_mass_budget="consistent") -> str:
    """``_adaf{eta}[wind]`` when the ADAF regime is on, else ``""``.

    ``wind`` without the regime is a contradiction and raises, as
    ``sim_config.adaf_suffix`` always did.
    """
    val = float(adaf_eta_crit or 0.0)
    if adaf_mass_budget not in ADAF_BUDGETS:
        raise ValueError(f"adaf_mass_budget must be one of {ADAF_BUDGETS}, got {adaf_mass_budget!r}")
    if adaf_mass_budget == "wind" and val <= 0.0:
        raise ValueError("adaf_mass_budget='wind' needs the ADAF regime on (adaf_eta_crit > 0)")
    if val <= 0.0:
        return ""
    return f"_adaf{val:g}" + ("wind" if adaf_mass_budget == "wind" else "")


def model_suffix(growth_sum_max, madau_feff_correction, adaf_eta_crit=0.0,
                 adaf_mass_budget="consistent") -> str:
    """The model-option tokens ``[_g{cap}][_feffcorr][_adaf{eta}[wind]]``, in that order."""
    return (growth_token(growth_sum_max)
            + ("_feffcorr" if madau_feff_correction else "")
            + adaf_token(adaf_eta_crit, adaf_mass_budget))


def fh_cap_token(cap_mode, cap_f) -> str:
    """Full-history cap-mode token: ``capcb8`` for clipboost f=8, ``""`` for freeze."""
    if cap_mode == "clipboost":
        return f"capcb{float(cap_f):g}".replace(".", "p")
    return ""


FH_RNG_SEED_DEFAULT = 12345


def fh_rng_token(seed) -> str:
    """Full-history engine-seed token: ``rng{N}`` for a non-default generator seed.

    ``main_evolution_full_history`` draws the BH seed masses AND the IID accretion
    (hence every merger delivery) from ONE generator, historically fixed at
    ``default_rng(12345)``. ``BAQARO_FH_RNG_SEED`` varies it (2026-11-13, paper II RT
    plan: independent realisations of the model, not only of the DRW accretion), and
    the driver appends this token to its notes label so two realisations never share
    a filename. The default emits nothing, so every existing name is unchanged.
    """
    seed = int(seed)
    return "" if seed == FH_RNG_SEED_DEFAULT else f"rng{seed}"


#: (parameter, env var, filename token) of main_evolution's parameter-override tokens, in its resolution order: a
#: parameter env var that moves a REGISTERED bestfit off its value appends ``_{token}{value:g}`` (e.g. ``_tau7``).
PARAM_OVERRIDES = (
    ("log_eta_mean_0", "BAQARO_LOG_ETA_MEAN_0", "eta0"),
    ("log_eta_mean_evol", "BAQARO_LOG_ETA_MEAN_EVOL", "etaevol"),
    ("std_0", "BAQARO_STD_0", "std0"),
    ("logfseed", "BAQARO_LOGFSEED", "fseed"),
    ("sigmaseed", "BAQARO_SIGMASEED", "sseed"),
    ("logtcoherence", "BAQARO_LOGTCOHERENCE", "tau"),
)


def param_override_suffix(registry_entry, environ) -> str:
    """``param_override_suffix`` of a forward run: ``_{token}{value:g}`` for every parameter whose env var (in
    ``environ``, e.g. ``os.environ``) moves the registered value of ``registry_entry`` by more than 1e-9, in
    :data:`PARAM_OVERRIDES` order; ``""`` without a registry entry (a free-form bestfit tag is its own
    differentiator). The ONE copy of main_evolution's rule (it asserts agreement at every run)."""
    if not registry_entry:
        return ""
    out = ""
    for param, env, token in PARAM_OVERRIDES:
        if env in environ and param in registry_entry:
            val = float(environ[env])
            if abs(val - float(registry_entry[param])) > 1e-9:
                out += f"_{token}{val:g}"
    return out


def _truthy(value) -> bool:
    """The tolerant idiom every producer uses for BAQARO_MADAU_FEFF_CORRECTION."""
    return str(value).strip().lower() not in ("0", "", "false", "no", "off")


# ---------------------------------------------------------------------------
# Bounded names (module docstring, "Bounded filenames")
# ---------------------------------------------------------------------------
def _nbytes(s: str) -> int:
    return len(s.encode())


def name_hash(full_name: str) -> str:
    """The first :data:`HASH_LEN` hex digits of sha256(``full_name``): the part of a compacted
    name that identifies it (collision probability ~5e-13 for 1e6 distinct names)."""
    return hashlib.sha256(full_name.encode()).hexdigest()[:HASH_LEN]


def _cut(text: str, room: int) -> str:
    """``text`` cut to at most ``room`` bytes, at the last ``_`` that keeps at least half of it."""
    if _nbytes(text) <= room:
        return text
    head = text.encode()[:max(room, 0)].decode(errors="ignore")
    j = head.rfind("_")
    if j >= room // 2:
        head = head[:j]
    return head.rstrip("_")


def fit_name(prefix: str, stem: str, suffix: str = "", *, budget: int = NAME_BUDGET) -> str:
    """A bounded basename for anything named after a (possibly long) stem -- a cache keyed by a
    product's ``name_file``, a backup of a product file, an export named after its source.

    ``prefix + stem + suffix`` when it fits in ``budget`` bytes (so every name that fits today
    is unchanged), otherwise ``prefix + head(stem) + _h{name_hash(stem)} + suffix``: distinct
    stems never share a name. Prefer :meth:`RunIdentity.derived_name` when the identity is at hand
    (it keeps the informative tokens instead of the head of the string)."""
    full = prefix + stem + suffix
    if _nbytes(full) <= budget:
        return full
    tail = HASH_TAG + name_hash(stem) + suffix
    room = budget - _nbytes(prefix) - _nbytes(tail)
    if room < 1:
        raise ValueError(f"fit_name: prefix {prefix!r} and suffix {suffix!r} leave no room in {budget} bytes")
    return prefix + _cut(stem, room) + tail


def check_basename(path: str, extra: int = 0) -> str:
    """Raise if ``basename(path)`` (plus ``extra`` bytes of a temporary suffix) exceeds
    :data:`NAME_MAX`; return ``path``. Producers call it at STARTUP on every output they will
    write, so a name built outside :class:`RunIdentity` fails in seconds, not at the save."""
    n = _nbytes(os.path.basename(path)) + int(extra)
    if n > NAME_MAX:
        raise ValueError(f"filename of {n} bytes exceeds the {NAME_MAX}-byte limit: {os.path.basename(path)}")
    return path


def _short_subset_tag(tag: str) -> str:
    """The subset tag in a compacted name: the K-label of a stratified tag (``K22``) or the
    multinode tag, plus a ``_chunk{k}of{N}`` suffix (kept readable: launchers read the chunk id)."""
    m = re.search(r"_chunk\d+of\d+$", tag)
    chunk = m.group(0) if m else ""
    core = tag[:m.start()] if m else tag
    k = re.search(r"(?:^|_)(K\d+)(?:_|$)", core)
    if k:
        core = k.group(1)
    elif _nbytes(core) > 24:
        core = _cut(core, 24)
    return core + chunk


# Every decoration (prefix, tail) one identity is written under, per product family. The family's
# longest decoration decides whether ITS members keep the full name (so a forward run and its merger
# catalogue always share one stem).
_FORWARD = (("bh_evolution_", ".hdf5"), ("bh_evolution_", ".log"), ("merger_catalog_", ".hdf5"))
_MULTINODE = _FORWARD + (("bh_evolution_stats_", ".hdf5"), ("bh_evolution_catalog_", ".hdf5"),
                         ("bh_evolution_chunked_", ".log"))
_FULL_HISTORY = (("bh_evolution_full_history_", ".hdf5"), ("bh_evolution_full_history_", ".log"))
_TRAINING = (("training_data_emulation_", "x" * TRAINING_PATH_SUFFIX_MAX + ".hdf5"),
             ("training_data_emulation_", "x" * TRAINING_PATH_SUFFIX_MAX + ".log"))
_EMULATOR = tuple((f"{kind}_{stat}_", ext) for kind in ("emulator", "pca")
                  for stat in EMULATOR_STATISTICS for ext in (".xz", ".hdf5"))
FAMILIES = {"forward": _FORWARD, "multinode": _MULTINODE, "full_history": _FULL_HISTORY,
            "training": _TRAINING, "emulator": _EMULATOR}


def _decoration(family: str) -> int:
    return max(_nbytes(p) + _nbytes(t) for p, t in FAMILIES[family])


#: the DATA members (subdir, prefix, tail) whose presence decides which stem a family uses on disk; logs never
#: decide (a leftover log of a deleted run must not pin a rerun to another stem)
_FAMILY_ANCHORS = {
    "forward": (("evolution", "bh_evolution_", ".hdf5"), ("evolution", "merger_catalog_", ".hdf5")),
    "multinode": (("evolution", "bh_evolution_", ".hdf5"), ("evolution", "bh_evolution_stats_", ".hdf5"),
                  ("evolution", "bh_evolution_catalog_", ".hdf5"), ("evolution", "merger_catalog_", ".hdf5")),
    "full_history": (("evolution", "bh_evolution_full_history_", ".hdf5"),),
    "training": (("training", "training_data_emulation_", ".hdf5"),),
    "emulator": tuple(("emulators", p, t) for p, t in _EMULATOR),
}

_HASH_RE = re.compile(re.escape(HASH_TAG) + r"([0-9a-f]{%d})(?=[._]|$)" % HASH_LEN)


def parse_name_hash(basename: str) -> Optional[str]:
    """The name hash a compacted basename carries (``..._h3f9a1c2d7e.hdf5`` -> ``3f9a1c2d7e``), else None.
    The ONE parser of the hash tag (readers must not copy the pattern)."""
    hits = _HASH_RE.findall(basename)
    return hits[-1] if hits else None


def _hash_glob(directory, prefix: str, hash_: str, tail: str, stem_start: str) -> list:
    """Existing files ``{prefix}{stem}{tail}`` in ``directory`` whose stem is a compaction of the identity with
    hash ``hash_``: it ends in ``_h{hash_}`` and starts with ``stem_start`` (the simulation name + ``_``; every
    stem, full or compacted, does). The second test keeps the ``*`` from swallowing a LONGER prefix of another
    product of the same identity (``bh_evolution_*`` must not match ``bh_evolution_stats_*``, nor a leaf product's
    prefix the longer prefix of a sibling leaf product; review 2026-11-19)."""
    pat = os.path.join(_glob.escape(str(directory)), _glob.escape(prefix) + "*" + _glob.escape(HASH_TAG + hash_ + tail))
    return sorted(h for h in _glob.glob(pat) if os.path.basename(h)[len(prefix):].startswith(stem_start))


#: product prefixes of the forward / multinode families, longest first (so ``bh_evolution_stats_`` wins over
#: ``bh_evolution_``)
_SIBLING_PREFIXES = ("bh_evolution_full_history_", "bh_evolution_catalog_", "bh_evolution_chunked_",
                     "bh_evolution_stats_", "merger_catalog_", "bh_evolution_")


def sibling(path: str, prefix: str, ext: Optional[str] = None) -> str:
    """The path of a SIBLING product of the file at ``path``: the same stem under another family prefix
    (``sibling(run, "merger_catalog_")`` gives a forward run's merger catalogue). Valid for legacy and bounded
    names alike, because one identity's family members always share one stem; ``ext`` replaces the
    extension (``.hdf5`` kept by default). Only between members of the forward / multinode families."""
    d, name = os.path.split(path)
    old = next((p for p in _SIBLING_PREFIXES if name.startswith(p)), None)
    if old is None or old == "bh_evolution_full_history_" or prefix == "bh_evolution_full_history_":
        raise ValueError(f"sibling: {name!r} is not a forward / multinode product, or {prefix!r} is not one")
    stem, cur_ext = os.path.splitext(name[len(old):])
    return os.path.join(d, prefix + stem + (cur_ext if ext is None else ext))


# ---------------------------------------------------------------------------
# The identity
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class RunIdentity:
    """Everything that enters a product filename, as typed fields.

    Build one per product and read ``.name_file`` (or a ``*_file`` path helper).
    Fields that are ``None`` / empty emit no token. Use :func:`dataclasses.replace`
    (or :meth:`replace`) to derive a sibling product — the emulator identity of a
    forward run is ``run.replace(bestfit_name=None, notes_file=notes_emulation,
    physics_suffix="", param_override_suffix="")``, for instance.
    """
    simulation_name: str
    max_snap: int
    merger_delay_mode: str
    erdf_model: str = ERDF_MODEL_DEFAULT
    fold_subhalo_mass: bool = True
    halo_mass_def: str = "lastmax"
    selection_tag: str = ""
    notes_file: Optional[str] = None
    bestfit_name: Optional[str] = None
    subset_tag: Optional[str] = None
    growth_sum_max: float = GROWTH_CAP_OFF
    madau_feff_correction: bool = False
    adaf_eta_crit: float = 0.0
    adaf_mass_budget: str = "consistent"
    physics_suffix: str = ""
    param_override_suffix: str = ""
    fh_cap_token: str = ""

    def __post_init__(self):
        if self.adaf_mass_budget not in ADAF_BUDGETS:
            raise ValueError(f"adaf_mass_budget must be one of {ADAF_BUDGETS}, "
                             f"got {self.adaf_mass_budget!r}")
        for name in ("physics_suffix", "param_override_suffix"):
            v = getattr(self, name)
            if v and not v.startswith("_"):
                raise ValueError(f"{name} must start with '_' (got {v!r})")
        if not self.halo_mass_def or "_mdef_" in self.halo_mass_def or " " in self.halo_mass_def:
            raise ValueError(f"halo_mass_def must be a bare registry key (got {self.halo_mass_def!r})")
        if self.fold_subhalo_mass and self.halo_mass_def.startswith(("nested", "m200c_incl", "mbound_incl")):
            # mirrors sim_config.check_fold_for_halo_mass_def / INCLUSIVE_KEY_PREFIXES (import-free)
            raise ValueError("inclusive halo-mass definitions are built without the sub-threshold "
                             f"fold: fold_subhalo_mass must be False with {self.halo_mass_def!r}")

    # -- the grammar ---------------------------------------------------------
    @property
    def base(self) -> str:
        return f"{self.simulation_name}_erdf_{self.erdf_model}_maxsnap_{int(self.max_snap)}"

    @property
    def halo_tokens(self) -> str:
        """``[_foldmass][_{merger_delay_mode}][_mdef_{halo_mass_def}]`` — shared with the
        halo-history names (``sim_config.halo_histories_name`` appends the same chain)."""
        tok = "_foldmass" if self.fold_subhalo_mass else ""
        if self.merger_delay_mode != "instant_old":
            tok += f"_{self.merger_delay_mode}"
        if self.halo_mass_def != "lastmax":
            tok += f"_mdef_{self.halo_mass_def}"
        return tok

    @property
    def model_suffix(self) -> str:
        """``[_g{cap}][_feffcorr][_adaf{eta}[wind]]`` from this identity's model options."""
        return model_suffix(self.growth_sum_max, self.madau_feff_correction,
                            self.adaf_eta_crit, self.adaf_mass_budget)

    @property
    def name_file(self) -> str:
        nf = self.base + self.halo_tokens
        if self.selection_tag:
            nf += f"_{self.selection_tag}"
        if self.notes_file:
            nf += f"_{self.notes_file}"
        if self.bestfit_name:
            nf += f"_bestfit_{self.bestfit_name}"
        if self.subset_tag:
            nf += f"_sub_{self.subset_tag}"
        nf += self.model_suffix
        nf += self.physics_suffix
        nf += self.param_override_suffix
        if self.fh_cap_token:
            nf += f"_{self.fh_cap_token}"
        return nf

    def __str__(self) -> str:
        return self.name_file

    def replace(self, **changes) -> "RunIdentity":
        return dataclasses.replace(self, **changes)

    # -- bounded names (module docstring, "Bounded filenames") ---------------
    @property
    def name_hash(self) -> str:
        return name_hash(self.name_file)

    @property
    def forward_family(self) -> str:
        """``multinode`` for a whole-catalogue partition (its subset slot holds the multinode
        tag, and the chunked driver writes stats / catalog / chunked-log files), else ``forward``."""
        return "multinode" if (self.subset_tag or "").startswith("multinode") else "forward"

    def compact_stem(self, room: int) -> str:
        """A stem of at most ``room`` bytes ending in ``_h{hash}``: the informative tokens of
        ``name_file`` with the least informative dropped first (module docstring)."""
        tail = HASH_TAG + self.name_hash
        avail = room - _nbytes(tail)
        if avail < 1:
            raise ValueError(f"no room for a compacted name in {room} bytes")
        base = (f"{self.simulation_name}_maxsnap_{int(self.max_snap)}" if self.erdf_model == ERDF_MODEL_DEFAULT
                else self.base)
        sel = f"_{self.selection_tag}" if self.selection_tag else ""
        notes = f"_{self.notes_file}" if self.notes_file else ""
        sub = f"_sub_{_short_subset_tag(self.subset_tag)}" if self.subset_tag else ""
        rest = self.physics_suffix + self.param_override_suffix + (f"_{self.fh_cap_token}" if self.fh_cap_token
                                                                   else "")
        halo = self.halo_tokens
        bf = f"_bestfit_{self.bestfit_name}" if self.bestfit_name else ""
        ladder = (
            base + halo + sel + notes + bf + sub + self.model_suffix + rest,
            base + halo.replace("_foldmass", "", 1) + sel + notes
            + (f"_bf_{self.bestfit_name}" if self.bestfit_name else "") + sub + self.model_suffix + rest,
            base + halo.replace("_foldmass", "", 1) + sel + notes
            + (f"_bf_{self.bestfit_name}" if self.bestfit_name else "") + sub + rest,
        )
        for visible in ladder:
            if _nbytes(visible) <= avail:
                return visible + tail
        return _cut(ladder[-1], avail) + tail

    def stem(self, family: str, extra: int = 0) -> str:
        """The on-disk stem of this identity's products in ``family`` (``forward``, ``multinode``,
        ``full_history``, ``training``, ``emulator``): ``name_file`` itself if the family's longest
        member fits in :data:`NAME_BUDGET`, else :meth:`compact_stem`. ``extra`` widens the decoration
        (a leaf product's own suffix, e.g. the likelihood string of a chain)."""
        deco = (_decoration(family) if family in FAMILIES else 0) + int(extra)
        if _nbytes(self.name_file) + deco <= NAME_BUDGET:
            return self.name_file
        return self.compact_stem(NAME_BUDGET - deco)

    def is_compacted(self, family: str, extra: int = 0) -> bool:
        return self.stem(family, extra) != self.name_file

    def disk_stem(self, path_out, family: str) -> str:
        """The stem this identity's ``family`` uses ON DISK under ``path_out``: the canonical :meth:`stem`,
        unless the family's data already exist under another stem of this identity -- the historical full
        name (products written before the bounded-name rule) or a compacted name with this identity's hash
        written under an earlier version of the compaction ladder (so a change of the ladder never orphans a
        product). Decided once per family on its data members (logs never decide), so every member -- logs
        included -- uses the same answer and siblings pair by prefix."""
        canonical = self.stem(family)
        if canonical == self.name_file or family not in _FAMILY_ANCHORS:
            return canonical
        anchors = _FAMILY_ANCHORS[family]

        def present(stem):
            return any(os.path.lexists(os.path.join(path_out, sub, p + stem + t)) for sub, p, t in anchors)

        if present(canonical):
            return canonical
        if present(self.name_file):
            return self.name_file
        for sub, p, t in anchors:
            for hit in _hash_glob(os.path.join(path_out, sub), p, self.name_hash, t, self.simulation_name + "_"):
                return os.path.basename(hit)[len(p):len(os.path.basename(hit)) - len(t)]
        return canonical

    def _product(self, path_out, subdir, prefix, tail, family, *, extra=0, resolve=True) -> str:
        if family in _FAMILY_ANCHORS:
            stem = self.disk_stem(path_out, family) if resolve else self.stem(family)
            return os.path.join(path_out, subdir, prefix + stem + tail)
        # a leaf product (a chain, an emulator outside the families): bounded on its own, resolved on its own
        canonical = os.path.join(path_out, subdir, prefix + self.stem(family, extra) + tail)
        if not resolve or os.path.basename(canonical) == prefix + self.name_file + tail:
            return canonical
        if os.path.lexists(canonical):
            return canonical
        legacy = os.path.join(path_out, subdir, prefix + self.name_file + tail)
        if os.path.lexists(legacy):
            return legacy                   # written before the bounded-name rule
        hits = _hash_glob(os.path.join(path_out, subdir), prefix, self.name_hash, tail, self.simulation_name + "_")
        return hits[0] if hits else canonical

    def derived_name(self, prefix: str, suffix: str = "") -> str:
        """A bounded basename for a file named after this identity outside the product families
        (a cache, a report): ``prefix + name_file + suffix`` when it fits, else the compact stem."""
        if _nbytes(prefix) + _nbytes(self.name_file) + _nbytes(suffix) <= NAME_BUDGET:
            return prefix + self.name_file + suffix
        return prefix + self.compact_stem(NAME_BUDGET - _nbytes(prefix) - _nbytes(suffix)) + suffix

    def index_record(self) -> dict:
        """The identity record of the name index (deterministic for one identity): the hash, ``name_file``,
        the fields, and the canonical compacted stem of every family whose names are compacted (whether or
        not that family is ever written)."""
        return dict(hash=self.name_hash, name_file=self.name_file,
                    compacted_stems={fam: self.stem(fam) for fam in FAMILIES if self.is_compacted(fam)},
                    fields=dataclasses.asdict(self))

    def register(self, path_out, *product_paths) -> Optional[str]:
        """Record a compacted identity in ``{path_out}/run_name_index/``: ``{hash}.json`` (the identity
        record, written once; concurrent writers write identical content) and one ``{hash}.leaf.{h}.json``
        per compacted leaf product among ``product_paths`` (separate files: no read-modify-write, so two
        producers of one identity starting together cannot lose an entry). Producers call it before
        writing, passing the products they will write. Returns the record path, or None if neither a family
        of this identity nor one of ``product_paths`` is compacted (the name IS the identity)."""
        rec = self.index_record()
        tag = HASH_TAG + self.name_hash
        leaves = sorted({os.path.basename(str(p)) for p in product_paths if tag in os.path.basename(str(p))})
        if not rec["compacted_stems"] and not leaves:
            return None
        d = os.path.join(str(path_out), INDEX_DIR)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{self.name_hash}.json")

        def _write(target, payload):
            fd, tmp = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=d)     # unique across hosts and pids
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=1, sort_keys=True)
            os.replace(tmp, target)

        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
            if old.get("name_file") != self.name_file:
                raise RuntimeError(f"name hash collision in {path}: {old.get('name_file')!r} vs {self.name_file!r}")
        else:
            _write(path, rec)
        for leaf in leaves:
            lp = os.path.join(d, f"{self.name_hash}.leaf.{name_hash(leaf)}.json")
            if not os.path.exists(lp):
                _write(lp, {"hash": self.name_hash, "leaf": leaf})
        return path

    # -- product paths ------------------------------------------------------
    # ``resolve=True`` (default): the legacy full name when that file exists and the bounded one does
    # not; ``resolve=False``: always the bounded (canonical) name.
    def forward_run_file(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "evolution", "bh_evolution_", ".hdf5", self.forward_family, resolve=resolve)

    def forward_run_log(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "logs", "bh_evolution_", ".log", self.forward_family, resolve=resolve)

    def merger_catalog_file(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "evolution", "merger_catalog_", ".hdf5", self.forward_family,
                             resolve=resolve)

    def multinode_stats_file(self, path_out, *, resolve=True) -> str:
        """``bh_evolution_stats_`` (per-chunk statistics of the chunked driver)."""
        return self._product(path_out, "evolution", "bh_evolution_stats_", ".hdf5", "multinode", resolve=resolve)

    def multinode_catalog_file(self, path_out, *, resolve=True) -> str:
        """``bh_evolution_catalog_`` (per-chunk BH catalogue of the chunked driver)."""
        return self._product(path_out, "evolution", "bh_evolution_catalog_", ".hdf5", "multinode",
                             resolve=resolve)

    def multinode_log(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "logs", "bh_evolution_chunked_", ".log", "multinode", resolve=resolve)

    def full_history_file(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "evolution", "bh_evolution_full_history_", ".hdf5", "full_history",
                             resolve=resolve)

    def full_history_log(self, path_out, *, resolve=True) -> str:
        return self._product(path_out, "logs", "bh_evolution_full_history_", ".log", "full_history",
                             resolve=resolve)

    @staticmethod
    def _check_path_suffix(path_suffix: str) -> None:
        if path_suffix and (not path_suffix.startswith("_") or _nbytes(path_suffix) > TRAINING_PATH_SUFFIX_MAX):
            raise ValueError(f"training path suffix {path_suffix!r}: must start with '_' and be at most "
                             f"{TRAINING_PATH_SUFFIX_MAX} bytes")

    def training_file(self, path_out, path_suffix: str = "", *, resolve=True) -> str:
        """``training/training_data_emulation_{name}{path_suffix}.hdf5`` (the suffix is
        filename-only, see ``emulation.writing_helpers.training_output_paths``)."""
        self._check_path_suffix(path_suffix)
        return self._product(path_out, "training", "training_data_emulation_", f"{path_suffix}.hdf5", "training",
                             resolve=resolve)

    def training_log(self, path_out, path_suffix: str = "", *, resolve=True) -> str:
        self._check_path_suffix(path_suffix)
        return self._product(path_out, "logs", "training_data_emulation_", f"{path_suffix}.log", "training",
                             resolve=resolve)

    def emulator_file(self, path_out, statistic: str, kind: str = "emulator", *, ext: str = ".xz",
                      resolve=True) -> str:
        """``emulators/{kind}_{statistic}_{name}{ext}`` with ``kind`` ``emulator`` or ``pca`` and ``ext``
        ``.xz`` (the trained object) or ``.hdf5`` (the portable export)."""
        if (f"{kind}_{statistic}_", ext) not in FAMILIES["emulator"]:
            raise ValueError(f"emulator_file: unknown product {kind}_{statistic}_*{ext}")
        return self._product(path_out, "emulators", f"{kind}_{statistic}_", ext, "emulator", resolve=resolve)


    def mcmc_file(self, path_out, active_likelihoods: str, mcmc_notes: Optional[str] = None, *,
                  resolve=True) -> str:
        """``mcmc/mcmc_{name}_{qlf+cerdf+corr}[_{mcmc_notes}].h5`` (a leaf product, bounded on its own)."""
        tail = f"_{active_likelihoods}" + (f"_{mcmc_notes}" if mcmc_notes else "") + ".h5"
        return self._product(path_out, "mcmc", "mcmc_", tail, None, extra=_nbytes("mcmc_") + _nbytes(tail),
                             resolve=resolve)

    # -- constructors --------------------------------------------------------
    @classmethod
    def from_tokens(cls, d: dict) -> "RunIdentity":
        """From a string-valued token dict of the kind ``plotting_paper/fiducial_data``
        keeps (keys ``sim``, ``max_snap``, ``foldmass`` ("1"/"0"), ``merger_delay_mode``,
        ``halo_mass_def`` (default "lastmax"), ``selection_tag``, ``notes_file``, ``bestfit_name``, ``subset_tag``,
        ``growth_sum_max``, ``feffcorr``, ``adaf_eta_crit``, ``adaf_mass_budget``,
        ``cap_token``; missing keys take the no-token default)."""
        return cls(
            simulation_name=d["sim"],
            max_snap=int(d["max_snap"]),
            merger_delay_mode=d["merger_delay_mode"],
            erdf_model=d.get("erdf_model", ERDF_MODEL_DEFAULT),
            fold_subhalo_mass=str(d.get("foldmass", "1")) == "1",
            halo_mass_def=d.get("halo_mass_def") or "lastmax",
            selection_tag=d.get("selection_tag") or "",
            notes_file=d.get("notes_file") or None,
            bestfit_name=d.get("bestfit_name") or None,
            subset_tag=d.get("subset_tag") or None,
            growth_sum_max=float(d.get("growth_sum_max", GROWTH_CAP_OFF)),
            madau_feff_correction=_truthy(d.get("feffcorr", "0")),
            adaf_eta_crit=float(d.get("adaf_eta_crit", "0") or 0.0),
            adaf_mass_budget=d.get("adaf_mass_budget") or "consistent",
            fh_cap_token=d.get("cap_token") or "",
        )

    @classmethod
    def from_env(cls, *, bestfit_default=None, include_physics_suffix: bool = False,
                 subset_tag=None, notes_file=None) -> "RunIdentity":
        """The READER-side resolution of ``plotting_common/load_data_to_plot``:
        sim / max_snap / fold / merger mode from ``utils.sim_config``, ``bestfit_name``
        from ``BAQARO_BESTFIT_NAME`` (``bestfit_default`` when unset, ``""`` = none),
        ``notes_file`` through ``bestfit_registry.resolve_notes_file`` (env presence >
        registry ``notes`` > none), ``subset_tag`` from ``BAQARO_SUBSET_TAG`` or the
        production default ``tree_subsample.resolve_subset_tag()``, and the model
        options from ``BAQARO_GROWTH_SUM_MAX`` / ``BAQARO_MADAU_FEFF_CORRECTION`` /
        ``BAQARO_ADAF_ETA_CRIT`` / ``BAQARO_ADAF_MASS_BUDGET`` with the fiducial
        defaults. Pass ``subset_tag`` / ``notes_file`` explicitly (``""`` for none) to
        bypass their env resolution. ``include_physics_suffix`` adds the physics-toggle
        tokens a PRODUCER would append (readers address variants explicitly instead).

        Imports lazily so this module stays importable before the env is pinned.
        """
        from baqaro.utils import sim_config as sc
        from baqaro.core_functions.bestfit_registry import resolve_notes_file

        bf_env = os.environ.get("BAQARO_BESTFIT_NAME")
        bestfit = (bf_env if bf_env is not None else bestfit_default) or None
        if notes_file is None:
            notes_file = resolve_notes_file(bestfit)
        if subset_tag is None:
            if "BAQARO_SUBSET_TAG" in os.environ:
                subset_tag = os.environ["BAQARO_SUBSET_TAG"]
            else:
                from baqaro.core_functions.tree_subsample import resolve_subset_tag
                subset_tag = resolve_subset_tag()
        return cls(
            simulation_name=sc.simulation_name,
            max_snap=int(sc.max_snap),
            merger_delay_mode=sc.merger_delay_mode,
            fold_subhalo_mass=bool(sc.fold_subhalo_mass),
            halo_mass_def=sc.halo_mass_def,
            notes_file=notes_file or None,
            bestfit_name=bestfit,
            subset_tag=subset_tag or None,
            growth_sum_max=float(os.environ.get("BAQARO_GROWTH_SUM_MAX", str(sc.FIDUCIAL_GROWTH_SUM_MAX))),
            madau_feff_correction=_truthy(os.environ.get(
                "BAQARO_MADAU_FEFF_CORRECTION", "1" if sc.FIDUCIAL_MADAU_FEFF_CORRECTION else "0")),
            adaf_eta_crit=sc.adaf_eta_crit_from_env(),
            adaf_mass_budget=sc.adaf_mass_budget_from_env(),
            physics_suffix=sc.physics_toggle_suffix() if include_physics_suffix else "",
        )


# ---------------------------------------------------------------------------
# explain: the identity behind any product filename
# ---------------------------------------------------------------------------
def explain(path: str, path_out: Optional[str] = None) -> dict:
    """The identity behind a product file: its ``provenance/`` (any HDF5 product written since
    2026-07) and, for a compacted name, the ``run_name_index`` record of its hash. ``path_out``
    defaults to the parent of the file's directory (``{path_out}/evolution/<file>``)."""
    out = {"file": os.path.basename(path)}
    h = parse_name_hash(os.path.basename(path))
    if h:
        out["hash"] = h
        root = path_out or os.path.dirname(os.path.dirname(os.path.abspath(path)))
        rec = os.path.join(root, INDEX_DIR, f"{h}.json")
        if os.path.exists(rec):
            with open(rec) as fh:
                out["index"] = json.load(fh)
            leaves = []
            for lp in sorted(_glob.glob(os.path.join(_glob.escape(os.path.join(root, INDEX_DIR)), f"{h}.leaf.*.json"))):
                with open(lp) as fh:
                    leaves.append(json.load(fh).get("leaf"))
            if leaves:
                out["index"]["leaf_products"] = leaves
        else:
            out["index"] = f"no record at {rec}"
    if path.endswith((".hdf5", ".h5")) and os.path.exists(path):
        try:
            import h5py                       # lazy: this module imports nothing beyond the stdlib
            with h5py.File(path, "r", locking=False) as f:     # never block a writer
                if "provenance" in f:
                    out["provenance"] = {k: (v.decode() if isinstance(v, bytes) else
                                             v.item() if hasattr(v, "item") else v)
                                         for k, v in f["provenance"].attrs.items() if k != "swift_env_json"}
                elif "name_file" in f.attrs:
                    out["name_file"] = str(f.attrs["name_file"])
        except OSError as exc:
            out["provenance"] = f"unreadable: {exc}"
    return out


def _main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="bounded product names: explain a file, or show a name_file's names")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("explain", help="the identity behind a product file (provenance + name index)")
    e.add_argument("paths", nargs="+")
    e.add_argument("--path-out", default=None)
    a = ap.parse_args(argv)
    for p in a.paths:
        json.dump(explain(p, a.path_out), sys.stdout, indent=1, sort_keys=True, default=str)
        sys.stdout.write("\n")


if __name__ == "__main__":
    _main()
