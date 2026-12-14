"""Find products by their identity, not by their filename (2026-11-19).

Product names are bounded (``utils.run_identity``, "Bounded filenames"): a name that would exceed 240 bytes is
compacted, so a glob on its tokens (``*_bestfit_{key}_sub_*{tag}*.hdf5``) or a regex on its token order no longer
finds it. Every forward run, full-history run and training file written since 2026-07 carries its identity in
the ``provenance/`` group, mirrored to the root attributes (``utils.provenance._ROOT_MIRROR``: ``name_file``,
``bestfit_name``, ``notes_file``, ``merger_delay_mode``, ``subset_tag``, ``max_snap``, ``simulation_name``,
``selection_tag``, ``halo_mass_def``, ``fold_subhalo_mass``, ``name_hash``). This module lists the products of
one kind with those attributes and selects on them::

    from baqaro.utils.run_catalog import find_products
    runs = find_products(path_out, "forward", bestfit_name="qcclfz7_adaf003_K22_v1", notes_file="v2k22")

Reading the root attributes of the ~100 HDF5 files of an output tree takes a second; the listing is cached per
process and refreshed when a directory changes. Files are opened without HDF5 locking, so a listing never blocks a
producer writing its output.

Caveat (old products): files renamed by hand on 2026-08-25 (the dropped `_6d` token; some ck22final runs lost their
notes token in the filename) still store their old attributes. For a non-compacted name ``name_file`` is taken from
the filename (it IS the identity there); the other attributes are as stored, so e.g. five ck22final runs answer to
``notes_file="ck22final"`` although their filenames carry no notes token. ``identity_consistent`` is False on those
records (the stored ``name_file`` differs from the filename by more than a multinode ``_chunkKofN``).
"""
from __future__ import annotations

import fnmatch
import os
import re
from typing import Optional

#: kind -> (subdirectory, product prefix, basename prefixes that belong to OTHER kinds)
KINDS = {
    "forward": ("evolution", "bh_evolution_",
                ("bh_evolution_full_history_", "bh_evolution_stats_", "bh_evolution_catalog_")),
    "full_history": ("evolution", "bh_evolution_full_history_", ()),
    "multinode_stats": ("evolution", "bh_evolution_stats_", ()),
    "training": ("training", "training_data_emulation_", ()),
}
_ATTRS = ("name_file", "name_hash", "simulation_name", "max_snap", "notes_file", "bestfit_name", "fold_subhalo_mass",
          "merger_delay_mode", "halo_mass_def", "subset_tag", "selection_tag", "engine")
_CACHE: dict = {}


def _clean(v):
    if isinstance(v, bytes):
        return v.decode()
    if hasattr(v, "item") and getattr(v, "shape", None) == ():
        return v.item()
    return v


def _read_attrs(path: str) -> Optional[dict]:
    import h5py
    try:
        # locking=False: a read must never hold a lock a writer could trip over (a producer opening its output
        # for writing at that instant would fail); a file mid-write may then read badly, which is skipped below.
        with h5py.File(path, "r", locking=False) as f:
            src = f.attrs
            if "name_file" not in src and "provenance" in f:
                src = f["provenance"].attrs
            if "name_file" not in src:
                return None
            return {k: _clean(src[k]) for k in _ATTRS if k in src}
    except Exception:   # unreadable, being written, truncated: not listed
        return None


def list_products(path_out, kind: str = "forward") -> list[dict]:
    """Every product of ``kind`` under ``path_out`` that carries its identity, as dicts of the root identity
    attributes plus ``path``. Products written before 2026-07 (no ``name_file`` attribute) are not listed.
    Cached per process on every listed file's (size, mtime), so a file written in place is picked up."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}: one of {sorted(KINDS)}")
    from baqaro.utils.run_identity import parse_name_hash
    sub, prefix, others = KINDS[kind]
    pattern = prefix + "*.hdf5"
    d = os.path.join(str(path_out), sub)
    if not os.path.isdir(d):
        return []
    entries = []
    for name in sorted(os.listdir(d)):
        if not fnmatch.fnmatch(name, pattern) or name.startswith(others) or name.endswith((".partial", ".tmp")):
            continue
        p = os.path.join(d, name)
        try:
            st = os.stat(p)
        except OSError:
            continue
        if os.path.isfile(p):
            entries.append((name, st.st_size, st.st_mtime_ns))
    key = (d, kind)
    stamp = tuple(entries)
    if key in _CACHE and _CACHE[key][0] == stamp:
        return _CACHE[key][1]
    out = []
    for name, _, _ in entries:
        p = os.path.join(d, name)
        a = _read_attrs(p)
        if a is None:
            continue
        a["path"] = p
        # The filename of a non-compacted product IS its name_file; the stored attribute can lag behind it
        # (products renamed on 2026-08-25 still store the dropped `_6d` token; multinode combined files
        # written before 2026-11-19 store chunk 0's name). A compacted name carries the hash of the true
        # name_file, so there the attribute is the record. A training `_partN` file (filename-only suffix,
        # BAQARO_TRAINING_PATH_SUFFIX) has the same name_file as its main file.
        stem = name[len(prefix):-len(".hdf5")]
        attr = str(a.get("name_file"))
        a["name_file_attr"] = a.get("name_file")
        if kind == "training" and stem != attr and stem.startswith(attr) and stem[len(attr):].startswith("_") \
                and len(stem[len(attr):].encode()) <= 8:
            a["path_suffix"] = stem[len(attr):]
            stem = attr
        h = parse_name_hash(stem)
        if h is None:
            a["name_file"] = stem
        elif kind == "training" and not stem.endswith(h):          # a compacted `{stem}_h{hash}_part2`
            a["path_suffix"] = stem[stem.rindex(h) + len(h):]
        stored = _CHUNK.sub("", attr, count=1)
        a["identity_consistent"] = stored == a["name_file"] or attr == a["name_file"]
        out.append(a)
    _CACHE[key] = (stamp, out)
    return out


def find_products(path_out, kind: str = "forward", *, name_file_endswith: Optional[str] = None,
                  **match) -> list[str]:
    """Paths of the products of ``kind`` whose identity attributes equal every ``match`` item (compared as
    strings; ``None`` matches an absent or empty attribute) and whose ``name_file`` ends with
    ``name_file_endswith`` when given (the model tokens: ``growth_feff_suffix()`` selects one model and drops
    the physics variants, as the old ``*{suffix}.hdf5`` globs did)."""
    hits = []
    for a in list_products(path_out, kind):
        ok = True
        for k, v in match.items():
            have = a.get(k, "")
            if v is None:
                ok = have in ("", None)
            else:
                ok = str(have) == str(v)
            if not ok:
                break
        if ok and name_file_endswith is not None:
            ok = str(a.get("name_file", "")).endswith(name_file_endswith)
        if ok:
            hits.append(a["path"])
    return hits


_CHUNK = re.compile(r"_chunk\d+of\d+(?=_|$)")
