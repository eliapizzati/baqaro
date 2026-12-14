"""Fold a ``_part`` training file back into its main chunk file.

Why: two SLURM batches that append to the same HDF5 must chain ``afterok``
(HDF5 has no concurrent writers), and on a saturated cluster every handoff
costs a fresh ~day of queue wait because dependent jobs accrue no age. Running
the second batch to its OWN file (``BAQARO_TRAINING_PATH_SUFFIX=_part2``, with
``BAQARO_SOBOL_START_INDEX`` telling it which indices to compute) lets both
queue at once; this module appends the part's rows into the main file so the
result is indistinguishable from the chained outcome -- same run_ids (name_file
is in the hashed config and the suffix is filename-only), same Sobol indices,
same seeded outputs -- and it PROVES that with the index column.

Safety: both files are purged of incomplete rows first; schemas, param names
and ranges must match; run_ids and parameter vectors must be disjoint (so a
second merge of the same part fails instead of duplicating); the per-design
Sobol-index union must have no ``-1`` and, by default, be a contiguous
``[0, n)``; the main file is replaced atomically (copy -> append -> os.replace)
so a reader can never see a torn file.

Env-driven CLI (mirrors pool_chunks): the usual identity block +
BAQARO_N_CHUNKS, BAQARO_TRAINING_PATH_SUFFIX (default ``_part2``),
BAQARO_MERGE_DESIGN (default ``local_box``), ``--dry-run``.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import h5py
import numpy as np

from baqaro.emulation.writing_helpers import (
    STATUS_DONE, SOBOL_INDEX_UNKNOWN, purge_incomplete_runs, read_local_bounds,
)

_PARAM_DECIMALS = 6   # == pool_chunks / make_run_id dedup granularity


class MergeError(RuntimeError):
    pass


def _str(a):
    """Decode an h5py string dataset read (bytes or str elements) to a str array."""
    arr = np.asarray(a)
    flat = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.ravel()]
    return np.array(flat, dtype=str).reshape(arr.shape)


def _scalar_str(dset):
    v = dset[()]
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def _check_compatible(fm: h5py.File, fp: h5py.File, *, allow_box_mismatch: bool = False):
    if "runs/sobol_index" not in fm:
        raise MergeError("main file has no runs/sobol_index (pre-column file); refusing to merge")
    if "runs/sobol_index" not in fp:
        raise MergeError("part file has no runs/sobol_index; refusing to merge")
    km, kp = sorted(fm["runs"].keys()), sorted(fp["runs"].keys())
    if km != kp:
        raise MergeError(f"runs/ datasets differ: main={km} part={kp}")
    for k in km:
        sm, sp = fm[f"runs/{k}"].shape[1:], fp[f"runs/{k}"].shape[1:]
        if sm != sp:
            raise MergeError(f"runs/{k} per-row shape differs: main={sm} part={sp}")
        if fm[f"runs/{k}"].dtype != fp[f"runs/{k}"].dtype:
            raise MergeError(f"runs/{k} dtype differs: main={fm[f'runs/{k}'].dtype} part={fp[f'runs/{k}'].dtype}")
    for key in ("schema/param_names", "schema/param_ranges"):
        if (key in fm) != (key in fp):
            raise MergeError(f"{key} present in only one file")
        if key in fm and not np.array_equal(_str(fm[key][...]) if "names" in key else fm[key][...],
                                            _str(fp[key][...]) if "names" in key else fp[key][...]):
            raise MergeError(f"{key} differs between main and part")
    # The hashed model config is what makes two rows comparable at all: a part computed
    # with a different config has different run_ids, so the disjointness check passes
    # and the merge would silently mix two models under one design (review H3).
    key = "schema/config_json"
    if (key in fm) != (key in fp):
        raise MergeError(f"{key} present in only one file")
    if key in fm and _scalar_str(fm[key]) != _scalar_str(fp[key]):
        raise MergeError(f"{key} differs: the two files were computed with different model configs")
    # Same for the local_box sampling box: Sobol index k means a different parameter
    # vector in a different box, so contiguity across boxes proves nothing.
    bm, bp = read_local_bounds(fm), read_local_bounds(fp)
    if bm != bp and not allow_box_mismatch:
        raise MergeError("schema/local_bounds_json differs between main and part (different local_box "
                         f"sampling boxes): main={bm} part={bp}; pass allow_box_mismatch / "
                         "BAQARO_MERGE_ALLOW_BOX_MISMATCH=1 to merge them as two boxes")


def _check_disjoint(fm: h5py.File, fp: h5py.File):
    rid_m, rid_p = set(_str(fm["runs/run_id"][...])), set(_str(fp["runs/run_id"][...]))
    dup = rid_m & rid_p
    if dup:
        raise MergeError(f"{len(dup)} run_id(s) present in BOTH files (already merged?), e.g. {sorted(dup)[:3]}")
    pm = np.round(fm["runs/params"][...].astype(np.float64), _PARAM_DECIMALS)
    pp = np.round(fp["runs/params"][...].astype(np.float64), _PARAM_DECIMALS)
    if pm.size and pp.size:
        sm = {tuple(r) for r in pm}
        clash = [tuple(r) for r in pp if tuple(r) in sm]
        if clash:
            raise MergeError(f"{len(clash)} parameter vector(s) present in BOTH files, e.g. {clash[0]}")


def _index_report(fm: h5py.File, fp: h5py.File, design: str | None, expect_contiguous: bool):
    """Per-design Sobol-index union AFTER the merge; raises on -1 or (optionally) gaps."""
    out = {}
    dm, dp = _str(fm["runs/design"][...]), _str(fp["runs/design"][...])
    im, ip = fm["runs/sobol_index"][...], fp["runs/sobol_index"][...]
    for d in sorted(set(dm) | set(dp)):
        u = np.concatenate([im[dm == d], ip[dp == d]]).astype(np.int64)
        if (u == SOBOL_INDEX_UNKNOWN).any():
            raise MergeError(f"design {d!r}: {(u == SOBOL_INDEX_UNKNOWN).sum()} row(s) with unknown Sobol index")
        uu = np.unique(u)
        if uu.size != u.size:
            raise MergeError(f"design {d!r}: {u.size - uu.size} duplicate Sobol index(es) across the two files")
        contiguous = bool(uu.size and np.array_equal(uu, np.arange(uu.size)))
        out[d] = {"n": int(uu.size), "min": int(uu.min()) if uu.size else None,
                  "max": int(uu.max()) if uu.size else None, "contiguous": contiguous,
                  "n_from_part": int((dp == d).sum())}
        if expect_contiguous and (design is None or d == design) and (dp == d).any() and not contiguous:
            missing = np.setdiff1d(np.arange(uu.max() + 1), uu)
            raise MergeError(f"design {d!r}: merged Sobol indices are not contiguous [0, {uu.max() + 1}); "
                             f"missing {missing.size}, e.g. {missing[:5].tolist()}")
    return out


def merge_part_into_main(main_path: str, part_path: str, *, design: str | None = "local_box",
                         expect_contiguous: bool = True, dry_run: bool = False, verbose: bool = True,
                         allow_box_mismatch: bool = False) -> dict:
    """Append every DONE row of ``part_path`` into ``main_path`` (atomically).

    Returns a stats dict. Raises MergeError (and leaves main untouched) on any
    inconsistency. ``design`` restricts the contiguity requirement to that
    design (None = every design the part contributes to).
    """
    for p in (main_path, part_path):
        if not os.path.exists(p):
            raise MergeError(f"missing file: {p}")
    n_purged = (purge_incomplete_runs(main_path), purge_incomplete_runs(part_path))

    with h5py.File(main_path, "r") as fm, h5py.File(part_path, "r") as fp:
        _check_compatible(fm, fp, allow_box_mismatch=allow_box_mismatch)
        part_boxes = read_local_bounds(fp)
        _check_disjoint(fm, fp)
        n_main, n_part = fm["runs/run_id"].shape[0], fp["runs/run_id"].shape[0]
        if n_part == 0:
            raise MergeError(f"part file has no DONE rows after purge: {part_path}")
        if (fp["runs/status"][...] != STATUS_DONE).any() or (fm["runs/status"][...] != STATUS_DONE).any():
            raise MergeError("non-DONE rows survived purge (should be impossible)")
        idx = _index_report(fm, fp, design, expect_contiguous)
        keys = sorted(fm["runs"].keys())

    stats = {"main": main_path, "part": part_path, "n_main": int(n_main), "n_part": int(n_part),
             "n_total": int(n_main + n_part), "purged": n_purged, "indices": idx, "dry_run": dry_run}
    if verbose:
        print(f"merge: {os.path.basename(main_path)}\n   +   {os.path.basename(part_path)}")
        print(f"       rows {n_main} + {n_part} -> {n_main + n_part}   (purged {n_purged[0]}/{n_purged[1]} incomplete)")
        for d, r in idx.items():
            print(f"       {d:12s}: {r['n']} indices [{r['min']}, {r['max']}] contiguous={r['contiguous']} "
                  f"({r['n_from_part']} from part)")
    if dry_run:
        print("       dry-run: main file NOT modified")
        return stats

    tmp = main_path + ".merging.tmp.hdf5"
    if os.path.exists(tmp):
        os.remove(tmp)
    shutil.copyfile(main_path, tmp)
    try:
        with h5py.File(tmp, "r+") as ft, h5py.File(part_path, "r") as fp:
            # Re-verify on the copy (the files could have changed under us).
            _check_disjoint(ft, fp)
            for k in keys:
                dt, dpart = ft[f"runs/{k}"], fp[f"runs/{k}"]
                data = dpart[...]
                dt.resize((n_main + n_part,) + dt.shape[1:])
                dt[n_main:n_main + n_part] = data
            # The merged file records every box its local_box rows came from.
            for box in (part_boxes or []):
                if box not in (read_local_bounds(ft) or []):
                    _append_box(ft, box)
            ft.flush()
        # Post-write verification on the copy before it becomes the main file.
        with h5py.File(tmp, "r") as ft, h5py.File(part_path, "r") as fp:
            if ft["runs/run_id"].shape[0] != n_main + n_part:
                raise MergeError("row count after append is wrong")
            tail_ids = _str(ft["runs/run_id"][n_main:])
            if not np.array_equal(tail_ids, _str(fp["runs/run_id"][...])):
                raise MergeError("appended run_ids do not match the part file")
            for k in keys:
                a, b = ft[f"runs/{k}"][n_main:], fp[f"runs/{k}"][...]
                a, b = (_str(a), _str(b)) if a.dtype.kind in "OSU" else (a, b)
                if not np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else not np.array_equal(a, b):
                    raise MergeError(f"appended runs/{k} does not match the part file")
        os.replace(tmp, main_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    if verbose:
        print(f"       merged -> {os.path.basename(main_path)} ({n_main + n_part} rows)")
    return stats


def _append_box(f, box):
    boxes = (read_local_bounds(f) or []) + [box]
    payload = json.dumps(boxes, sort_keys=True)
    if "schema/local_bounds_json" in f:
        f["schema/local_bounds_json"][...] = payload
    else:
        f.create_dataset("schema/local_bounds_json", data=payload, dtype=h5py.string_dtype(encoding="utf-8"))


def derive_pairs_from_env():
    """(main_path, part_path) per chunk, from the same env pool_chunks uses."""
    from baqaro.emulation.pool_chunks import training_path
    from baqaro.utils.sim_config import max_snap, env_bool
    notes = os.environ.get("BAQARO_NOTES_FILE") or None
    suffix = os.environ.get("BAQARO_TRAINING_PATH_SUFFIX", "_part2")
    n_chunks = int(os.environ.get("BAQARO_N_CHUNKS", "1"))
    if not env_bool("BAQARO_USE_SUBSAMPLE", False):
        raise SystemExit("merge_training_parts: BAQARO_USE_SUBSAMPLE=1 required")
    if not suffix.startswith("_"):
        raise SystemExit(f"merge_training_parts: BAQARO_TRAINING_PATH_SUFFIX must start with '_', got {suffix!r}")
    pairs = []
    for c in range(n_chunks):
        main = training_path(notes=notes, max_snap=max_snap, chunk_id=c, n_chunks=n_chunks)
        # the identity's own name for the part file (bounded names share the main file's stem; 2026-11-19)
        part = training_path(notes=notes, max_snap=max_snap, chunk_id=c, n_chunks=n_chunks, path_suffix=suffix)
        pairs.append((main, part))
    return pairs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dry = "--dry-run" in argv
    design = os.environ.get("BAQARO_MERGE_DESIGN", "local_box") or None
    pairs = derive_pairs_from_env()
    missing = [p for pair in pairs for p in pair if not os.path.exists(p)]
    if missing:
        raise SystemExit("merge_training_parts: missing file(s):\n  " + "\n  ".join(missing))
    print(f"merge_training_parts: {len(pairs)} chunk(s), design={design!r}, dry_run={dry}")
    all_stats = []
    for main_path, part_path in pairs:
        all_stats.append(merge_part_into_main(main_path, part_path, design=design, dry_run=dry,
                                              allow_box_mismatch=os.environ.get("BAQARO_MERGE_ALLOW_BOX_MISMATCH", "0") == "1"))
    print("merge_training_parts: " + ("dry-run complete" if dry else "ALL CHUNKS MERGED"))
    return all_stats


if __name__ == "__main__":
    main()
