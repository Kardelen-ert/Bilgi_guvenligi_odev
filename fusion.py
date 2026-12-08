"""
Feature fusion (Person C): row alignment + per-branch z-score + concatenation.

Contract used by run_experiments.py (README, section 4 "Kod arayüzü"):

    fuse(blocks, split) -> {"train": X_tr, "val": X_va, "test": X_te}

    blocks: {"roberta": (E, row_ids), "tcn": (E, row_ids), "tabllm": (E, row_ids)}  E: (N, d)
    split : {"train": row_ids, "val": row_ids, "test": row_ids}

Steps, for every branch separately:
  1. validate the block (2-D, finite, one row_id per row, unique row_ids, expected width);
  2. re-order rows to follow each split's row_id order exactly (never assume the
     embedding file is already in split order); a missing row_id is an error, rows are
     never dropped, padded or imputed;
  3. fit a StandardScaler on the TRAIN rows only and transform train / val / test.
Then the branches are concatenated along the feature axis in the fixed order
roberta -> tcn -> tabllm (unknown branch names follow, alphabetically).

Output rows are in split order, i.e. X[k][i] belongs to split[k][i]; run_experiments.py
reads labels in the same order.

Every safety check raises FusionError (a ValueError) instead of relying on `assert`,
so the checks also run under `python -O`.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from sklearn.preprocessing import StandardScaler

SPLIT_KEYS = ("train", "val", "test")
BRANCH_ORDER = ("roberta", "tcn", "tabllm")
EXPECTED_DIMS = {"roberta": 768, "tcn": 32, "tabllm": 768}


class FusionError(ValueError):
    """Raised when blocks or splits are inconsistent; fusion never continues silently."""


def ordered_branches(names) -> list[str]:
    names = list(names)
    known = [b for b in BRANCH_ORDER if b in names]
    return known + sorted(n for n in names if n not in BRANCH_ORDER)


def _as_ids(x, what: str) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 1:
        raise FusionError(f"{what}: row_ids must be 1-D, got shape {a.shape}")
    if a.size and not np.issubdtype(a.dtype, np.integer):
        raise FusionError(f"{what}: row_ids must be integers, got dtype {a.dtype}")
    return a.astype(np.int64, copy=False)


def validate_split(split: Mapping) -> dict[str, np.ndarray]:
    """Unique row_ids inside each split and no overlap between train / val / test."""
    out = {}
    for k in SPLIT_KEYS:
        if k not in split:
            raise FusionError(f"split has no '{k}' part")
        ids = _as_ids(split[k], f"split[{k}]")
        if len(ids) == 0:
            raise FusionError(f"split[{k}] is empty")
        if len(np.unique(ids)) != len(ids):
            raise FusionError(f"split[{k}] contains duplicated row_ids")
        out[k] = ids
    for i, a in enumerate(SPLIT_KEYS):
        for b in SPLIT_KEYS[i + 1:]:
            both = np.intersect1d(out[a], out[b])
            if len(both):
                raise FusionError(f"{len(both)} row_ids are both in {a} and {b} (e.g. {both[:5]})")
    return out


def validate_block(name: str, E, row_ids, expected_dim: int | None = None):
    E = np.asarray(E)
    rid = _as_ids(row_ids, name)
    if E.ndim != 2:
        raise FusionError(f"{name}: embedding must be 2-D (N, d), got shape {E.shape}")
    if len(E) != len(rid):
        raise FusionError(f"{name}: {len(E)} embedding rows but {len(rid)} row_ids")
    if expected_dim is not None and E.shape[1] != expected_dim:
        raise FusionError(f"{name}: width {E.shape[1]}, expected {expected_dim}")
    if len(np.unique(rid)) != len(rid):
        raise FusionError(f"{name}: duplicated row_ids in the embedding file")
    if not np.isfinite(E).all():
        raise FusionError(f"{name}: embedding contains NaN or Inf")
    return E, rid


def align_rows(E: np.ndarray, row_ids: np.ndarray, target: np.ndarray, name: str = "") -> np.ndarray:
    """Return E's rows re-ordered to follow `target` (all target ids must exist)."""
    order = np.argsort(row_ids, kind="stable")
    sorted_ids = row_ids[order]
    pos = np.searchsorted(sorted_ids, target)
    pos_c = np.clip(pos, 0, len(sorted_ids) - 1)
    found = (pos < len(sorted_ids)) & (sorted_ids[pos_c] == target)
    if not found.all():
        miss = target[~found]
        raise FusionError(f"{name}: {len(miss)} row_ids of the split are missing from the "
                          f"embedding (e.g. {miss[:5]})")
    idx = order[pos_c]
    if not np.array_equal(row_ids[idx], target):          # explicit, also under -O
        raise FusionError(f"{name}: row alignment failed")
    assert np.array_equal(row_ids[idx], target)
    return E[idx]


def fuse_with_info(blocks: Mapping, split: Mapping, expected_dims: Mapping | None = EXPECTED_DIMS):
    """Fuse and also return diagnostics (branch order, widths, fitted scalers, row ids)."""
    if not blocks:
        raise FusionError("no branch given")
    sp = validate_split(split)
    names = ordered_branches(blocks.keys())
    info = {"branches": names, "dims": {}, "offsets": {}, "scalers": {}, "row_ids": sp}

    # validate every block first, so the output can be allocated once (low peak memory:
    # each branch is written in place into its column slice = concatenation along axis 1)
    checked = {}
    offset = 0
    for name in names:
        blk = blocks[name]
        if len(blk) < 2:
            raise FusionError(f"{name}: block must be (E, row_ids)")
        exp = (expected_dims or {}).get(name)
        checked[name] = validate_block(name, blk[0], blk[1], exp)
        d = int(checked[name][0].shape[1])
        info["dims"][name] = d
        info["offsets"][name] = (offset, offset + d)
        offset += d

    X = {k: np.empty((len(sp[k]), offset), dtype=np.float32) for k in SPLIT_KEYS}
    for name in names:
        E, rid = checked[name]
        lo, hi = info["offsets"][name]
        tr = align_rows(E, rid, sp["train"], f"{name}/train")
        scaler = StandardScaler().fit(tr)                     # TRAIN ONLY
        X["train"][:, lo:hi] = scaler.transform(tr)
        del tr
        for k in ("val", "test"):
            X[k][:, lo:hi] = scaler.transform(align_rows(E, rid, sp[k], f"{name}/{k}"))
        info["scalers"][name] = scaler

    for k in SPLIT_KEYS:
        if X[k].shape != (len(sp[k]), offset):
            raise FusionError(f"fused {k} has shape {X[k].shape}, expected {(len(sp[k]), offset)}")
        if not np.isfinite(X[k]).all():
            raise FusionError(f"fused {k} contains NaN or Inf")
    return X, info


def fuse(blocks: Mapping, split: Mapping) -> dict[str, np.ndarray]:
    """run_experiments.py interface: {"train", "val", "test"} -> float32 (n, sum of widths)."""
    X, _ = fuse_with_info(blocks, split)
    return X
