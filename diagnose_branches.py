"""
Branch diagnostics (Person C). NOT part of the M1-M4 table.

For every dataset / seed / branch set the embeddings are fused exactly as in the experiments
(fusion.fuse: row_id alignment, per-branch z-score fit on train only). Two questions:

1. probe_auc (SUPERVISED): is attack information linearly accessible in the embedding?
   A logistic regression is fit on the TRAIN rows (with train labels) and evaluated on the
   TEST rows. It mirrors the RoBERTa-only probe documented in results/_tani/NOT.md.
2. norm_auc (label-free score): are attacks "far from typical" in the embedding at all?
   The score of a test row is its Euclidean norm in the train-standardized space, i.e. its
   distance from the train centroid. AUC > 50: attacks lie farther out than benign rows;
   AUC < 50: attacks lie CLOSER to the centre than benign rows, which is the opposite of
   what an isolation-based detector assumes.

Validation rows are not used and nothing is tuned. These numbers are diagnostics: they must
never be mixed with, or reported as, the unsupervised M1-M4 results.

Usage:
    python diagnose_branches.py                      # both datasets, seed 0
    python diagnose_branches.py --datasets veremi --seeds 0 1
Writes results/_tani/branch_diagnostics_c.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

import run_experiments as rx
from fusion import fuse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BRANCH_SETS = {
    "roberta": ["roberta"], "tcn": ["tcn"], "tabllm": ["tabllm"],
    **rx.EXPERIMENTS,
}


def probe(a, ds, seed, branches):
    split = rx.load_split(a.splits, ds, seed)
    X = fuse({b: rx.load_branch(a.emb, ds, b, seed) for b in branches}, split)
    data_path = os.path.join(a.data_dir, f"{ds}.csv")
    y_train = rx.load_labels(data_path, split["train"])
    y_test = rx.load_labels(data_path, split["test"])
    t0 = time.perf_counter()
    clf = LogisticRegression(max_iter=a.max_iter).fit(X["train"], y_train)   # train only
    p = clf.predict_proba(X["test"])[:, 1]
    norm = np.linalg.norm(X["test"], axis=1)                # distance from the train centroid
    return {"dataset": ds, "seed": seed, "branches": branches, "dim": int(X["train"].shape[1]),
            "probe_auc": 100 * float(roc_auc_score(y_test, p)),
            "probe_f1": 100 * float(f1_score(y_test, (p > 0.5).astype(int), zero_division=0)),
            "norm_auc": 100 * float(roc_auc_score(y_test, norm)),
            "converged": bool(clf.n_iter_[0] < a.max_iter),
            "seconds": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["veremi", "toniot"], choices=["veremi", "toniot"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--sets", nargs="+", default=list(BRANCH_SETS), choices=list(BRANCH_SETS))
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--emb", default="emb")
    ap.add_argument("--data-dir", default=os.path.join("data", "processed"))
    ap.add_argument("--out", default=os.path.join("results", "_tani", "branch_diagnostics_c.json"))
    a = ap.parse_args()

    rows = []
    for ds in a.datasets:
        for seed in a.seeds:
            for name in a.sets:
                r = {"set": name, **probe(a, ds, seed, BRANCH_SETS[name])}
                rows.append(r)
                print(f"{ds} seed{seed} {name:8s} dim={r['dim']:5d} probe AUC={r['probe_auc']:.2f} "
                      f"F1={r['probe_f1']:.2f} | norm AUC={r['norm_auc']:.2f} | "
                      f"converged={r['converged']} ({r['seconds']} s)", flush=True)
                with open(a.out, "w", encoding="utf-8") as f:      # keep partial progress
                    json.dump({"note": "probe_*: SUPERVISED logistic regression (train -> test). norm_auc: AUC "
                                       "of the distance from the train centroid (label-free score). Diagnostics "
                                       "only; not comparable with the unsupervised M1-M4 results.",
                               "rows": rows}, f, indent=2)
    print(f"Written -> {a.out}")


if __name__ == "__main__":
    main()
