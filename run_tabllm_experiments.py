"""
Resumable driver for the M2 / M3 / M4 runs (Person C).

It does NOT re-implement anything: every run is run_experiments.run_one() (Person A),
which loads the embeddings, calls fusion.fuse() (Person C) and pipeline.ACIDSPipeline
(Person B), computes eval.metrics and writes the standard JSON. This wrapper only adds:

  * skip runs whose result file already exists and is valid (restartable);
  * write each result to a staging folder first and move it into results/ only after
    it has been validated -> a crashed run never corrupts an existing valid file;
  * refuse to produce results with the PLACEHOLDER fusion or pipeline
    (unless --allow-placeholder, meant for smoke tests in a scratch --out folder);
  * never touches M1 unless explicitly asked with --exps M1;
  * append one line per run (status, sizes, threshold, wall time, error) to
    <out>/_logs/c_runs.jsonl.

Usage:
    python run_tabllm_experiments.py                         # 2 datasets x M2-M4 x 5 seeds
    python run_tabllm_experiments.py --datasets veremi --exps M4 --seeds 0
    python run_tabllm_experiments.py --dry-run               # show what would run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import run_experiments as rx

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

C_EXPERIMENTS = ["M2", "M3", "M4"]
REQUIRED_KEYS = ("dataset", "experiment", "branches", "seed", "n", "dim",
                 "test_paper_threshold", "test_val_threshold", "threshold_paper")


def valid_result(path: Path, ds: str, exp: str, seed: int, allow_placeholder: bool) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return False, f"unreadable ({e})"
    if any(k not in r for k in REQUIRED_KEYS):
        return False, "incomplete schema"
    if (r["dataset"], r["experiment"], r["seed"]) != (ds, exp, seed):
        return False, "dataset/experiment/seed mismatch"
    if list(r["branches"]) != rx.EXPERIMENTS[exp]:
        return False, f"branches {r['branches']} != {rx.EXPERIMENTS[exp]}"
    if r.get("placeholder") and not allow_placeholder:
        return False, "placeholder result"
    return True, "ok"


def log_run(out: Path, rec: dict) -> None:
    d = out / "_logs"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "c_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["veremi", "toniot"], choices=["veremi", "toniot"])
    ap.add_argument("--exps", nargs="+", default=C_EXPERIMENTS, choices=list(rx.EXPERIMENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=rx.SEEDS)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--emb", default="emb")
    ap.add_argument("--data-dir", default=os.path.join("data", "processed"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true", help="Re-run even if a valid result exists")
    ap.add_argument("--allow-placeholder", action="store_true",
                    help="Accept fallback fusion/pipeline (smoke tests only, use a scratch --out)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    fuse, fuse_name = rx.get_fuse()
    _, pipe_name = rx.get_pipeline(0)
    print(f"fusion  : {fuse_name}\npipeline: {pipe_name}")
    if ("PLACEHOLDER" in fuse_name + pipe_name) and not a.allow_placeholder:
        print("ERROR: fusion.py or pipeline/ (ACIDSPipeline) is not importable; refusing to "
              "write PLACEHOLDER results. Make B's pipeline importable (see README section 9).")
        return 2
    if "M1" in a.exps:
        print("NOTE: M1 requested explicitly; existing valid M1 files are still skipped unless --force.")

    staging = out / "_staging"
    todo = []
    for ds in a.datasets:
        for exp in a.exps:
            for seed in a.seeds:
                if not (Path(a.splits) / ds / f"seed{seed}.json").exists():
                    print(f"  {ds} {exp} seed{seed}: no split file -> skipped")
                    continue
                ok, why = valid_result(out / ds / exp / f"seed{seed}.json", ds, exp, seed,
                                       a.allow_placeholder)
                if ok and not a.force:
                    print(f"  {ds} {exp} seed{seed}: valid result exists -> skipped")
                    continue
                todo.append((ds, exp, seed, why))
    print(f"\n{len(todo)} run(s) to do")
    for ds, exp, seed, why in todo:
        print(f"  {ds} {exp} seed{seed} ({why})")
    if a.dry_run or not todo:
        return 0

    n_fail = 0
    for ds, exp, seed, _ in todo:
        branches = rx.EXPERIMENTS[exp]
        ns = argparse.Namespace(splits=a.splits, emb=a.emb, data_dir=a.data_dir, out=str(staging))
        rec = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "dataset": ds, "experiment": exp, "seed": seed, "branches": branches,
               "split_file": str(Path(a.splits) / ds / f"seed{seed}.json")}
        print(f"\n=== {ds} | {exp} | {branches} | seed{seed} ===", flush=True)
        t0 = time.perf_counter()
        try:
            r = rx.run_one(ns, ds, exp, branches, seed, fuse, fuse_name)
            src = staging / ds / exp / f"seed{seed}.json"
            ok, why = valid_result(src, ds, exp, seed, a.allow_placeholder)
            if not ok:
                raise RuntimeError(f"result failed validation: {why}")
            dst = out / ds / exp / f"seed{seed}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            p, v = r["test_paper_threshold"], r["test_val_threshold"]
            rec.update(status="ok", dim=r["dim"], n=r["n"], threshold_paper=r["threshold_paper"],
                       threshold_val_f1=r["threshold_val_f1"], fit_seconds=r["fit_seconds"],
                       f1_paper=p["f1"], recall_paper=p["recall"], fpr_paper=p["fpr"],
                       auc=p.get("auc"), f1_val_thr=v["f1"], fusion=r["fusion"], pipeline=r["pipeline"])
            print(f"  dim={r['dim']} | paper thr F1={p['f1']:.2f} R={p['recall']:.2f} "
                  f"FPR={p['fpr']:.2f} AUC={p.get('auc', float('nan')):.2f} | val thr F1={v['f1']:.2f}")
        except Exception as e:                       # keep going with the other runs
            n_fail += 1
            rec.update(status="failed", error=f"{type(e).__name__}: {str(e)[:500]}",
                       traceback=traceback.format_exc(limit=5)[-4000:])
            try:
                print(f"  FAILED: {type(e).__name__}: {str(e)[:500]}", flush=True)
            except OSError:                          # broken console must not stop the loop
                pass
        rec["wall_seconds"] = round(time.perf_counter() - t0, 2)
        log_run(out, rec)
    shutil.rmtree(staging, ignore_errors=True)
    print(f"\nDone: {len(todo) - n_fail} ok, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
