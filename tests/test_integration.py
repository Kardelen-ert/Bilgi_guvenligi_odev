"""Integration: fusion.py inside run_experiments.py, result JSON -> make_tables.py, driver."""
import argparse
import json

import numpy as np
import pandas as pd
import pytest

import make_tables
import run_experiments as rx
import run_tabllm_experiments as drv
from fusion import fuse

DIMS = {"roberta": 768, "tcn": 32, "tabllm": 768}
N = 400


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.arange(10, 10 + N)
    y = (rng.random(N) < 0.25).astype(int)
    (tmp_path / "data").mkdir()
    pd.DataFrame({"row_id": ids, "label": y}).to_csv(tmp_path / "data" / "toy.csv", index=False)
    sp = tmp_path / "splits" / "toy"
    sp.mkdir(parents=True)
    for s in (0, 1):
        p = np.random.default_rng(s).permutation(ids)
        json.dump({"seed": s, "train": sorted(p[:260].tolist()), "val": sorted(p[260:300].tolist()),
                   "test": sorted(p[300:].tolist())}, open(sp / f"seed{s}.json", "w"))
    emb = tmp_path / "emb" / "toy"
    for name in ("roberta", "tabllm"):
        emb.mkdir(parents=True, exist_ok=True)
        perm = rng.permutation(ids)
        E = rng.normal(size=(N, DIMS[name])).astype(np.float32)
        E[np.isin(perm, ids[y == 1])] += 0.5
        np.save(emb / f"{name}.npy", E)
        np.save(emb / f"{name}_row_ids.npy", perm)
    for s in (0, 1):
        d = emb / f"seed{s}"
        d.mkdir()
        np.save(d / "tcn.npy", np.full((N, 32), float(s), np.float32)
                + rng.normal(size=(N, 32)).astype(np.float32))
        np.save(d / "tcn_row_ids.npy", ids)
    return tmp_path


def ns(project, out):
    return argparse.Namespace(splits=str(project / "splits"), emb=str(project / "emb"),
                              data_dir=str(project / "data"), out=str(out))


@pytest.fixture
def fallback_pipeline(monkeypatch):
    monkeypatch.setattr(rx, "get_pipeline", lambda seed: (rx.PipelineFallback(seed), "PLACEHOLDER (test)"))


def test_get_fuse_uses_fusion_py():
    f, name = rx.get_fuse()
    assert name == "fusion.py" and f is fuse


def test_tcn_loader_is_seed_specific(project):
    E0, _ = rx.load_branch(str(project / "emb"), "toy", "tcn", 0)
    E1, _ = rx.load_branch(str(project / "emb"), "toy", "tcn", 1)
    assert abs(E0.mean() - 0.0) < 0.2 and abs(E1.mean() - 1.0) < 0.2


@pytest.mark.parametrize("exp", ["M2", "M3", "M4"])
def test_run_one_with_fusion(project, tmp_path, fallback_pipeline, exp):
    r = rx.run_one(ns(project, tmp_path / "res"), "toy", exp, rx.EXPERIMENTS[exp], 0, fuse, "fusion.py")
    assert r["dim"] == sum(DIMS[b] for b in rx.EXPERIMENTS[exp])
    assert r["n"] == {"train": 260, "val": 40, "test": 100}
    t = r["test_paper_threshold"]
    assert t["tn"] + t["fp"] + t["fn"] + t["tp"] == 100
    saved = json.load(open(tmp_path / "res" / "toy" / exp / "seed0.json", encoding="utf-8"))
    ok, why = drv.valid_result(tmp_path / "res" / "toy" / exp / "seed0.json", "toy", exp, 0, True)
    assert ok, why
    assert saved["fusion"] == "fusion.py"


def test_results_are_readable_by_make_tables(project, tmp_path, fallback_pipeline, monkeypatch):
    out = tmp_path / "res"
    for s in (0, 1):
        rx.run_one(ns(project, out), "toy", "M4", rx.EXPERIMENTS["M4"], s, fuse, "fusion.py")
    monkeypatch.setattr(make_tables, "DATASETS", {"toy": "Toy"})
    monkeypatch.setitem(make_tables.PAPER, "toy", {"f1": 0.0})
    rows, cms, notes = make_tables.build(str(out), include_placeholder=True)
    m4 = [r for r in rows if r["exp"] == "M4"]
    assert len(m4) == 2 and m4[0]["n"] == 2 and m4[0]["f1"] is not None
    assert cms[("toy", "M4")].sum() == 200


def test_driver_refuses_placeholder_and_resumes(project, tmp_path, fallback_pipeline):
    args = ["--datasets", "veremi", "--splits", str(project / "splits"), "--out", str(tmp_path / "r")]
    assert drv.main(args) == 2                                # placeholder pipeline refused


def test_driver_runs_skips_and_logs(project, tmp_path, fallback_pipeline):
    # the driver only accepts real dataset names: expose the toy data as 'veremi'
    for sub in ("splits", "emb"):
        (project / sub / "toy").rename(project / sub / "veremi")
    (project / "data" / "toy.csv").rename(project / "data" / "veremi.csv")
    out = tmp_path / "r"
    args = ["--datasets", "veremi", "--exps", "M4", "--seeds", "0",
            "--splits", str(project / "splits"), "--emb", str(project / "emb"),
            "--data-dir", str(project / "data"), "--out", str(out), "--allow-placeholder"]
    assert drv.main(args) == 0
    f = out / "veremi" / "M4" / "seed0.json"
    assert f.exists() and not (out / "_staging").exists()
    mtime = f.stat().st_mtime_ns
    assert drv.main(args) == 0
    assert f.stat().st_mtime_ns == mtime                       # skipped, not overwritten
    logs = (out / "_logs" / "c_runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(logs) == 1 and json.loads(logs[0])["status"] == "ok"
    f.write_text("{broken", encoding="utf-8")                  # corrupt file -> re-run
    assert drv.main(args) == 0
    assert json.loads(f.read_text(encoding="utf-8"))["experiment"] == "M4"


def test_branch_diagnostics_separate_informative_from_noise_branch(project):
    import diagnose_branches as dlp
    a = ns(project, project / "unused")
    a.max_iter = 200
    informative = dlp.probe(a, "toy", 0, ["roberta"])       # positives shifted by +0.5 per dim
    noise = dlp.probe(a, "toy", 0, ["tcn"])                 # label-independent
    assert informative["dim"] == 768 and noise["dim"] == 32
    assert informative["probe_auc"] > 90
    assert 25 < noise["probe_auc"] < 75
    assert 0 <= informative["norm_auc"] <= 100 and 25 < noise["norm_auc"] < 75
    assert set(dlp.BRANCH_SETS) == {"roberta", "tcn", "tabllm", "M1", "M2", "M3", "M4"}
