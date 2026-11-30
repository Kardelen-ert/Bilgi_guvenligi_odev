"""
Deney scripti (Kişi A) - M1..M4'ü aynı bölmeler ve aynı hatla çalıştırır.

    M1 = roberta + tcn            (makale)
    M2 = roberta + tabllm
    M3 = tcn + tabllm
    M4 = roberta + tcn + tabllm   (önerilen)

Kullanım (proje ana klasöründen):
    python run_experiments.py --dataset veremi --exp M1               # 5 tohum
    python run_experiments.py --dataset toniot --exp M4 --seeds 0
    python run_experiments.py --dataset veremi --branches roberta     # tek kol, hızlı kontrol
    python run_experiments.py --dataset veremi --exp M1 M2 M3 M4      # hepsi

Akış (her tohum için):
    1. splits/<ds>/seed{k}.json      -> train / val / test row_id'leri
    2. emb/<ds>/...                   -> kolların embedding'leri (row_ids ile hizalı)
    3. füzyon (C: fusion.py)          -> kol başına z-score (train'de fit) + concat
    4. hat    (B: pipeline/)          -> UMAP -> VAE -> FEIF, yalnızca train'de fit
    5. metrikler (eval/metrics.py)    -> test'te; ayrıca val'de seçilen eşikle EK satır
    6. results/<ds>/<deney>/seed{k}.json

B veya C'nin kodu henüz yoksa script YEDEK kullanır ve sonuca
"PLACEHOLDER" yazar. Bu sonuçlar bildiriye GİRMEZ, yalnızca deneme içindir.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from eval.metrics import evaluate, timed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EXPERIMENTS = {
    "M1": ["roberta", "tcn"],
    "M2": ["roberta", "tabllm"],
    "M3": ["tcn", "tabllm"],
    "M4": ["roberta", "tcn", "tabllm"],
}
SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- yükleme
def load_split(splits_dir, ds, seed):
    with open(os.path.join(splits_dir, ds, f"seed{seed}.json"), encoding="utf-8") as f:
        s = json.load(f)
    return {k: np.asarray(s[k], dtype=np.int64) for k in ("train", "val", "test")}


def load_branch(emb_dir, ds, name, seed):
    """(E, row_ids). TCN tohuma bağlı (train'de eğitildiği için), diğerleri değil."""
    base = os.path.join(emb_dir, ds, f"seed{seed}") if name == "tcn" else os.path.join(emb_dir, ds)
    e_path, r_path = os.path.join(base, f"{name}.npy"), os.path.join(base, f"{name}_row_ids.npy")
    if not (os.path.exists(e_path) and os.path.exists(r_path)):
        raise FileNotFoundError(f"{name} embedding'i yok: {e_path}")
    E, rid = np.load(e_path), np.load(r_path)
    assert len(E) == len(rid), f"{name}: satır sayısı ile row_ids uyuşmuyor"
    return E.astype(np.float32), rid.astype(np.int64)


def load_labels(data_path, ids):
    df = pd.read_csv(data_path, usecols=["row_id", "label"]).set_index("row_id")
    return df.loc[ids, "label"].to_numpy().astype(int)


# ---------------------------------------------------------------- füzyon
def fuse_fallback(blocks, split):
    """YEDEK füzyon: row_id ile hizala -> kol başına z-score (train'de fit) -> concat."""
    out = {k: [] for k in ("train", "val", "test")}
    for name, (E, rid) in blocks.items():
        pos = pd.Series(np.arange(len(rid)), index=rid)
        parts = {}
        for k in out:
            missing = np.setdiff1d(split[k], rid)
            assert len(missing) == 0, f"{name}: {k} kümesinden {len(missing)} satır embedding'de yok"
            parts[k] = E[pos.loc[split[k]].to_numpy()]
        mu, sd = parts["train"].mean(0), parts["train"].std(0) + 1e-8   # SADECE train
        for k in out:
            out[k].append((parts[k] - mu) / sd)
    return {k: np.hstack(v).astype(np.float32) for k, v in out.items()}


def get_fuse():
    try:
        from fusion import fuse          # C'nin modülü: fuse(blocks, split) -> {"train","val","test"}
        return fuse, "fusion.py"
    except ImportError:
        return fuse_fallback, "PLACEHOLDER (run_experiments içi z-score + concat)"


# ---------------------------------------------------------------- hat
class PipelineFallback:
    """YEDEK hat: sklearn IsolationForest + makaledeki eşik θ = μ + 2σ (train skorları)."""

    def __init__(self, seed):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1)

    def fit(self, X):
        self.m.fit(X)
        s = self.score(X)
        self.threshold = float(s.mean() + 2 * s.std())
        return self

    def score(self, X):                       # yüksek = daha anormal
        return -self.m.score_samples(X)

    def predict(self, X):
        return (self.score(X) > self.threshold).astype(int)


def get_pipeline(seed):
    try:
        from pipeline import ACIDSPipeline   # B'nin modülü: fit(X), score(X), predict(X), .threshold
        return ACIDSPipeline(seed=seed), "pipeline/ (UMAP -> VAE -> FEIF)"
    except ImportError:
        return PipelineFallback(seed), "PLACEHOLDER (sklearn IsolationForest)"


def best_val_threshold(scores, y):
    """Val'de F1'i en yüksek yapan eşik (EK satır için; test ASLA kullanılmaz)."""
    from sklearn.metrics import f1_score
    qs = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y, (scores > t).astype(int), zero_division=0) for t in qs]
    return float(qs[int(np.argmax(f1s))])


# ---------------------------------------------------------------- tek koşu
def run_one(a, ds, exp, branches, seed, fuse, fuse_name):
    split = load_split(a.splits, ds, seed)
    blocks = {b: load_branch(a.emb, ds, b, seed) for b in branches}
    X = fuse(blocks, split)
    data_path = os.path.join(a.data_dir, f"{ds}.csv")
    y = {k: load_labels(data_path, split[k]) for k in X}

    pipe, pipe_name = get_pipeline(seed)
    t0 = time.perf_counter()
    pipe.fit(X["train"])                                   # yalnızca train
    fit_s = time.perf_counter() - t0

    pred, ms = timed(lambda: pipe.predict(X["test"]), n=len(X["test"]))
    s_test = pipe.score(X["test"])
    res_paper = evaluate(y["test"], pred, scores=s_test, inference_ms=ms)

    thr_val = best_val_threshold(pipe.score(X["val"]), y["val"])
    res_val = evaluate(y["test"], (s_test > thr_val).astype(int), scores=s_test, inference_ms=ms)

    out = {
        "dataset": ds, "experiment": exp, "branches": branches, "seed": seed,
        "n": {k: int(len(v)) for k, v in X.items()}, "dim": int(X["train"].shape[1]),
        "fusion": fuse_name, "pipeline": pipe_name,
        "placeholder": "PLACEHOLDER" in fuse_name + pipe_name,
        "threshold_paper": float(getattr(pipe, "threshold", np.nan)),
        "threshold_val_f1": thr_val, "fit_seconds": fit_s,
        "test_paper_threshold": res_paper,     # makaledeki eşik (ana sonuç)
        "test_val_threshold": res_val,         # val'de seçilen eşik (ek satır)
        "env": {"python": platform.python_version(), "platform": platform.platform()},
    }
    out_dir = os.path.join(a.out, ds, exp)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veremi", "toniot"])
    ap.add_argument("--exp", nargs="+", default=None, choices=list(EXPERIMENTS))
    ap.add_argument("--branches", nargs="+", default=None,
                    help="Özel kol listesi (ör. roberta). --exp yerine kullanılır, adı 'custom-...' olur")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--emb", default="emb")
    ap.add_argument("--data-dir", default=os.path.join("data", "processed"))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    if a.branches:
        runs = {"custom-" + "+".join(a.branches): a.branches}
    else:
        runs = {e: EXPERIMENTS[e] for e in (a.exp or ["M1"])}

    fuse, fuse_name = get_fuse()
    for exp, branches in runs.items():
        print(f"\n=== {a.dataset} | {exp} | kollar: {branches} ===")
        for seed in a.seeds:
            try:
                r = run_one(a, a.dataset, exp, branches, seed, fuse, fuse_name)
            except FileNotFoundError as e:
                print(f"  seed{seed}: ATLANDI -> {e}")
                continue
            p, v = r["test_paper_threshold"], r["test_val_threshold"]
            tag = "  [PLACEHOLDER]" if r["placeholder"] else ""
            print(f"  seed{seed}: dim={r['dim']} | makale eşiği F1={p['f1']:.2f} R={p['recall']:.2f} "
                  f"FPR={p['fpr']:.2f} | val eşiği F1={v['f1']:.2f} | AUC={p.get('auc', float('nan')):.2f}{tag}")


if __name__ == "__main__":
    main()
