"""
Ortak değerlendirme modülü - M1..M4 hepsi BUNU kullanır.

Ödevin zorunlu metrikleri: Precision, Recall, F1, Macro-F1, FPR, inference time.
Makaleyle karşılaştırma için: Accuracy, AUC.
Pozitif sınıf = 1 = saldırı.

Kullanım (B ve C'nin scriptlerinden):
    from eval.metrics import evaluate, timed, aggregate
    pred, ms = timed(lambda: model.predict(X_test), n=len(X_test))
    res = evaluate(y_test, pred, scores=anomaly_scores, inference_ms=ms)
    ...
    aggregate([res_seed0, ..., res_seed4])   # ortalama ± std
"""
import time

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate(y_true, y_pred, scores=None, inference_ms=None):
    """Tek bir koşunun (tek tohum) sonuçları. Yüzde olarak döner."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res = {
        "accuracy": 100 * accuracy_score(y_true, y_pred),
        "precision": 100 * precision_score(y_true, y_pred, zero_division=0),
        "recall": 100 * recall_score(y_true, y_pred, zero_division=0),
        "f1": 100 * f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": 100 * f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fpr": float(100 * fp / (fp + tn)) if (fp + tn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if scores is not None:
        # Yüksek skor = daha anormal olacak şekilde ver (FEIF skoru böyle)
        res["auc"] = 100 * roc_auc_score(y_true, np.asarray(scores))
    if inference_ms is not None:
        res["inference_ms_per_sample"] = inference_ms
    return res


def timed(fn, n, repeats=3):
    """fn()'i çalıştırır; (sonuç, örnek başına ms) döner. En iyi tekrar alınır."""
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, 1000 * best / max(n, 1)


def aggregate(runs):
    """Tohumlar üzerinde ortalama ve standart sapma."""
    keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
    return {k: (float(np.mean([r[k] for r in runs])),
                float(np.std([r[k] for r in runs], ddof=1) if len(runs) > 1 else 0.0))
            for k in keys}


def fmt(agg, keys=("precision", "recall", "f1", "macro_f1", "fpr", "auc",
                   "inference_ms_per_sample")):
    """Bildiri tablosu için 'ort ± std' metinleri."""
    return {k: f"{agg[k][0]:.2f} ± {agg[k][1]:.2f}" for k in keys if k in agg}


if __name__ == "__main__":
    # Kendi kendine test
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    s = y + rng.normal(0, 0.8, 1000)
    runs = []
    for seed in range(5):
        p, ms = timed(lambda: (s > 0.5).astype(int), n=len(y))
        runs.append(evaluate(y, p, scores=s, inference_ms=ms))
    print(runs[0])
    print(fmt(aggregate(runs)))
