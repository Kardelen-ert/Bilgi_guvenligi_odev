"""
Sonuç tabloları (Kişi A) - results/ -> bildiriye girecek tablolar ve şekiller

Okur  : results/<veri>/<deney>/seed{k}.json   (run_experiments.py çıktısı)
Yazar : results/tables/
          main_table.md     -> README / grup için okunur tablo
          main_table.csv    -> ham sayılar (ort, std)
          main_table.tex    -> Overleaf'e yapıştırılacak IEEE tablosu
          confusion_<veri>.png -> deney başına karışıklık matrisi (5 tohumun toplamı)

Tablo üç düzeylidir (ödevin istediği gibi):
    (i)   Makale (Tablo 2, FEIF)        -> referans
    (ii)  Bizim M1                       -> yeniden üretim
    (iii) Bizim M2, M3, M4               -> TabLLM genişletmesi
Her deney için iki satır: makaledeki eşik (ana sonuç) ve val'de seçilen eşik (ek satır).

Kurallar:
  - "placeholder": true olan sonuçlar ALINMAZ (yedek hat/füzyon ile üretilmiş).
  - results/_tani/ ve "custom-..." deneyleri ALINMAZ.
  - Eksik tohum varsa tabloda "(n=3)" gibi yazılır; 5 tohum beklenir.

Kullanım:
    python make_tables.py
    python make_tables.py --include-placeholder     # sadece deneme için, bildiriye GİRMEZ
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATASETS = {"veremi": "VeReMi", "toniot": "ToN-IoT"}
EXPS = ["M1", "M2", "M3", "M4"]
EXP_DESC = {"M1": "RoBERTa + TCN", "M2": "RoBERTa + TabLLM",
            "M3": "TCN + TabLLM", "M4": "RoBERTa + TCN + TabLLM"}
METRICS = [("precision", "P"), ("recall", "R"), ("f1", "F1"), ("macro_f1", "Macro-F1"),
           ("fpr", "FPR"), ("auc", "AUC"), ("inference_ms_per_sample", "Inf. (ms)")]
THRESHOLDS = [("test_paper_threshold", "makale eşiği (μ+2σ)", "paper thr."),
              ("test_val_threshold", "val eşiği", "val thr.")]

# Makale Tablo 2 (FEIF) + FPR Tablo 7. Macro-F1 ve inference time makalede yok.
PAPER = {
    "veremi": {"precision": 99.05, "recall": 98.92, "f1": 99.02, "auc": 99.11, "fpr": 2.0},
    "toniot": {"precision": 99.18, "recall": 99.04, "f1": 99.12, "auc": 99.25, "fpr": 2.0},
}


def load_runs(results_dir, ds, exp, include_placeholder):
    runs, skipped = [], 0
    for p in sorted(glob.glob(os.path.join(results_dir, ds, exp, "seed*.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("placeholder") and not include_placeholder:
            skipped += 1
            continue
        runs.append(r)
    return runs, skipped


def agg(runs, key, metric):
    vals = [r[key][metric] for r in runs if metric in r[key]]
    if not vals:
        return None
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return float(np.mean(vals)), sd


def fmt(x, ms=False):
    if x is None:
        return "–"
    m, s = x
    return f"{m:.4f} ± {s:.4f}" if ms else f"{m:.2f} ± {s:.2f}"


def build(results_dir, include_placeholder):
    rows, cms, notes = [], {}, []
    for ds in DATASETS:
        rows.append({"dataset": ds, "level": "Makale", "exp": "A-CIDS (paper)",
                     "desc": "Tablo 2, FEIF", "thr": "–", "n": None,
                     **{m: (PAPER[ds][m], 0.0) if m in PAPER[ds] else None for m, _ in METRICS}})
        for exp in EXPS:
            runs, skipped = load_runs(results_dir, ds, exp, include_placeholder)
            if skipped:
                notes.append(f"{DATASETS[ds]} {exp}: {skipped} PLACEHOLDER sonuç atlandı")
            if not runs:
                notes.append(f"{DATASETS[ds]} {exp}: sonuç yok")
                continue
            if len(runs) < 5:
                notes.append(f"{DATASETS[ds]} {exp}: {len(runs)}/5 tohum")
            for key, tr, _ in THRESHOLDS:
                rows.append({"dataset": ds, "level": "Bizim (yeniden üretim)" if exp == "M1"
                             else "Bizim (TabLLM)", "exp": exp, "desc": EXP_DESC[exp],
                             "thr": tr, "n": len(runs),
                             **{m: agg(runs, key, m) for m, _ in METRICS}})
            # karışıklık matrisi: makale eşiği, tohumların toplamı
            cm = np.zeros((2, 2), dtype=int)
            for r in runs:
                t = r["test_paper_threshold"]
                cm += np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
            cms[(ds, exp)] = cm
    return rows, cms, notes


def write_md(rows, notes, path, include_placeholder):
    L = ["# Sonuç tablosu (test kümesi, 5 tohum ortalama ± std)", ""]
    if include_placeholder:
        L += ["> ⚠️ PLACEHOLDER sonuçlar DAHİL. Bu tablo bildiriye GİRMEZ.", ""]
    for ds, name in DATASETS.items():
        L += [f"## {name}", "",
              "| Düzey | Deney | Kollar | Eşik | n | " + " | ".join(h for _, h in METRICS) + " |",
              "|" + "---|" * (5 + len(METRICS))]
        for r in (x for x in rows if x["dataset"] == ds):
            paper = r["exp"].startswith("A-CIDS")
            cells = [("–" if r[m] is None else f"{r[m][0]:.2f}") if paper
                     else fmt(r[m], ms=(m == "inference_ms_per_sample")) for m, _ in METRICS]
            L.append(f"| {r['level']} | {r['exp']} | {r['desc']} | {r['thr']} | {r['n'] or '–'} | "
                     + " | ".join(cells) + " |")
        L.append("")
    L += ["Notlar:", "- Makale satırında Macro-F1 ve inference time yok; FPR makalenin Tablo 7'sinden.",
          "- Ana sonuç: makale eşiği. Val eşiği satırı ek sonuçtur (eşik val'de seçildi, test kullanılmadı)."]
    L += [f"- {n}" for n in notes]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "level", "exp", "branches", "threshold", "n"]
                   + [f"{m}_{s}" for m, _ in METRICS for s in ("mean", "std")])
        for r in rows:
            vals = []
            for m, _ in METRICS:
                vals += ["", ""] if r[m] is None else [f"{r[m][0]:.6f}", f"{r[m][1]:.6f}"]
            w.writerow([r["dataset"], r["level"], r["exp"], r["desc"], r["thr"], r["n"] or ""] + vals)


def write_tex(rows, path):
    """IEEE tek sütuna sığması için: P, R, F1, Macro-F1, FPR (AUC ve süre CSV'de)."""
    cols = [("precision", "P"), ("recall", "R"), ("f1", "F1"), ("macro_f1", "MF1"), ("fpr", "FPR")]
    thr_en = {t[1]: t[2] for t in THRESHOLDS}
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Test results (\%, mean $\pm$ std over 5 seeds). Paper values from [1], Table~2 (FPR: Table~7).}",
         r"\label{tab:results}", r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
         "Data & Model & " + " & ".join(h for _, h in cols) + r" \\", r"\midrule"]
    for ds, name in DATASETS.items():
        first = True
        for r in (x for x in rows if x["dataset"] == ds):
            label = "Paper" if r["exp"].startswith("A-CIDS") else f"{r['exp']} ({thr_en.get(r['thr'], '')})"
            cells = []
            for m, _ in cols:
                v = r[m]
                cells.append("--" if v is None else (f"{v[0]:.1f}" if r["exp"].startswith("A-CIDS")
                                                     else f"{v[0]:.1f}$\\pm${v[1]:.1f}"))
            L.append((name if first else "") + " & " + label + " & " + " & ".join(cells) + r" \\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_confusion(cms, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    for ds, name in DATASETS.items():
        exps = [e for e in EXPS if (ds, e) in cms]
        if not exps:
            continue
        fig, axes = plt.subplots(1, len(exps), figsize=(2.6 * len(exps), 2.6), squeeze=False)
        for ax, e in zip(axes[0], exps):
            cm = cms[(ds, e)]
            norm = cm / cm.sum(1, keepdims=True).clip(min=1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}\n({100 * norm[i, j]:.1f}%)", ha="center", va="center",
                            fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
            ax.set_xticks([0, 1], ["Normal", "Attack"], fontsize=7)
            ax.set_yticks([0, 1], ["Normal", "Attack"], fontsize=7)
            ax.set_title(f"{e}: {EXP_DESC[e]}", fontsize=7)
            ax.set_xlabel("Predicted", fontsize=7)
            if e == exps[0]:
                ax.set_ylabel("True", fontsize=7)
        fig.suptitle(f"{name} — confusion matrices (paper threshold, all seeds summed)", fontsize=8)
        fig.tight_layout()
        p = os.path.join(out_dir, f"confusion_{ds}.png")
        fig.savefig(p, dpi=300)
        plt.close(fig)
        made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--include-placeholder", action="store_true")
    a = ap.parse_args()

    rows, cms, notes = build(a.results, a.include_placeholder)
    out = os.path.join(a.results, "tables")
    os.makedirs(out, exist_ok=True)
    write_md(rows, notes, os.path.join(out, "main_table.md"), a.include_placeholder)
    write_csv(rows, os.path.join(out, "main_table.csv"))
    write_tex(rows, os.path.join(out, "main_table.tex"))
    figs = write_confusion(cms, out)

    with open(os.path.join(out, "main_table.md"), encoding="utf-8") as f:
        print(f.read())
    print("Yazıldı ->", os.path.join(out, "main_table.{md,csv,tex}"), *figs, sep="\n  ")


if __name__ == "__main__":
    main()
