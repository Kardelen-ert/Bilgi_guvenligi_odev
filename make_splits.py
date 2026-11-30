import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from sklearn.model_selection import train_test_split

SUBSAMPLE_SEED = 42          
SEEDS = [0, 1, 2, 3, 4]      
TEST_SIZE = 0.20             
VAL_FRAC_OF_TRAIN = 0.10    


def load(path, cols):
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=cols)
    return pd.read_csv(path, usecols=cols, low_memory=False)


def ratio(y):
    y = np.asarray(y)
    return f"n={len(y):>9,}  saldırı oranı={y.mean():.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dataset", required=True, help="veremi | toniot")
    ap.add_argument("--label", default="label")
    ap.add_argument("--id", default="row_id")
    ap.add_argument("--n", type=int, default=100_000, help="alt örneklem boyutu")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--attack-ratio", type=float, default=None,
                    help="Alt örneklemde hedef saldırı oranı (ör. 0.24). Verilirse tüm normal "
                         "satırlar (en fazla --n) alınır, saldırılar bu orana göre seçilir.")
    ap.add_argument("--strata", default=None,
                    help="Saldırıları bu sütuna göre orantılı seç (ör. attack_type)")
    a = ap.parse_args()

    head = pd.read_csv(a.path, nrows=0).columns if a.path.endswith(".csv") \
        else pd.read_parquet(a.path).columns
    cols = [a.label] + ([a.id] if a.id in head else []) + ([a.strata] if a.strata else [])
    df = load(a.path, cols)
    if a.id not in df.columns:
        df[a.id] = np.arange(len(df))
        print(f"'{a.id}' yoktu, 0..N-1 olarak eklendi. Diğer scriptler de aynı sırayı kullanmalı!")

    y_all = df[a.label].astype(int).values
    assert set(np.unique(y_all)) <= {0, 1}, "Etiket 0/1 olmalı (önce prepare adımında dönüştür)"
    ids_all = df[a.id].values
    assert len(np.unique(ids_all)) == len(ids_all), "row_id benzersiz olmalı"

    if a.attack_ratio is not None:
        normal = df[df[a.label] == 0]
        if a.n and len(normal) > a.n * (1 - a.attack_ratio):
            normal = normal.sample(int(a.n * (1 - a.attack_ratio)), random_state=SUBSAMPLE_SEED)
        n_att = int(round(len(normal) * a.attack_ratio / (1 - a.attack_ratio)))
        att = df[df[a.label] == 1]
        if a.strata:
            parts = []
            for _, g in att.groupby(a.strata):
                k = max(1, int(round(n_att * len(g) / len(att))))
                parts.append(g.sample(min(k, len(g)), random_state=SUBSAMPLE_SEED))
            att = pd.concat(parts)
        else:
            att = att.sample(n_att, random_state=SUBSAMPLE_SEED)
        sub = pd.concat([normal, att])
        ids, y = sub[a.id].values, sub[a.label].astype(int).values
        if a.strata:
            lines_extra = ["Saldırı türleri (alt örneklem): " +
                           str(att[a.strata].value_counts().to_dict())]
    elif a.n and a.n < len(df):
        ids, _, y, _ = train_test_split(
            ids_all, y_all, train_size=a.n, stratify=y_all, random_state=SUBSAMPLE_SEED)
    else:
        ids, y = ids_all, y_all

    out_dir = os.path.join(a.out, a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    lines = [f"Dataset: {a.dataset}",
             f"Tam veri   : {ratio(y_all)}",
             f"Alt örnek  : {ratio(y)}  (seed={SUBSAMPLE_SEED})"]
    if a.attack_ratio is not None:
        lines.append(f"Hedef saldırı oranı: {a.attack_ratio} (makaledeki sınıf oranı)")
        lines += locals().get("lines_extra", [])
    with open(os.path.join(out_dir, "subsample.json"), "w") as f:
        json.dump({"row_ids": sorted(map(int, ids)), "seed": SUBSAMPLE_SEED}, f)

    for s in SEEDS:
        tr_ids, te_ids, tr_y, te_y = train_test_split(
            ids, y, test_size=TEST_SIZE, stratify=y, random_state=s)
        tr_ids, va_ids, tr_y, va_y = train_test_split(
            tr_ids, tr_y, test_size=VAL_FRAC_OF_TRAIN, stratify=tr_y, random_state=s)

        st, sv, se = set(tr_ids), set(va_ids), set(te_ids)
        assert not (st & sv) and not (st & se) and not (sv & se), "Kümeler çakışıyor!"
        assert len(st) + len(sv) + len(se) == len(ids)

        with open(os.path.join(out_dir, f"seed{s}.json"), "w") as f:
            json.dump({"seed": s,
                       "train": sorted(map(int, tr_ids)),
                       "val": sorted(map(int, va_ids)),
                       "test": sorted(map(int, te_ids))}, f)
        lines += [f"seed{s}: train {ratio(tr_y)}",
                  f"       val   {ratio(va_y)}",
                  f"       test  {ratio(te_y)}"]

    txt = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"\nKaydedildi -> {out_dir}/")


if __name__ == "__main__":
    main()
