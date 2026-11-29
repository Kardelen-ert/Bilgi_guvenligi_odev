"""
1. GÜN - Veriyi tanı.

Kullanım:
    python inspect_data.py <dosya_veya_klasor> [--nrows 200000]

Desteklenen: .csv, .parquet, .json / .jsonl (satır başına bir JSON),
ya da içinde bu dosyalardan olan bir klasör (ilk 50 dosyayı okur).

Çıktıyı bir txt'ye kaydet ve grupla / Claude ile paylaş:
    python inspect_data.py veri.csv > inspect_veremi.txt
"""
import argparse
import os
import sys

import pandas as pd


def read_any(path, nrows=None):
    if os.path.isdir(path):
        files = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(path)
            for f in fs
            if f.endswith((".csv", ".parquet", ".json", ".jsonl"))
        )
        print(f"[klasör] {len(files)} dosya bulundu, ilk 50 okunuyor")
        for f in files[:10]:
            print("   ", f)
        parts = [read_any(f, nrows) for f in files[:50]]
        return pd.concat(parts, ignore_index=True)
    if path.endswith(".csv"):
        return pd.read_csv(path, nrows=nrows, low_memory=False)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith((".json", ".jsonl")):
        try:
            return pd.read_json(path, lines=True, nrows=nrows)
        except ValueError:
            return pd.read_json(path)
    sys.exit(f"Tanınmayan dosya türü: {path}")


def count_rows(path):
    """CSV'nin toplam satır sayısını hızlıca say (başlık hariç)."""
    if os.path.isfile(path) and path.endswith(".csv"):
        with open(path, "rb") as f:
            return sum(1 for _ in f) - 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--nrows", type=int, default=200_000,
                    help="Hızlı bakış için okunacak satır (CSV/JSONL)")
    a = ap.parse_args()

    total = count_rows(a.path)
    if total is not None:
        print(f"TOPLAM SATIR (dosyada): {total:,}")
        print("  Makale: VeReMi 3,146,076 | ToN-IoT 2,690,120\n")

    df = read_any(a.path, a.nrows)
    print(f"Okunan: {df.shape[0]:,} satır x {df.shape[1]} sütun\n")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 100)
    print("=== İLK 5 SATIR ===")
    print(df.head(), "\n")

    print("=== SÜTUNLAR ===")
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "eksik_%": (df.isna().mean() * 100).round(2),
        "benzersiz": df.nunique(dropna=True),
        "örnek": [df[c].dropna().iloc[0] if df[c].notna().any() else None
                  for c in df.columns],
    })
    print(info.to_string(), "\n")

    print("=== ETİKET ADAYLARI (az benzersiz değerli veya isminden) ===")
    keys = ("label", "class", "type", "attack", "target")
    for c in df.columns:
        if any(k in c.lower() for k in keys) or df[c].nunique() <= 20:
            print(f"--- {c}")
            print(df[c].value_counts(dropna=False).head(20).to_string(), "\n")


if __name__ == "__main__":
    main()
