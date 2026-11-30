"""
ToN-IoT (Train_Test_Network) -> temiz tablo + sütun listesi

Girdi : data/raw/train_test_network.csv
Çıktı : data/processed/toniot.csv
        configs/columns_toniot.yaml   (her sütunun türü; B ve C bunu okur)

Kullanım:
    python prepare_toniot.py data/raw/train_test_network.csv

Ne yapar:
- label -> 0/1, type -> attack_type (SADECE hata analizi için, ASLA özellik değil)
- row_id = dosyadaki orijinal sıra (bu sürümde zaman damgası yok; sıra zaman yerine kullanılır)
- '-' ve boş değerler: metinsel/kategorik sütunlarda "none", sayısal sütunlarda ortalama
- Sütunları otomatik sınıflandırır: kimlik / etiket / sayısal / kategorik / metinsel
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Modele ÖZELLİK olarak verilmeyecek sütunlar (sızıntı)
ID_COLS = ["src_ip", "dst_ip", "src_port"]   # IP'ler etiketlemede kullanılmış; src_port geçici port
LABEL_COLS = ["label", "attack_type"]
# Serbest metin içeren sütunlar (RoBERTa için en anlamlı alanlar)
TEXT_HINTS = ("dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent",
              "http_orig_mime_types", "http_resp_mime_types", "weird_name", "weird_addl")
CATEGORICAL_FORCE = ["dst_port", "proto", "service", "conn_state"]


def yaml_list(name, items):
    if not items:
        return f"{name}: []\n"
    return f"{name}:\n" + "".join(f"  - {c}\n" for c in items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default=os.path.join("data", "processed", "toniot.csv"))
    ap.add_argument("--cols-out", default=os.path.join("configs", "columns_toniot.yaml"))
    a = ap.parse_args()

    df = pd.read_csv(a.path, low_memory=False, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    print(f"Okunan: {len(df):,} satır x {df.shape[1]} sütun")
    for need in ("label", "type"):
        if need not in df.columns:
            sys.exit(f"'{need}' sütunu yok. Sütunlar: {list(df.columns)}")

    df = df.rename(columns={"type": "attack_type"})
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df.insert(0, "row_id", np.arange(len(df)))

    numeric, categorical, text = [], [], []
    feats = [c for c in df.columns if c not in ["row_id"] + ID_COLS + LABEL_COLS]
    for c in feats:
        s = df[c].str.strip()
        s = s.where(~s.isin(["-", "", "nan", "NaN"]), np.nan)
        as_num = pd.to_numeric(s, errors="coerce")
        nonmissing = s.notna().sum()
        is_num = nonmissing > 0 and as_num.notna().sum() >= 0.95 * nonmissing
        if c in CATEGORICAL_FORCE or not is_num:
            df[c] = s.fillna("none")
            (text if c in TEXT_HINTS else categorical).append(c)
        else:
            df[c] = as_num.fillna(as_num.mean() if as_num.notna().any() else 0.0)
            numeric.append(c)
    for c in ID_COLS:
        if c not in df.columns:
            ID_COLS.remove(c)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)

    os.makedirs(os.path.dirname(a.cols_out) or ".", exist_ok=True)
    with open(a.cols_out, "w", encoding="utf-8") as f:
        f.write("# ToN-IoT (Train_Test_Network) sütun türleri - prepare_toniot.py üretti\n")
        f.write("dataset: toniot\nrow_id: row_id\nlabel: label\n")
        f.write("time: null            # bu sürümde zaman damgası yok; row_id sırası kullanılır\n")
        f.write("group_by: [src_ip]    # TCN penceresi için gruplama\n")
        f.write(yaml_list("id", [c for c in ID_COLS if c in df.columns]))
        f.write(yaml_list("label_like", ["attack_type"]) .replace(
            "label_like:", "label_like:   # ASLA özellik değil"))
        f.write(yaml_list("numeric", numeric))
        f.write(yaml_list("categorical", categorical))
        f.write(yaml_list("text", text))
        f.write("# Kollar:\n")
        f.write(yaml_list("roberta_fields", categorical + text))
        f.write(yaml_list("tabllm_fields", numeric + categorical + text))
        f.write(yaml_list("tcn_fields", numeric))

    n1 = int(df["label"].sum())
    print(f"Normal: {len(df) - n1:,} | Saldırı: {n1:,} | saldırı oranı: {n1 / len(df):.3f}")
    print(f"Sayısal ({len(numeric)}): {numeric}")
    print(f"Kategorik ({len(categorical)}): {categorical}")
    print(f"Metinsel ({len(text)}): {text}")
    print(f"Kimlik (özellik DEĞİL): {[c for c in ID_COLS if c in df.columns]}")
    print("Saldırı türleri:", df["attack_type"].value_counts().to_dict())
    print(f"\nKaydedildi -> {a.out}\nSütun listesi -> {a.cols_out}")


if __name__ == "__main__":
    main()
