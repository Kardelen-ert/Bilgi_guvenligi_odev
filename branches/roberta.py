"""
RoBERTa kolu (Kişi A) -> emb/<dataset>/roberta.npy + roberta_row_ids.npy

Ne yapar:
  1. splits/<dataset>/subsample.json'daki satırları alır (alt örneklemin tamamı, bir kez)
  2. Her satırı METNE çevirir (configs/columns_<dataset>.yaml -> roberta_fields)
       - VeReMi : ham log satırı   ->  "pos=[202.1425, 558.4822] spd=[0.0000, 0.0000] ..."
       - ToN-IoT: alan: değer      ->  "proto: tcp | service: dns | conn_state: REJ | ..."
  3. roberta-base -> son katman -> attention mask'li mean pooling -> 768 boyut
  4. float32 olarak kaydeder; satır sırası roberta_row_ids.npy ile birebir aynı

Etiket, saldırı türü ve kimlik sütunları METNE GİRMEZ (yaml'daki roberta_fields'ta yoklar).
Model eğitilmez (dondurulmuş, önceden eğitilmiş). Bu yüzden train/test ayrımı burada
sızıntı yaratmaz; normalizasyon füzyon adımında yalnızca train'de fit edilir.

Kullanım (proje ana klasöründen):
    python -m branches.roberta --dataset veremi
    python -m branches.roberta --dataset toniot
    python -m branches.roberta --dataset veremi --limit 200     # hızlı deneme
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# VeReMi'de x/y çiftleri tek alan gibi yazılır: pos_x, pos_y -> pos=[x, y]
VEC_PREFIXES = ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"          # Mac (Apple Silicon)
    return "cpu"


def to_text_veremi(df, fields):
    parts = []
    for p in VEC_PREFIXES:
        if f"{p}_x" in fields and f"{p}_y" in fields:
            parts.append((p, df[f"{p}_x"].to_numpy(), df[f"{p}_y"].to_numpy()))
    out = []
    for i in range(len(df)):
        out.append(" ".join(f"{p}=[{x[i]:.4f}, {y[i]:.4f}]" for p, x, y in parts))
    return out


def to_text_fields(df, fields):
    cols = [df[c].astype(str).to_numpy() for c in fields]
    return [" | ".join(f"{f}: {v[i]}" for f, v in zip(fields, cols)) for i in range(len(df))]


@torch.no_grad()
def embed(texts, tok, model, device, batch_size, max_len):
    out = []
    t0 = time.time()
    for s in range(0, len(texts), batch_size):
        b = tok(texts[s:s + batch_size], padding=True, truncation=True,
                max_length=max_len, return_tensors="pt").to(device)
        h = model(**b).last_hidden_state                      # (B, T, 768)
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)     # (B, T, 1)
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy())
        done = min(s + batch_size, len(texts))
        if (s // batch_size) % 50 == 0 or done == len(texts):
            rate = done / max(time.time() - t0, 1e-9)
            eta = (len(texts) - done) / max(rate, 1e-9)
            print(f"  {done:,}/{len(texts):,}  ({rate:.0f} satır/sn, kalan ~{eta / 60:.1f} dk)")
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veremi", "toniot"])
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=None,
                    help="Varsayılan: VeReMi 128, ToN-IoT 256 (ToN-IoT metni daha uzun)")
    ap.add_argument("--limit", type=int, default=None, help="Hızlı deneme için ilk N satır")
    ap.add_argument("--data", default=None, help="Varsayılan: data/processed/<dataset>.csv")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--out", default="emb")
    a = ap.parse_args()
    if a.max_len is None:
        a.max_len = 128 if a.dataset == "veremi" else 256

    cfg_path = os.path.join(a.configs, f"columns_{a.dataset}.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fields = cfg["roberta_fields"]
    forbidden = set(cfg.get("id", [])) | {cfg["label"]} | set(cfg.get("label_like", []) or [])
    assert not (set(fields) & forbidden), f"Yasak sütun RoBERTa'ya giriyor: {set(fields) & forbidden}"

    with open(os.path.join(a.splits, a.dataset, "subsample.json"), encoding="utf-8") as f:
        row_ids = np.array(json.load(f)["row_ids"], dtype=np.int64)
    if a.limit:
        row_ids = row_ids[:a.limit]

    data_path = a.data or os.path.join("data", "processed", f"{a.dataset}.csv")
    df = pd.read_csv(data_path, usecols=[cfg["row_id"]] + fields, low_memory=False)
    df = df.set_index(cfg["row_id"]).loc[row_ids]
    assert (df.index.to_numpy() == row_ids).all()

    texts = to_text_veremi(df, fields) if a.dataset == "veremi" else to_text_fields(df, fields)
    print(f"[{a.dataset}] {len(texts):,} satır | örnek metin:\n  {texts[0][:200]}")

    device = pick_device()
    print(f"Model: {a.model} | cihaz: {device}")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(device).eval()

    E = embed(texts, tok, model, device, a.batch_size, a.max_len)
    assert E.shape == (len(row_ids), model.config.hidden_size)
    assert np.isfinite(E).all(), "Embedding'te NaN/inf var"

    out_dir = os.path.join(a.out, a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_limit{a.limit}" if a.limit else ""
    np.save(os.path.join(out_dir, f"roberta{suffix}.npy"), E)
    np.save(os.path.join(out_dir, f"roberta{suffix}_row_ids.npy"), row_ids)
    with open(os.path.join(out_dir, f"roberta{suffix}_examples.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texts[:5]) + "\n")
    print(f"Kaydedildi -> {out_dir}/roberta{suffix}.npy  {E.shape}")


if __name__ == "__main__":
    main()
