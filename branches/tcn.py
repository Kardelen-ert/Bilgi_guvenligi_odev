"""
TCN kolu (Kisi B) -> emb/<dataset>/seed{k}/tcn.npy + tcn_row_ids.npy

Kurallar:
- Pencereler alt orneklemden ONCE tam veride kurulur; yalnizca gecmise bakar (causal).
- Olcekleme (z-score) ve TCN egitimi her tohumda YALNIZCA train uzerinde yapilir.
- Kimlik ve etiket sutunlari ozellik olarak asla modele girmez.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.pad] if self.pad > 0 else out


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.downsample(x)


class TCNEncoder(nn.Module):
    def __init__(self, in_features, hidden_ch=64, out_dim=32, kernel_size=3, dropout=0.2):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(in_features, hidden_ch, kernel_size, dilation=1, dropout=dropout),
            TCNBlock(hidden_ch, hidden_ch, kernel_size, dilation=2, dropout=dropout),
            TCNBlock(hidden_ch, out_dim, kernel_size, dilation=4, dropout=dropout),
        )
        self.classifier = nn.Linear(out_dim, 1)

    def encode(self, x):
        # x: (B, T, F) -> Conv1d icin (B, F, T)
        h = self.tcn(x.transpose(1, 2))
        # Nedensel konvolusyon sayesinde son zaman adimi (T-1) tum gecmisi ozetler
        return h[:, :, -1]

    def forward(self, x):
        emb = self.encode(x)
        logits = self.classifier(emb).squeeze(-1)
        return logits, emb


def build_causal_windows(df: pd.DataFrame, group_cols: list, sort_col: str, feature_cols: list, window_size: int):
    """Tam veri uzerinde yalnizca gecmis k mesaji iceren (N_sub, k, F) pencereleri kurar."""
    df_sorted = df.sort_values(by=group_cols + [sort_col], kind="mergesort").reset_index(drop=True)
    feats = df_sorted[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    row_ids = df_sorted["row_id"].to_numpy(dtype=np.int64)

    # Grup sinirlarini tespit et (arac/IP degistiginde gecmis sifirlanir)
    grp_codes = df_sorted.groupby(group_cols, sort=False).ngroup().to_numpy()
    n_total, n_feats = feats.shape
    windows = np.zeros((n_total, window_size, n_feats), dtype=np.float32)

    # Vektorize kaydirma: her lag t=0..window_size-1 icin ayni grupta mi kontrol et
    for lag in range(window_size):
        pos = window_size - 1 - lag
        if lag == 0:
            windows[:, pos, :] = feats
        else:
            same_grp = grp_codes[lag:] == grp_codes[:-lag]
            windows[lag:, pos, :][same_grp] = feats[:-lag][same_grp]

    return windows, row_ids


def train_and_extract(X_all, row_ids_all, split, tcn_cfg, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    pos_map = pd.Series(np.arange(len(row_ids_all)), index=row_ids_all)
    tr_idx = pos_map.loc[split["train"]].to_numpy()

    # Sadece train uzerinde z-score fit
    X_tr_raw = X_all[tr_idx]
    mu = X_tr_raw.mean(axis=(0, 1), keepdims=True)
    sd = X_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-8
    X_norm = ((X_all - mu) / sd).astype(np.float32)

    X_tr = torch.from_numpy(X_norm[tr_idx])
    y_tr = torch.from_numpy(split["train_labels"].astype(np.float32))

    in_features = X_norm.shape[2]
    model = TCNEncoder(
        in_features=in_features,
        hidden_ch=tcn_cfg.get("hidden_channels", 64),
        out_dim=tcn_cfg.get("out_dim", 32),
        kernel_size=tcn_cfg.get("kernel_size", 3),
        dropout=tcn_cfg.get("dropout", 0.2),
    ).to(device)

    # Sinif dengesizligi icin pos_weight
    n_pos = max(float(y_tr.sum()), 1.0)
    n_neg = max(float(len(y_tr) - n_pos), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = torch.optim.Adam(model.parameters(), lr=tcn_cfg.get("lr", 1e-3))

    dl = DataLoader(TensorDataset(X_tr, y_tr), batch_size=tcn_cfg.get("batch_size", 256), shuffle=True)
    epochs = tcn_cfg.get("epochs", 15)

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    embs = []
    with torch.no_grad():
        for s in range(0, len(X_norm), 1024):
            bx = torch.from_numpy(X_norm[s:s + 1024]).to(device)
            embs.append(model.encode(bx).cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veremi", "toniot"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--out", default="emb")
    a = ap.parse_args()

    with open(os.path.join(a.configs, f"columns_{a.dataset}.yaml"), encoding="utf-8") as f:
        col_cfg = yaml.safe_load(f)
    with open(os.path.join(a.configs, "default.yaml"), encoding="utf-8") as f:
        def_cfg = yaml.safe_load(f)
    tcn_cfg = def_cfg.get("tcn", {})

    fields = col_cfg["tcn_fields"]
    forbidden = set(col_cfg.get("id", [])) | {col_cfg["label"]} | set(col_cfg.get("label_like", []) or [])
    assert not (set(fields) & forbidden), f"Yasak sutun TCN'e giriyor: {set(fields) & forbidden}"

    group_cols = col_cfg["group_by"]
    sort_col = col_cfg["time"] if col_cfg.get("time") else col_cfg["row_id"]
    usecols = list(dict.fromkeys([col_cfg["row_id"], col_cfg["label"], sort_col] + group_cols + fields))

    data_path = a.data or os.path.join("data", "processed", f"{a.dataset}.csv")
    print(f"[{a.dataset}] Tam veri okunuyor ve gecmis pencereleri kuruluyor (k={tcn_cfg.get('window_size', 10)})...")
    t0 = time.time()
    df = pd.read_csv(data_path, usecols=usecols, low_memory=False)
    windows_full, row_ids_full = build_causal_windows(
        df, group_cols=group_cols, sort_col=sort_col, feature_cols=fields, window_size=tcn_cfg.get("window_size", 10)
    )

    with open(os.path.join(a.splits, a.dataset, "subsample.json"), encoding="utf-8") as f:
        sub_row_ids = np.asarray(json.load(f)["row_ids"], dtype=np.int64)

    pos_full = pd.Series(np.arange(len(row_ids_full)), index=row_ids_full)
    sub_idx = pos_full.loc[sub_row_ids].to_numpy()
    X_sub = windows_full[sub_idx]
    labels_full = df.set_index(col_cfg["row_id"])[col_cfg["label"]]
    print(f"  Pencereler hazir: {X_sub.shape} ({time.time() - t0:.1f} sn)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Cihaz: {device}")

    for seed in a.seeds:
        with open(os.path.join(a.splits, a.dataset, f"seed{seed}.json"), encoding="utf-8") as f:
            sp = json.load(f)
        split = {k: np.asarray(sp[k], dtype=np.int64) for k in ("train", "val", "test")}
        split["train_labels"] = labels_full.loc[split["train"]].to_numpy()

        t_s = time.time()
        E = train_and_extract(X_sub, sub_row_ids, split, tcn_cfg, seed, device)
        assert E.shape == (len(sub_row_ids), tcn_cfg.get("out_dim", 32))
        assert np.isfinite(E).all(), "TCN embedding'inde NaN/inf var!"

        out_dir = os.path.join(a.out, a.dataset, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "tcn.npy"), E)
        np.save(os.path.join(out_dir, "tcn_row_ids.npy"), sub_row_ids)
        print(f"  seed{seed}: kaydedildi -> {out_dir}\\tcn.npy {E.shape} ({time.time() - t_s:.1f} sn)")


if __name__ == "__main__":
    main()
