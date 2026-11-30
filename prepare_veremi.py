import argparse
import json
import os
import re
import sys

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NAME = re.compile(r"traceJSON-(\d+)-(\d+)-A(\d+)-(\d+)-(\d+)\.json$")
VEC = ["pos", "pos_noise", "spd", "spd_noise", "acl", "acl_noise", "hed", "hed_noise"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=os.path.join("data", "processed", "veremi.csv"))
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.folder) if NAME.match(f))
    if not files:
        sys.exit("traceJSON-*.json bulunamadı. Klasör yolu doğru mu?")

    # 1) Saldırgan araçlar: dosya adındaki A bayrağı
    attackers = set()
    for f in files:
        veh, _, att, _, _ = NAME.match(f).groups()
        if att != "0":
            attackers.add(int(veh))

    # 2) Alınan mesajlar (type 3)
    rows = []
    for i, f in enumerate(files, 1):
        receiver = int(NAME.match(f).group(1))
        with open(os.path.join(a.folder, f), encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                if o.get("type") != 3:
                    continue
                r = {"receiver": receiver, "sender": o["sender"],
                     "senderPseudo": o["senderPseudo"], "messageID": o["messageID"],
                     "rcvTime": o["rcvTime"], "sendTime": o["sendTime"]}
                for k in VEC:            # z bileşeni hep 0 -> sadece x, y
                    r[f"{k}_x"], r[f"{k}_y"] = o[k][0], o[k][1]
                r["label"] = int(o["sender"] in attackers)
                rows.append(r)
        if i % 300 == 0:
            print(f"  {i}/{len(files)} dosya, {len(rows):,} mesaj")

    df = pd.DataFrame(rows)
    # Zaman sırası: alıcı -> gönderen -> alış zamanı (TCN pencereleri bu sırayla kurulur)
    df = df.sort_values(["receiver", "sender", "rcvTime"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "row_id", range(len(df)))

    # Eksik değer kontrolü (makale: <%0,5, forward-fill / ortalama)
    na = df.isna().mean().max()
    if na > 0:
        df = df.groupby(["receiver", "sender"], group_keys=False).apply(lambda g: g.ffill())
        df = df.fillna(df.mean(numeric_only=True))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)

    n, n1 = len(df), int(df["label"].sum())
    print(f"\nAraç dosyası: {len(files)} | saldırgan araç: {len(attackers)}")
    print(f"Mesaj: {n:,} | normal: {n - n1:,} | saldırı: {n1:,} | saldırı oranı: {n1 / n:.3f}")
    print(f"En yüksek eksik oranı: {na:.4%}")
    print("Makale: 3,146,076 mesaj | 2,221,825 normal | 924,251 saldırı | ~70:30")
    print(f"Kaydedildi -> {a.out}  ({df.shape[1]} sütun)")


if __name__ == "__main__":
    main()
