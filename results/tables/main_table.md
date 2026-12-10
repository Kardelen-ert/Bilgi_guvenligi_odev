# Sonuç tablosu (test kümesi, 5 tohum ortalama ± std)

## VeReMi

| Düzey | Deney | Kollar | Eşik | n | P | R | F1 | Macro-F1 | FPR | AUC | Inf. (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Makale | A-CIDS (paper) | Tablo 2, FEIF | – | – | 99.05 | 98.92 | 99.02 | – | 2.00 | 99.11 | – |
| Bizim (yeniden üretim) | M1 | RoBERTa + TCN | makale eşiği (μ+2σ) | 5 | 55.53 ± 3.01 | 8.10 ± 0.38 | 14.13 ± 0.62 | 48.43 ± 0.35 | 2.69 ± 0.30 | 60.01 ± 3.48 | 0.5075 ± 0.0218 |
| Bizim (yeniden üretim) | M1 | RoBERTa + TCN | val eşiği | 5 | 33.35 ± 3.04 | 81.11 ± 7.55 | 47.03 ± 2.08 | 45.84 ± 7.05 | 68.00 ± 13.05 | 60.01 ± 3.48 | 0.5075 ± 0.0218 |
| Bizim (TabLLM) | M2 | RoBERTa + TabLLM | makale eşiği (μ+2σ) | 5 | 34.61 ± 3.38 | 5.05 ± 0.50 | 8.80 ± 0.74 | 45.22 ± 0.34 | 3.99 ± 0.72 | 51.30 ± 0.50 | 0.7955 ± 0.1812 |
| Bizim (TabLLM) | M2 | RoBERTa + TabLLM | val eşiği | 5 | 29.31 ± 0.09 | 98.08 ± 1.90 | 45.13 ± 0.17 | 24.78 ± 1.92 | 97.67 ± 2.17 | 51.30 ± 0.50 | 0.7955 ± 0.1812 |
| Bizim (TabLLM) | M3 | TCN + TabLLM | makale eşiği (μ+2σ) | 5 | 42.71 ± 7.98 | 6.87 ± 1.48 | 11.82 ± 2.49 | 46.91 ± 1.45 | 3.79 ± 0.58 | 55.46 ± 4.81 | 0.7317 ± 0.1023 |
| Bizim (TabLLM) | M3 | TCN + TabLLM | val eşiği | 5 | 31.39 ± 2.34 | 92.80 ± 6.69 | 46.77 ± 1.83 | 35.08 ± 11.33 | 84.74 ± 14.55 | 55.46 ± 4.81 | 0.7317 ± 0.1023 |
| Bizim (TabLLM) | M4 | RoBERTa + TCN + TabLLM | makale eşiği (μ+2σ) | 5 | 44.89 ± 3.84 | 7.41 ± 0.69 | 12.68 ± 0.89 | 47.37 ± 0.34 | 3.83 ± 0.95 | 54.93 ± 0.96 | 1.1769 ± 0.0496 |
| Bizim (TabLLM) | M4 | RoBERTa + TCN + TabLLM | val eşiği | 5 | 29.45 ± 0.48 | 96.90 ± 2.77 | 45.17 ± 0.56 | 26.39 ± 3.62 | 95.85 ± 3.97 | 54.93 ± 0.96 | 1.1769 ± 0.0496 |

## ToN-IoT

| Düzey | Deney | Kollar | Eşik | n | P | R | F1 | Macro-F1 | FPR | AUC | Inf. (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Makale | A-CIDS (paper) | Tablo 2, FEIF | – | – | 99.18 | 99.04 | 99.12 | – | 2.00 | 99.25 | – |
| Bizim (yeniden üretim) | M1 | RoBERTa + TCN | makale eşiği (μ+2σ) | 5 | 36.28 ± 8.00 | 3.59 ± 1.22 | 6.52 ± 2.10 | 46.17 ± 1.10 | 1.97 ± 0.37 | 62.32 ± 3.60 | 0.4145 ± 0.0148 |
| Bizim (yeniden üretim) | M1 | RoBERTa + TCN | val eşiği | 5 | 31.25 ± 3.73 | 89.79 ± 13.25 | 45.96 ± 3.11 | 48.17 ± 7.74 | 63.87 ± 15.34 | 62.32 ± 3.60 | 0.4145 ± 0.0148 |
| Bizim (TabLLM) | M2 | RoBERTa + TabLLM | makale eşiği (μ+2σ) | 5 | 8.66 ± 6.22 | 0.42 ± 0.34 | 0.80 ± 0.63 | 43.24 ± 0.34 | 1.49 ± 0.50 | 42.17 ± 2.66 | 0.4853 ± 0.0201 |
| Bizim (TabLLM) | M2 | RoBERTa + TabLLM | val eşiği | 5 | 26.70 ± 0.55 | 96.64 ± 1.52 | 41.84 ± 0.74 | 34.70 ± 1.95 | 83.81 ± 2.28 | 42.17 ± 2.66 | 0.4853 ± 0.0201 |
| Bizim (TabLLM) | M3 | TCN + TabLLM | makale eşiği (μ+2σ) | 5 | 12.36 ± 5.97 | 2.41 ± 1.26 | 4.03 ± 2.09 | 44.01 ± 1.15 | 5.31 ± 0.61 | 43.81 ± 5.01 | 0.3698 ± 0.0140 |
| Bizim (TabLLM) | M3 | TCN + TabLLM | val eşiği | 5 | 26.09 ± 1.67 | 96.74 ± 2.98 | 41.05 ± 1.84 | 31.33 ± 8.12 | 87.09 ± 9.56 | 43.81 ± 5.01 | 0.3698 ± 0.0140 |
| Bizim (TabLLM) | M4 | RoBERTa + TCN + TabLLM | makale eşiği (μ+2σ) | 5 | 8.69 ± 8.04 | 1.41 ± 1.26 | 2.43 ± 2.18 | 43.26 ± 1.33 | 4.86 ± 0.82 | 47.11 ± 2.60 | 0.4265 ± 0.0381 |
| Bizim (TabLLM) | M4 | RoBERTa + TCN + TabLLM | val eşiği | 5 | 27.64 ± 1.09 | 98.56 ± 0.97 | 43.16 ± 1.27 | 36.92 ± 3.84 | 81.64 ± 4.72 | 47.11 ± 2.60 | 0.4265 ± 0.0381 |

Notlar:
- Makale satırında Macro-F1 ve inference time yok; FPR makalenin Tablo 7'sinden.
- Ana sonuç: makale eşiği. Val eşiği satırı ek sonuçtur (eşik val'de seçildi, test kullanılmadı).
