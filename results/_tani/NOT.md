# Tanı (diagnostic) sonuçları — BİLDİRİDEKİ M1–M4 TABLOSUNA GİRMEZ

Bu klasördeki sonuçlar yalnızca kontrol amaçlıdır:
- Embedding'ler GERÇEK: roberta-base, gerçek veri, Colab T4 GPU.
- Füzyon ve hat YEDEK: z-score + sklearn IsolationForest (B'nin UMAP → VAE → FEIF hattı ve C'nin fusion.py'ı değil).

Sonuçlar (seed 0, yalnız RoBERTa kolu):
| Veri | Denetimsiz IF AUC | Denetimli lojistik regresyon AUC |
|---|---|---|
| VeReMi | 50.02 | 78.45 |
| ToN-IoT | 55.42 | 98.59 |

Yorum: Saldırı bilgisi embedding'lerde var, ancak denetimsiz yöntem bulmakta zorlanıyor.
Bildiride en fazla Discussion bölümünde "doğrusal probe" tanı analizi olarak, açıkça belirtilerek kullanılabilir.
