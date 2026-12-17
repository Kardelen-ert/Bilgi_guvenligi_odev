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

---

## M1 (RoBERTa + TCN, Gerçek UMAP -> VAE -> FEIF Hattı) Sonuçları ve Makale Fark Analizi (Kişi B)

- **Kullanılan bileşenler:** Gerçek RoBERTa (768-d) + gerçek nedensel TCN (`k=10`, 32-d) + gerçek ortak hat (`UMAP(64) -> VAE(32, top_k=16) -> FEIF(100 ağaç, derinlik 10, eps=0.05)`). *(Not: `fusion.py` henüz C kişisi tarafından eklenmediği için 800-d birleştirme + train-only z-score yedeği kullanıldı.)*
- **5 Tohum Ortalaması (`seed0..4`):**
  - **ToN-IoT M1:** Makale eşiği ($\mu+2\sigma$) `F1 = 6.52`, `Recall = 3.59`, `FPR = 1.97` | Val eşiği `F1 = 45.96` | `AUC = 62.32` (Makale Tablo 2: `F1 = 99.12`, `AUC = 99.25`)
  - **VeReMi M1:** Makale eşiği ($\mu+2\sigma$) `F1 = 14.13`, `Recall = 8.10`, `FPR = 2.69` | Val eşiği `F1 = 47.03` | `AUC = 60.01` (Makale Tablo 2: `F1 = 99.02`, `AUC = 99.11`)

### Makaleyle Farkın 4 Teknik Nedeni (Bildiri Bulgular / Tartışma Bölümü İçin)
1. **Eşik Seçimi ve Sınıf Oranı Uyumsuzluğu ($\theta = \mu + 2\sigma$):** Normal dağılımda $\mu + 2\sigma$ yalnızca üst ~%2.3 kuyruğu anomali işaretler. Bizim FPR değerlerimiz (%1.97 ve %2.69) makalenin Tablo 7'deki %2 FPR hedefine yakındır; ancak alt örneklemlerde saldırı oranı %24–%29 olduğu için katı eşik Recall'u %4–%8'de tutmakta, `val` kümesinde F1-optimum eşiğe geçildiğinde F1 skoru ~%46–%47 bandına yükselmektedir (resmî M1: VeReMi 47,03, ToN-IoT 45,96).
2. **Boyut Dengesizliği (768-d RoBERTa vs. 32-d TCN):** UMAP öncesi dondurulmuş 768 boyutlu `roberta-base` vektörü, 32 boyutlu TCN vektörüne göre 24 kat daha fazla sütun kapladığından Öklid komşuluk grafiğinde (`n_neighbors=15`) dondurulmuş metin temsilleri baskın kalmaktadır.
3. **Denetimsiz İzolasyon Sınırı:** Kişi A'nın doğrusal probe bulgusuyla tutarlı olarak (lojistik regresyon AUC: VeReMi 78.45, ToN-IoT 98.59), saldırı sinyali temsillerde mevcuttur; ancak yüksek oranlı (%24–%29) saldırı kümeleri FEIF ağaçlarında "nadir aykırı değer" yerine yoğun alt kümeler oluşturduğu için denetimsiz izolasyon skoru ayrışması sınırlı kalmaktadır.
4. **Veri Kapsamı Farkı:** Makaledeki 3.14M (VeReMi) ve 2.69M (ToN-IoT) tam sürümler yerine tek saldırı tipi (`ConstPos_0709`, 100k alt örneklem) ve zaman damgasız `Train_Test_Network` alt kümesinin kullanılması zamansal ayrışmayı kısıtlamaktadır.
