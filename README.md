# A-CIDS + TabLLM: Araç Ağlarında Anomali Tespiti

Bilgi Güvenliği dönem ödevi. Frimpong ve ark. (2025) makalesindeki **A-CIDS** sistemini yeniden üretiyoruz (M1). Sonra sisteme **TabLLM** tabanlı üçüncü bir özellik kolu ekleyip katkısını ölçüyoruz (M2–M4).

> Referans: S. A. Frimpong, M. Han, W. Zheng, I. J. Chowdhury, "An adaptive collaborative intrusion detection system for vehicular fog computing networks," *Engineering Applications of Artificial Intelligence*, vol. 158, 111563, 2025. DOI: 10.1016/j.engappai.2025.111563
> Yazarların kodu (eksik, sadece demo): https://github.com/hellosam23/Project-A-CIDS

**Teslim:** 1 hafta (G1–G7). 4 sayfalık İngilizce IEEE bildirisi + bu repo.

---

## 1. Sistem tek bakışta

```
                 ┌─ RoBERTa ──┐   (makalede var)  metin/kategorik alanlar → 768-d
mesaj (satır) ──►├─ TCN ──────┤   (makalede var)  aracın geçmiş mesajları  → 32-d
                 └─ TabLLM ───┘   (BİZİM EKLEDİĞİMİZ) satır → cümle → FLAN-T5 encoder → 768-d
                        │
                 kol başına z-score (train'de fit) → birleştir (concat)
                        │
                 UMAP → VAE (latent 32, top-k seçim) → FEIF → normal / saldırı
```

| Deney | Kollar | Amaç |
|---|---|---|
| **M1** | RoBERTa + TCN | Makaleyi yeniden üretmek |
| **M2** | RoBERTa + TabLLM | TCN olmadan TabLLM'in katkısı |
| **M3** | TCN + TabLLM | RoBERTa olmadan TabLLM'in katkısı |
| **M4** | RoBERTa + TCN + TabLLM | Önerilen yöntem |

**UMAP, VAE ve FEIF ayarları dört deneyde de AYNI.** Değişen tek şey kol listesi.

---

## 2. ⚠️ Altın kurallar (herkes okusun)

Bu kurallardan biri çiğnenirse sonuçlar geçersiz olur ve hoca bunu kontrol edecek.

1. **Herkes aynı bölmeyi kullanır.** Train/val/test ayrımı yalnızca `splits/<dataset>/seed{0..4}.json` dosyalarından okunur. Kimse kendi `train_test_split`'ini yazmaz.
2. **Her şey yalnızca train'de `fit` edilir.** Scaler, z-score, UMAP, VAE, FEIF ve TCN eğitimi buna dahil. Val ve test'e yalnızca `transform` / `predict` uygulanır.
3. **Test kümesine dokunulmaz.** Hiperparametre, epoch ya da eşik seçimi **val** üzerinde yapılır. Test yalnızca en sonda, bir kez kullanılır.
4. **Etiket ve kimlik sütunları hiçbir kola girmez.** `label` ve `type` (saldırı türü) dışında **kimlik sütunları** da özellik değildir: VeReMi'de `sender`, `senderPseudo`, `messageID`, `receiver`; ToN-IoT'ta `src_ip`, `dst_ip`. Saldırgan araçlar ve IP'ler sabit olduğu için model bunları ezberler (sızıntı). Bu sütunlar yalnızca gruplama ve sıralama (TCN penceresi) için kullanılır.
   Ayrıca: `label` ve saldırı türü sütunları RoBERTa metnine, TabLLM cümlesine ya da TCN girdisine **asla** konmaz.
5. **TCN penceresi yalnızca geçmişe bakar.** Pencere aracın kendi *önceki* mesajlarından kurulur, gelecekteki mesajları görmez. Pencereler alt örneklemden **önce** tam veride kurulur, sonra `row_id` ile seçilir.
6. **Satır hizası `row_id` ile sağlanır.** Her `.npy` dosyasının yanında aynı sırada bir `*_row_ids.npy` dosyası bulunur. Füzyondan önce `assert` ile kontrol edilir.
7. **Her sayının bir config'i olur.** Tüm hiperparametreler ve tohumlar `configs/default.yaml` dosyasında tutulur, kodun içine sabit sayı gömülmez.
8. **Makaleden sapmalar not edilir.** Makaleden farklı yaptığımız her şey aşağıdaki "Sapmalar" tablosuna yazılır. Bu tablo bildiriye aynen geçecek.

---

## 3. Kurulum

Python **3.10 veya üstü** gerekli. Kontrol: Mac'te `python3 --version`, Windows'ta `py --version`.

### 🍎 Mac / Linux (Terminal)

```bash
git clone <repo-url>
cd <repo>
python3 -m venv .venv
source .venv/bin/activate          # her yeni terminalde tekrar
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m eval.metrics             # test: metrikler ekrana basılmalı
```

### 🪟 Windows (PowerShell)

1. Python yoksa https://www.python.org/downloads/ adresinden kur. Kurulumun ilk ekranında **"Add python.exe to PATH" kutusunu işaretle.**
2. Git yoksa https://git-scm.com/download/win adresinden kur.
3. PowerShell'i aç:

```powershell
git clone <repo-url>
cd <repo>
py -m venv .venv
.venv\Scripts\Activate.ps1           # her yeni terminalde tekrar
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m eval.metrics              # test: metrikler ekrana basılmalı
```

Windows'ta sık çıkan sorunlar:

| Hata | Çözüm |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Bir kere çalıştır: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, sonra tekrar aktive et |
| `py` veya `python` bulunamadı | Python'u kurarken "Add to PATH" işaretlenmemiş. Python'u yeniden kurup kutuyu işaretle |
| PowerShell yerine CMD kullanıyorsan | Aktivasyon komutu: `.venv\Scripts\activate.bat` |
| Türkçe karakterler bozuk görünüyor | Önce `$env:PYTHONUTF8=1` çalıştır (scriptler UTF-8 yazıyor) |
| NVIDIA ekran kartın var ve GPU kullanmak istiyorsun | `requirements.txt`'ten önce torch'u https://pytorch.org/get-started/locally/ sayfasındaki seçiciden (Windows, Pip, CUDA) verilen komutla kur |

### Herkes için

- `.venv/`, `data/` ve `emb/` klasörleri **git'e gönderilmez** (`.gitignore` içinde).
- Komutlar README'de Mac yazımıyla verilmiş (`/`). Windows'ta da Python komutları aynen çalışır; yalnızca klasör yolu yazarken `\` de kullanabilirsin.
- Ağır işler (embedding çıkarma, TCN eğitimi) için **Google Colab** veya **Kaggle** GPU kullanılabilir. İşletim sistemi farkı orada sorun olmaz.
- Kodda dosya yolları her zaman `os.path.join(...)` ile kurulur, `"data/raw/x.csv"` gibi elle yazılmaz. Böylece kod hem Mac'te hem Windows'ta çalışır.

## 4. Klasör yapısı

```
data/raw/                 # indirilen ham veri (git'e GİTMEZ)
data/processed/           # temiz tablo: veremi.csv, toniot.csv (git'e GİTMEZ)
splits/<dataset>/         # subsample.json, seed0..4.json, summary.txt   (git'e GİDER)
emb/<dataset>/            # embedding'ler (git'e GİTMEZ, Drive'da paylaşılır)
    roberta.npy, roberta_row_ids.npy
    tabllm.npy,  tabllm_row_ids.npy
    seed{k}/tcn.npy, seed{k}/tcn_row_ids.npy
branches/                 # roberta.py, tcn.py, tabllm.py
pipeline/                 # umap_step.py, vae.py, feif.py
fusion.py                 # kol normalizasyonu + birleştirme
run_experiments.py        # --dataset --seed --branches roberta,tcn,tabllm
eval/metrics.py           # ortak metrikler (herkes bunu kullanır)
results/<dataset>/<M1..M4>/seed{k}.json
configs/default.yaml
inspect_data.py, make_splits.py
```

**Embedding arayüzü (sözleşme):** Her kol `(N, d)` boyutlu, `float32` bir matris üretir. Yanında aynı sırada `row_ids` bulunur. RoBERTa ve TabLLM embedding'leri alt örneklemdeki her satır için **bir kez** çıkarılır. TCN ise train'de eğitildiği için **her tohumda ayrı** üretilir.

---

### Kod arayüzü (run_experiments.py bunları çağırır)

**C — `fusion.py`** (proje ana klasöründe):
```python
def fuse(blocks, split):
    """
    blocks: {"roberta": (E, row_ids), "tcn": (E, row_ids), ...}   E: (N, d) float32
    split : {"train": row_ids, "val": row_ids, "test": row_ids}
    return: {"train": X_tr, "val": X_va, "test": X_te}            # her kol z-score (train'de fit) + concat
    """
```

**B — `pipeline/__init__.py`**:
```python
class ACIDSPipeline:
    def __init__(self, seed): ...
    def fit(self, X_train): ...        # UMAP -> VAE -> FEIF, hepsi yalnızca train'de; self.threshold = mu + 2*sigma
    def score(self, X): ...            # anomali skoru, YÜKSEK = daha anormal
    def predict(self, X): ...          # (score > self.threshold) -> 0/1
```

Bu ikisi yokken `run_experiments.py` yedek kullanır (z-score + sklearn IsolationForest) ve sonuca **PLACEHOLDER** yazar. PLACEHOLDER sonuçları bildiriye girmez.

**Çalıştırma:**
```bash
python run_experiments.py --dataset veremi --exp M1 M2 M3 M4     # 5 tohum
python run_experiments.py --dataset toniot --branches roberta     # tek kol, hızlı kontrol
```
Sonuçlar: `results/<veri>/<deney>/seed{k}.json` → `test_paper_threshold` (ana sonuç, makale eşiği) ve `test_val_threshold` (ek satır, val'de seçilen eşik).

## 5. Veri ve protokol (makaleden)

| | VeReMi Extension | ToN-IoT |
|---|---|---|
| Kaynak | https://github.com/josephkamel/VeReMi-Dataset (MEGA linki) | https://research.unsw.edu.au/projects/toniot-datasets |
| Makalenin kullandığı | `0709` dosyası (07–09 saat aralığı) | Alt küme belirtilmemiş: 44 özellik, 2.690.120 satır |
| Satır | 3.146.076 (2.221.825 normal / 924.251 saldırı) | 2.690.120 (2.045.640 normal / 644.480 saldırı) |
| Dengesizlik | ~70:30 | ~76:24 |

- **Bölme:** 80/20 **stratified** hold-out, **5 tohum** (0–4), sonuçların ortalaması (makale Bölüm 4.2–4.3)
- **İki veri kümesi ayrı ayrı işlenir.** Makalenin Denklem 7'si iki kümeyi satır bazında birleştiriyor, bu mümkün değil. Bölüm 9'daki kararlar tablosuna bakın.
- **Makalenin hedef rakamları (Tablo 2, FEIF):**
  - VeReMi: Acc 99,12 · P 99,05 · R 98,92 · F1 99,02 · AUC 99,11
  - ToN-IoT: Acc 99,27 · P 99,18 · R 99,04 · F1 99,12 · AUC 99,25
  - FPR %2 (Tablo 7)
- **Makaledeki hiperparametreler:** VAE latent 32, 50 epoch, batch 128, Adam, lr 0,001 · FEIF 100 ağaç, derinlik 10, ε = 0,05, eşik θ = μ + 2σ

---

## 6. Görev dağılımı

### 👤 Kişi A: Veri ve değerlendirme (Kardelen)

**Sorumlu olduğu yerler:** `data/`, `splits/`, `eval/`, `results/` tabloları, bildirinin *Experimental Setup* bölümü

| Gün | Görev | Bitti sayılması için |
|---|---|---|
| G1 | Repo, `.gitignore`, `requirements.txt`, klasör yapısı; B ve C'yi ekle | Herkes clone edip `python -m eval.metrics` çalıştırabiliyor |
| G1 | VeReMi `0709` ve ToN-IoT'u indir, `inspect_data.py` çalıştır | Satır sayıları makaleyle eşleşti (ya da fark not edildi) |
| G1 | Temizleme: etiketi 0/1 yap, eksik değerleri doldur (forward-fill / ortalama), saldırı türü sütununu girdiden çıkar, `row_id` ekle | `data/processed/{veremi,toniot}.csv` |
| G1 | **Alan listesi:** her sütunu *sayısal / kategorik / metinsel / zamansal / kimlik / etiket* olarak etiketle | `configs/columns.yaml`, B ve C ile paylaşıldı |
| G1 | `make_splits.py` → **pushla ve gruba haber ver** | `splits/*/summary.txt` sınıf oranları tutarlı |
| G2 | `eval/metrics.py` son hali: P, R, F1, Macro-F1, FPR, AUC, inference time, karışıklık matrisi | B ve C import edip kullanabiliyor |
| G2 | `results/` → tablo üreten script (`make_tables.py`): M1–M4 × 2 veri kümesi, ort ± std | Örnek tabloyu sahte sonuçla üretiyor |
| G3–G5 | *Experimental Setup* yazımı: veri, makalenin protokolü, bizim uyguladığımız, sapmalar, donanım ve yazılım sürümleri | Overleaf'te taslak |
| G4 | B ile birlikte M1 sonuçlarını makaleyle karşılaştır, fark analizi | M1 tablosu + 3–4 madde neden |
| G5–G6 | Son tablolar, karışıklık matrisleri, inference time | Bildiriye girecek tablo ve şekiller |

### 👤 Kişi B: Temel yöntem / M1

**Sorumlu olduğu yerler:** `branches/roberta.py`, `branches/tcn.py`, `pipeline/`, bildirinin *Proposed Method* ve *Conclusion* bölümleri, mimari şema

| Gün | Görev | Bitti sayılması için |
|---|---|---|
| G1 | Bölüm 9'daki "Makaleden yorumlarımız" kararlarını oku, gerekirse netleştir; makalede yazmayan her seçimi oraya ekle | Kararlar README'de |
| G1 | Ortam, `roberta-base` indir, kol iskeletleri (boş fonksiyonlar, doğru imzalar) | `branches/*.py` import ediliyor |
| G2 | **RoBERTa kolu:** A'nın metinsel/kategorik alanlarından metin → `roberta-base` → son katman **mean pooling** → 768-d | `emb/<ds>/roberta.npy` + `row_ids` |
| G2 | **TCN kolu:** araç (`sender`) bazında zamana göre sırala → son *k* mesajlık pencere (yalnızca geçmiş) → TCN → 32-d. **Her tohumda yalnızca train'de** eğit | `emb/<ds>/seed{k}/tcn.npy` |
| G3 | **Ortak hat:** UMAP (boyut config'te, ör. 64) → VAE (latent 32, Var(μ)+ort σ ile top-k) → FEIF. Hepsi yalnızca train'de fit | `pipeline/` tek fonksiyon: `fit(X_train)`, `predict(X)` |
| G3 | **FEIF:** `isotree` extended isolation forest (100 ağaç, derinlik 10) + ε kuralı; eşik θ = μ + 2σ (train skorlarından) | Skor ve etiket döndürüyor |
| G4 | **M1 koşusu:** 2 veri kümesi × 5 tohum | `results/<ds>/M1/seed{k}.json` |
| G5–G6 | *Proposed Method* yazımı + mimari şema (M4) | Overleaf'te taslak |

> Dikkat: Makaledeki eşik (μ + 2σ) verinin yalnızca ~%2–5'ini anomali olarak işaretler, ama veride saldırı oranı %24–30. Recall düşük çıkarsa bu beklenen bir durum. Makaledeki eşiği **aynen uygula**, val üzerinde seçilmiş bir eşikle sonucu **ek satır** olarak raporla.

### 👤 Kişi C: TabLLM ve füzyon / M2–M4

**Sorumlu olduğu yerler:** `branches/tabllm.py`, `fusion.py`, `run_experiments.py`, bildirinin *Introduction* ve *Related Work* bölümleri

| Gün | Görev | Bitti sayılması için |
|---|---|---|
| G1 | Ortam, `google/flan-t5-base` indir, `tabllm.py` iskeleti | Import ediliyor |
| G2 | **Serialization:** her satır → `"The <sütun> is <değer>."` cümleleri. **Etiket ve saldırı türü sütunları YOK.** Sütun adlarını okunur hale getir (`spd` → `speed`) | 5 örnek cümle gruba gösterildi |
| G2 | **TabLLM embedding:** FLAN-T5-base **encoder**'ı, son katman, attention mask'li **mean pooling** → 768-d. Karar/üretim (decode) YOK | `emb/<ds>/tabllm.npy` + `row_ids` |
| G3 | **`fusion.py`:** split'teki row_id'lerle satırları seç → kol başına z-score (**train'de fit**) → concat | `assert` ile hiza kontrolü |
| G3 | **`run_experiments.py`:** `--dataset --seed --branches` → fusion → B'nin pipeline'ı → A'nın metrikleri → `results/` | M1'i de bu script çalıştırabiliyor |
| G4–G5 | **M2, M3, M4:** 2 veri kümesi × 5 tohum | `results/<ds>/M{2,3,4}/seed{k}.json` |
| G1–G3 | *Related Work*: A-CIDS, RoBERTa, TCN, TabLLM (girdi, çıktı, görev) | Overleaf'te taslak |
| G6 | *Introduction* + *Abstract* (sonuçlar belli olunca) | Overleaf'te taslak |

Bildiriye girecek TabLLM cümlesi: *"Each row is serialized as 'The ⟨column⟩ is ⟨value⟩.' and encoded with the FLAN-T5-base encoder; we use the attention-masked mean of the last-layer hidden states (768-d) as the TabLLM embedding."*

### 👥 Ortak

| Gün | Görev |
|---|---|
| G1 | Bu README'deki kuralları ve `configs/columns.yaml`'ı onayla, **dondur** |
| Her gün | 15 dakikalık toplantı: ne bitti, ne takıldı, yarın ne var |
| G6 | Bildiriyi birleştir, 4 sayfaya sığdır, her bölümü yazarı dışındaki iki kişi okusun |
| G7 | Son kontrol listesi (aşağıda), README ve kodu temiz ortamda baştan çalıştır, teslim |

---

## 7. Takvim ve kontrol noktaları

| Kontrol noktası | Ne zaman | Ne hazır olmalı |
|---|---|---|
| 🔷 Bölmeler hazır | G1 sonu | `splits/` pushlandı |
| 🔷 Kollar hazır | G2 sonu | 3 kolun embedding'leri en az bir veri kümesinde |
| 🔷 **M1 hazır** | **G4 sonu** | M1, 5 tohum, 2 veri kümesi. **En kritik nokta bu.** |
| 🔷 Tüm sonuçlar | G5 sonu | M1–M4 sonuçları `results/` içinde |
| 🔷 Teslim | G7 | PDF + repo |

---

## 8. Bildiri (IEEE, 4 sayfa, kaynakça dahil)

| Bölüm | Yazar | Sayfa |
|---|---|---|
| Title, Abstract, Keywords | C | 0,25 |
| Introduction | C | 0,4 |
| Related Work | C | 0,35 |
| Proposed Method (+ mimari şema) | B | 0,8 |
| Experimental Setup | A | 0,6 |
| Results and Discussion | A + B | 1,0 |
| Conclusion | B | 0,15 |
| References | Hepsi | 0,45 |

**Results tablosu üç düzeyli olmalı:** (i) makalenin raporladığı, (ii) bizim M1, (iii) bizim M2–M4.

---

## 9. Makaleden yorumlarımız (kararlar)

Makalenin açık bıraktığı noktalarda aşağıdaki şekilde ilerliyoruz. Ödev metni de bunu istiyor: makalede yeterince açık olmayan ayrıntılarda varsayımlarımızı ve yeniden üretim sınırlılıklarımızı raporluyoruz. Bu tablo bildiriye varsayım olarak girer.

| Konu | Makalede durum | Kararımız | Gerekçe |
|---|---|---|---|
| İki veri kümesinin birleştirilmesi (Denk. 7) | Z_VeReMi ve Z_ToN birleştiriliyor | Her veri kümesi **ayrı** işlenir ve ayrı raporlanır | Farklı örnekler satır bazında birleştirilemez; makalenin sonuçları da (Tablo 2) küme başına ayrı |
| RoBERTa'nın girdisi | "Metinsel loglar" deniyor ama hangi alanlar olduğu yazmıyor | Metinsel ve kategorik alanlar (ör. mesaj türü, protokol, servis) `"<sütun>: <değer>"` metni olarak | Veri kümelerinde gerçek serbest metin alanı yok |
| TabLLM'in girdisi | (Makalede yok, bizim eklememiz) | Satırın **tüm** özellik sütunları | RoBERTa'dan farkı net olsun: RoBERTa metinsel alanlara, TabLLM satırın tamamına bakar |
| TCN penceresi | Araç ve zaman bazlı dizi; uzunluk yazmıyor | Aracın son *k* = 10 mesajı (yalnızca geçmiş), sayısal alanlar | Makaledeki tanım (Denk. 3–4); *k* config'te |
| UMAP boyutu | Yazmıyor (yazarların kodunda 2) | 64 | 2 boyut, latent'i 32 olan VAE'den küçük; çelişkili |
| VAE top-k | *k* yazmıyor | k = 16 (32 latent boyuttan) | Config'te; val üzerinde kontrol edilir |
| FEIF'in eğitim verisi | Yazmıyor | Train kümesinin tamamı (etiketsiz, denetimsiz) | Algoritma 3: "Training dataset D" |
| FEIF eşiği | θ = μ_C + 2σ_C | Makaledeki eşik aynen; val'de seçilen eşik **ek satır** | Protokolü bozmadan farkı göstermek |
| MPSP / 50 fog düğümü / gecikme | Var | Kapsam dışı; inference time ölçülür | Ödev özellik çıkarımı genişletmesini ve inference time'ı istiyor |
| RoBERTa girdisi (VeReMi) | "Metinsel loglar" | Mesajın ham log satırı (`pos=[x, y] spd=[...] ...`) | VeReMi'de metin/kategorik alan yok; TabLLM aynı sayıları doğal dil cümlesiyle okur |
| TCN zaman sırası (ToN-IoT) | Belirtilmemiş | `src_ip` bazında, dosyadaki satır sırası (`row_id`) | `train_test_network.csv`'de zaman damgası yok |
| Sütun türleri | Belirtilmemiş | `configs/columns_veremi.yaml`, `configs/columns_toniot.yaml` | Her kolun hangi sütunu okuduğu buradan gelir |
| Tohum değerleri | "5 farklı tohum", değerler yok | 0, 1, 2, 3, 4 | Config'te |

## 10. Sapmalar (makaleden farklı yaptıklarımız; bildiriye aynen girer)

| Konu | Makale | Biz | Neden |
|---|---|---|---|
| Veri boyutu | Tam veri | Stratified 100.000 satır / veri kümesi | 1 haftalık süre; makalenin Tablo 3'ü de 10k–100k ile çalışıyor |
| Doğrulama kümesi | Yok | Train'in %10'u | Ödev gereği; test'e dokunmamak için |
| Veri birleştirme (Denk. 7) | İki küme concat | Her küme ayrı | Farklı örnekler satır bazında birleştirilemez |
| FEIF uygulaması | Kendi kodu (depoda eksik) | `isotree` + ε kuralı | Yazarların kodu makaledeki algoritmayla uyuşmuyor |
| Çerçeve | TensorFlow 2.11 | PyTorch | Yazarların deposu da PyTorch |
| MPSP / 50 fog düğümü | Var | Yok | Ödev kapsamı özellik çıkarımı; gecikme yerine inference time |
| VeReMi alt kümesi | `0709`, 3.146.076 mesaj, birden çok saldırı türü | `ConstPos_0709` (sabit konum saldırısı), 1.169.673 alınan mesaj, saldırı oranı 0,292 | İndirilen VeReMi paketinde 0709 için yalnızca bu dosya var; ~70:30 oranı makaleyle uyumlu |
| VeReMi etiketi | Belirtilmemiş | Gönderen araç saldırgansa (dosya adında `A≠0`) 1 | VeReMi Extension'ın standart etiketleme yöntemi |
| ToN-IoT alt kümesi | Belirtilmemiş (2,69M satır, 44 özellik) | `Train_Test_Network`: 211.043 satır, 39 özellik (kimlik ve etiket hariç) | Makale alt kümeyi yazmıyor |
| ToN-IoT sınıf oranı | %76 normal / %24 saldırı | Dosyada tersi (%24 normal / %76 saldırı). Alt örneklem makaledeki orana göre kuruldu: 50.000 normalin tamamı + saldırı türlerinden orantılı 15.790 saldırı = 65.790 satır, %24 saldırı | Isolation forest anomalilerin azınlık olduğunu varsayar; makalenin oranına sadık kalmak için |
| *(eklenecek)* | | | |

---

## 11. Git düzeni

- Herkes kendi branch'inde çalışır: `a-data`, `b-m1`, `c-tabllm`
- `main`'e **Pull Request** ile birleştirilir, PR'ı bir başkası onaylar
- Büyük dosyalar (`data/`, `emb/`) git'e **girmez**, Google Drive'da paylaşılır
- Commit mesajı kısa ve anlaşılır olsun: `TCN: train-only fit eklendi`

---

## 12. Teslim öncesi kontrol listesi

- [ ] M1–M4'ün hepsi aynı `splits/*/seed{0..4}.json` dosyalarıyla çalıştı
- [ ] UMAP, VAE ve FEIF ayarları dört deneyde aynı
- [ ] Bütün öğrenilebilir adımlar yalnızca train'de fit edildi; test hiçbir seçimde kullanılmadı
- [ ] Etiket hiçbir kolun girdisinde yok (TabLLM cümlesi dahil)
- [ ] Raporlananlar: Precision, Recall, F1, Macro-F1, FPR, inference time (ort ± std, 5 tohum)
- [ ] Üç düzeyli karşılaştırma tablosu var (makale / bizim M1 / M2–M4)
- [ ] Karışıklık matrisi; sınıf dengesizliği, hata türleri ve hesaplama maliyeti tartışıldı
- [ ] Experimental Setup'ta makalenin özgün protokolü ve sapmalar yazılı
- [ ] TabLLM embedding'inin hangi katmandan, hangi pooling ile alındığı yazılı
- [ ] Mimari şema bildiride
- [ ] Bildiri 4 sayfa, IEEE şablonunda
- [ ] Bu README'deki kurulum adımları temiz bir ortamda baştan denendi
