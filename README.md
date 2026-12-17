# A-CIDS + TabLLM: Araç Ağlarında Anomali Tespiti

Bilgi Güvenliği dönem ödevi. Frimpong ve ark. (2025) makalesindeki **A-CIDS** sistemini yeniden üretiyoruz (M1). Sonra sisteme **TabLLM** tabanlı üçüncü bir özellik kolu ekleyip katkısını ölçüyoruz (M2–M4).

> Referans: S. A. Frimpong, M. Han, W. Zheng, I. J. Chowdhury, "An adaptive collaborative intrusion detection system for vehicular fog computing networks," *Engineering Applications of Artificial Intelligence*, vol. 158, 111563, 2025. DOI: 10.1016/j.engappai.2025.111563
> Yazarların kodu (eksik, sadece demo): https://github.com/hellosam23/Project-A-CIDS

**Teslim:** 4 sayfalık İngilizce IEEE bildirisi (Word, OneDrive'daki ortak dosya) + bu repo.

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
configs/columns_veremi.yaml, columns_toniot.yaml   # sütun türleri ve kolların okuduğu alanlar
configs/default.yaml      # hiperparametreler ve tohumlar (B ve C ekler)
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

**Öncelik:** 🔴 KRİTİK = gecikirse herkes bekler / sonuçlar geçersiz olur · 🟠 ÖNEMLİ = zamanında bitmeli · 🟢 NORMAL = esnek

### ⚖️ Dağılım özeti (herkese eşit yük)

| | Kol (embedding) | Altyapı | Deney | Bildiri |
|---|---|---|---|---|
| **A** | RoBERTa | Veri, bölme, metrik, deney scripti | Tablolar + M1 karşılaştırması | Experimental Setup + Results (tablolar) |
| **B** | TCN | UMAP → VAE → FEIF hattı | M1 koşusu | Proposed Method + Conclusion + mimari şema |
| **C** | TabLLM | Füzyon (kolları birleştirme) | M2, M3, M4 koşuları | Introduction + Related Work + Abstract |

### 🔗 İş sırası (kim kimi bekliyor?)

1. A bölmeleri oluşturup GitHub'a pushlar ve gruba haber verir. Herkes kendi embedding koluna başlar.
2. Kollar tamamlanınca: C birleştirmeyi (`fusion.py`), B ortak hattı (`pipeline/`), A deney scriptini (`run_experiments.py`) hazırlar.
3. 🔴 B, M1 deneyini; 🔴 C, M2–M4 deneylerini çalıştırır. **En kritik nokta: M1.**
4. Tüm sonuçlar çıkınca A tabloları ve karışıklık matrislerini üretir (`make_tables.py`).
5. Bildiri birleştirilir, kontrol edilir ve teslim edilir.

---

### 👤 Kişi A — Veri, RoBERTa kolu ve değerlendirme

**Sorumluluk:** `data/`, `splits/`, `eval/`, `branches/roberta.py`, `run_experiments.py`, `make_tables.py`, `results/` tabloları

| # | Öncelik | Görev | ✔ Tamamlanma kriteri | Durum |
|---|---|---|---|---|
| 1 | 🔴 | **Repo ve altyapı:** GitHub reposu, `.gitignore`, `requirements.txt`, klasör yapısı; B ve C'yi repoya ekle | Herkes clone edip `python -m eval.metrics` çalıştırabiliyor | ✅ |
| 2 | 🔴 | **Veri indirme ve temizleme:** VeReMi `ConstPos_0709`, ToN-IoT `train_test_network.csv`. Etiket 0/1, eksik değerler, saldırı türü özelliklerden çıkarılır, `row_id` eklenir (`prepare_veremi.py`, `prepare_toniot.py`) | `data/processed/veremi.csv`, `data/processed/toniot.csv` | ✅ |
| 3 | 🟠 | **Sütun sınıflandırması:** her sütun sayısal / kategorik / metinsel / zamansal / kimlik / etiket | `configs/columns_veremi.yaml`, `configs/columns_toniot.yaml`, B ve C'ye iletildi | ✅ |
| 4 | 🔴 | **Veri bölmeleri:** `make_splits.py` çalıştır → pushla → gruba haber ver | `splits/*/summary.txt` sınıf oranları tutarlı | ✅ |
| 5 | 🔴 | **RoBERTa kolu:** metinsel/kategorik alanlar `"<sütun>: <değer>"` (VeReMi: ham log satırı) → `roberta-base` → son katman mean pooling → 768 boyut | `emb/<veri>/roberta.npy` + `roberta_row_ids.npy` | ✅ |
| 6 | 🟠 | **Deney scripti:** `run_experiments.py` (`--dataset`, `--seeds`, `--exp` / `--branches`) → embedding'leri yükle → C'nin füzyonu → B'nin hattı → metrikler → `results/` | Tek komutla M1–M4'ten herhangi biri çalışıyor | ✅ |
| 7 | 🟢 | **Sonuç tabloları:** `make_tables.py` → M1–M4 × 2 veri kümesi, ort ± std, karışıklık matrisleri | Bildiride kullanılabilecek tablo ve şekiller | ✅ script hazır, gerçek sonuç bekleniyor |
| 8 | 🟠 | **Bildiri:** *Experimental Setup* (veri setleri, makalenin protokolü, bizim protokolümüz, sapmalar, donanım/yazılım) + *Results* (sonuçlar, karşılaştırma tabloları, performans değerlendirmesi) | Ortak Word dosyasında taslak | 🟡 Setup ✅, Results bekleniyor |

### 👤 Kişi B — TCN kolu, ortak hat ve M1

**Sorumluluk:** `branches/tcn.py`, `pipeline/`, `configs/default.yaml`, M1 sonuçları

| # | Öncelik | Görev | ✔ Tamamlanma kriteri | Durum |
|---|---|---|---|---|
| 1 | 🟠 | **Ortam ve iskelet dosyaları:** ortamı kur, `branches/tcn.py` ve `pipeline/` oluştur, fonksiyonların giriş/çıkışlarını belirle (Bölüm 4 → "Kod arayüzü") | Dosyalar hatasız import ediliyor | ✅ |
| 2 | 🔴 | **TCN kolu:** alıcı + gönderici bazında zamana göre sırala (ToN-IoT: `src_ip` bazında `row_id` sırası) → son *k* mesaj, **yalnızca geçmiş** → TCN → 32 boyut. Her tohumda **yalnızca train'de** eğit. Pencereler alt örneklemden **önce** tam veride kurulur | `emb/<veri>/seed{k}/tcn.npy` + `tcn_row_ids.npy` | ✅ (5 tohum) |
| 3 | 🔴 | **Ortak hat:** UMAP → 64 boyut → VAE (latent 32) → top-k özellik seçimi → FEIF. Bütün öğrenilebilir bileşenler **yalnızca train'de** fit | `pipeline/` içinde `ACIDSPipeline`: `fit(X_train)`, `score(X)`, `predict(X)` | ✅ |
| 4 | 🔴 | **FEIF:** `isotree` Extended Isolation Forest, 100 ağaç, derinlik 10, ε kuralı; eşik θ = μ + 2σ (train skorlarından) | Hem anomali skoru hem anomali etiketi dönüyor | ✅ |
| 5 | 🔴 | **M1 deneyleri:** 2 veri kümesi × 5 tohum = 10 koşu | `results/<veri>/M1/seed{k}.json` | ✅ (`fusion.py` sonrası 1 kez tekrar koşulacak) |
| 6 | 🔴 | **M1 vs makale:** sonuçları makaleyle karşılaştır, farkların nedenlerini incele (A ile birlikte; kanıtlar `results/_tani/NOT.md`) | Results'a girecek 3–4 maddelik fark analizi | ✅ (`results/_tani/NOT.md`) |
| 7 | 🟠 | **Bildiri:** *Proposed Method* (yöntem, TCN mimarisi, UMAP → VAE → FEIF), M4 mimari şeması, *Conclusion* (sonuçlar, katkılar, kısıtlar, gelecek çalışma) | Ortak Word dosyasında taslak | 🟡 Sıradaki adım |

> ❗ **Anomali eşiği:** Makaledeki θ = μ + 2σ verinin yaklaşık %2–5'ini saldırı olarak işaretler, ama veride saldırı oranı %24–30. Recall'ün düşük çıkması beklenebilir.
> - Makaledeki eşik **aynen** uygulanır.
> - Val kümesinde seçilen eşikle elde edilen sonuç **ek satır** olarak raporlanır.
> - Test verisi eşik seçiminde **kullanılmaz**.

### 👤 Kişi C — TabLLM kolu, füzyon ve M2–M4

**Sorumluluk:** `branches/tabllm.py`, `fusion.py`, M2–M4 sonuçları, README Bölüm 9

| # | Öncelik | Görev | ✔ Tamamlanma kriteri |
|---|---|---|---|
| 1 | 🟠 | **Ortam ve model:** ortamı kur, `google/flan-t5-base` indir, `tabllm.py` iskeleti | Dosya hatasız import ediliyor |
| 2 | 🔴 | **Serialization:** her satır → `"The <sütun> is <değer>."`. `label`, `type` ve kimlik sütunları **kullanılmaz**; sütun adları okunur hale getirilir (ör. `spd` → `speed`). Sütunlar: `configs/columns_*.yaml` → `tabllm_fields` | 5 örnek cümle gruba gösterildi |
| 3 | 🔴 | **TabLLM embedding:** FLAN-T5-base **encoder**, son katman hidden state, attention mask'li mean pooling → 768 boyut. Cevap üretimi (decode) **yok** | `emb/<veri>/tabllm.npy` + `tabllm_row_ids.npy` |
| 4 | 🔴 | **`fusion.py`:** split'teki `row_id`'lerle satırları seç → her kola ayrı z-score (scaler **yalnızca train'de** fit) → yan yana birleştir → `assert` ile satır hizası | `fuse(blocks, split)` hatasız ve doğru hizalamayla çalışıyor |
| 5 | 🔴 | **M2, M3, M4 deneyleri:** 2 veri kümesi × 5 tohum × 3 deney = 30 koşu | `results/<veri>/M2|M3|M4/seed{k}.json` |
| 6 | 🟠 | **TabLLM katkısı:** M4 vs M1, M4 vs M2, M4 vs M3 | Results'a girecek 3–4 maddelik değerlendirme |
| 7 | 🟢 | **README Bölüm 9:** "Makaleden yorumlarımız" güncel tutulur; makalede açıkça belirtilmeyen her tercih buraya eklenir | Proje kararları README'de kayıtlı |
| 8 | 🟠 | **Bildiri:** *Introduction* (problem, motivasyon, katkılar), *Related Work* (A-CIDS, RoBERTa, TCN, TabLLM), *Abstract* (problem, yöntem, deney yaklaşımı, temel sonuçlar) | Ortak Word dosyasında taslak |

📌 **Bildiride kullanılacak TabLLM açıklaması:**
*"Each row is serialized as 'The ⟨column⟩ is ⟨value⟩.' and encoded with the FLAN-T5-base encoder; we use the attention-masked mean of the last-layer hidden states (768-d) as the TabLLM embedding."*

### 👥 Ortak görevler

| # | Öncelik | Görev |
|---|---|---|
| 1 | 🟠 | **Ortak kuralların onayı:** README'deki kurallar ve sütun listeleri herkes tarafından incelenip onaylanır; sonra sabit tutulur |
| 2 | 🟢 | **Günlük kısa toplantı (15 dk):** ne tamamlandı, hangi sorun çıktı, sıradaki görev ne |
| 3 | 🔴 | **Bildirinin birleştirilmesi:** bölümler birleştirilir, 4 sayfaya sığdırılır, her bölümü yazarı dışındaki 2 kişi okur, teknik tutarlılık ve kaynakça kontrol edilir |
| 4 | 🔴 | **Son kontrol ve teslim:** kod temiz ortamda baştan çalıştırılır, bağımlılıklar, veri bölmeleri, embedding hizaları ve M1–M4 sonuç dosyaları kontrol edilir; bildiri son kez okunur; GitHub deposu ve teslim dosyaları düzenlenir |

**Teslim öncesi tüm kontrollerin tamamlanması zorunludur.**

---

## 7. Genel hedef

RoBERTa, TCN ve TabLLM embedding yaklaşımlarını bir araya getirerek A-CIDS mimarisini oluşturmak; M1–M4 deneyleriyle her kolun ve füzyonun katkısını ölçmek ve elde edilen sonuçları bilimsel bildiri formatında sunmak.

---

## 8. Bildiri (IEEE konferans şablonu, Word, 4 sayfa, kaynakça dahil)

Ortak dosya OneDrive'da. Herkes **kendi bölümünün altına** yazar; başkasının bölümüne değişiklik yerine **yorum** bırakılır. Dosya indirilip ayrı kopyada çalışılmaz.

| Bölüm | Yazar | Yaklaşık sayfa |
|---|---|---|
| Title, Abstract, Index Terms | C | 0,25 |
| I. Introduction | C | 0,4 |
| II. Related Work | C | 0,35 |
| III. Proposed Method (+ Fig. 1 mimari şema) | B | 0,8 |
| IV. Experimental Setup | A | 0,6 |
| V. Results and Discussion | A (tablolar) + B (M1 vs makale) + C (TabLLM katkısı) | 1,0 |
| VI. Conclusion | B | 0,15 |
| References | Hepsi | 0,45 |

**Biçim:** Times New Roman. Gövde 10 pt, başlık 24 pt, Abstract/Index Terms 9 pt kalın, tablo ve kaynakça 8 pt. Şablonun stillerini kullanın (Body Text, Heading 1, Heading 2). Sığmazsa yazı küçültülmez, metin kısaltılır.

**Sonuç tablosu üç düzeyli:** (i) makalenin raporladığı (Tablo 2), (ii) bizim M1, (iii) bizim M2–M4.

**Kaynaklar:** IEEE biçimi, mümkünse DOI ile. Künyeler hafızadan yazılmaz, Google Scholar'dan doğrulanır. Numaralar metinde ilk geçiş sırasına göre verilir.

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
| **TabLLM yaklaşımı** (C) | (Makalede yok, bizim eklememiz) | TabLLM'den *esinlenen* temsil: TabLLM'in satır→cümle serileştirmesi alınır; TabLLM'in few-shot sınıflandırması (görev istemi, etiket sözcükleri, T0/T-Few ince ayarı) **uygulanmaz** | Hat denetimsiz; etiketsiz, dondurulmuş bir embedding gerekli |
| TabLLM modeli (C) | — | `google/flan-t5-base`, HF revizyonu `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`; yalnızca **encoder** (`T5EncoderModel`), `eval()`, `inference_mode`, gradyan yok, decoder / `generate()` yok | Görev dağılımı; revizyon tekrar üretilebilirlik için `emb/<veri>/tabllm_meta.json`'a yazılır |
| TabLLM cümle biçimi (C) | — | Her özellik için `"The <okunur sütun adı> is <değer>."`, cümleler tek boşlukla birleşir; sütun sırası `columns_*.yaml → tabllm_fields` sırası | Görev dağılımındaki biçim; deterministik |
| TabLLM sütunları (C) | — | Yalnızca `tabllm_fields` (VeReMi 16, ToN-IoT 39). Ek güvenlik: `label`, `type`, `attack_type`, `row_id`, yaml'daki `id` / `label_like` ve PDF'teki kimlik sütunları ile kesişirse kod **hata verir**. ToN-IoT'ta `src_port` da (A'nın yaml'ında `id`) hariç. Zaman sütunları (`rcvTime`, `sendTime`) A'nın listesinde olmadığı için girmez | Kural 3–4 |
| TabLLM sütun adları (C) | — | VeReMi: `pos/spd/acl/hed` → position / speed / acceleration / heading, `*_noise` → "... noise", `_x/_y` → "x/y" (ör. `spd_noise_y` → "speed noise y"). ToN-IoT: Zeek alan adları açılır (ör. `dst_port` → "destination port", `conn_state` → "connection state", `dns_RD` → "DNS recursion desired"). Anlamı bilinmeyen ad olursa **değiştirilmez** | Tam liste `branches/tabllm.py` |
| TabLLM değer biçimi (C) | — | Değerler `data/processed/*.csv`'den **metin olarak** okunur, yuvarlama yapılmaz (ör. `202.14251065628477`, `2.8272856324838477e-06`). Yeni eksik-değer doldurma yok; beklenmeyen boş değer olursa hata verir. ToN-IoT'taki `none` ve A'nın ortalamayla doldurduğu değerler olduğu gibi kalır | Hassasiyet keyfî değiştirilmez. Not: RoBERTa VeReMi'de 4 ondalık kullanıyor; iki kolun girdi biçimi bu yüzden de farklı |
| TabLLM token uzunluğu (C) | — | `max_len` = alt örneklemdeki en uzun satır (VeReMi 269 token; ToN-IoT 445 token); **kesilen satır: 0**. Uzunluk etiketsiz girdi istatistiğidir, test performansına bakılmadı. `max_len` altına inilirse kod hata verir (`--allow-truncation` olmadan) | Kesmenin sessizce özellik silmesini önlemek |
| TabLLM pooling (C) | — | Son katman `last_hidden_state` üzerinde attention-mask'li ortalama (padding hariç) → 768-d, `float32` | Görev dağılımı |
| TabLLM embedding saklama (C) | — | `emb/<veri>/tabllm.npy` + `tabllm_row_ids.npy` (int64, `subsample.json` sırası) + `tabllm_meta.json` (parmak izi, revizyon, token istatistikleri) + `tabllm_examples.txt`. Tohumdan bağımsız, **bir kez** üretilir (model dondurulmuş). Parmak izi model/revizyon/`max_len`/row_id/metin değişince değişir → eski cache kullanılmaz | README Bölüm 4 sözleşmesi |
| TabLLM toplu işlem (C) | — | batch 32, uzunluğa göre sıralı batch'ler (çıktı orijinal sıraya döner), 8192 satırlık parçalar diske yazılır (kesilirse kaldığı yerden devam). RTX 3050 4 GB: VeReMi 32,8 dk, ToN-IoT ≈ 41 dk | — |
| Füzyon (C) | Makalede normalizasyon ayrıntısı yok | `fusion.fuse`: split'teki `row_id` sırasına göre her kol **yeniden hizalanır** (dosya sırası varsayılmaz); eksik/tekrarlı row_id, satır-sayısı uyuşmazlığı, beklenmeyen genişlik (RoBERTa 768, TCN 32, TabLLM 768), NaN/Inf, split çakışması → **hata** (assert değil, `-O` altında da çalışır). Her kola ayrı `StandardScaler`, **yalnızca train**'de fit; val/test yalnızca transform. Sabit sıra: RoBERTa → TCN → TabLLM, `axis=1` birleştirme | Kural 1, 2, 5 |
| Deney sürücüsü (C) | — | `run_tabllm_experiments.py`, A'nın `run_experiments.run_one`'ını **değiştirmeden** çağırır; geçerli sonuçları atlar, önce `_staging`'e yazıp doğrulayınca taşır, PLACEHOLDER füzyon/hat ile sonuç yazmayı reddeder, her koşuyu `results/_logs/c_runs.jsonl`'a kaydeder. M1'e dokunmaz | Yarım kalan koşu geçerli dosyayı bozmasın |
| Val eşiği (C, A'nın kodu) | — | `run_experiments.best_val_threshold`: val skorlarının %1–99 kantillerinden F1'i en yüksek yapan eşik; yalnızca **ek satır** | Test eşik seçiminde kullanılmaz |

### 9.1 TabLLM kolu, füzyon ve M2–M4: çalıştırma (Kişi C)

Önkoşul: `data/processed/<veri>.csv`, `emb/<veri>/roberta*.npy` ve `emb/<veri>/seed{k}/tcn*.npy` yerinde olmalı (Drive), B'nin `pipeline/` klasörü import edilebilmeli (`b-m1` branch'i birleştirilmiş olmalı).

```bash
# 1) Testler (gerçek model indirmez; ~30 sn)
python -m pytest tests -q

# 2) 5 örnek cümle (model gerekmez) -> docs/tabllm_serialization_examples.md ile aynı çıktı
python -m branches.tabllm --dataset veremi --examples-only

# 3) TabLLM embedding'leri (veri kümesi başına bir kez; GPU varsa otomatik kullanılır)
python -m branches.tabllm --dataset veremi --batch-size 32
python -m branches.tabllm --dataset toniot --batch-size 32
#    GPU belleği yetmezse: --batch-size 8   |   GPU yoksa: --device cpu (çok yavaş)
#    Yarıda kesilirse aynı komut kaldığı parçadan devam eder. Ayar/veri değişmediyse "Cache is up to date" der.

# 4) M2, M3, M4 (2 veri kümesi x 3 deney x 5 tohum = 30 koşu); tamamlananları atlar
python run_tabllm_experiments.py
python run_tabllm_experiments.py --dry-run                         # neyin koşacağını göster
python run_tabllm_experiments.py --datasets toniot --exps M4 --seeds 0 1

# 5) TabLLM katkısı (M4 vs M1 / M2 / M3, tohum eşleştirmeli) ve ana tablo
python analyze_tabllm_contribution.py                                # M1'i results/<veri>/M1'den okur (resmî M1)
python make_tables.py

# 6) M1'i gerçek fusion.py ile koş (resmî M1 sonuçları bu komutla üretildi)
python run_tabllm_experiments.py --exps M1

# 7) (İsteğe bağlı) Tanı: denetimli doğrusal probe + merkezden uzaklık AUC'si. Tabloya GİRMEZ.
python diagnose_branches.py                                          # -> results/_tani/branch_diagnostics_c.json
```

**Ortam (C'nin koşuları):** Windows 11, Python 3.13, torch 2.14.1+cu126, transformers 5.27.0, umap-learn 0.6.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, isotree 0.6.1.post10; NVIDIA RTX 3050 Laptop (4 GB), 8 GB RAM.

**Windows notu:** `isotree`'nin hazır Windows paketi yok; `pip install isotree` için "Visual Studio Build Tools → C++ ile masaüstü geliştirme" iş yükü kurulu olmalı.

**Bilinen kısıtlar (C):**
- TabLLM kolu TabLLM'in sınıflandırma yöntemi değildir; yalnızca serileştirme + dondurulmuş encoder embedding'idir.
- VeReMi cümleleri uzun ondalıklı sayılardan oluşur (satır başına ~244 token); dil modeli tokenizer'ı sayıları parçalara böler, sayısal büyüklük bilgisi dolaylı kodlanır.
- A'nın `prepare_toniot.py` adımı sayısal eksikleri **tüm verinin** ortalamasıyla dolduruyor (val/test satırları dahil). Bu, füzyondan önceki veri hazırlama adımıdır ve üç kolu da aynı şekilde etkiler; C tarafında değiştirilmedi, burada not edildi.
- B'nin TCN'i train etiketleriyle (BCE) eğitiliyor; RoBERTa ve TabLLM kolları etiketsizdir. Kollar arası karşılaştırmalar yorumlanırken bu fark dikkate alınmalı.
- Füzyonda her boyut ayrı ayrı z-score'lanır; bu yüzden birleşik vektörde bir kolun ağırlığı boyut sayısıyla orantılıdır (M4'te TabLLM 768/1568, TCN 32/1568). Kol bazında yeniden ağırlıklandırma **yapılmadı**: görev tanımında yok ve sonucu iyileştirmek için protokol değiştirmek olurdu (bkz. 9.2).
- Yanlış tohuma ait bir TCN dosyası **içerikten anlaşılamaz**: B'nin `tcn.npy` çıktısı tohum bilgisi taşımıyor ve beş tohumda da aynı `row_id` kümesini içeriyor. Koruma, A'nın `run_experiments.load_branch` işlevinin dosyayı tohumdan türetilen klasörden (`emb/<veri>/seed{k}/`) okumasıdır (`tests/test_integration.py::test_tcn_loader_is_seed_specific`). `fusion.fuse(blocks, split)` tohumu bilmediği için bu durumda ayrıca hata veremez; dosyalar elle taşınmamalı.
- Katkı analizi A'nın JSON şemasındaki metrikleri kullanır (accuracy, precision, recall, F1, macro-F1, FPR, ROC-AUC, karışıklık matrisi). **PR-AUC** şemada olmadığı için raporlanmadı; eklemek A'nın `eval/metrics.py` dosyasını değiştirmeyi gerektirir.
- JSON'lardaki `fit_seconds` dizüstü bilgisayarda ölçülen duvar saati süresidir ve o andaki yüke göre oynar (ör. ToN-IoT M3 seed2–4: 386–472 sn, diğer tohumlar ~300 sn). Metrikler ve `inference_ms_per_sample` (3 tekrarın en iyisi) bundan etkilenmez.

### 9.2 Sonuç özeti: TabLLM'in katkısı (Kişi C)

Kaynak: `results/<veri>/M{2,3,4}/seed{0..4}.json` (30 koşu; `fusion.py` + B'nin `pipeline/` hattı; `placeholder: false`). Ayrıntılı tablolar: [docs/tabllm_contribution.md](docs/tabllm_contribution.md) (`analyze_tabllm_contribution.py` üretir). Farklar **yüzde puanı (pp)** olarak, aynı tohumlar eşleştirilerek verilir.

**M1 hakkında:** Resmî M1 sonuçları (`results/<veri>/M1/`) `fusion.py` ve B'nin `pipeline/` hattıyla koşuldu (`placeholder: false`). B'nin ilk M1 dosyaları yedek füzyonla üretilmişti ve birleştirme sırasında bu koşuyla değiştirildi; koşu günlüğü `results/_logs/c_m1_runs.jsonl`.

**Tekrar eden satırlar:** Satırların yaklaşık yarısı başka bir satırla birebir aynı (VeReMi %47, ToN-IoT %52); test satırlarının %37 (VeReMi) / %51'inin (ToN-IoT) aynısı train'de de var. Bu etiket sızıntısı değil ve "embedding'ler saldırı bilgisini taşıyor" sonucunu bozmuyor. Ancak ToN-IoT'taki "saldırılar merkeze daha yakın" bulgusu (uzaklık AUC 33,2) büyük ölçüde tekrar satırlardan geliyor; tekrarsız satırlarda değer 54,6. Train etiketleriyle eğitilen TCN'in sonuçları yorumlanırken de bu akılda tutulmalı.

Test kümesi, 5 tohum ortalama ± std, **makale eşiği (μ + 2σ)**:

| Veri | Deney | F1 | Recall | Precision | FPR | AUC |
|---|---|---|---|---|---|---|
| VeReMi | M1 RoBERTa+TCN | 14,13 ± 0,62 | 8,10 ± 0,38 | 55,53 ± 3,01 | 2,69 ± 0,30 | 60,01 ± 3,48 |
| VeReMi | M2 RoBERTa+TabLLM | 8,80 ± 0,74 | 5,05 ± 0,50 | 34,61 ± 3,38 | 3,99 ± 0,72 | 51,30 ± 0,50 |
| VeReMi | M3 TCN+TabLLM | 11,82 ± 2,49 | 6,87 ± 1,48 | 42,71 ± 7,98 | 3,79 ± 0,58 | 55,46 ± 4,81 |
| VeReMi | M4 RoBERTa+TCN+TabLLM | 12,68 ± 0,89 | 7,41 ± 0,69 | 44,89 ± 3,84 | 3,83 ± 0,95 | 54,93 ± 0,96 |
| ToN-IoT | M1 RoBERTa+TCN | 6,52 ± 2,10 | 3,59 ± 1,22 | 36,28 ± 8,00 | 1,97 ± 0,37 | 62,32 ± 3,60 |
| ToN-IoT | M2 RoBERTa+TabLLM | 0,80 ± 0,63 | 0,42 ± 0,34 | 8,66 ± 6,22 | 1,49 ± 0,50 | 42,17 ± 2,66 |
| ToN-IoT | M3 TCN+TabLLM | 4,03 ± 2,09 | 2,41 ± 1,26 | 12,36 ± 5,97 | 5,31 ± 0,61 | 43,81 ± 5,01 |
| ToN-IoT | M4 RoBERTa+TCN+TabLLM | 2,43 ± 2,18 | 1,41 ± 1,26 | 8,69 ± 8,04 | 4,86 ± 0,82 | 47,11 ± 2,60 |

Eşleştirilmiş farklar (M4 eksi diğeri; parantez içi: M4'ün daha iyi olduğu tohum sayısı):

| Karşılaştırma | Veri | ΔF1 (pp) | ΔAUC (pp) | ΔPrecision (pp) | ΔFPR (pp) |
|---|---|---|---|---|---|
| M4 − M1 (**TabLLM eklenir**) | VeReMi | −1,46 ± 1,11 (1/5) | −5,08 ± 4,23 (0/5) | −10,64 ± 2,99 (0/5) | +1,14 ± 0,87 (1/5) |
| M4 − M1 (**TabLLM eklenir**) | ToN-IoT | −4,09 ± 3,71 (1/5) | −15,21 ± 4,71 (0/5) | −27,59 ± 12,23 (0/5) | +2,90 ± 0,69 (0/5) |
| M4 − M2 (TCN eklenir) | VeReMi | +3,87 ± 1,28 (5/5) | +3,63 ± 1,13 (5/5) | +10,28 ± 6,30 (5/5) | −0,16 ± 1,43 (3/5) |
| M4 − M2 (TCN eklenir) | ToN-IoT | +1,62 ± 2,45 (3/5) | +4,94 ± 3,49 (4/5) | +0,04 ± 10,46 (3/5) | +3,38 ± 0,41 (0/5) |
| M4 − M3 (RoBERTa eklenir) | VeReMi | +0,86 ± 3,22 (3/5) | −0,53 ± 5,10 (3/5) | +2,17 ± 8,37 (4/5) | +0,04 ± 1,09 (3/5) |
| M4 − M3 (RoBERTa eklenir) | ToN-IoT | −1,61 ± 1,55 (1/5) | +3,30 ± 4,29 (4/5) | −3,67 ± 6,34 (1/5) | −0,45 ± 1,00 (4/5) |

**Yorum (yalnızca verinin gösterdiği kadar):**
- **TabLLM kolu katkı sağlamadı.** TabLLM'i doğrudan ölçen tek karşılaştırma M4 − M1'dir (diğerlerinde değişen kol TCN ya da RoBERTa'dır). Bu karşılaştırmada AUC her iki veri kümesinde 5 tohumun 5'inde düştü; F1 ve precision düştü, FPR arttı.
- **İşe yarayan sinyal TCN kolundan geliyor.** TCN'siz tek deney olan M2 en zayıf sonuçtur (VeReMi AUC 51,3 ≈ şans). TCN eklemek (M4 − M2) VeReMi'de 5/5 tohumda iyileştirdi. Not: TCN train etiketleriyle eğitilir; RoBERTa ve TabLLM etiketsizdir.
- **ToN-IoT'ta TabLLM'li üç deneyin AUC'si 50'nin altında** (42,2 – 47,1): saldırı satırları normal satırlardan daha *düşük* anomali skoru alıyor.
- **Val eşiği satırı TabLLM'li deneylerde tespit yeteneği göstermez.** Val'de F1'i en yüksek yapan eşik neredeyse her satırı saldırı işaretliyor (recall %92,8–98,6; FPR %81,6–97,7). F1 değerleri (VeReMi 45,1–46,8; ToN-IoT 41,1–43,2) "her satıra saldırı de" tabanına (VeReMi 45,23; ToN-IoT 38,71) yakın. Bu yüzden karşılaştırmada AUC ve makale eşiği satırı esas alınmalı.
- **Makaledeki düzeye (F1 > %99) hiçbir yapılandırma yaklaşmıyor**; bu fark M1'de (yeniden üretim) de var, TabLLM'e özgü değil.

**Tanı (tohum 0; denetimli / tabloya girmez; `results/_tani/branch_diagnostics_c.json`):**

| Girdi | VeReMi probe AUC | VeReMi uzaklık AUC | ToN-IoT probe AUC | ToN-IoT uzaklık AUC |
|---|---|---|---|---|
| RoBERTa (768) | 85,02 | 49,95 | 99,84 | 38,35 |
| TCN (32) | 99,48 | 85,49 | 98,29 | 88,99 |
| TabLLM (768) | 77,84 | 49,62 | 99,98 | 33,20 |
| M1 füzyonu (800) | 99,63 | 56,47 | 99,98 | 38,58 |
| M4 füzyonu (1568) | 99,70 | 54,56 | 100,00 | 34,78 |

- *Probe AUC*: füzyon çıktısı üzerinde train'de eğitilen lojistik regresyonun test AUC'si (**denetimli**; etiket kullanır). *Uzaklık AUC*: test satırının train merkezine uzaklığının (standartlaştırılmış uzayda L2 normu) saldırıyı ne kadar ayırdığı (etiketsiz skor).
- TabLLM embedding'i saldırı bilgisini **taşıyor** (probe AUC 77,8 ve 99,98); yani `row_id` hizalaması ve embedding doğru, bilgi var. Sorun bilginin denetimsiz hat tarafından kullanılamaması.
- TabLLM ve RoBERTa uzayında saldırılar merkezden uzak değil (VeReMi ≈ 50), ToN-IoT'ta ise merkeze normal satırlardan **daha yakın** (33–38; tekrar satırlar çıkarılınca ≈ 55, yukarıdaki nota bakın). İzolasyon tabanlı bir dedektör "anomali = az ve farklı" varsayar; bu geometri o varsayıma ters ve ToN-IoT'taki 50 altı AUC ile tutarlı.
- TCN'in 32 boyutu tek başına ayırt edici (uzaklık AUC 85–89), füzyonda 768'lik kollarla birleşince bu ölçü 54–57'ye (VeReMi) iniyor. **Olası açıklama (test edilmedi):** boyut başına z-score sonrası yüksek boyutlu kollar birleşik vektöre baskın geliyor; TabLLM eklemek TCN'in payını 32/800'den 32/1568'e düşürüyor. Bunu doğrulamak için kol bazında ağırlıklandırma deneyi gerekir; protokol değişikliği olacağı için yapılmadı, ekip kararına bırakıldı.

**Maliyet:** TabLLM embedding çıkarımı tek seferlik; RTX 3050 (4 GB), batch 32: VeReMi 100.000 satır 32,8 dk (≈ 19,7 ms/satır), ToN-IoT 65.790 satır 37,0 dk (≈ 33,8 ms/satır). Hattın örnek başına çıkarım süresi (embedding hariç): VeReMi M1 0,51 ms → M4 1,18 ms; ToN-IoT M1 0,41 ms → M4 0,43 ms.

**Tekrar üretilebilirlik:** VeReMi M2 seed4 aynı ortamda iki kez koşuldu; eşikler ve tüm metrikler bire bir aynı çıktı (yalnızca süre farklı). İnceleme sırasında iki deney daha yeniden koşuldu: VeReMi M3 bire bir aynı; ToN-IoT M4'te eşikler aynı, 13.158 test satırından 1–2'si farklı sınıflandı (GPU kaynaklı küçük sayısal farklar). Yani sonuçlar **bire bir ya da birkaç satır farkla** tekrar üretilebilir; ortalamalar değişmez. İlk koşu bilgisayar uykuya geçtiği için `fit_seconds` = 3657 sn ölçmüştü; depodaki dosya ikinci koşudur (512 sn).

## 10. Sapmalar (makaleden farklı yaptıklarımız; bildiriye aynen girer)

| Konu | Makale | Biz | Neden |
|---|---|---|---|
| Veri boyutu | Tam veri | VeReMi: stratified 100.000 satır; ToN-IoT: 65.790 satır (sınıf oranı düzeltmesiyle) | 1 haftalık süre; makalenin Tablo 3'ü de 10k–100k ile çalışıyor |
| Doğrulama kümesi | Yok | Train'in %10'u | Ödev gereği; test'e dokunmamak için |
| Veri birleştirme (Denk. 7) | İki küme concat | Her küme ayrı | Farklı örnekler satır bazında birleştirilemez |
| FEIF uygulaması | Kendi kodu (depoda eksik) | `isotree` + ε kuralı | Yazarların kodu makaledeki algoritmayla uyuşmuyor |
| Çerçeve | TensorFlow 2.11 | PyTorch | Yazarların deposu da PyTorch |
| MPSP / 50 fog düğümü | Var | Yok | Ödev kapsamı özellik çıkarımı; gecikme yerine inference time |
| VeReMi alt kümesi | `0709`, 3.146.076 mesaj, birden çok saldırı türü | `ConstPos_0709` (sabit konum saldırısı), 1.169.673 alınan mesaj, saldırı oranı 0,292 | İndirilen VeReMi paketinde 0709 için yalnızca bu dosya var; ~70:30 oranı makaleyle uyumlu |
| VeReMi etiketi | Belirtilmemiş | Gönderen araç saldırgansa (dosya adında `A≠0`) 1 | VeReMi Extension'ın standart etiketleme yöntemi |
| ToN-IoT alt kümesi | Belirtilmemiş (2,69M satır, 44 özellik) | `Train_Test_Network`: 211.043 satır, 39 özellik (kimlik ve etiket hariç) | Makale alt kümeyi yazmıyor |
| ToN-IoT sınıf oranı | %76 normal / %24 saldırı | Dosyada tersi (%24 normal / %76 saldırı). Alt örneklem makaledeki orana göre kuruldu: 50.000 normalin tamamı + saldırı türlerinden orantılı 15.790 saldırı = 65.790 satır, %24 saldırı | Isolation forest anomalilerin azınlık olduğunu varsayar; makalenin oranına sadık kalmak için |
| TCN mimarisi ve pencere boyutu | Belirtilmemiş | 3 katmanlı Dilated Causal TCN (dilation=1,2,4, k=10), sınıf ağırlıklı BCEWithLogitsLoss ile train üzerinde eğitilip 32-d son zaman adımı gömmesi alınır | Gelecek mesaj sızıntısını önlemek ve dengesiz sınıflarda zamansal örüntüyü yakalamak için |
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
