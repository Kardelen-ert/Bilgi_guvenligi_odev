# Kişi A — 1. gün yapılacaklar

1. GitHub'da repo aç, bu dosyaları koy, B ve C'yi ekle.
   pip install -r requirements.txt

2. Veriyi indir -> data/raw/
   - VeReMi Extension: https://mega.nz/folder/z0pnGA4a#WFEUISyS5_maabhcEI7HQA
     Makale "0709" dosyasını kullanmış (07-09 saat aralığı). Adında 0709 geçen dosya(lar)ı al.
     Toplam satır 3,146,076 olmalı (2,221,825 normal + 924,251 saldırı).
   - ToN-IoT: https://research.unsw.edu.au/projects/toniot-datasets
     Makale: 2,690,120 satır, 44 özellik (2,045,640 normal + 644,480 saldırı).
     Hangi alt küme olduğunu satır sayısından bul.

3. Veriyi tanı ve çıktıyı paylaş:
   python inspect_data.py data/raw/<dosya> > inspect_veremi.txt
   python inspect_data.py data/raw/<dosya> > inspect_toniot.txt

4. (Çıktıyı gördükten sonra) temizle -> data/processed/{veremi,toniot}.csv
   İçinde: row_id, label (0/1), araç/gönderen kimliği, zaman, özellikler.
   Saldırı türü sütunu girdiden ÇIKARILIR (sızıntı).

5. Bölmeleri üret:
   python make_splits.py data/processed/veremi.csv --dataset veremi
   python make_splits.py data/processed/toniot.csv --dataset toniot
   splits/ klasörünü repoya pushla, B ve C'ye haber ver.

6. Metrik modülü hazır: eval/metrics.py  (test: python -m eval.metrics)
