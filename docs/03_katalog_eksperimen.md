# Katalog Eksperimen

Setiap eksperimen punya kode tetap (E01, E02, …). Folder hasilnya ada di `results/eksperimen/<kode>_<nama>/`.
Format tiap entri: **Tujuan → Cara → Perintah → Hasil → Kesimpulan → Status**.

> **Semua hasil masih prototipe.** Label varietas (E01–E09) dibuat dengan aturan if-else, data many-to-many
> (E10–E14) dibuat dengan rumus dummy, dan 5 dari 9 fitur tanah masih dummy. Angka-angka di bawah menguji
> apakah pipeline bekerja benar, belum boleh diklaim sebagai temuan penelitian. Lihat [01_data.md](01_data.md).

Singkatan: Acc = Accuracy, P/R = Precision/Recall, (w) = weighted, (m) = macro, MAE = rata-rata kesalahan
mutlak, "normal" = tanpa bulan tanam yang masa tanamnya kena hujan ekstrem November 2025. Penjelasan lengkap:
[istilah.md](istilah.md).

## Ringkasan

| Kode | Eksperimen | Jalur | Status | Kesimpulan satu kalimat |
|---|---|---|---|---|
| [E01](#e01) | Audit hasil lama | A, B | Historis | Angka lama terlalu optimis karena evaluasinya bocor |
| [E02](#e02) | Model cuaca harian vs tebakan sederhana | B | Aktif | Untuk suhu, BiLSTM setara rata-rata kalender; hujan harian tak bisa ditebak |
| [E03](#e03) | Reproduksi pipeline lama | A | Historis | Baseline identik; Hybrid berubah antar-komputer → perlu banyak seed |
| [E04](#e04) | Cek dimensi embedding (PCA) | A | Historis | 32 angka LSTM hanya setara ±4 informasi |
| [E05](#e05) | Pipeline sesuai proposal, 5 lokasi | C | **Bab IV** | Hybrid terbaik di F1 & Top-3; Accuracy setara LSTM saja |
| [E06](#e06) | Batas atas label dummy | C | Aktif | Akurasi rendah karena label if-else, bukan karena model |
| [E07](#e07) | Per bulan vs per musim tanam | – | Aktif | Hujan per musim jauh lebih stabil (17% vs 52%) |
| [E08](#e08) | Fitur turunan data harian (cara B) | C | Ablation | Tidak meningkatkan Hybrid |
| [E09](#e09) | Pipeline sesuai proposal, 20 lokasi | C | **Bab IV** | Hybrid tetap terbaik di semua metrik; LSTM overfit cepat |
| [E10](#e10) | RF skor kecocokan many-to-many | D | Aktif (web) | RF saja > Hybrid; komoditas tepat ±93% |
| [E11](#e11) | LSTM harian (5 & 1 epoch) untuk RF | D | Ablation | Epoch terbaik = 1; tetap kalah dari RF saja |
| [E12](#e12) | Prediksi hasil & umur panen | D | Aktif (web) | Umur: MAE ±1,7 hari; hasil: Hybrid belum mengalahkan tebakan |
| [E13](#e13) | Hasil panen dengan cuaca biasa | D | Aktif (web) | Cuaca biasa mengalahkan Hybrid 32 dimensi |
| [E14](#e14) | Kenapa RF saja unggul | D | Aktif | Bukan karena kurang informasi; LSTM overfit & sulit menangkap interaksi |
| [E15](#e15) | LSTM prediksi cuaca, 10 kecamatan | E | Aktif | LSTM anomali ≈ klimatologi; cuaca 1 musim ke depan sulit dikalahkan rata-rata kalender |
| [E16](#e16) | LSTM prediksi varietas, 10 kecamatan | E | Aktif | Acc 72% (berjalan), sedikit di bawah tebakan "kebiasaan kecamatan" 73% |
| [E17](#e17) | RF prediksi varietas, 10 kecamatan | E | Aktif | Acc 74%, Top-3 93%; batas atas dengan cuaca sempurna hanya 77% |
| [E18](#e18) | Hybrid: prakiraan cuaca LSTM → RF | E | Aktif | Ringkas 2 parameter 74,8% ≈ batas atas; 5 parameter 72,8%; klimatologi sama/lebih baik |

Jalur: **A** = pipeline lama (label if-else, `pipelines/arsip_lama/`), **B** = cuaca harian Rahmat
(`pipelines/cuaca_harian/`), **C** = klasifikasi sesuai proposal (`pipelines/klasifikasi_proposal/`),
**D** = many-to-many varietas (`pipelines/varietas/`), **E** = dataset gabungan 10 kecamatan
(`pipelines/gabungan/`, data `data/raw/dummy_gabungan_10_kecamatan/`).

---

<a id="e01"></a>
## E01 — Audit hasil lama

- **Tujuan:** memeriksa apakah angka di log sebelum perbaikan layak dipakai untuk Bab IV.
- **Cara:** membaca kode dan log run 21 Nov 2026 (jalur A dan notebook Colab jalur B).
- **Hasil di log lama:** Hybrid 20 lokasi Acc 0,425 / F1 0,462 / Top-3 0,625; BiLSTM cuaca "akurasi WAPE 81,27%".
- **Masalah ditemukan:** data uji 2025 dipakai memilih model (BiLSTM); nilai aktual hujan dipotong sebelum dinilai
  (60 hari > 37,8 mm, maks 212 mm); tuning RF memakai pembagian acak/per lokasi; LSTM dan RF belajar dari label
  yang sama; label varietas berupa aturan if-else.
- **Kesimpulan:** angka lama tidak dipakai. Semua eksperimen berikutnya memakai pembagian data kronologis.
- **Folder:** `results/eksperimen/E01_audit_hasil_lama/` (13 run asli, termasuk impor Colab).
- **Status:** historis.

<a id="e02"></a>
## E02 — Model cuaca harian (BiLSTM) vs tebakan sederhana

- **Tujuan:** mengecek apakah BiLSTM cuaca Rahmat lebih baik dari tebakan tanpa model.
- **Cara:** Jan–Mar 2025, 5 lokasi, nilai aktual asli. Pembanding: persistence (besok = hari ini) dan
  klimatologi (rata-rata tanggal yang sama 2020–2024).
- **Perintah:** `python -m pipelines.analisis.e02_cuaca_vs_tebakan`
- **Hasil (MAE):**

| Variabel | BiLSTM | Persistence | Klimatologi |
|---|---|---|---|
| Curah hujan (mm) | 7,08 (R² −0,04) | 8,58 | 7,95 |
| Suhu rata-rata (°C) | 0,353 | 0,364 | 0,354 |
| Suhu maksimal (°C) | 0,664 | 0,875 | **0,657** |
| Suhu minimum (°C) | **0,413** | 0,469 | 0,538 |
| Kelembaban (%) | **2,16** | 2,51 | 2,89 |
| Radiasi | **2,97** | 3,61 | 3,20 |

  "Akurasi WAPE" bila hanya menebak rata-rata konstan: suhu 93–96%, kelembaban 95%. Tebak hujan/tidak:
  BiLSTM 72,7% = selalu tebak "hujan" 72,7%; besok = hari ini 82,9%.
- **Kesimpulan:** angka "81%" menyesatkan. Untuk suhu, BiLSTM tidak lebih baik dari rata-rata kalender;
  hujan harian praktis tidak bisa ditebak.
- **Folder:** `results/eksperimen/E02_cuaca_harian_vs_tebakan/hasil_analisis.txt`
- **Status:** aktif (perlu dicantumkan sebagai pembanding bila model cuaca dibahas).

<a id="e03"></a>
## E03 — Reproduksi pipeline lama

- **Tujuan:** apakah angka log lama bisa didapat ulang.
- **Hasil:** Baseline RF 20 lokasi identik (0,258 / 0,227 / 0,675). Hybrid 20 lokasi 0,367 (log: 0,425) karena
  beda versi torch/hardware; konsisten antar-run di komputer yang sama. 5 lokasi (11 kelas): Baseline 0,183,
  Hybrid 0,317, Hybrid tuned 0,300.
- **Kesimpulan:** satu kali run tidak cukup → eksperimen berikutnya memakai 5 seed.
- **Perintah:** `python -m pipelines.arsip_lama.train_lstm` lalu `python -m pipelines.arsip_lama.train_rf`
- **Status:** historis.

<a id="e04"></a>
## E04 — Cek dimensi embedding (PCA)

- **Hasil (jalur A, 5 lokasi):** 3 dari 32 dimensi selalu 0; 4 komponen PCA menjelaskan 99,7% variasi; porsi
  importance LSTM 81,7% vs porsi jumlah fitur 78%.
- **Kesimpulan:** 32 angka ≈ 4 informasi; LSTM tampak dominan karena jumlah kolomnya. Versi terkini ada di E14.
- **Status:** historis.

<a id="e05"></a>
## E05 — Pipeline sesuai proposal, 5 lokasi

- **Tujuan:** menjalankan rancangan Bab III proposal dengan evaluasi yang bersih.
- **Cara:** iklim bulanan, outlier IQR, Z-Score, input 12 bulan; train 2021–2023 (180), validasi 2024 (60),
  uji 2025 (60); LSTM 128→64→32 dilatih meramal iklim bulan depan; RF di-tuning per tahun; 5 seed.
  Detail: [02_metodologi.md](02_metodologi.md).
- **Perintah:** `LOKASI_AKTIF=L001,L002,L003,L004,L005 python -m pipelines.klasifikasi_proposal.train_hybrid_proposal`
  (atau `python run_all.py --hanya E05`)
- **Hasil (uji 2025, rata-rata ± std 5 seed):**

| Model | Acc | P (w) | R (w) | F1 (w) | F1 (m) | Top-3 |
|---|---|---|---|---|---|---|
| **Hybrid LSTM + RF** | 0,367 ± 0,039 | **0,476** | 0,367 | **0,405 ± 0,043** | **0,288** | **0,843 ± 0,019** |
| RF saja | 0,290 ± 0,022 | 0,156 | 0,290 | 0,194 ± 0,009 | 0,247 | 0,713 ± 0,025 |
| LSTM saja | **0,370** ± 0,062 | 0,283 | **0,370** | 0,308 ± 0,063 | 0,206 | 0,670 ± 0,036 |

- **Kesimpulan:** Hybrid > RF saja di 5/5 seed dan > LSTM saja di 4/5 seed (F1 w). Accuracy setara LSTM saja.
  Laporan lengkap (draf Bab IV): `results/eksperimen/E05_proposal_5_lokasi/20261124_205335_Hybrid_LSTM_RF_Proposal/laporan_hasil_bab4.md`.
- **Commit:** `0414b2f` · **Status:** dipakai untuk Bab IV.

<a id="e06"></a>
## E06 — Batas atas label dummy

- **Tujuan:** menjelaskan kenapa akurasi klasifikasi hanya ±36%.
- **Cara:** membandingkan beberapa cara menebak label pada uji 2025.
- **Perintah:** `python -m pipelines.analisis.e06_batas_label_dummy`
- **Hasil:**

| Cara menebak | 5 lokasi (asli) | 20 lokasi (bundle sekarang) |
|---|---|---|
| Aturan label pada iklim aktual bulan itu | 100% | 100% |
| Aturan label pada iklim bulan sebelumnya | 43% | 41% |
| Aturan label pada ramalan LSTM | 25% | 31% |
| Hybrid Top-1 / Top-3 (seed 42) | 33% / 85% | lihat E09 |

  Error ramalan hujan bulanan: median 73 mm (5 lokasi) / 80 mm (20 lokasi), lebih lebar dari jarak batas kelas
  (55–70 mm).
- **Kesimpulan:** label dummy ditentukan hujan bulan target; batas atas akurasi ±40–50%. Tebakan "sama dengan
  bulan lalu" perlu dicantumkan sebagai pembanding naif di Bab IV.
- **Status:** aktif.

<a id="e07"></a>
## E07 — Per bulan vs per musim tanam

- **Perintah:** `python -m pipelines.analisis.e07_bulan_vs_musim`
- **Hasil (5 lokasi):** variasi antar-tahun hujan per bulan 52%, per musim 17%. Lhoksukon: hujan Januari saja
  46–210 mm; total hujan MT I 996–1.433 mm. Sampel per musim: 55 (5 lokasi), ±220 (20 lokasi).
- **Kesimpulan:** rekomendasi per musim tanam lebih stabil dan sesuai cara petani menanam; butuh 20 lokasi
  dan label asli per musim.
- **Status:** aktif (bahan diskusi desain).

<a id="e08"></a>
## E08 — Fitur turunan data harian (cara B)

- **Cara:** sama dengan E05, ditambah 5 fitur per bulan dari data harian (hari hujan, hari hujan lebat ≥50 mm,
  hujan harian maks, deret kering terpanjang, hari panas).
- **Perintah:** `LOKASI_AKTIF=L001,L002,L003,L004,L005 python -m pipelines.klasifikasi_proposal.train_hybrid_harian`
- **Hasil (uji 2025, 5 seed):**

| Model | Acc | F1 (w) | F1 (m) | Top-3 |
|---|---|---|---|---|
| Hybrid tanpa fitur harian (E05) | 0,367 | **0,405** | **0,288** | 0,843 |
| Hybrid + fitur harian | 0,357 ± 0,048 | 0,376 ± 0,053 | 0,264 | **0,863** |
| LSTM saja + fitur harian | 0,387 | 0,311 | 0,214 | 0,710 |

- **Kesimpulan:** tidak ada peningkatan konsisten (F1 w naik hanya di 1/5 seed); ramalan iklim LSTM memburuk
  (MAE 0,44 → 0,48).
- **Commit:** `64239e8` · **Status:** ablation.

<a id="e09"></a>
## E09 — Pipeline sesuai proposal, 20 lokasi

- **Perintah:** `python -m pipelines.klasifikasi_proposal.train_hybrid_proposal` (config default = 20 lokasi)
- **Hasil (uji 2025: 240 sampel, 12 kelas, 5 seed):**

| Model | Acc | P (w) | F1 (w) | F1 (m) | Top-3 |
|---|---|---|---|---|---|
| **Hybrid LSTM + RF** | **0,367** ± 0,033 | **0,461** | **0,388** ± 0,022 | **0,332** ± 0,017 | **0,788** ± 0,053 |
| RF saja | 0,313 ± 0,016 | 0,215 | 0,243 ± 0,016 | 0,241 | 0,676 ± 0,014 |
| LSTM saja | 0,345 ± 0,034 | 0,204 | 0,246 ± 0,028 | 0,119 | 0,545 ± 0,034 |

- **Kesimpulan:** Hybrid terbaik di semua metrik. Epoch terbaik LSTM hanya 3–5 (5 lokasi: 14–28) karena 20 lokasi
  hanya punya 2 seri iklim unik. Model ini dipakai web sebagai Model 1.
- **Commit:** `9f95e9c` · **Status:** dipakai untuk Bab IV dan web.

<a id="e10"></a>
## E10 — RF skor kecocokan many-to-many

- **Tujuan:** memakai karakteristik varietas (Tujuan 2 proposal) dan menilai ke-25 varietas.
- **Cara:** data dummy lokasi × bulan tanam × varietas (30.000 baris); fitur = vektor LSTM (E09) + 9 tanah +
  8 varietas + 2 musim; target skor kecocokan 0–100; RF regresi; 3 konfigurasi; 5 seed.
- **Perintah:** `python -m pipelines.data.buat_data_dummy_varietas`, `python -m pipelines.data.buat_data_rf_varietas`,
  `python -m pipelines.varietas.train_rf_varietas`
- **Hasil (uji 2025):**

| Model | MAE | R² | MAE normal | R² normal | Spearman normal | Top-3 memuat terbaik (normal) | Komoditas tepat (normal) |
|---|---|---|---|---|---|---|---|
| Hybrid (LSTM + tanah + varietas) | 25,6 | −0,18 | 17,5 | −0,16 | 0,30 | 0,19 | 0,94 |
| **RF saja (rata-rata iklim)** | **23,3** | **0,01** | **14,4** | **0,24** | **0,51** | **0,27** | 0,93 |
| Tanpa iklim | 25,0 | −0,08 | 16,9 | −0,04 | 0,37 | 0,18 | 0,94 |

- **Kesimpulan:** RF saja mengungguli Hybrid. Hujan ekstrem Nov 2025 (782–801 mm) membuat R² semua model negatif.
  Model Hybrid tetap dipakai web sebagai Model 2 (pembahasan lanjut di E14).
- **Commit:** `9f95e9c` · **Status:** aktif (web).

<a id="e11"></a>
## E11 — LSTM harian untuk RF (5 epoch & 1 epoch)

- **Cara:** LSTM dilatih per hari (jendela 30 hari, ramal besok), vektor 32 harian dirata-rata per bulan; RF
  memakai rata-rata bulan t−1.
- **Perintah:** `python -m pipelines.varietas.train_lstm_harian --epoch 5|1 --out ...` lalu
  `buat_data_rf_varietas --lstm-harian ...` dan `train_rf_varietas --data-dir ... --label Harian|Harian1`
  (lihat `run_all.py`).
- **Hasil:** epoch terbaik di validasi = 1 (loss validasi naik sejak epoch 2). RF skor dengan LSTM harian:
  MAE normal 17,3, R² normal −0,09, Spearman normal 0,28 — setara LSTM bulanan, tetap kalah RF saja (0,51).
- **Commit:** `af47cda`, `328e2fc` · **Status:** ablation.

<a id="e12"></a>
## E12 — Prediksi hasil panen & umur panen aktual

- **Cara:** target `hasil_dummy_ton_ha` dan `umur_panen_aktual_dummy` (thermal time); pembanding tebakan tanpa
  model (potensi × rasio rata-rata; umur deskripsi).
- **Perintah:** `python -m pipelines.varietas.train_rf_hasil_umur` (dan `--data-dir data/processed/rf_varietas_harian1 --label Harian1`)
- **Hasil hasil panen (t/ha):**

| Model | MAE | R² | MAE normal | R² normal |
|---|---|---|---|---|
| Tebakan tanpa model | 1,93 | 0,25 | 1,19 | 0,70 |
| Hybrid, LSTM bulanan | 1,98 | 0,20 | 1,35 | 0,58 |
| Hybrid, LSTM harian 1 epoch | 1,91 | 0,25 | 1,31 | 0,62 |
| **RF saja** | **1,79** | **0,33** | **1,11** | **0,72** |

- **Hasil umur panen (hari):** tebakan (umur deskripsi) MAE 4,07; Hybrid bulanan 1,76 (R² 0,98); Hybrid harian
  1,77; tanpa iklim **1,74**; RF saja 2,07.
- **Kesimpulan:** umur panen tertebak hingga batas noise dummy (±2 hari) dan musim sudah cukup; hasil panen:
  Hybrid belum mengalahkan tebakan sederhana.
- **Commit:** `328e2fc` · **Status:** aktif (web).

<a id="e13"></a>
## E13 — Hasil panen dengan variabel cuaca biasa

- **Cara:** fitur cuaca biasa menggantikan vektor LSTM: C1 rata-rata 12 bulan; C2 + rata-rata 3 bulan; C3 +
  normal iklim masa tanam (dari tahun lain). Set dipilih dari MAE validasi.
- **Perintah:** `python -m pipelines.varietas.train_rf_hasil_cuaca`
- **Hasil (t/ha):**

| Set | MAE validasi | MAE uji | R² uji | MAE normal | R² normal |
|---|---|---|---|---|---|
| C1 rata-rata 12 bulan | 1,07 | 1,79 | 0,33 | **1,11** | **0,72** |
| **C2 + rata-rata 3 bulan** (dipilih) | **0,99** | **1,74** | **0,39** | 1,30 | 0,61 |
| C3 + normal iklim masa tanam | 1,02 | 1,81 | 0,35 | 1,25 | 0,65 |
| Acuan Hybrid 32 dimensi (E12) | – | 1,98 | 0,20 | 1,35 | 0,58 |

- **Kesimpulan:** beberapa angka cuaca yang jelas mengalahkan 32 angka abstrak. Web menampilkan keduanya
  berdampingan.
- **Commit:** `685ed3b` · **Status:** aktif (web).

<a id="e14"></a>
## E14 — Kenapa RF saja mengungguli Hybrid

- **Perintah:** `python -m pipelines.analisis.e14_isi_informasi_lstm`
- **Hasil (R² menebak iklim masa tanam pada 2025, Ridge | RF):**

| Fitur | Hujan masa tanam | Suhu masa tanam |
|---|---|---|
| Rata-rata iklim 12 bulan (6 fitur) | −0,08 / −0,37 | 0,89 / 0,78 |
| Vektor LSTM bulanan (32) | −0,03 / −0,07 | 0,92 / 0,97 |
| Vektor LSTM harian 1 epoch (32) | **0,17 / 0,16** | **0,97** / 0,94 |
| Rata-rata bulan kalender | 0,12 | 0,10 |

  3 komponen PCA menjelaskan 92–95% variasi vektor; hanya 240 pola iklim unik dari 1.200 lokasi-bulan.
- **Kesimpulan:** vektor LSTM tidak kekurangan informasi. RF saja unggul karena (1) pola iklim unik sedikit
  sehingga 32 fitur mudah dihafal, (2) interaksi iklim × kebutuhan varietas lebih mudah ditangkap dari satu kolom
  yang jelas, (3) data dummy dibangun dari rata-rata. Usulan lanjutan: beri RF keduanya, mampatkan vektor (PCA 4–8),
  latih LSTM meramal iklim 3–4 bulan, data iklim lebih detail.
- **Status:** aktif.

<a id="e15"></a>
## E15 — LSTM prediksi cuaca (10 kecamatan, 2016–2025)

- **Tujuan:** meramal parameter cuaca satu musim tanam ke depan, untuk nanti dipakai sebagai input RF (gabungan).
- **Cara:** input cuaca harian 90 hari (6 parameter + sin/cos hari + one-hot kecamatan), arsitektur proposal
  128→64→32, keluaran 6 blok × 30 hari × 6 parameter (hujan = jumlah per 30 hari, lainnya rata-rata).
  Dua varian: *langsung* dan *anomali* (klimatologi + koreksi LSTM); dipilih di validasi. Train: ramalan yang
  berakhir ≤ Sep 2023; val: Okt 2023–Sep 2024; test: awal ramalan Okt 2024–Jul 2025 (2.780 ramalan). 3 seed.
- **Perintah:** `python -m pipelines.gabungan.e15_lstm_cuaca`
- **Hasil (MAE test, rata-rata 6 blok):**

  | Parameter | LSTM langsung | LSTM anomali | Klimatologi | Persistence |
  |---|---|---|---|---|
  | Curah hujan (mm/30 hari) | 43,2 | **40,9** | 41,3 | 90,6 |
  | Suhu rata-rata (°C) | 0,35 | 0,36 | **0,34** | 0,72 |
  | Suhu maks (°C) | 0,47 | 0,47 | **0,45** | 1,08 |
  | Suhu min (°C) | 0,26 | 0,29 | **0,25** | 0,49 |
  | Kelembaban (%) | 1,98 | **1,79** | 1,87 | 3,46 |
  | Penyinaran (jam/hari) | 0,65 | **0,57** | 0,59 | 1,35 |

- **Kesimpulan:** varian anomali (terpilih) setara klimatologi: sedikit lebih baik untuk hujan, kelembaban,
  penyinaran; sedikit lebih buruk untuk suhu. Prakiraan di setiap awal musim disimpan di
  `data/processed/gabungan/prakiraan_musim_lstm.csv` untuk tahap gabungan LSTM + RF.
- **Folder:** `results/eksperimen/E15_lstm_cuaca/`
- **Status:** aktif.

<a id="e16"></a>
## E16 — LSTM prediksi varietas per kecamatan & musim

- **Tujuan:** memprediksi varietas unggulan untuk kecamatan X pada musim tanam Y, sebelum musim dimulai.
- **Cara:** input urutan 90 hari sebelum musim × 20 kolom (cuaca harian + tanah + jenis musim), arsitektur
  proposal, augmentasi geser jendela 0–28 hari (train saja), early stopping di validasi lalu dilatih ulang di
  train+val. 5 seed. Evaluasi: test utama (MT I 2024/2025 + MT II 2025, n = 20) dan **evaluasi berjalan**
  2020–2025 (tiap tahun diuji dengan model yang hanya melihat tahun sebelumnya, n = 120).
- **Perintah:** `python -m pipelines.gabungan.e16_lstm_varietas`
- **Hasil:** lihat tabel gabungan di E17.
- **Kesimpulan:** LSTM belum mengalahkan tebakan "varietas yang biasa menang di kecamatan & musim itu"; antar-seed
  cukup bervariasi (sd Acc 0,02–0,05).
- **Folder:** `results/eksperimen/E16_lstm_varietas/`
- **Status:** aktif.

<a id="e17"></a>
## E17 — Random Forest prediksi varietas per kecamatan & musim

- **Tujuan:** sama dengan E16, memakai Random Forest.
- **Cara:** ringkasan cuaca 90 hari sebelum musim (rata-rata, sd, min, maks, 3 blok 30 hari, total & hari hujan)
  + tanah + jenis musim. Tuning 16 kombinasi di validasi, dilatih ulang di train+val, 5 seed. Pembanding:
  RF tanpa cuaca, dan **batas atas** RF yang diberi cuaca AKTUAL selama musim (bocor, hanya diagnostik).
- **Perintah:** `python -m pipelines.gabungan.e17_rf_varietas`
- **Hasil evaluasi berjalan 2020–2025 (n = 120, rata-rata 5 seed):**

  | Model | Acc | F1 (m) | F1 (w) | Top-3 | Komoditas tepat |
  |---|---|---|---|---|---|
  | Mayoritas global | 0,600 | 0,083 | 0,450 | 0,775 | 0,825 |
  | Mayoritas per kecamatan | 0,700 | 0,285 | 0,635 | 0,942 | 0,858 |
  | Mayoritas per kecamatan & jenis musim | 0,733 | 0,448 | 0,710 | 0,900 | 0,867 |
  | E16 LSTM | 0,722 | 0,404 | 0,689 | 0,898 | **0,873** |
  | **E17 RF** | **0,742** | **0,462** | 0,709 | 0,930 | 0,863 |
  | RF tanpa cuaca | 0,683 | 0,445 | 0,685 | 0,933 | 0,825 |
  | Batas atas: RF + cuaca aktual musim (bocor) | 0,767 | 0,442 | 0,718 | 0,958 | 0,888 |

  Test utama (n = 20): RF 0,80; LSTM 0,77; mayoritas per kecamatan & musim 0,85 — selisih 1 sampel = 5%,
  jadi evaluasi berjalan yang dipakai sebagai acuan.
- **Kesimpulan:** label dummy ini sebagian besar ditentukan kecamatan (adopsi varietas & tanah). Cuaca
  sebelum musim menaikkan RF dari 68% ke 74%; bahkan cuaca musim yang diketahui sempurna hanya memberi 77%.
  Artinya RF gabungan dengan prakiraan LSTM (E15) paling banyak bisa menambah ±2–3 poin akurasi.
- **Folder:** `results/eksperimen/E17_rf_varietas/`
- **Status:** aktif.

<a id="e18"></a>
## E18 — Hybrid: prakiraan parameter cuaca LSTM sebagai input Random Forest

- **Tujuan:** menguji apakah parameter cuaca musim yang diramal LSTM (E15) menaikkan akurasi RF (E17).
- **Cara:** prakiraan **pseudo-real-time**: untuk tiap awal musim Apr 2017 – Apr 2025 (17 kali) LSTM varian
  anomali dilatih ulang hanya dengan data sebelum tanggal itu, lalu meramal 6 blok × 30 hari. Klimatologi juga
  hanya dari data sebelumnya. Ramalan diringkas jadi parameter musim (hujan bulanan, suhu, kelembaban,
  penyinaran, kering_akhir, hujan tiap blok) dan ditambahkan ke fitur E17. Musim MT II 2016 & MT I 2016/2017
  tidak dipakai (belum ada 1 tahun riwayat), jadi RF dasar dihitung ulang pada musim yang sama.
- **Perintah:** `python -m pipelines.gabungan.e18_hybrid_lstm_rf` (prakiraan disimpan di
  `data/processed/gabungan/prakiraan_realtime.csv`; `--ulang` untuk melatih ulang 17 LSTM, ±4 menit).
- **Kualitas prakiraan musim (170 kecamatan-musim):** MAE hujan bulanan LSTM 27,4 vs klimatologi 27,3 mm;
  korelasi dengan aktual 0,78 vs 0,77; kelembaban & penyinaran LSTM lebih buruk. Epoch terbaik sering 1–2:
  LSTM hampir tidak menemukan pola di luar rata-rata kalender.
- **Hasil evaluasi berjalan 2020–2025 (n = 120, rata-rata 5 seed):**

  | Model | Acc | F1 (m) | F1 (w) | Top-3 |
  |---|---|---|---|---|
  | Mayoritas per kecamatan & jenis musim | 0,733 | 0,464 | 0,717 | 0,900 |
  | RF dasar (fitur E17) | 0,738 | 0,355 | 0,684 | 0,913 |
  | RF + klimatologi (11 parameter) | 0,713 | 0,369 | 0,681 | 0,912 |
  | Hybrid: RF + LSTM (11 parameter) | 0,708 | 0,323 | 0,669 | 0,910 |
  | RF + klimatologi 5 ringkasan musim | 0,748 | **0,449** | **0,713** | 0,912 |
  | Hybrid 5: RF + LSTM 5 ringkasan musim | 0,728 | 0,363 | 0,677 | 0,917 |
  | RF + klimatologi ringkas (2 parameter) | **0,752** | 0,420 | 0,701 | 0,913 |
  | **Hybrid ringkas: RF + LSTM (2 parameter)** | 0,748 | **0,434** | **0,707** | 0,917 |
  | Batas atas: RF + cuaca aktual musim | 0,753 | 0,386 | 0,697 | 0,923 |

  Test utama (n = 20): Hybrid 5 Acc 0,86 / F1 (m) 0,586; Hybrid ringkas 0,85 / 0,698; RF dasar 0,84 / 0,584.
  Di test utama Hybrid 5 tertinggi, tapi di evaluasi berjalan (6× lebih banyak sampel) ia di bawah RF dasar.
- **Kesimpulan:** menambah 11 parameter prakiraan justru menurunkan akurasi (terlalu banyak fitur
  berisik untuk ±150 sampel). Versi ringkas (hujan musim + kering_akhir) menaikkan RF ±1 poin Acc dan ±8 poin
  F1 macro, hampir menyamai batas atas. Versi 5 ringkasan musim (tanpa hujan per blok) turun lagi ke 72,8%:
  kelembaban & penyinaran adalah parameter yang paling meleset diramal LSTM (lebih buruk dari klimatologi) dan
  tidak dipakai rumus label, sehingga hanya menambah noise; versi klimatologinya 74,8%. Namun klimatologi ringkas memberi hasil yang sama, jadi keuntungan itu
  datang dari memberi tahu RF "musim seperti apa yang biasanya terjadi", bukan dari kemampuan LSTM meramal.
  Selisih 1 poin ≈ 1 dari 120 sampel, belum bermakna secara statistik.
- **Folder:** `results/eksperimen/E18_hybrid_lstm_rf/`
- **Status:** aktif.

## Status reproduksi (diuji 27 Nov 2026)

`python run_all.py` dijalankan penuh dari struktur repo baru (19 langkah, 44,9 menit, tanpa error) dan hasilnya
dibandingkan dengan folder run di `results/eksperimen/`:

| Eksperimen | Hasil jalan ulang |
|---|---|
| E02, E05, E07, E08, E09, E12 (4 run), E13, E14 | Identik (selisih 0) |
| E06 | Angka identik; hanya nomor run bundle yang berbeda |
| E11 (1 epoch) | Identik |
| E10, E11 (5 epoch) | MAE, R², Spearman identik; Top-1/Top-3/irisan berbeda ≤ 1,4 poin persen karena run asli dibuat sebelum pemecah skor seri dijadikan stabil (commit `ebda3d4`). Angka E10 di katalog sudah memakai versi stabil |

Model di `models/` saat ini berasal dari jalan ulang tersebut.

---

## Cara menambah eksperimen baru

1. Ambil kode berikutnya (E15, …) dan tambahkan baris di tabel Ringkasan.
2. Commit kode **sebelum** menjalankan, agar log mencatat commit yang bersih.
3. Jalankan dengan kode eksperimen: `EKSPERIMEN=E15_nama_singkat python -m pipelines....`
   (hasil otomatis masuk `results/eksperimen/E15_nama_singkat/`).
4. Tambahkan langkahnya ke `run_all.py` dan entri lengkap di katalog ini.
