# Laporan

| File | Isi |
|---|---|
| `Ringkasan_Eksperimen_Hybrid.docx` | Ringkasan E01–E14 dalam format Word (tujuan, cara, hasil, kesimpulan; E05 lengkap per metrik, per seed, per varietas) |
| `buat_laporan_word.js` | Script pembuat file Word di atas |
| `Ringkasan_Hasil_Penelitian_10_Kecamatan.pdf` / `.docx` | Ringkasan 6 halaman hasil 4 model (Model 1 LSTM Cuaca, Model 2 LSTM Varietas, Model 3 Random Forest, Model 4 Hybrid) |
| `Laporan_Lengkap_Hasil_Penelitian_10_Kecamatan.pdf` / `.docx` | Ringkasan + lampiran teknis A–L: data lengkap, rumus label, fitur, pengaturan pelatihan, uji signifikansi, per varietas, per tahun, per kecamatan |
| `buat_ringkasan_pdf.py`, `buat_ringkasan_docx.py`, `lampiran_teknis.py`, `ringkasan_pdf.css` | Pembuat keempat file di atas (angka dibaca dari `results/eksperimen/`) |

Membuat ulang (perlu Node.js):

```bash
npm install docx@9.5.1
# Pratinjau tanpa Microsoft Word: D:WordCraftwordcraft-cli.exe render <file.docx> hal1.png --page 1
node docs/laporan/buat_laporan_word.js docs/laporan/Ringkasan_Eksperimen_Hybrid.docx
```

Angka di script ini disalin dari `docs/03_katalog_eksperimen.md`; bila katalog berubah, perbarui script lalu jalankan ulang.
Laporan draf Bab IV yang dibuat otomatis per run ada di `results/eksperimen/E05_*/…/laporan_hasil_bab4.md` dan `E09_*`.

Ringkasan dan laporan lengkap 10 kecamatan (PDF lewat Chrome headless, Word lewat python-docx):

```bash
python -m pipelines.gabungan.analisis_lanjutan   # sekali, ±25 menit: uji signifikansi & prediksi per sampel
python docs/laporan/buat_ringkasan_pdf.py
python docs/laporan/buat_ringkasan_docx.py
```
