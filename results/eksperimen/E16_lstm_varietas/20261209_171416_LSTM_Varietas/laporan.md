# E16 - LSTM prediksi varietas per kecamatan & musim

Input urutan 90 hari x 20 kolom (cuaca harian + tanah + jenis musim), arsitektur proposal 128-64-32, rata-rata 5 seed.

## Test utama

| model (test utama: MT I 2024/2025 + MT II 2025, n=20) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.700 | 0.137 | 0.576 | 0.800 | 0.850 |
| Mayoritas per kecamatan | 0.800 | 0.371 | 0.783 | 1.000 | 0.900 |
| Mayoritas per kecamatan & jenis musim | 0.850 | 0.698 | 0.872 | 1.000 | 0.950 |
| LSTM (cuaca harian 90 hari sebelum + tanah + musim) | 0.770 | 0.459 | 0.763 | 0.940 | 0.900 |
| LSTM (cuaca harian 90 hari sebelum + tanah + musim) (sd antar seed) | 0.051 | 0.132 | 0.050 | 0.049 | 0.000 |

## Evaluasi berjalan 2020-2025 (lebih andal)

| model (evaluasi berjalan 2020-2025, n=120) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.600 | 0.083 | 0.450 | 0.775 | 0.825 |
| Mayoritas per kecamatan | 0.700 | 0.285 | 0.635 | 0.942 | 0.858 |
| Mayoritas per kecamatan & jenis musim | 0.733 | 0.448 | 0.710 | 0.900 | 0.867 |
| LSTM (cuaca harian 90 hari sebelum + tanah + musim) | 0.722 | 0.404 | 0.689 | 0.898 | 0.873 |
| LSTM (cuaca harian 90 hari sebelum + tanah + musim) (sd antar seed) | 0.019 | 0.040 | 0.021 | 0.016 | 0.010 |

## Akurasi per tahun uji

| tahun uji (accuracy) | Mayoritas global (selalu varietas terbanyak) | Mayoritas per kecamatan | Mayoritas per kecamatan & jenis musim | LSTM (cuaca harian 90 hari sebelum + tanah + musim) |
|---|---|---|---|---|
| uji 2019/2020 | 0.450 | 0.500 | 0.550 | 0.560 |
| uji 2020/2021 | 0.700 | 0.800 | 0.800 | 0.780 |
| uji 2021/2022 | 0.700 | 0.850 | 0.900 | 0.880 |
| uji 2022/2023 | 0.400 | 0.500 | 0.650 | 0.630 |
| uji 2023/2024 | 0.650 | 0.750 | 0.650 | 0.710 |
| uji 2024/2025 | 0.700 | 0.800 | 0.850 | 0.770 |
