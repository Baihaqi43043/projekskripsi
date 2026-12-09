# E17 - Random Forest prediksi varietas per kecamatan & musim

Input: cuaca 90 hari SEBELUM musim + tanah + jenis musim. Tuning di validasi, model akhir dilatih ulang di train+val, rata-rata 5 seed.

## Test utama

| model (test utama: MT I 2024/2025 + MT II 2025, n=20) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.700 | 0.137 | 0.576 | 0.800 | 0.850 |
| Mayoritas per kecamatan | 0.800 | 0.371 | 0.783 | 1.000 | 0.900 |
| Mayoritas per kecamatan & jenis musim | 0.850 | 0.698 | 0.872 | 1.000 | 0.950 |
| RF (cuaca 90 hari sebelum + tanah + musim) | 0.800 | 0.551 | 0.800 | 0.990 | 0.950 |
| RF (cuaca 90 hari sebelum + tanah + musim) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.020 | 0.000 |
| RF (tanah + musim saja, tanpa cuaca) | 0.850 | 0.698 | 0.872 | 1.000 | 0.950 |
| RF (tanah + musim saja, tanpa cuaca) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) | 0.800 | 0.551 | 0.800 | 0.990 | 0.950 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.020 | 0.000 |

## Evaluasi berjalan 2020-2025 (lebih andal)

| model (evaluasi berjalan 2020-2025, n=120) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.600 | 0.083 | 0.450 | 0.775 | 0.825 |
| Mayoritas per kecamatan | 0.700 | 0.285 | 0.635 | 0.942 | 0.858 |
| Mayoritas per kecamatan & jenis musim | 0.733 | 0.448 | 0.710 | 0.900 | 0.867 |
| RF (cuaca 90 hari sebelum + tanah + musim) | 0.742 | 0.462 | 0.709 | 0.930 | 0.863 |
| RF (cuaca 90 hari sebelum + tanah + musim) (sd antar seed) | 0.005 | 0.018 | 0.008 | 0.008 | 0.004 |
| RF (tanah + musim saja, tanpa cuaca) | 0.683 | 0.445 | 0.685 | 0.933 | 0.825 |
| RF (tanah + musim saja, tanpa cuaca) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.007 | 0.000 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) | 0.767 | 0.442 | 0.718 | 0.958 | 0.888 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) (sd antar seed) | 0.005 | 0.024 | 0.007 | 0.009 | 0.004 |

## Akurasi per tahun uji

| tahun uji (accuracy) | Mayoritas global (selalu varietas terbanyak) | Mayoritas per kecamatan | Mayoritas per kecamatan & jenis musim | RF (cuaca 90 hari sebelum + tanah + musim) | RF (tanah + musim saja, tanpa cuaca) | Batas atas: RF + cuaca AKTUAL musim (bocor) |
|---|---|---|---|---|---|---|
| uji 2019/2020 | 0.450 | 0.500 | 0.550 | 0.550 | 0.550 | 0.590 |
| uji 2020/2021 | 0.700 | 0.800 | 0.800 | 0.830 | 0.650 | 0.830 |
| uji 2021/2022 | 0.700 | 0.850 | 0.900 | 0.890 | 0.900 | 0.950 |
| uji 2022/2023 | 0.400 | 0.500 | 0.650 | 0.680 | 0.650 | 0.630 |
| uji 2023/2024 | 0.650 | 0.750 | 0.650 | 0.700 | 0.500 | 0.800 |
| uji 2024/2025 | 0.700 | 0.800 | 0.850 | 0.800 | 0.850 | 0.800 |

## Kepentingan fitur per kelompok (split utama)

|  | importance |
|---|---|
| cuaca 90 hari | 0.665 |
| musim | 0.002 |
| tanah | 0.333 |

## 10 fitur terpenting

|  | importance |
|---|---|
| t_nitrogen_mg_kg | 0.0750 |
| t_kalium_mg_kg | 0.0702 |
| t_ph_tanah | 0.0459 |
| t_elevasi_mdpl | 0.0399 |
| c_suhu_minimum_blok1 | 0.0296 |
| c_suhu_minimum_std | 0.0295 |
| t_fosfor_mg_kg | 0.0291 |
| t_karbon_organik_persen | 0.0286 |
| c_suhu_minimum_blok2 | 0.0272 |
| c_suhu_minimum_min | 0.0269 |
