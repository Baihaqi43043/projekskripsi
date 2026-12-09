# E18 - Hybrid: prakiraan parameter cuaca LSTM + Random Forest

Prakiraan LSTM pseudo-real-time (dilatih ulang tiap awal musim dengan data sebelumnya saja). Musim MT II 2017 .. MT II 2025. RF rata-rata 5 seed.

## Kualitas prakiraan parameter musim

| parameter musim (n=170) | MAE LSTM | MAE klimatologi | korelasi LSTM-aktual | korelasi klim-aktual |
|---|---|---|---|---|
| hujan_bulanan_musim | 27.372 | 27.309 | 0.776 | 0.768 |
| suhu_musim | 0.295 | 0.282 | 0.864 | 0.857 |
| kelembaban_musim | 1.103 | 0.986 | 0.804 | 0.832 |
| penyinaran_musim | 0.501 | 0.395 | 0.569 | 0.673 |
| kering_akhir | 0.133 | 0.134 | 0.695 | 0.669 |

## Test utama

| model (test utama: MT I 2024/2025 + MT II 2025, n=20) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.700 | 0.137 | 0.576 | 0.800 | 0.850 |
| Mayoritas per kecamatan | 0.800 | 0.371 | 0.783 | 1.000 | 0.900 |
| Mayoritas per kecamatan & jenis musim | 0.800 | 0.692 | 0.842 | 1.000 | 0.900 |
| RF dasar (= E17: cuaca 90 hari + tanah + musim) | 0.840 | 0.584 | 0.831 | 0.980 | 0.950 |
| RF dasar (= E17: cuaca 90 hari + tanah + musim) (sd antar seed) | 0.020 | 0.057 | 0.023 | 0.024 | 0.000 |
| RF + parameter musim klimatologi | 0.800 | 0.551 | 0.800 | 1.000 | 0.950 |
| RF + parameter musim klimatologi (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Hybrid: RF + parameter musim prakiraan LSTM | 0.800 | 0.551 | 0.800 | 1.000 | 0.950 |
| Hybrid: RF + parameter musim prakiraan LSTM (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| RF + klimatologi 5 ringkasan musim | 0.810 | 0.552 | 0.806 | 1.000 | 0.950 |
| RF + klimatologi 5 ringkasan musim (sd antar seed) | 0.020 | 0.002 | 0.011 | 0.000 | 0.000 |
| Hybrid 5: RF + LSTM 5 ringkasan musim | 0.860 | 0.586 | 0.842 | 1.000 | 0.950 |
| Hybrid 5: RF + LSTM 5 ringkasan musim (sd antar seed) | 0.020 | 0.059 | 0.029 | 0.000 | 0.000 |
| RF + klimatologi ringkas (hujan, kering_akhir) | 0.850 | 0.585 | 0.837 | 0.980 | 0.950 |
| RF + klimatologi ringkas (hujan, kering_akhir) (sd antar seed) | 0.000 | 0.057 | 0.018 | 0.024 | 0.000 |
| Hybrid ringkas: RF + LSTM (hujan, kering_akhir) | 0.850 | 0.698 | 0.872 | 1.000 | 0.950 |
| Hybrid ringkas: RF + LSTM (hujan, kering_akhir) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) | 0.850 | 0.557 | 0.828 | 1.000 | 0.950 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) (sd antar seed) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Evaluasi berjalan 2020-2025

| model (evaluasi berjalan 2020-2025, n=120) | accuracy | f1_macro | f1_weighted | top3_accuracy | komoditas_tepat |
|---|---|---|---|---|---|
| Mayoritas global (selalu varietas terbanyak) | 0.600 | 0.083 | 0.450 | 0.775 | 0.825 |
| Mayoritas per kecamatan | 0.675 | 0.286 | 0.625 | 0.942 | 0.850 |
| Mayoritas per kecamatan & jenis musim | 0.733 | 0.464 | 0.717 | 0.900 | 0.867 |
| RF dasar (= E17: cuaca 90 hari + tanah + musim) | 0.738 | 0.355 | 0.684 | 0.913 | 0.862 |
| RF dasar (= E17: cuaca 90 hari + tanah + musim) (sd antar seed) | 0.008 | 0.011 | 0.009 | 0.004 | 0.004 |
| RF + parameter musim klimatologi | 0.713 | 0.369 | 0.681 | 0.912 | 0.850 |
| RF + parameter musim klimatologi (sd antar seed) | 0.004 | 0.005 | 0.003 | 0.004 | 0.005 |
| Hybrid: RF + parameter musim prakiraan LSTM | 0.708 | 0.323 | 0.669 | 0.910 | 0.848 |
| Hybrid: RF + parameter musim prakiraan LSTM (sd antar seed) | 0.007 | 0.029 | 0.006 | 0.006 | 0.010 |
| RF + klimatologi 5 ringkasan musim | 0.748 | 0.449 | 0.713 | 0.912 | 0.865 |
| RF + klimatologi 5 ringkasan musim (sd antar seed) | 0.010 | 0.014 | 0.009 | 0.004 | 0.006 |
| Hybrid 5: RF + LSTM 5 ringkasan musim | 0.728 | 0.363 | 0.677 | 0.917 | 0.857 |
| Hybrid 5: RF + LSTM 5 ringkasan musim (sd antar seed) | 0.011 | 0.017 | 0.011 | 0.000 | 0.003 |
| RF + klimatologi ringkas (hujan, kering_akhir) | 0.752 | 0.420 | 0.701 | 0.913 | 0.875 |
| RF + klimatologi ringkas (hujan, kering_akhir) (sd antar seed) | 0.003 | 0.013 | 0.006 | 0.004 | 0.000 |
| Hybrid ringkas: RF + LSTM (hujan, kering_akhir) | 0.748 | 0.434 | 0.707 | 0.917 | 0.870 |
| Hybrid ringkas: RF + LSTM (hujan, kering_akhir) (sd antar seed) | 0.006 | 0.016 | 0.006 | 0.000 | 0.008 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) | 0.753 | 0.386 | 0.697 | 0.923 | 0.873 |
| Batas atas: RF + cuaca AKTUAL musim (bocor) (sd antar seed) | 0.007 | 0.006 | 0.006 | 0.003 | 0.003 |

## Akurasi per tahun uji

| tahun uji (accuracy) | Mayoritas global (selalu varietas terbanyak) | Mayoritas per kecamatan | Mayoritas per kecamatan & jenis musim | RF dasar (= E17: cuaca 90 hari + tanah + musim) | RF + parameter musim klimatologi | Hybrid: RF + parameter musim prakiraan LSTM | RF + klimatologi 5 ringkasan musim | Hybrid 5: RF + LSTM 5 ringkasan musim | RF + klimatologi ringkas (hujan, kering_akhir) | Hybrid ringkas: RF + LSTM (hujan, kering_akhir) | Batas atas: RF + cuaca AKTUAL musim (bocor) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uji 2019/2020 | 0.450 | 0.450 | 0.550 | 0.560 | 0.600 | 0.510 | 0.550 | 0.550 | 0.560 | 0.540 | 0.550 |
| uji 2020/2021 | 0.700 | 0.800 | 0.800 | 0.850 | 0.820 | 0.750 | 0.840 | 0.780 | 0.800 | 0.810 | 0.850 |
| uji 2021/2022 | 0.700 | 0.750 | 0.850 | 0.830 | 0.890 | 0.840 | 0.890 | 0.860 | 0.900 | 0.890 | 0.920 |
| uji 2022/2023 | 0.400 | 0.500 | 0.700 | 0.600 | 0.600 | 0.610 | 0.700 | 0.600 | 0.650 | 0.650 | 0.600 |
| uji 2023/2024 | 0.650 | 0.750 | 0.700 | 0.750 | 0.570 | 0.740 | 0.700 | 0.720 | 0.750 | 0.750 | 0.750 |
| uji 2024/2025 | 0.700 | 0.800 | 0.800 | 0.840 | 0.800 | 0.800 | 0.810 | 0.860 | 0.850 | 0.850 | 0.850 |

## Kepentingan fitur Hybrid per kelompok

|  | importance |
|---|---|
| cuaca 90 hari | 0.466 |
| musim | 0.001 |
| prakiraan LSTM | 0.167 |
| tanah | 0.366 |
