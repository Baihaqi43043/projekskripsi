# E15 - LSTM prediksi cuaca (10 kecamatan)

Input 90 hari -> ramalan 6 blok x 30 hari ("LSTM anomali" = klimatologi + koreksi LSTM). Test: awal ramalan Okt 2024 - Jul 2025 (2780 ramalan). Rata-rata 3 seed.

## MAE rata-rata 6 blok (test)

|  | satuan | LSTM langsung | LSTM anomali | Klimatologi | Persistence | LSTM langsung sd_seed | LSTM langsung vs klim % | LSTM anomali sd_seed | LSTM anomali vs klim % |
|---|---|---|---|---|---|---|---|---|---|
| curah_hujan | mm/30 hari | 43.194 | 40.925 | 41.316 | 90.638 | 1.304 | -4.545 | 0.843 | 0.947 |
| suhu_rata_rata | °C | 0.353 | 0.364 | 0.339 | 0.716 | 0.018 | -4.110 | 0.010 | -7.262 |
| suhu_maksimal | °C | 0.472 | 0.474 | 0.454 | 1.080 | 0.035 | -3.969 | 0.013 | -4.427 |
| suhu_minimum | °C | 0.258 | 0.289 | 0.251 | 0.491 | 0.012 | -2.732 | 0.009 | -15.251 |
| kelembaban_rata_rata | % | 1.977 | 1.791 | 1.868 | 3.464 | 0.057 | -5.875 | 0.021 | 4.075 |
| lama_penyinaran | jam/hari | 0.646 | 0.571 | 0.593 | 1.353 | 0.017 | -9.009 | 0.003 | 3.688 |

## MAE per blok, LSTM (test)

|  | blok1 | blok2 | blok3 | blok4 | blok5 | blok6 | rata2 |
|---|---|---|---|---|---|---|---|
| curah_hujan | 51.551 | 39.948 | 35.117 | 34.948 | 39.441 | 44.547 | 40.925 |
| suhu_rata_rata | 0.343 | 0.341 | 0.366 | 0.372 | 0.393 | 0.368 | 0.364 |
| suhu_maksimal | 0.416 | 0.410 | 0.469 | 0.495 | 0.534 | 0.518 | 0.474 |
| suhu_minimum | 0.318 | 0.314 | 0.296 | 0.274 | 0.285 | 0.248 | 0.289 |
| kelembaban_rata_rata | 1.418 | 1.601 | 1.795 | 1.960 | 2.027 | 1.948 | 1.791 |
| lama_penyinaran | 0.640 | 0.541 | 0.516 | 0.583 | 0.562 | 0.585 | 0.571 |

## MAE parameter musim di awal musim test (MT I 2024/2025, MT II 2025)

|  | LSTM anomali | Klimatologi |
|---|---|---|
| hujan_bulanan_musim | 14.573 | 11.573 |
| suhu_musim | 0.263 | 0.190 |
| kelembaban_musim | 0.855 | 0.904 |
| penyinaran_musim | 0.107 | 0.153 |
| kering_akhir | 0.159 | 0.150 |
