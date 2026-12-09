"""Tarik data cuaca 10 kecamatan (5 kabupaten di Aceh) selama 10 tahun dari NASA POWER.

Sumber   : NASA POWER Daily API (community AG), lalu diagregasi per bulan dengan aturan yang sama
           seperti data lama (src/data/data_fetcher.py): curah hujan dijumlah, variabel lain dirata-rata.
Koordinat: titik tengah batas kecamatan dari OpenStreetMap (Nominatim), diambil 9 Des 2026.
           "Idi Cut" pada permintaan = Kecamatan Darul Aman (ibu kotanya Idi Cut).
Periode  : 1 Jan 2016 - 31 Des 2025.

Output (data/raw/cuaca_10_kecamatan/):
  lokasi.csv               id_lokasi, kecamatan, kabupaten, lintang, bujur, catatan
  agroklimat_bulanan.csv   id_lokasi,tahun,bulan,curah_hujan,suhu_rata_rata,suhu_maksimal,suhu_minimum,
                           kelembaban_rata_rata,lama_penyinaran
  agroklimat_harian.csv    kolom yang sama + tanggal (sebelum diagregasi)

Jalankan: python -m pipelines.data.fetch_cuaca_kecamatan
"""

from __future__ import annotations

import os
import time

import pandas as pd

from src.data.data_fetcher import aggregate_daily_to_monthly, fetch_nasa_power_daily

OUT_DIR = "data/raw/cuaca_10_kecamatan"
MULAI, AKHIR = "20160101", "20251231"

# (id, kecamatan, kabupaten, lintang, bujur, catatan)
LOKASI = [
    ("K01", "Lhoksukon", "Aceh Utara", 5.0284, 97.3408, ""),
    ("K02", "Dewantara", "Aceh Utara", 5.2354, 97.0181, ""),
    ("K03", "Peureulak Timur", "Aceh Timur", 4.7307, 97.8903, ""),
    ("K04", "Darul Aman", "Aceh Timur", 4.9683, 97.6978, "ibu kota kecamatan: Idi Cut"),
    ("K05", "Peusangan", "Bireuen", 5.1960, 96.7778, ""),
    ("K06", "Samalanga", "Bireuen", 5.0858, 96.3760, ""),
    ("K07", "Bandar Baru", "Pidie Jaya", 5.1890, 96.0852, ""),
    ("K08", "Meureudu", "Pidie Jaya", 5.2265, 96.2424, "titik KUA Kecamatan Meureudu (batas kecamatan tidak ada di OSM)"),
    ("K09", "Indrapuri", "Aceh Besar", 5.4173, 95.4490, ""),
    ("K10", "Kota Jantho", "Aceh Besar", 5.1877, 95.7155, ""),
]
KOLOM_BULANAN = ["id_lokasi", "tahun", "bulan", "curah_hujan", "suhu_rata_rata", "suhu_maksimal", "suhu_minimum",
                 "kelembaban_rata_rata", "lama_penyinaran"]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    harian, bulanan = [], []
    for lid, kec, kab, lat, lon, _ in LOKASI:
        for coba in range(1, 4):
            try:
                print(f"NASA POWER {lid} {kec} ({kab}) [{lat}, {lon}] percobaan {coba}...")
                d = fetch_nasa_power_daily(lat=lat, lon=lon, start_date=MULAI, end_date=AKHIR, id_lokasi=lid)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  gagal: {exc}")
                time.sleep(3)
        else:
            raise RuntimeError(f"Gagal mengambil data {lid} {kec}")
        harian.append(d)
        bulanan.append(aggregate_daily_to_monthly(d, id_lokasi=lid))
        time.sleep(1)

    h = pd.concat(harian, ignore_index=True)
    b = pd.concat(bulanan, ignore_index=True)[KOLOM_BULANAN]
    num = KOLOM_BULANAN[3:]
    b[num] = b[num].round(2)
    pd.DataFrame(LOKASI, columns=["id_lokasi", "kecamatan", "kabupaten", "lintang", "bujur", "catatan"]).to_csv(
        os.path.join(OUT_DIR, "lokasi.csv"), index=False)
    b.to_csv(os.path.join(OUT_DIR, "agroklimat_bulanan.csv"), index=False)
    h.to_csv(os.path.join(OUT_DIR, "agroklimat_harian.csv"), index=False)
    print(f"[OK] bulanan {len(b)} baris, harian {len(h)} baris -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
