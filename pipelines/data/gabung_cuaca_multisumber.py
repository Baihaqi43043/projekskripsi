"""Gabungkan data cuaca multisumber menjadi data bulanan 10 kecamatan (2016-2025).

Kolom keluaran (sama dengan data lama):
  id_lokasi, tahun, bulan, curah_hujan, suhu_rata_rata, suhu_maksimal, suhu_minimum, kelembaban_rata_rata,
  lama_penyinaran

Pemilihan sumber per kolom:
  curah_hujan                    CHIRPS (mm/bulan, jumlah harian)
  suhu_rata_rata/maksimal/minimum ERA5-Land (°C, rata-rata harian dalam sebulan)
  kelembaban_rata_rata           ERA5-Land (%)
  lama_penyinaran                ERA5 sunshine_duration (JAM/HARI, rata-rata harian dalam sebulan)

Juga menulis perbandingan dengan NASA POWER (agroklimat_bulanan.csv) ke perbandingan_sumber.csv.
Prasyarat: python -m pipelines.data.fetch_cuaca_multisumber
Jalankan : python -m pipelines.data.gabung_cuaca_multisumber
"""

from __future__ import annotations

import os

import pandas as pd

DIR = "data/raw/cuaca_10_kecamatan"
SRC = os.path.join(DIR, "sumber")
KOLOM = ["id_lokasi", "tahun", "bulan", "curah_hujan", "suhu_rata_rata", "suhu_maksimal", "suhu_minimum",
         "kelembaban_rata_rata", "lama_penyinaran"]


def _bulanan(df: pd.DataFrame, agg: dict) -> pd.DataFrame:
    t = pd.to_datetime(df["tanggal"])
    df = df.assign(tahun=t.dt.year, bulan=t.dt.month)
    return df.groupby(["id_lokasi", "tahun", "bulan"], as_index=False).agg(agg)


def main() -> None:
    ch = pd.read_csv(os.path.join(SRC, "chirps_harian.csv"))
    el = pd.read_csv(os.path.join(SRC, "era5_land_harian.csv"))
    e5 = pd.read_csv(os.path.join(SRC, "era5_harian.csv"))
    e5["lama_penyinaran_jam"] = e5["sunshine_duration"] / 3600.0

    hujan = _bulanan(ch, {"curah_hujan_chirps": "sum"}).rename(columns={"curah_hujan_chirps": "curah_hujan"})
    suhu = _bulanan(el, {"temperature_2m_mean": "mean", "temperature_2m_max": "mean", "temperature_2m_min": "mean",
                         "relative_humidity_2m_mean": "mean"}).rename(columns={
        "temperature_2m_mean": "suhu_rata_rata", "temperature_2m_max": "suhu_maksimal",
        "temperature_2m_min": "suhu_minimum", "relative_humidity_2m_mean": "kelembaban_rata_rata"})
    sinar = _bulanan(e5, {"lama_penyinaran_jam": "mean"}).rename(columns={"lama_penyinaran_jam": "lama_penyinaran"})

    gab = hujan.merge(suhu, on=["id_lokasi", "tahun", "bulan"]).merge(sinar, on=["id_lokasi", "tahun", "bulan"])
    gab = gab[KOLOM].sort_values(["id_lokasi", "tahun", "bulan"]).reset_index(drop=True)
    gab[KOLOM[3:]] = gab[KOLOM[3:]].round(2)
    assert len(gab) == 1200 and not gab.isna().any().any(), "data gabungan tidak lengkap"
    gab.to_csv(os.path.join(DIR, "agroklimat_bulanan_multisumber.csv"), index=False)

    # Perbandingan rata-rata 2016-2025 per lokasi: multisumber vs NASA POWER vs ERA5
    nasa = pd.read_csv(os.path.join(DIR, "agroklimat_bulanan.csv"))
    e5b = _bulanan(e5, {"precipitation_sum": "sum", "temperature_2m_mean": "mean", "relative_humidity_2m_mean": "mean"})
    lok = pd.read_csv(os.path.join(DIR, "lokasi.csv"))[["id_lokasi", "kecamatan"]]
    ring = lambda d, c: d.groupby("id_lokasi")[c].mean()  # noqa: E731
    banding = pd.DataFrame({
        "hujan_tahunan_chirps": ring(gab, "curah_hujan") * 12,
        "hujan_tahunan_era5": ring(e5b, "precipitation_sum") * 12,
        "hujan_tahunan_nasa": ring(nasa, "curah_hujan") * 12,
        "suhu_era5land": ring(gab, "suhu_rata_rata"),
        "suhu_era5": ring(e5b, "temperature_2m_mean"),
        "suhu_nasa": ring(nasa, "suhu_rata_rata"),
        "lembab_era5land": ring(gab, "kelembaban_rata_rata"),
        "lembab_nasa": ring(nasa, "kelembaban_rata_rata"),
        "penyinaran_jam_era5": ring(gab, "lama_penyinaran"),
    }).round(1).reset_index().merge(lok, on="id_lokasi")
    banding.to_csv(os.path.join(DIR, "perbandingan_sumber.csv"), index=False)
    print(banding.to_string(index=False))
    print(f"\n[OK] {len(gab)} baris -> {DIR}/agroklimat_bulanan_multisumber.csv")


if __name__ == "__main__":
    main()
