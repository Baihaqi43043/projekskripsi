"""Tarik data cuaca harian 10 kecamatan (2016-2025) dari beberapa sumber yang lebih tajam daripada NASA POWER.

Sumber (semua gratis, tanpa akun):
  CHIRPS v2.0      curah hujan harian, grid 0,05° (±5 km); UCSB Climate Hazards Center, diambil lewat
                   ClimateSERV (NASA-SERVIR). Nilai = rata-rata piksel di kotak ±0,05° sekitar titik kecamatan.
  ERA5-Land        suhu rata-rata/maks/min dan kelembaban, grid 0,1° (±9 km); ECMWF/Copernicus, lewat Open-Meteo.
  ERA5             lama penyinaran (detik -> jam), radiasi, hujan & suhu pembanding, grid 0,25°; lewat Open-Meteo.
Koordinat lokasi sama dengan pipelines/data/fetch_cuaca_kecamatan.py.

Output (data/raw/cuaca_10_kecamatan/sumber/): chirps_harian.csv, era5_land_harian.csv, era5_harian.csv
Lalu jalankan: python -m pipelines.data.gabung_cuaca_multisumber

Jalankan: python -m pipelines.data.fetch_cuaca_multisumber
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import requests

from pipelines.data.fetch_cuaca_kecamatan import LOKASI

OUT_DIR = "data/raw/cuaca_10_kecamatan/sumber"
MULAI, AKHIR = "2016-01-01", "2025-12-31"
H = {"User-Agent": "projekskripsi-data/1.0"}
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
CLIMATESERV = "https://climateserv.servirglobal.net/api"


def _get(url: str, params: dict, coba: int = 4) -> requests.Response:
    for i in range(1, coba + 1):
        try:
            r = requests.get(url, params=params, headers=H, timeout=120)
            if r.status_code == 200:
                return r
            print(f"  status {r.status_code}: {r.text[:120]}")
        except requests.RequestException as exc:
            print(f"  gagal ({exc})")
        time.sleep(5 * i)
    raise RuntimeError(f"Gagal mengakses {url}")


def open_meteo(lat: float, lon: float, model: str, variabel: list[str]) -> pd.DataFrame:
    p = {"latitude": lat, "longitude": lon, "start_date": MULAI, "end_date": AKHIR, "daily": ",".join(variabel),
         "timezone": "Asia/Jakarta", "models": model}
    j = _get(OPEN_METEO, p).json()
    d = pd.DataFrame(j["daily"]).rename(columns={"time": "tanggal"})
    d["grid_lat"], d["grid_lon"], d["grid_elevasi"] = j["latitude"], j["longitude"], j.get("elevation")
    return d


def chirps(lat: float, lon: float, setengah: float = 0.05) -> pd.DataFrame:
    poly = {"type": "Polygon", "coordinates": [[[lon - setengah, lat - setengah], [lon + setengah, lat - setengah],
                                               [lon + setengah, lat + setengah], [lon - setengah, lat + setengah],
                                               [lon - setengah, lat - setengah]]]}
    awal = pd.Timestamp(MULAI).strftime("%m/%d/%Y")
    akhir = pd.Timestamp(AKHIR).strftime("%m/%d/%Y")
    jid = _get(f"{CLIMATESERV}/submitDataRequest/", {"datatype": 0, "begintime": awal, "endtime": akhir,
                                                      "intervaltype": 0, "operationtype": 5,
                                                      "geometry": json.dumps(poly)}).json()[0]
    for _ in range(180):
        prog = _get(f"{CLIMATESERV}/getDataRequestProgress/", {"id": jid}).json()[0]
        if prog in (100, 100.0) or prog == -1:
            break
        time.sleep(5)
    if prog == -1:
        raise RuntimeError("ClimateSERV gagal memproses permintaan")
    data = _get(f"{CLIMATESERV}/getDataFromRequest/", {"id": jid}).json()["data"]
    return pd.DataFrame({"tanggal": [pd.Timestamp(year=x["year"], month=x["month"], day=x["day"]).strftime("%Y-%m-%d")
                                     for x in data],
                         "curah_hujan_chirps": [x["value"]["avg"] for x in data]})


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    hasil = {"chirps": [], "era5_land": [], "era5": []}
    for lid, kec, kab, lat, lon, _ in LOKASI:
        print(f"{lid} {kec} ({kab})")
        print("  CHIRPS ...")
        c = chirps(lat, lon)
        hasil["chirps"].append(c.assign(id_lokasi=lid))
        print("  ERA5-Land ...")
        el = open_meteo(lat, lon, "era5_land", ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
                                                 "relative_humidity_2m_mean"])
        hasil["era5_land"].append(el.assign(id_lokasi=lid))
        print("  ERA5 ...")
        e = open_meteo(lat, lon, "era5", ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
                                          "relative_humidity_2m_mean", "precipitation_sum", "sunshine_duration",
                                          "shortwave_radiation_sum"])
        hasil["era5"].append(e.assign(id_lokasi=lid))
        time.sleep(1)
    for nama, frames in hasil.items():
        df = pd.concat(frames, ignore_index=True)
        df = df[["id_lokasi"] + [c for c in df.columns if c != "id_lokasi"]]
        df.to_csv(os.path.join(OUT_DIR, f"{nama}_harian.csv"), index=False)
        print(f"[OK] {nama}: {len(df)} baris, kosong {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
