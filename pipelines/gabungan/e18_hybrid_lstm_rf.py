"""E18 - Hybrid: prakiraan PARAMETER cuaca dari LSTM (E15) sebagai input Random Forest (E17).

Alur:
1. Prakiraan pseudo-real-time. Untuk setiap awal musim S (Apr 2017 .. Apr 2025) LSTM varian anomali (E15)
   dilatih ulang HANYA dengan data sebelum S (ramalan yang targetnya berakhir sebelum S; 15% terakhir untuk
   validasi/early stopping), lalu meramal 6 blok x 30 hari mulai S untuk 10 kecamatan. Klimatologi juga
   dihitung hanya dari data sebelum S. Dengan begitu ramalan untuk musim train sama "jujur"-nya dengan
   ramalan untuk musim test (tidak ada ramalan in-sample yang terlalu bagus).
   Disimpan di data/processed/gabungan/prakiraan_realtime.csv (dipakai ulang; --ulang untuk menghitung lagi).
2. Parameter musim dari 6 blok: hujan bulanan rata-rata, suhu, kelembaban, penyinaran, kering_akhir
   (+ hujan tiap blok).
3. RF dengan fitur E17 (cuaca 90 hari sebelum + tanah + musim) DITAMBAH parameter musim dari:
     a. tidak ada (RF dasar)       b. klimatologi       c. LSTM (Hybrid)       d. cuaca aktual (batas atas, bocor)
   serta varian b/c dengan 5 ringkasan musim saja (hujan bulanan, suhu, kelembaban, penyinaran, kering_akhir;
   tanpa hujan per blok 30 hari) dan varian ringkas 2 parameter (hujan bulanan musim, kering_akhir).
   Tuning di validasi, dilatih ulang di train+val, 5 seed; test utama + evaluasi berjalan 2020-2025.
   Musim MT II 2016 dan MT I 2016/2017 tidak dipakai (belum ada 1 tahun riwayat untuk klimatologi/LSTM).

Jalankan: python -m pipelines.gabungan.e18_hybrid_lstm_rf [--ulang]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from pipelines.gabungan._data import CUACA, WINDOW, baca, daftar_musim, evaluasi, folder_run, tabel_md
from pipelines.gabungan.e15_lstm_cuaca import AGG, BLOK, HORIZON, N_BLOK, agregat_musim, target_blok
from pipelines.gabungan.e17_rf_varietas import fitur_cuaca_aktual_musim, prediktor_rf, siapkan
from src.models.lstm_encoder import predict_forecast, train_forecast_encoder

CACHE = "data/processed/gabungan/prakiraan_realtime.csv"
STRIDE, SEED = 3, 42
AWAL_PRAKIRAAN = pd.Timestamp("2017-04-01")


def klimatologi(g: pd.DataFrame) -> np.ndarray:
    """(365, 6) rata-rata harian per hari-dalam-tahun dari data g, dihaluskan +-7 hari."""
    doy = g["tanggal"].dt.dayofyear.clip(upper=365).to_numpy()
    v = g[CUACA].to_numpy(float)
    k = np.vstack([v[doy == d].mean(0) for d in range(1, 366)])
    return np.vstack([k[np.arange(d - 7, d + 8) % 365].mean(0) for d in range(365)])


def prakiraan_di(d: pd.DataFrame, S: pd.Timestamp, lokasi: list[str]) -> pd.DataFrame:
    """Latih LSTM anomali dengan data < S, lalu ramal 180 hari mulai S untuk tiap kecamatan."""
    lalu = d[d["tanggal"] < S]
    x = lalu[CUACA].astype(float).copy()
    x["curah_hujan"] = np.log1p(x["curah_hujan"].clip(lower=0))
    mu, sd = x.mean(), x.std(ddof=0)

    def masukan(g):
        z = g[CUACA].astype(float).copy()
        z["curah_hujan"] = np.log1p(z["curah_hujan"].clip(lower=0))
        z = ((z - mu) / sd).to_numpy(np.float32)
        doy = g["tanggal"].dt.dayofyear.to_numpy()
        oh = np.zeros((len(g), len(lokasi)), np.float32)
        oh[:, lokasi.index(g["id_lokasi"].iloc[0])] = 1
        return np.concatenate([z, np.sin(2 * np.pi * doy / 365.25)[:, None], np.cos(2 * np.pi * doy / 365.25)[:, None],
                               oh], 1).astype(np.float32)

    X, Y, C, asal, uji_X, uji_C, uji_lok = [], [], [], [], [], [], []
    for loc in lokasi:
        g = lalu[lalu["id_lokasi"] == loc].reset_index(drop=True)
        a, raw, klim = masukan(g), g[CUACA].to_numpy(np.float32), klimatologi(g)
        doy = g["tanggal"].dt.dayofyear.clip(upper=365).to_numpy() - 1
        for i in range(WINDOW, len(g) - HORIZON + 1, STRIDE):
            X.append(a[i - WINDOW:i])
            Y.append(target_blok(raw, i))
            C.append(target_blok(klim[doy[i:i + HORIZON]], 0))
            asal.append(g["tanggal"].iloc[i])
        uji_X.append(a[-WINDOW:])
        doy_S = (pd.date_range(S, periods=HORIZON).dayofyear.to_numpy().clip(max=365)) - 1
        uji_C.append(target_blok(klim[doy_S], 0))
        uji_lok.append(loc)
    X, Y, C = np.stack(X), np.stack(Y), np.stack(C)
    asal = pd.Series(asal)
    batas_val = asal.quantile(0.85)
    tr, va = (asal < batas_val).to_numpy(), (asal >= batas_val).to_numpy()
    flat = (Y - C).reshape(len(Y), -1)
    m_, s_ = flat[tr].mean(0), flat[tr].std(0) + 1e-6
    mdl = train_forecast_encoder(X[tr], (flat[tr] - m_) / s_, X[va], (flat[va] - m_) / s_, max_epochs=40,
                                 patience=6, batch_size=64, learning_rate=1e-3, seed=SEED)
    uji_C = np.stack(uji_C)
    pred = (predict_forecast(mdl, np.stack(uji_X)) * s_ + m_).reshape(uji_C.shape) + uji_C
    pred[:, :, 0] = np.clip(pred[:, :, 0], 0, None)
    out = pd.DataFrame({"id_lokasi": uji_lok, "mulai": S})
    for nama, arr in (("lstm", pred), ("klim", uji_C)):
        agg = agregat_musim(arr)
        for j, c in enumerate(AGG):
            out[f"{nama}_{c}"] = agg[:, j]
        for k in range(N_BLOK):
            out[f"{nama}_hujan_b{k + 1}"] = arr[:, k, 0]
    print(f"  {S.date()}: {int(tr.sum())} sampel train, {int(va.sum())} val, epoch terbaik "
          f"{mdl.training_history_['best_epoch']}")
    return out


def buat_prakiraan(d: pd.DataFrame, m: pd.DataFrame, ulang: bool) -> pd.DataFrame:
    if os.path.exists(CACHE) and not ulang:
        print(f"[E18] memakai prakiraan tersimpan {CACHE}")
        return pd.read_csv(CACHE, parse_dates=["mulai"])
    torch.set_num_threads(os.cpu_count() or 4)
    lokasi = sorted(d["id_lokasi"].unique())
    starts = sorted(s for s in m["mulai"].unique() if s >= AWAL_PRAKIRAAN)
    print(f"[E18] membuat prakiraan pseudo-real-time untuk {len(starts)} awal musim (1 LSTM per awal musim)")
    p = pd.concat([prakiraan_di(d, pd.Timestamp(s), lokasi) for s in starts], ignore_index=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    p.round(4).to_csv(CACHE, index=False)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ulang", action="store_true", help="hitung ulang prakiraan LSTM walau sudah tersimpan")
    a = ap.parse_args()
    t0 = time.time()
    d = baca()
    m_all = daftar_musim(d)
    prak = buat_prakiraan(d, m_all, a.ulang)

    m = m_all[m_all["mulai"] >= AWAL_PRAKIRAAN].reset_index(drop=True)
    m = m.merge(prak, on=["id_lokasi", "mulai"], how="left", validate="one_to_one")
    assert m.filter(like="lstm_").notna().all().all()
    aktual = fitur_cuaca_aktual_musim(d, m)
    X = siapkan(d, m)
    lstm_kol = [f"lstm_{c}" for c in AGG] + [f"lstm_hujan_b{k + 1}" for k in range(N_BLOK)]
    klim_kol = [f"klim_{c}" for c in AGG] + [f"klim_hujan_b{k + 1}" for k in range(N_BLOK)]
    X_klim = pd.concat([X, m[klim_kol]], axis=1)
    X_lstm = pd.concat([X, m[lstm_kol]], axis=1)
    X_aktual = pd.concat([X, aktual], axis=1)
    # varian ringkas: hanya 2 parameter yang paling menentukan label (hujan musim & turunnya hujan di akhir musim)
    ringkas = ["hujan_bulanan_musim", "kering_akhir"]
    X_lstm2 = pd.concat([X, m[[f"lstm_{c}" for c in ringkas]]], axis=1)
    X_klim2 = pd.concat([X, m[[f"klim_{c}" for c in ringkas]]], axis=1)
    # varian 5 ringkasan musim (tanpa hujan per blok 30 hari)
    X_lstm5 = pd.concat([X, m[[f"lstm_{c}" for c in AGG]]], axis=1)
    X_klim5 = pd.concat([X, m[[f"klim_{c}" for c in AGG]]], axis=1)

    # kualitas prakiraan parameter musim (semua musim, pseudo-real-time)
    akt = aktual.rename(columns={"a_hujan_bulanan": "hujan_bulanan_musim", "a_suhu": "suhu_musim",
                                 "a_kelembaban": "kelembaban_musim", "a_penyinaran": "penyinaran_musim",
                                 "a_kering_akhir": "kering_akhir"})
    kual = pd.DataFrame({
        "MAE LSTM": [np.abs(m[f"lstm_{c}"] - akt[c]).mean() for c in AGG],
        "MAE klimatologi": [np.abs(m[f"klim_{c}"] - akt[c]).mean() for c in AGG],
        "korelasi LSTM-aktual": [np.corrcoef(m[f"lstm_{c}"], akt[c])[0, 1] for c in AGG],
        "korelasi klim-aktual": [np.corrcoef(m[f"klim_{c}"], akt[c])[0, 1] for c in AGG]}, index=AGG)
    kual.index.name = "parameter musim (n=%d)" % len(m)

    out = folder_run("E18_hybrid_lstm_rf", "Hybrid_LSTM_RF")
    catat: dict = {}
    ev = evaluasi(m, {
        "RF dasar (= E17: cuaca 90 hari + tanah + musim)": prediktor_rf(X, m),
        "RF + parameter musim klimatologi": prediktor_rf(X_klim, m),
        "Hybrid: RF + parameter musim prakiraan LSTM": prediktor_rf(X_lstm, m, catat),
        "RF + klimatologi 5 ringkasan musim": prediktor_rf(X_klim5, m),
        "Hybrid 5: RF + LSTM 5 ringkasan musim": prediktor_rf(X_lstm5, m),
        "RF + klimatologi ringkas (hujan, kering_akhir)": prediktor_rf(X_klim2, m),
        "Hybrid ringkas: RF + LSTM (hujan, kering_akhir)": prediktor_rf(X_lstm2, m),
        "Batas atas: RF + cuaca AKTUAL musim (bocor)": prediktor_rf(X_aktual, m),
    })
    ev["tabel_utama"].round(4).to_csv(os.path.join(out, "metrik_test_utama.csv"))
    ev["tabel_berjalan"].round(4).to_csv(os.path.join(out, "metrik_evaluasi_berjalan.csv"))
    ev["per_tahun"].round(4).to_csv(os.path.join(out, "akurasi_per_tahun.csv"))
    kual.round(4).to_csv(os.path.join(out, "kualitas_prakiraan_musim.csv"))
    imp = catat["importance"].sort_values(ascending=False)
    grup = imp.groupby(lambda c: "prakiraan LSTM" if c.startswith("lstm_") else (
        "cuaca 90 hari" if c.startswith("c_") else ("tanah" if c.startswith("t_") else "musim"))).sum()
    imp.round(4).to_csv(os.path.join(out, "importance_fitur_hybrid.csv"))

    json.dump({"awal_prakiraan": str(AWAL_PRAKIRAAN.date()), "n_musim": int(len(m)),
               "n_split_utama": m["bagian"].value_counts().to_dict(), "param_hybrid_split_utama": catat["param"],
               "fitur_lstm": lstm_kol, "durasi_detik": round(time.time() - t0, 1)},
              open(os.path.join(out, "info_run.json"), "w"), indent=2)
    with open(os.path.join(out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("# E18 - Hybrid: prakiraan parameter cuaca LSTM + Random Forest\n\n")
        f.write("Prakiraan LSTM pseudo-real-time (dilatih ulang tiap awal musim dengan data sebelumnya saja). "
                "Musim MT II 2017 .. MT II 2025. RF rata-rata 5 seed.\n\n")
        f.write("## Kualitas prakiraan parameter musim\n\n" + tabel_md(kual) + "\n\n")
        f.write("## Test utama\n\n" + tabel_md(ev["tabel_utama"]) + "\n\n")
        f.write("## Evaluasi berjalan 2020-2025\n\n" + tabel_md(ev["tabel_berjalan"]) + "\n\n")
        f.write("## Akurasi per tahun uji\n\n" + tabel_md(ev["per_tahun"]) + "\n\n")
        f.write("## Kepentingan fitur Hybrid per kelompok\n\n" + tabel_md(grup.to_frame("importance")) + "\n")
    pd.set_option("display.width", 220)
    print(kual.round(3).to_string(), "\n")
    for k in ("tabel_utama", "tabel_berjalan", "per_tahun"):
        print(ev[k].round(3).to_string(), "\n")
    print(grup.round(3).to_string())
    print(f"[E18] selesai {time.time() - t0:.0f} dtk -> {out}")


if __name__ == "__main__":
    main()
