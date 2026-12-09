"""Membuat model akhir untuk web demo E15-E18 (apps/app_demo_gabungan.py).

Semua model varietas dilatih dengan musim yang mulai <= Apr 2024 (train + val pembagian utama), sehingga
MT I 2024/2025, MT II 2025 (test) dan MT I 2025/2026 (musim berikutnya) benar-benar belum pernah dilihat.
  - E17 RF        : tuning di val (grid E17), lalu dilatih ulang di train+val.            -> rf_e17.joblib
  - E18 Hybrid    : RF + 2 / 5 parameter musim prakiraan LSTM pseudo-real-time.             -> rf_e18_2.joblib, rf_e18_5.joblib
  - E16 LSTM      : early stopping di val, dilatih ulang di train+val dengan epoch terbaik.  -> lstm_e16.pt
  - E15 cuaca     : memakai models/e15_anomali.pt dari E15 (tidak dilatih ulang di sini).
Prakiraan pseudo-real-time E18 ditambah satu LSTM untuk awal musim 1 Okt 2025 (MT I 2025/2026).

Output: models/demo_gabungan/  (+ data/processed/gabungan/prakiraan_demo.csv)
Jalankan (sesudah E15 dan E18): python -m pipelines.gabungan.buat_bundle_demo
"""

from __future__ import annotations

import itertools
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

from pipelines.gabungan._data import (KOMODITAS, VARIETAS_URUT, WINDOW, baca, fitur_tanah, metrik_klasifikasi,
                                      mulai_musim)
from pipelines.gabungan.e15_lstm_cuaca import AGG
from pipelines.gabungan.e16_lstm_varietas import GESER, bangun_x, latih
from pipelines.gabungan.e17_rf_varietas import GRID, fitur_cuaca_sebelum
from pipelines.gabungan.e18_hybrid_lstm_rf import AWAL_PRAKIRAAN, CACHE, prakiraan_di

OUT = "models/demo_gabungan"
BATAS_LATIH = pd.Timestamp("2024-04-01")     # musim terakhir yang dipakai melatih model demo
BATAS_TUNING = pd.Timestamp("2023-04-01")    # train untuk tuning; musim sesudahnya s.d. BATAS_LATIH = val
MUSIM_BERIKUT = pd.Timestamp("2025-10-01")
SEED = 42
RINGKAS2 = ["hujan_bulanan_musim", "kering_akhir"]


def semua_musim(d: pd.DataFrame) -> pd.DataFrame:
    m = d.drop_duplicates(["id_lokasi", "musim_tanam"])[
        ["id_lokasi", "kecamatan", "kabupaten", "musim_tanam", "target_komoditas", "target_varietas"]].copy()
    m["mulai"] = m["musim_tanam"].map(mulai_musim)
    m["mt_ii"] = m["musim_tanam"].str.startswith("MT II").astype(int)
    m = m[m["mulai"] - pd.Timedelta(days=WINDOW) >= d["tanggal"].min()]
    m["bagian"] = np.where(m["mulai"] <= BATAS_TUNING, "train", np.where(m["mulai"] <= BATAS_LATIH, "val", "baru"))
    return m.sort_values(["mulai", "id_lokasi"]).reset_index(drop=True)


def rf_akhir(X: pd.DataFrame, m: pd.DataFrame) -> tuple[RandomForestClassifier, dict]:
    y = m["target_varietas"].to_numpy()
    tr, va = (m["bagian"] == "train").to_numpy(), (m["bagian"] == "val").to_numpy()

    def proba(rf, Xs):
        p = np.zeros((len(Xs), len(VARIETAS_URUT)))
        p[:, [VARIETAS_URUT.index(c) for c in rf.classes_]] = rf.predict_proba(Xs)
        return p
    best, skor_best = None, -1.0
    for vals in itertools.product(*GRID.values()):
        prm = dict(zip(GRID.keys(), vals))
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, **prm).fit(X[tr], y[tr])
        mt = metrik_klasifikasi(y[va], proba(rf, X[va]), VARIETAS_URUT, KOMODITAS)
        s = (mt["accuracy"] + mt["f1_macro"] + mt["top3_accuracy"]) / 3
        if s > skor_best + 1e-9:
            best, skor_best = prm, s
    rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1, **best).fit(X[tr | va], y[tr | va])
    return rf, best


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    d = baca()
    m = semua_musim(d)
    lokasi = sorted(d["id_lokasi"].unique())
    tanah = fitur_tanah(d, lokasi)

    # ---------- prakiraan pseudo-real-time (cache E18 + awal musim 1 Okt 2025)
    prak = pd.read_csv(CACHE, parse_dates=["mulai"])
    if MUSIM_BERIKUT not in set(prak["mulai"]):
        torch.set_num_threads(os.cpu_count() or 4)
        prak = pd.concat([prak, prakiraan_di(d, MUSIM_BERIKUT, lokasi)], ignore_index=True)
    prak.round(4).to_csv("data/processed/gabungan/prakiraan_demo.csv", index=False)

    # ---------- E17 RF
    Xc = fitur_cuaca_sebelum(d, m)
    X = pd.concat([Xc, tanah.loc[m["id_lokasi"]].set_index(m.index)], axis=1)
    X["musim_mt_ii"] = m["mt_ii"].astype(float)
    latih_mask = m["bagian"] != "baru"
    rf17, p17 = rf_akhir(X[latih_mask], m[latih_mask])
    joblib.dump({"model": rf17, "fitur": list(X.columns), "param": p17}, os.path.join(OUT, "rf_e17.joblib"))
    print("[demo] RF E17:", p17)

    # ---------- E18 Hybrid (2 & 5 parameter)
    mh = m[m["mulai"] >= AWAL_PRAKIRAAN].merge(prak, on=["id_lokasi", "mulai"], how="left")
    mh.index = m.index[m["mulai"] >= AWAL_PRAKIRAAN]
    for n, kol in (("2", RINGKAS2), ("5", AGG)):
        Xh = pd.concat([X.loc[mh.index], mh[[f"lstm_{c}" for c in kol]]], axis=1)
        msk = (mh["bagian"] != "baru").to_numpy()
        rf, prm = rf_akhir(Xh[msk], mh[msk])
        joblib.dump({"model": rf, "fitur": list(Xh.columns), "param": prm, "parameter_musim": kol},
                    os.path.join(OUT, f"rf_e18_{n}.joblib"))
        print(f"[demo] RF E18 ({n} parameter):", prm)

    # ---------- E16 LSTM
    torch.set_num_threads(os.cpu_count() or 4)
    y_all = m["target_varietas"].map({k: i for i, k in enumerate(VARIETAS_URUT)}).to_numpy()
    tr = np.where(m["bagian"] == "train")[0]
    va = np.where(m["bagian"] == "val")[0]
    batas = BATAS_LATIH - pd.Timedelta(days=1)
    Xtr, rtr = bangun_x(d, m, batas, tr, GESER)
    Xva, rva = bangun_x(d, m, batas, va, [0])
    _, ep = latih(Xtr, y_all[rtr], len(VARIETAS_URUT), SEED, Xva, y_all[rva])
    Xfit, rfit = bangun_x(d, m, batas, np.concatenate([tr, va]), GESER)
    model, _ = latih(Xfit, y_all[rfit], len(VARIETAS_URUT), SEED, epoch_tetap=max(ep, 1))
    torch.save({"state_dict": model.state_dict(), "input_dim": Xfit.shape[-1], "batas_norm": str(batas.date()),
                "epoch": max(ep, 1)}, os.path.join(OUT, "lstm_e16.pt"))
    print(f"[demo] LSTM E16: epoch {max(ep, 1)}")

    json.dump({"dibuat": pd.Timestamp.now().isoformat(timespec="seconds"),
               "musim_latih_terakhir": "MT II 2024 (mulai <= 2024-04-01)",
               "musim_baru": sorted(m.loc[m["bagian"] == "baru", "musim_tanam"].unique().tolist()),
               "param_rf_e17": p17, "epoch_lstm_e16": int(max(ep, 1)),
               "durasi_detik": round(time.time() - t0, 1)}, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    print(f"[demo] selesai {time.time() - t0:.0f} dtk -> {OUT}/")


if __name__ == "__main__":
    main()
