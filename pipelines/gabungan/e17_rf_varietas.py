"""E17 - Random Forest untuk prediksi varietas unggulan per kecamatan & musim tanam.

Pertanyaan: "Di kecamatan X, untuk musim tanam Y yang akan datang, varietas apa yang paling cocok?"
Input (semua tersedia SEBELUM musim dimulai):
  - Ringkasan cuaca 90 hari sebelum musim: rata-rata, simpangan, min, maks tiap parameter; jumlah hujan,
    hari hujan (>1 mm), hujan harian maks; rata-rata/jumlah tiap blok 30 hari (3 blok).
  - Tanah (Tabel 3.2) + jenis musim (MT I / MT II).
Tuning hiperparameter memakai data VALIDASI; model akhir dievaluasi di TEST dengan 5 seed.

Diagnostik "batas atas" (BUKAN untuk klaim): RF yang diberi cuaca AKTUAL selama musim (yang mustahil diketahui
saat tanam). Gunanya menunjukkan berapa akurasi bila cuaca musim bisa diramal sempurna -> target untuk RF
gabungan dengan prakiraan LSTM (E15).

Jalankan: python -m pipelines.gabungan.e17_rf_varietas
"""

from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pipelines.gabungan._data import (CUACA, SEED_LIST, WINDOW, baca, baseline_varietas, daftar_musim, fitur_tanah,
                                      evaluasi, folder_run, metrik_klasifikasi, tabel_md, KOMODITAS, VARIETAS_URUT)

GRID = {"max_depth": [None, 8], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.5],
        "class_weight": [None, "balanced_subsample"]}


def fitur_cuaca_sebelum(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for loc, mulai in zip(m["id_lokasi"], m["mulai"]):
        g = d[(d["id_lokasi"] == loc) & (d["tanggal"] < mulai) & (d["tanggal"] >= mulai - pd.Timedelta(days=WINDOW))]
        assert len(g) == WINDOW
        r = {}
        for c in CUACA:
            v = g[c].to_numpy(float)
            r.update({f"c_{c}_mean": v.mean(), f"c_{c}_std": v.std(), f"c_{c}_min": v.min(), f"c_{c}_max": v.max()})
            for k in range(3):
                b = v[30 * k: 30 * (k + 1)]
                r[f"c_{c}_blok{k + 1}"] = b.sum() if c == "curah_hujan" else b.mean()
        h = g["curah_hujan"].to_numpy(float)
        r.update({"c_hujan_total": h.sum(), "c_hari_hujan": float((h > 1).sum())})
        rows.append(r)
    return pd.DataFrame(rows, index=m.index)


def fitur_cuaca_aktual_musim(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Cuaca SELAMA musim (bocor, hanya untuk diagnostik batas atas)."""
    rows = []
    for loc, musim in zip(m["id_lokasi"], m["musim_tanam"]):
        g = d[(d["id_lokasi"] == loc) & (d["musim_tanam"] == musim)]
        bln = g.groupby(g["tanggal"].dt.to_period("M"))["curah_hujan"].sum().to_numpy()
        awal, akhir = bln[: max(1, len(bln) // 2)].mean(), bln[len(bln) // 2:].mean()
        rows.append({"a_hujan_bulanan": bln.mean(), "a_suhu": g["suhu_rata_rata"].mean(),
                     "a_kelembaban": g["kelembaban_rata_rata"].mean(), "a_penyinaran": g["lama_penyinaran"].mean(),
                     "a_kering_akhir": float(np.clip(1 - akhir / max(awal, 1.0), 0, 1))})
    return pd.DataFrame(rows, index=m.index)


def siapkan(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    tanah = fitur_tanah(d, sorted(m.loc[m["bagian"] == "train", "id_lokasi"].unique()))
    X = fitur_cuaca_sebelum(d, m)
    X = pd.concat([X, tanah.loc[m["id_lokasi"]].set_index(m.index)], axis=1)
    X["musim_mt_ii"] = m["mt_ii"].astype(float)
    return X


def prediktor_rf(X: pd.DataFrame, m: pd.DataFrame, catat: dict | None = None):
    """Fungsi bag -> list proba test per seed. Tuning di val, model akhir dilatih ulang di train+val."""
    y = m["target_varietas"].to_numpy()

    def proba(model, Xs):
        p = np.zeros((len(Xs), len(VARIETAS_URUT)))
        p[:, [VARIETAS_URUT.index(c) for c in model.classes_]] = model.predict_proba(Xs)
        return p

    def fn(bag: pd.Series) -> list[np.ndarray]:
        tr, va, te = (bag == b for b in ("train", "val", "test"))
        terbaik, skor_terbaik = None, -1.0
        for vals in itertools.product(*GRID.values()):
            prm = dict(zip(GRID.keys(), vals))
            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, **prm).fit(X[tr], y[tr])
            mt = metrik_klasifikasi(y[va], proba(rf, X[va]), VARIETAS_URUT, KOMODITAS)
            s = (mt["accuracy"] + mt["f1_macro"] + mt["top3_accuracy"]) / 3
            if s > skor_terbaik + 1e-9:
                terbaik, skor_terbaik = prm, s
        fit = tr | va
        hasil, imp = [], []
        for s in SEED_LIST:
            rf = RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=-1, **terbaik).fit(X[fit], y[fit])
            hasil.append(proba(rf, X[te]))
            imp.append(pd.Series(rf.feature_importances_, index=X.columns))
        if catat is not None and bag.equals(m["bagian"]):
            catat.update(param=terbaik, importance=pd.concat(imp, axis=1).mean(axis=1), proba=hasil[0])
        return hasil
    return fn


def main() -> None:
    t0 = time.time()
    d = baca()
    m = daftar_musim(d)
    kelas = VARIETAS_URUT
    X = siapkan(d, m)
    Xa = pd.concat([X, fitur_cuaca_aktual_musim(d, m)], axis=1)
    out = folder_run("E17_rf_varietas", "RF_Varietas")
    catat: dict = {}
    nama_utama = "RF (cuaca 90 hari sebelum + tanah + musim)"
    ev = evaluasi(m, {
        nama_utama: prediktor_rf(X, m, catat),
        "RF (tanah + musim saja, tanpa cuaca)": prediktor_rf(X[[c for c in X.columns if not c.startswith("c_")]], m),
        "Batas atas: RF + cuaca AKTUAL musim (bocor)": prediktor_rf(Xa, m),
    })
    ev["tabel_utama"].round(4).to_csv(os.path.join(out, "metrik_test_utama.csv"))
    ev["tabel_berjalan"].round(4).to_csv(os.path.join(out, "metrik_evaluasi_berjalan.csv"))
    ev["per_tahun"].round(4).to_csv(os.path.join(out, "akurasi_per_tahun.csv"))

    imp = catat["importance"].sort_values(ascending=False)
    grup = imp.groupby(lambda c: "cuaca 90 hari" if c.startswith("c_") else ("tanah" if c.startswith("t_") else "musim")).sum()
    imp.round(4).to_csv(os.path.join(out, "importance_fitur.csv"))
    te = m["bagian"] == "test"
    pr = catat["proba"]
    top = np.argsort(-pr, axis=1, kind="mergesort")[:, :3]
    rek = m.loc[te, ["id_lokasi", "kecamatan", "musim_tanam", "target_varietas"]].copy()
    for k in range(3):
        rek[f"rekomendasi_{k + 1}"] = [kelas[i] for i in top[:, k]]
        rek[f"prob_{k + 1}"] = [round(float(pr[j, i]), 3) for j, i in enumerate(top[:, k])]
    rek.to_csv(os.path.join(out, "rekomendasi_top3_test.csv"), index=False)

    json.dump({"param_terbaik_split_utama": catat["param"], "n_split_utama": m["bagian"].value_counts().to_dict(),
               "fitur": list(X.columns), "durasi_detik": round(time.time() - t0, 1)},
              open(os.path.join(out, "info_run.json"), "w"), indent=2)
    with open(os.path.join(out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("# E17 - Random Forest prediksi varietas per kecamatan & musim\n\n")
        f.write("Input: cuaca 90 hari SEBELUM musim + tanah + jenis musim. Tuning di validasi, model akhir dilatih "
                "ulang di train+val, rata-rata 5 seed.\n\n")
        f.write("## Test utama\n\n" + tabel_md(ev["tabel_utama"]) + "\n\n")
        f.write("## Evaluasi berjalan 2020-2025 (lebih andal)\n\n" + tabel_md(ev["tabel_berjalan"]) + "\n\n")
        f.write("## Akurasi per tahun uji\n\n" + tabel_md(ev["per_tahun"]) + "\n\n")
        f.write("## Kepentingan fitur per kelompok (split utama)\n\n" + tabel_md(grup.to_frame("importance")))
        f.write("\n\n## 10 fitur terpenting\n\n" + tabel_md(imp.head(10).to_frame("importance"), 4) + "\n")
    pd.set_option("display.width", 200)
    for k in ("tabel_utama", "tabel_berjalan", "per_tahun"):
        print(ev[k].round(3).to_string(), "\n")
    print(grup.round(3).to_string())
    print(f"[E17] selesai {time.time() - t0:.0f} dtk -> {out}")


if __name__ == "__main__":
    main()
