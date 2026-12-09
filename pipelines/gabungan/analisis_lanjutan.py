"""Analisis lanjutan untuk laporan lengkap (Model 2, 3, 4 pada dataset gabungan 10 kecamatan).

Menjalankan ulang evaluasi Model 2 (E16 LSTM Varietas), Model 3 (E17 Random Forest) dan Model 4 (E18 Hybrid)
dengan fungsi dan seed yang sama, lalu MENYIMPAN prediksi per sampel (yang tidak disimpan oleh skrip aslinya).
Dari prediksi itu dihitung:
  - akurasi + selang kepercayaan 95% (bootstrap) per model,
  - uji beda berpasangan antarmodel (bootstrap selisih, uji permutasi tanda, McNemar eksak),
  - precision/recall/F1 per varietas dan confusion matrix,
  - akurasi per tahun uji, parameter RF terpilih per lipatan, epoch LSTM per lipatan,
  - prediksi Top-3 tiap kecamatan pada uji utama (MT I 2024/2025 + MT II 2025).

Model 1 (prakiraan cuaca) tidak dijalankan ulang; prakiraan pseudo-real-time Model 4 dibaca dari cache E18.

Jalankan: python -m pipelines.gabungan.analisis_lanjutan      (±25-30 menit, sebagian besar LSTM Varietas)
Output  : results/eksperimen/ANALISIS_lanjutan/<waktu>_Analisis/
"""

from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from pipelines.gabungan._data import (KOMODITAS, SEED_LIST, VARIETAS_URUT, baca, daftar_musim, evaluasi, folder_run,
                                      lipatan_berjalan, metrik_klasifikasi)
from pipelines.gabungan.e15_lstm_cuaca import AGG, N_BLOK
from pipelines.gabungan.e16_lstm_varietas import prediktor_lstm
from pipelines.gabungan.e17_rf_varietas import GRID, fitur_cuaca_aktual_musim, siapkan
from pipelines.gabungan.e18_hybrid_lstm_rf import AWAL_PRAKIRAAN, buat_prakiraan

N_BOOT = 10000
TEBAKAN = "Mayoritas per kecamatan & jenis musim"


def prediktor_rf_catat(X: pd.DataFrame, m: pd.DataFrame, log: dict):
    """Sama persis dengan e17.prediktor_rf, ditambah catatan parameter terpilih di setiap lipatan."""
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
        hasil = []
        for s in SEED_LIST:
            rf = RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=-1, **terbaik).fit(X[fit], y[fit])
            hasil.append(proba(rf, X[te]))
        uji = "utama" if bag.equals(m["bagian"]) else f"uji {m.loc[te, 'mulai'].max().year - 1}/{m.loc[te, 'mulai'].max().year}"
        log[uji] = dict(terbaik, n_train=int(tr.sum()), n_val=int(va.sum()), skor_val=round(skor_terbaik, 4))
        return hasil
    return fn


def ke_tabel(m: pd.DataFrame, mentah: dict, setting: str) -> pd.DataFrame:
    """Prediksi per sampel per model per seed -> tabel panjang."""
    lip = dict([("utama", m["bagian"])] + lipatan_berjalan(m))
    rows = []
    for nama_lip, (y, hasil) in mentah.items():
        te = m.loc[lip[nama_lip] == "test"]
        for model, per_seed in hasil.items():
            P = np.stack(per_seed)                      # seed x n x kelas
            pm = P.mean(0)
            benar_seed = (np.array(VARIETAS_URUT)[P.argmax(2)] == y[None, :]).mean(0)
            top = np.argsort(-pm, axis=1, kind="mergesort")[:, :3]
            for j, (_, r) in enumerate(te.iterrows()):
                rows.append({
                    "setting": setting, "lipatan": nama_lip, "model": model, "id_lokasi": r["id_lokasi"],
                    "kecamatan": r["kecamatan"], "musim_tanam": r["musim_tanam"], "tahun_uji": int(r["mulai"].year if r["mulai"].month < 10 else r["mulai"].year + 1),
                    "target": y[j], "benar_rata2_seed": float(benar_seed[j]),
                    "pred_ensembel": VARIETAS_URUT[top[j, 0]], "top2": VARIETAS_URUT[top[j, 1]],
                    "top3": VARIETAS_URUT[top[j, 2]], "p1": float(pm[j, top[j, 0]]), "p2": float(pm[j, top[j, 1]]),
                    "p3": float(pm[j, top[j, 2]]), "n_seed": P.shape[0]})
    return pd.DataFrame(rows)


def uji_beda(a: np.ndarray, b: np.ndarray, ea: np.ndarray, eb: np.ndarray, rng) -> dict:
    """a, b: benar rata-rata seed per sampel (0..1); ea, eb: benar ensembel (0/1)."""
    d = a - b
    n = len(d)
    boot = d[rng.integers(0, n, (N_BOOT, n))].mean(1)
    tanda = rng.choice([-1.0, 1.0], (N_BOOT, n))
    perm = np.abs((tanda * d).mean(1))
    p_perm = float((np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (N_BOOT + 1))
    b10, b01 = int(np.sum((ea == 1) & (eb == 0))), int(np.sum((ea == 0) & (eb == 1)))
    p_mc = float(binomtest(b10, b10 + b01, 0.5).pvalue) if b10 + b01 else 1.0
    return {"selisih": d.mean(), "ci_bawah": np.quantile(boot, 0.025), "ci_atas": np.quantile(boot, 0.975),
            "p_permutasi": p_perm, "hanya_A_benar": b10, "hanya_B_benar": b01, "p_mcnemar": p_mc}


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 4)
    d = baca()
    m = daftar_musim(d)
    out = folder_run("ANALISIS_lanjutan", "Analisis")
    rng = np.random.default_rng(2026)
    log_rf: dict = {}

    # ---------- setting A: musim MT II 2016 .. (sama dengan E16/E17)
    X = siapkan(d, m)
    Xa = pd.concat([X, fitur_cuaca_aktual_musim(d, m)], axis=1)
    catat16: dict = {}
    log_rf["Model 3"] = {}
    prA = {
        "Model 3 · Random Forest": prediktor_rf_catat(X, m, log_rf["Model 3"]),
        "Model 3 tanpa data cuaca": prediktor_rf_catat(X[[c for c in X.columns if not c.startswith("c_")]], m, {}),
        "Batas atas (cuaca musim aktual)": prediktor_rf_catat(Xa, m, {}),
        "Model 2 · LSTM Varietas": prediktor_lstm(d, m, catat16),
    }
    print("[analisis] setting A (Model 2 & 3)")
    evA = evaluasi(m, prA)

    # ---------- setting B: musim mulai Apr 2017 (sama dengan E18)
    prak = buat_prakiraan(d, m, False)
    mb = m[m["mulai"] >= AWAL_PRAKIRAAN].reset_index(drop=True)
    mb = mb.merge(prak, on=["id_lokasi", "mulai"], how="left", validate="one_to_one")
    Xb = siapkan(d, mb)
    akt = fitur_cuaca_aktual_musim(d, mb)
    ringkas = ["hujan_bulanan_musim", "kering_akhir"]
    kol11 = lambda p: [f"{p}_{c}" for c in AGG] + [f"{p}_hujan_b{k + 1}" for k in range(N_BLOK)]  # noqa: E731
    log_rf["Model 4"] = {}
    prB = {
        "Model 3 saja": prediktor_rf_catat(Xb, mb, {}),
        "+11 klimatologi": prediktor_rf_catat(pd.concat([Xb, mb[kol11("klim")]], axis=1), mb, {}),
        "+11 LSTM": prediktor_rf_catat(pd.concat([Xb, mb[kol11("lstm")]], axis=1), mb, {}),
        "+5 klimatologi": prediktor_rf_catat(pd.concat([Xb, mb[[f"klim_{c}" for c in AGG]]], axis=1), mb, {}),
        "+5 LSTM": prediktor_rf_catat(pd.concat([Xb, mb[[f"lstm_{c}" for c in AGG]]], axis=1), mb, {}),
        "+2 klimatologi": prediktor_rf_catat(pd.concat([Xb, mb[[f"klim_{c}" for c in ringkas]]], axis=1), mb, {}),
        "Model 4 · Hybrid (2 parameter)": prediktor_rf_catat(
            pd.concat([Xb, mb[[f"lstm_{c}" for c in ringkas]]], axis=1), mb, log_rf["Model 4"]),
        "Batas atas (cuaca musim aktual)": prediktor_rf_catat(pd.concat([Xb, akt], axis=1), mb, {}),
    }
    print("[analisis] setting B (Model 4)")
    evB = evaluasi(mb, prB)

    # ---------- simpan prediksi per sampel
    pred = pd.concat([ke_tabel(m, evA["mentah"], "A"), ke_tabel(mb, evB["mentah"], "B")], ignore_index=True)
    pred.to_csv(os.path.join(out, "prediksi_per_sampel.csv"), index=False)
    for nama, ev in (("A", evA), ("B", evB)):
        ev["tabel_berjalan"].round(4).to_csv(os.path.join(out, f"metrik_berjalan_{nama}.csv"))
        ev["tabel_utama"].round(4).to_csv(os.path.join(out, f"metrik_utama_{nama}.csv"))
        ev["per_tahun"].round(4).to_csv(os.path.join(out, f"akurasi_per_tahun_{nama}.csv"))

    wf = pred[pred["lipatan"] != "utama"]

    # ---------- akurasi + CI per model
    rows = []
    for (st, model), g in wf.groupby(["setting", "model"], sort=False):
        v = g["benar_rata2_seed"].to_numpy()
        boot = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
        rows.append({"setting": st, "model": model, "n": len(v), "akurasi": v.mean(),
                     "ci_bawah": np.quantile(boot, 0.025), "ci_atas": np.quantile(boot, 0.975),
                     "akurasi_ensembel": float((g["pred_ensembel"] == g["target"]).mean())})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "akurasi_ci.csv"), index=False)

    # ---------- uji beda berpasangan
    def vektor(st, model):
        g = wf[(wf["setting"] == st) & (wf["model"] == model)].sort_values(["lipatan", "id_lokasi", "musim_tanam"])
        return g["benar_rata2_seed"].to_numpy(), (g["pred_ensembel"] == g["target"]).to_numpy().astype(int)
    pasangan = [
        ("A", "Model 3 · Random Forest", TEBAKAN),
        ("A", "Model 2 · LSTM Varietas", TEBAKAN),
        ("A", "Model 3 · Random Forest", "Model 2 · LSTM Varietas"),
        ("A", "Model 3 · Random Forest", "Model 3 tanpa data cuaca"),
        ("A", "Batas atas (cuaca musim aktual)", "Model 3 · Random Forest"),
        ("B", "Model 4 · Hybrid (2 parameter)", "Model 3 saja"),
        ("B", "Model 4 · Hybrid (2 parameter)", "+2 klimatologi"),
        ("B", "Model 4 · Hybrid (2 parameter)", TEBAKAN),
        ("B", "Model 4 · Hybrid (2 parameter)", "+11 LSTM"),
    ]
    rows = []
    for st, a, b in pasangan:
        (va, ea), (vb, eb) = vektor(st, a), vektor(st, b)
        rows.append({"setting": st, "model_A": a, "model_B": b, **uji_beda(va, vb, ea, eb, rng)})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "uji_beda.csv"), index=False)

    # ---------- per varietas & confusion matrix (prediksi ensembel 5 seed, 120 sampel)
    pv, cms = [], {}
    for st, model in [("A", TEBAKAN), ("A", "Model 2 · LSTM Varietas"), ("A", "Model 3 · Random Forest"),
                      ("B", "Model 4 · Hybrid (2 parameter)")]:
        g = wf[(wf["setting"] == st) & (wf["model"] == model)]
        p, r, f, s = precision_recall_fscore_support(g["target"], g["pred_ensembel"], labels=VARIETAS_URUT,
                                                     zero_division=0)
        for k, v in enumerate(VARIETAS_URUT):
            pv.append({"model": model, "varietas": v, "komoditas": KOMODITAS[v], "precision": p[k], "recall": r[k],
                       "f1": f[k], "jumlah_sampel": int(s[k])})
        cm = pd.DataFrame(confusion_matrix(g["target"], g["pred_ensembel"], labels=VARIETAS_URUT),
                          index=VARIETAS_URUT, columns=VARIETAS_URUT)
        cm.index.name = "aktual \\ prediksi"
        cm.to_csv(os.path.join(out, f"confusion_{model.split(' ·')[0].replace(' ', '_')}.csv"))
        cms[model] = cm
    pd.DataFrame(pv).round(4).to_csv(os.path.join(out, "metrik_per_varietas.csv"), index=False)

    # ---------- parameter & epoch per lipatan
    rf_rows = [{"model": k, "lipatan": lip, **v} for k, d_ in log_rf.items() for lip, v in d_.items()]
    pd.DataFrame(rf_rows).to_csv(os.path.join(out, "param_rf_per_lipatan.csv"), index=False)
    json.dump({"epoch_lstm_varietas_per_lipatan": catat16.get("epoch_terbaik", {}), "n_bootstrap": N_BOOT,
               "durasi_detik": round(time.time() - t0, 1)},
              open(os.path.join(out, "info_run.json"), "w"), indent=2)

    pd.set_option("display.width", 220)
    print(evA["tabel_berjalan"].round(3).to_string(), "\n")
    print(evB["tabel_berjalan"].round(3).to_string(), "\n")
    print(pd.read_csv(os.path.join(out, "uji_beda.csv")).to_string())
    print(f"[analisis] selesai {time.time() - t0:.0f} dtk -> {out}")


if __name__ == "__main__":
    main()
