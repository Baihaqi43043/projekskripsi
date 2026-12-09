"""E16 - LSTM untuk prediksi varietas unggulan per kecamatan & musim tanam.

Input sama dengan E17 (RF) agar adil, tetapi dalam bentuk URUTAN harian:
  90 hari sebelum musim x [6 cuaca ter-normalisasi + sin/cos hari + 11 fitur tanah + jenis musim] = 90 x 20.
Arsitektur proposal: LSTM 128 -> LSTM 64 -> Dense 32 -> softmax 10 varietas.
Augmentasi data TRAIN: jendela digeser mundur 0, 7, 14, 21, 28 hari (tetap sebelum musim, tidak bocor).
Pelatihan: early stopping di validasi untuk mencari jumlah epoch, lalu dilatih ulang di train+val dengan jumlah
epoch itu (sama seperti RF yang dilatih ulang di train+val). 5 seed.
Evaluasi: test utama (MT I 2024/2025 + MT II 2025) dan evaluasi berjalan 2020-2025.

Jalankan: python -m pipelines.gabungan.e16_lstm_varietas
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pipelines.gabungan._data import (CUACA, SEED_LIST, VARIETAS_URUT, WINDOW, baca, daftar_musim, evaluasi,
                                      fitur_tanah, folder_run, normalisasi_cuaca, tabel_md)
from src.models.lstm_encoder import TemporalLSTMEncoder

GESER = [0, 7, 14, 21, 28]
MAX_EPOCH, PATIENCE, BATCH, LR = 150, 15, 16, 1e-3


def bangun_x(d: pd.DataFrame, m: pd.DataFrame, batas_norm: pd.Timestamp, idx: np.ndarray, geser: list[int]):
    dz, _ = normalisasi_cuaca(d, batas_norm)
    kol = [f"z_{c}" for c in CUACA] + ["z_doy_sin", "z_doy_cos"]
    tanah = fitur_tanah(d, sorted(d["id_lokasi"].unique()))
    seri = {l: g.set_index("tanggal")[kol] for l, g in dz.groupby("id_lokasi")}
    X, baris = [], []
    for i in idx:
        r = m.loc[i]
        statis = np.concatenate([tanah.loc[r["id_lokasi"]].to_numpy(float), [float(r["mt_ii"])]])
        for g in geser:
            akhir = r["mulai"] - pd.Timedelta(days=g + 1)
            w = seri[r["id_lokasi"]].loc[akhir - pd.Timedelta(days=WINDOW - 1): akhir].to_numpy(np.float32)
            if len(w) < WINDOW:  # jendela geseran yang jatuh sebelum awal data (hanya musim pertama) dilewati
                assert g > 0, (r["id_lokasi"], r["musim_tanam"])
                continue
            X.append(np.concatenate([w, np.tile(statis, (WINDOW, 1))], 1).astype(np.float32))
            baris.append(i)
    return np.stack(X), np.array(baris)


def latih(X, y, n_kelas, seed, X_val=None, y_val=None, epoch_tetap=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalLSTMEncoder(input_dim=X.shape[-1], num_classes=n_kelas)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, wait = float("inf"), 0, None, 0
    n_ep = epoch_tetap or MAX_EPOCH
    for ep in range(1, n_ep + 1):
        model.train()
        for b in torch.randperm(len(Xt), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        if epoch_tetap is None:
            model.eval()
            with torch.no_grad():
                vl = float(loss_fn(model(torch.tensor(X_val)), torch.tensor(y_val, dtype=torch.long)))
            if vl < best - 1e-6:
                best, best_ep, wait = vl, ep, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


def prediktor_lstm(d: pd.DataFrame, m: pd.DataFrame, catat: dict):
    kelas = VARIETAS_URUT
    y_all = m["target_varietas"].map({k: i for i, k in enumerate(kelas)}).to_numpy()

    def fn(bag: pd.Series) -> list[np.ndarray]:
        tr, va, te = (np.where(bag == b)[0] for b in ("train", "val", "test"))
        batas = m.loc[np.concatenate([tr, va]), "mulai"].max() - pd.Timedelta(days=1)
        Xtr, rtr = bangun_x(d, m, batas, tr, GESER)
        Xva, rva = bangun_x(d, m, batas, va, [0])
        Xte, _ = bangun_x(d, m, batas, te, [0])
        Xfit, rfit = bangun_x(d, m, batas, np.concatenate([tr, va]), GESER)
        hasil, epochs = [], []
        for s in SEED_LIST:
            _, ep = latih(Xtr, y_all[rtr], len(kelas), s, Xva, y_all[rva])
            ep = max(ep, 1)
            model, _ = latih(Xfit, y_all[rfit], len(kelas), s, epoch_tetap=ep)
            with torch.no_grad():
                hasil.append(torch.softmax(model(torch.tensor(Xte)), 1).numpy())
            epochs.append(ep)
        catat.setdefault("epoch_terbaik", {})[str(m.loc[te, "musim_tanam"].iloc[0])] = epochs
        if bag.equals(m["bagian"]):
            catat["proba"] = hasil[0]
        return hasil
    return fn


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 4)
    d = baca()
    m = daftar_musim(d)
    out = folder_run("E16_lstm_varietas", "LSTM_Varietas")
    catat: dict = {}
    nama = "LSTM (cuaca harian 90 hari sebelum + tanah + musim)"
    ev = evaluasi(m, {nama: prediktor_lstm(d, m, catat)})
    ev["tabel_utama"].round(4).to_csv(os.path.join(out, "metrik_test_utama.csv"))
    ev["tabel_berjalan"].round(4).to_csv(os.path.join(out, "metrik_evaluasi_berjalan.csv"))
    ev["per_tahun"].round(4).to_csv(os.path.join(out, "akurasi_per_tahun.csv"))
    te = m["bagian"] == "test"
    pr = catat["proba"]
    top = np.argsort(-pr, axis=1, kind="mergesort")[:, :3]
    rek = m.loc[te, ["id_lokasi", "kecamatan", "musim_tanam", "target_varietas"]].copy()
    for k in range(3):
        rek[f"rekomendasi_{k + 1}"] = [VARIETAS_URUT[i] for i in top[:, k]]
        rek[f"prob_{k + 1}"] = [round(float(pr[j, i]), 3) for j, i in enumerate(top[:, k])]
    rek.to_csv(os.path.join(out, "rekomendasi_top3_test.csv"), index=False)
    json.dump({"geser_augmentasi": GESER, "max_epoch": MAX_EPOCH, "patience": PATIENCE, "batch": BATCH, "lr": LR,
               "epoch_terbaik_per_lipatan": catat["epoch_terbaik"], "durasi_detik": round(time.time() - t0, 1)},
              open(os.path.join(out, "info_run.json"), "w"), indent=2)
    with open(os.path.join(out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("# E16 - LSTM prediksi varietas per kecamatan & musim\n\n")
        f.write("Input urutan 90 hari x 20 kolom (cuaca harian + tanah + jenis musim), arsitektur proposal "
                "128-64-32, rata-rata 5 seed.\n\n")
        f.write("## Test utama\n\n" + tabel_md(ev["tabel_utama"]) + "\n\n")
        f.write("## Evaluasi berjalan 2020-2025 (lebih andal)\n\n" + tabel_md(ev["tabel_berjalan"]) + "\n\n")
        f.write("## Akurasi per tahun uji\n\n" + tabel_md(ev["per_tahun"]) + "\n")
    pd.set_option("display.width", 200)
    for k in ("tabel_utama", "tabel_berjalan", "per_tahun"):
        print(ev[k].round(3).to_string(), "\n")
    print("epoch terbaik:", catat["epoch_terbaik"])
    print(f"[E16] selesai {time.time() - t0:.0f} dtk -> {out}")


if __name__ == "__main__":
    main()
