"""E15 - LSTM untuk prediksi CUACA saja (10 kecamatan, data harian 2016-2025).

Tugas: dari cuaca harian 90 hari terakhir, ramal 6 blok 30 hari ke depan (~1 musim tanam = 180 hari) untuk
6 parameter: curah hujan (jumlah mm per 30 hari) serta suhu rata-rata/maks/min, kelembaban, lama penyinaran
(rata-rata per 30 hari). Keluaran berupa PARAMETER CUACA, sehingga nanti bisa langsung dipakai Random Forest.

Input per hari: 6 cuaca ter-normalisasi + sin/cos hari-dalam-tahun + one-hot kecamatan (10) = 18 kolom.
Arsitektur proposal: LSTM 128 -> LSTM 64 -> Dense 32 -> 36 keluaran (6 blok x 6 parameter).
Pembagian kronologis berdasarkan tanggal awal ramalan (t) dan ujung ramalan (t+180):
  train : t+180 <= 2023-09-30          val : t >= 2023-10-01 dan t+180 <= 2024-09-30
  test  : t >= 2024-10-01 dan t+180 <= 2025-12-31
Pembanding tanpa model: klimatologi (rata-rata periode kalender yang sama tahun-tahun train) dan
persistence (30 hari terakhir dianggap berulang).

Output:
  results/eksperimen/E15_lstm_cuaca/<run>/  metrik, laporan.md, kurva loss
  data/processed/gabungan/prakiraan_musim_lstm.csv   prakiraan di setiap awal musim (untuk RF gabungan)

Jalankan: python -m pipelines.gabungan.e15_lstm_cuaca
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from pipelines.gabungan._data import CUACA, WINDOW, baca, daftar_musim, folder_run, normalisasi_cuaca, tabel_md
from src.models.lstm_encoder import predict_forecast, train_forecast_encoder

BLOK, N_BLOK = 30, 6
HORIZON = BLOK * N_BLOK
SEEDS = [42, 7, 123]
STRIDE_TRAIN = 3
TRAIN_AKHIR = pd.Timestamp("2023-09-30")
VAL_MULAI, VAL_AKHIR = pd.Timestamp("2023-10-01"), pd.Timestamp("2024-09-30")
TEST_MULAI, TEST_AKHIR = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-12-31")
OUT_DATA = "data/processed/gabungan"
SATUAN = {"curah_hujan": "mm/30 hari", "suhu_rata_rata": "°C", "suhu_maksimal": "°C", "suhu_minimum": "°C",
          "kelembaban_rata_rata": "%", "lama_penyinaran": "jam/hari"}


def target_blok(raw: np.ndarray, i: int) -> np.ndarray:
    """raw: (hari, 6) satuan asli. Blok k = hari [i+30k, i+30k+30). Hujan dijumlah, lainnya dirata-rata."""
    out = np.empty((N_BLOK, len(CUACA)), np.float32)
    for k in range(N_BLOK):
        b = raw[i + BLOK * k: i + BLOK * (k + 1)]
        out[k] = b.mean(0)
        out[k, 0] = b[:, 0].sum()
    return out


def susun(dz: pd.DataFrame, lokasi: list[str]):
    in_cols = [f"z_{c}" for c in CUACA] + ["z_doy_sin", "z_doy_cos"]
    X, Y, P, C, meta = [], [], [], [], []
    for li, (loc, g) in enumerate(dz.groupby("id_lokasi", sort=True)):
        a = g[in_cols].to_numpy(np.float32)
        oh = np.zeros((len(g), len(lokasi)), np.float32)
        oh[:, lokasi.index(loc)] = 1
        a = np.concatenate([a, oh], 1)
        raw = g[CUACA].to_numpy(np.float32)
        tgl = g["tanggal"].to_numpy()
        # klimatologi harian per kecamatan dari tahun-tahun train (dihaluskan +-7 hari)
        tr = g[g["tanggal"] <= TRAIN_AKHIR]
        doy_tr = tr["tanggal"].dt.dayofyear.clip(upper=365).to_numpy()
        klim = np.vstack([tr[CUACA].to_numpy()[doy_tr == d].mean(0) for d in range(1, 366)])
        klim = np.vstack([klim[np.arange(d - 7, d + 8) % 365].mean(0) for d in range(365)])
        doy = g["tanggal"].dt.dayofyear.clip(upper=365).to_numpy() - 1
        for i in range(WINDOW, len(g) - HORIZON + 1):
            X.append(a[i - WINDOW:i])
            Y.append(target_blok(raw, i))
            last = raw[i - BLOK:i]
            p = np.tile(last.mean(0), (N_BLOK, 1))
            p[:, 0] = last[:, 0].sum()
            P.append(p)
            C.append(target_blok(klim[doy[i:i + HORIZON]], 0))
            meta.append((loc, pd.Timestamp(tgl[i])))
    m = pd.DataFrame(meta, columns=["id_lokasi", "awal"])
    m["ujung"] = m["awal"] + pd.Timedelta(days=HORIZON - 1)
    return np.stack(X), np.stack(Y), np.stack(P), np.stack(C), m


def mae_tabel(y: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """MAE per parameter (baris) per blok (kolom) + rata-rata 6 blok."""
    e = np.abs(y - pred).mean(0)  # (blok, param)
    t = pd.DataFrame(e.T, index=CUACA, columns=[f"blok{k + 1}" for k in range(N_BLOK)])
    t["rata2"] = t.mean(axis=1)
    return t


def agregat_musim(b: np.ndarray) -> np.ndarray:
    """Dari 6 blok -> parameter musim: hujan bulanan, suhu, kelembaban, penyinaran, kering_akhir."""
    hujan = b[:, :, 0]
    awal, akhir = hujan[:, :3].mean(1), hujan[:, 3:].mean(1)
    return np.column_stack([hujan.mean(1), b[:, :, 1].mean(1), b[:, :, 4].mean(1), b[:, :, 5].mean(1),
                            np.clip(1 - akhir / np.maximum(awal, 1.0), 0, 1)])


AGG = ["hujan_bulanan_musim", "suhu_musim", "kelembaban_musim", "penyinaran_musim", "kering_akhir"]


def main() -> None:
    t0 = time.time()
    d = baca()
    dz, stat = normalisasi_cuaca(d, TRAIN_AKHIR)
    lokasi = sorted(d["id_lokasi"].unique())
    X, Y, P, C, meta = susun(dz, lokasi)
    tr = (meta["ujung"] <= TRAIN_AKHIR).to_numpy()
    va = ((meta["awal"] >= VAL_MULAI) & (meta["ujung"] <= VAL_AKHIR)).to_numpy()
    te = ((meta["awal"] >= TEST_MULAI) & (meta["ujung"] <= TEST_AKHIR)).to_numpy()
    idx_tr = np.where(tr)[0][::STRIDE_TRAIN]
    print(f"[E15] sampel train {len(idx_tr)} (stride {STRIDE_TRAIN}), val {va.sum()}, test {te.sum()}")
    out = folder_run("E15_lstm_cuaca", "LSTM_Cuaca")
    torch.set_num_threads(os.cpu_count() or 4)
    # Dua varian: (1) langsung meramal nilai cuaca; (2) meramal ANOMALI terhadap klimatologi, lalu
    # ramalan = klimatologi + anomali. Varian dengan MAE validasi terkecil dipakai untuk prakiraan musim.
    varian, riwayat = {}, {}
    for nama_v, basis in [("LSTM langsung", np.zeros_like(Y)), ("LSTM anomali", C)]:
        flat = (Y - basis).reshape(len(Y), -1)
        mu, sd = flat[tr].mean(0), flat[tr].std(0) + 1e-6
        Yz = (flat - mu) / sd
        preds = []
        for s in SEEDS:
            mdl = train_forecast_encoder(X[idx_tr], Yz[idx_tr], X[va], Yz[va], max_epochs=60, patience=8,
                                         batch_size=64, learning_rate=1e-3, seed=s)
            h = mdl.training_history_
            riwayat[f"{nama_v} s{s}"] = h
            print(f"  {nama_v} seed {s}: epoch terbaik {h['best_epoch']} dari {h['epochs_run']}, "
                  f"val loss {h['best_val_loss']:.4f}")
            pz = np.concatenate([predict_forecast(mdl, X[i:i + 4096]) for i in range(0, len(X), 4096)])
            p = (pz * sd + mu).reshape(Y.shape) + basis
            p[:, :, 0] = np.clip(p[:, :, 0], 0, None)
            preds.append(p)
            if s == SEEDS[0]:
                os.makedirs("models", exist_ok=True)
                torch.save({"state_dict": mdl.state_dict(), "input_dim": X.shape[-1], "out_dim": Yz.shape[1],
                            "target_mean": mu, "target_std": sd, "norm": stat, "lokasi": lokasi,
                            "anomali": nama_v == "LSTM anomali"},
                           f"models/e15_{'anomali' if nama_v == 'LSTM anomali' else 'langsung'}.pt")
        p_mean = np.mean(preds, 0)
        mae_val = float((np.abs(Y[va] - p_mean[va]).mean((0, 1)) / np.abs(Y[va] - C[va]).mean((0, 1))).mean())
        varian[nama_v] = {"pred": p_mean, "per_seed": preds, "mae_val_relatif": mae_val}
        print(f"  {nama_v}: MAE validasi relatif thd klimatologi = {mae_val:.3f}")
    terpilih = min(varian, key=lambda k: varian[k]["mae_val_relatif"])
    pred = varian[terpilih]["pred"]
    print(f"  -> varian terpilih (validasi): {terpilih}")

    # ---- metrik test
    hasil = {}
    for nama, v in varian.items():
        hasil[nama] = mae_tabel(Y[te], v["pred"][te])
    hasil["Klimatologi"] = mae_tabel(Y[te], C[te])
    hasil["Persistence"] = mae_tabel(Y[te], P[te])
    ringkas = pd.DataFrame({k: v["rata2"] for k, v in hasil.items()})
    for nama, v in varian.items():
        ps = pd.DataFrame({i: mae_tabel(Y[te], p[te])["rata2"] for i, p in enumerate(v["per_seed"])})
        ringkas[f"{nama} sd_seed"] = ps.std(axis=1, ddof=0)
        ringkas[f"{nama} vs klim %"] = (1 - ringkas[nama] / ringkas["Klimatologi"]) * 100
    ringkas.insert(0, "satuan", [SATUAN[c] for c in CUACA])
    for k, v in hasil.items():
        v.round(3).to_csv(os.path.join(out, f"mae_per_blok_{k}.csv"))
    ringkas.round(3).to_csv(os.path.join(out, "mae_ringkas_test.csv"))

    # ---- parameter musim (yang nanti dipakai RF) di setiap awal musim
    musim = daftar_musim(d)
    kunci = meta.assign(i=np.arange(len(meta))).set_index(["id_lokasi", "awal"])["i"]
    ada = [(l, t) in kunci.index for l, t in zip(musim["id_lokasi"], musim["mulai"])]
    musim = musim[ada].copy()
    ii = np.array([kunci[(l, t)] for l, t in zip(musim["id_lokasi"], musim["mulai"])])
    agg_pred, agg_true, agg_klim = agregat_musim(pred[ii]), agregat_musim(Y[ii]), agregat_musim(C[ii])
    for j, c in enumerate(AGG):
        musim[f"lstm_{c}"] = agg_pred[:, j].round(3)
        musim[f"aktual_{c}"] = agg_true[:, j].round(3)
        musim[f"klim_{c}"] = agg_klim[:, j].round(3)
    for k in range(N_BLOK):
        for j, c in enumerate(CUACA):
            musim[f"lstm_b{k + 1}_{c}"] = pred[ii, k, j].round(3)
    os.makedirs(OUT_DATA, exist_ok=True)
    musim.drop(columns=["mulai"]).to_csv(os.path.join(OUT_DATA, "prakiraan_musim_lstm.csv"), index=False)
    mt = musim["bagian"] == "test"
    musim_mae = pd.DataFrame({
        terpilih: np.abs(agg_pred[mt.to_numpy()] - agg_true[mt.to_numpy()]).mean(0),
        "Klimatologi": np.abs(agg_klim[mt.to_numpy()] - agg_true[mt.to_numpy()]).mean(0)}, index=AGG)
    musim_mae.round(3).to_csv(os.path.join(out, "mae_parameter_musim_test.csv"))

    # ---- kurva loss
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, h in riwayat.items():
            e = [r["epoch"] for r in h["loss_per_epoch"]]
            ax.plot(e, [r["val_loss"] for r in h["loss_per_epoch"]], label=f"val {k}")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE (skala z)"); ax.legend(fontsize=7); ax.set_title("E15 kurva loss")
        fig.tight_layout(); fig.savefig(os.path.join(out, "kurva_loss.png"), dpi=120); plt.close(fig)
    except Exception as e:  # grafik tidak wajib
        print("  (grafik dilewati:", e, ")")

    info = {"window_hari": WINDOW, "blok_hari": BLOK, "n_blok": N_BLOK, "seeds": SEEDS, "stride_train": STRIDE_TRAIN,
            "n_train": int(len(idx_tr)), "n_val": int(va.sum()), "n_test": int(te.sum()),
            "epoch_terbaik": {k: h["best_epoch"] for k, h in riwayat.items()}, "varian_terpilih": terpilih,
            "mae_val_relatif": {k: round(v["mae_val_relatif"], 4) for k, v in varian.items()},
            "durasi_detik": round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(out, "info_run.json"), "w"), indent=2)
    with open(os.path.join(out, "laporan.md"), "w", encoding="utf-8") as f:
        f.write("# E15 - LSTM prediksi cuaca (10 kecamatan)\n\n")
        f.write(f"Input 90 hari -> ramalan 6 blok x 30 hari (\"LSTM anomali\" = klimatologi + koreksi LSTM). Test: awal ramalan Okt 2024 - Jul 2025 "
                f"({int(te.sum())} ramalan). Rata-rata {len(SEEDS)} seed.\n\n")
        f.write("## MAE rata-rata 6 blok (test)\n\n" + tabel_md(ringkas) + "\n\n")
        f.write("## MAE per blok, LSTM (test)\n\n" + tabel_md(hasil[terpilih]) + "\n\n")
        f.write("## MAE parameter musim di awal musim test (MT I 2024/2025, MT II 2025)\n\n"
                + tabel_md(musim_mae) + "\n")
    print(ringkas.round(3).to_string())
    print(musim_mae.round(3).to_string())
    print(f"[E15] selesai {time.time() - t0:.0f} dtk -> {out}")


if __name__ == "__main__":
    main()
