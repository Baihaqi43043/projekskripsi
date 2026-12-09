"""Mesin prediksi untuk web demo E15-E18 (dataset gabungan 10 kecamatan).

Model dibuat oleh: python -m pipelines.gabungan.buat_bundle_demo   (sesudah E15 dan E18)
"""

from __future__ import annotations

import glob
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from pipelines.gabungan._data import (CUACA, KOMODITAS, TANAH_NUM, VARIETAS_URUT, WINDOW, baca, fitur_tanah,
                                      normalisasi_cuaca)
from pipelines.gabungan.buat_bundle_demo import BATAS_LATIH, OUT, semua_musim
from pipelines.gabungan.e15_lstm_cuaca import AGG, BLOK, HORIZON, N_BLOK, agregat_musim, target_blok
from pipelines.gabungan.e17_rf_varietas import fitur_cuaca_aktual_musim, fitur_cuaca_sebelum
from pipelines.gabungan.e18_hybrid_lstm_rf import AWAL_PRAKIRAAN, klimatologi
from src.models.lstm_encoder import TemporalLSTMEncoder

E15_MODEL = "models/e15_anomali.pt"
E15_TRAIN_AKHIR = pd.Timestamp("2023-09-30")
LABEL_CUACA = {"curah_hujan": ("Curah hujan", "mm"), "suhu_rata_rata": ("Suhu rata-rata", "°C"),
               "suhu_maksimal": ("Suhu maksimum", "°C"), "suhu_minimum": ("Suhu minimum", "°C"),
               "kelembaban_rata_rata": ("Kelembaban", "%"), "lama_penyinaran": ("Lama penyinaran", "jam/hari")}
LABEL_MUSIM = {"hujan_bulanan_musim": ("Hujan per bulan", "mm/bulan"), "suhu_musim": ("Suhu rata-rata", "°C"),
               "kelembaban_musim": ("Kelembaban", "%"), "penyinaran_musim": ("Penyinaran", "jam/hari"),
               "kering_akhir": ("Hujan turun di akhir musim", "0–1")}


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _hasil_terbaru(kode: str, nama: str) -> pd.DataFrame | None:
    f = sorted(glob.glob(os.path.join("results", "eksperimen", kode, "*", nama)))
    return pd.read_csv(f[-1], index_col=0) if f else None


class DemoGabungan:
    def __init__(self) -> None:
        if not os.path.exists(os.path.join(OUT, "meta.json")):
            raise FileNotFoundError("Model demo belum ada. Jalankan: python -m pipelines.gabungan.buat_bundle_demo")
        self.d = baca()
        self.m = semua_musim(self.d)
        self.lokasi = sorted(self.d["id_lokasi"].unique())
        self.info_lokasi = self.d.drop_duplicates("id_lokasi").set_index("id_lokasi")
        self.tanah_std = fitur_tanah(self.d, self.lokasi)
        num = self.info_lokasi[TANAH_NUM].astype(float)
        self.tanah_mu, self.tanah_sd = num.mean(), num.std(ddof=0).replace(0, 1)
        self.tabel_var = pd.read_csv("data/raw/dummy_gabungan_10_kecamatan/varietas_tabel_3_7.csv").set_index(
            "nama_varietas")
        self.skor = pd.read_csv("data/raw/dummy_gabungan_10_kecamatan/skor_varietas_per_musim.csv")
        self.prak = pd.read_csv("data/processed/gabungan/prakiraan_demo.csv", parse_dates=["mulai"])
        self.rf17 = joblib.load(os.path.join(OUT, "rf_e17.joblib"))
        self.rf18 = {n: joblib.load(os.path.join(OUT, f"rf_e18_{n}.joblib")) for n in ("2", "5")}
        ck = torch.load(os.path.join(OUT, "lstm_e16.pt"), weights_only=False)
        self.lstm16 = TemporalLSTMEncoder(input_dim=ck["input_dim"], num_classes=len(VARIETAS_URUT))
        self.lstm16.load_state_dict(ck["state_dict"])
        self.lstm16.eval()
        self.dz16, _ = normalisasi_cuaca(self.d, pd.Timestamp(ck["batas_norm"]))
        self.seri16 = {l: g.set_index("tanggal")[[f"z_{c}" for c in CUACA] + ["z_doy_sin", "z_doy_cos"]]
                       for l, g in self.dz16.groupby("id_lokasi")}
        # E15
        ck15 = torch.load(E15_MODEL, weights_only=False)
        self.e15 = TemporalLSTMEncoder(input_dim=ck15["input_dim"], num_classes=ck15["out_dim"])
        self.e15.load_state_dict(ck15["state_dict"])
        self.e15.eval()
        self.e15_ck = ck15
        self.seri = {l: g.reset_index(drop=True) for l, g in self.d.groupby("id_lokasi")}
        self.klim15 = {l: klimatologi(g[g["tanggal"] <= E15_TRAIN_AKHIR]) for l, g in self.seri.items()}
        self.metrik = self._metrik()

    # ------------------------------------------------------------------ meta
    def _metrik(self) -> dict:
        out = {}
        e15 = _hasil_terbaru("E15_lstm_cuaca", "mae_ringkas_test.csv")
        if e15 is not None:
            out["cuaca"] = [{"parameter": LABEL_CUACA[c][0], "satuan": e15.loc[c, "satuan"],
                             "lstm": _r(e15.loc[c, "LSTM anomali"]), "klimatologi": _r(e15.loc[c, "Klimatologi"]),
                             "persistence": _r(e15.loc[c, "Persistence"])} for c in CUACA]
        pilih = {
            "lstm": ("E16_lstm_varietas", "LSTM (cuaca harian 90 hari sebelum + tanah + musim)"),
            "rf": ("E17_rf_varietas", "RF (cuaca 90 hari sebelum + tanah + musim)"),
            "hybrid_2": ("E18_hybrid_lstm_rf", "Hybrid ringkas: RF + LSTM (hujan, kering_akhir)"),
            "hybrid_5": ("E18_hybrid_lstm_rf", "Hybrid 5: RF + LSTM 5 ringkasan musim"),
        }
        for k, (kode, baris) in pilih.items():
            t = _hasil_terbaru(kode, "metrik_evaluasi_berjalan.csv")
            if t is None or baris not in t.index:
                continue
            bl = "Mayoritas per kecamatan & jenis musim"
            out[k] = {"model": {c: _r(t.loc[baris, c], 3) for c in t.columns},
                      "tebakan": {c: _r(t.loc[bl, c], 3) for c in t.columns}}
        return out

    def meta(self) -> dict:
        lok = [{"id": l, "kecamatan": r["kecamatan"], "kabupaten": r["kabupaten"],
                "tanah": {"tekstur_tanah": r["tekstur_tanah"], "ph_tanah": float(r["ph_tanah"]),
                          "nitrogen_mg_kg": float(r["nitrogen_mg_kg"]), "fosfor_mg_kg": float(r["fosfor_mg_kg"]),
                          "kalium_mg_kg": float(r["kalium_mg_kg"]),
                          "karbon_organik_persen": float(r["karbon_organik_persen"]), "drainase": r["drainase"],
                          "resiko_bencana_hama": r["resiko_bencana_hama"], "elevasi_mdpl": float(r["elevasi_mdpl"])}}
               for l, r in self.info_lokasi.iterrows()]
        musim = self.m.drop_duplicates("musim_tanam")[["musim_tanam", "mulai", "bagian"]]
        return {
            "lokasi": lok,
            "musim": [{"nama": r["musim_tanam"], "mulai": str(r["mulai"].date()), "status": self._status(r["mulai"]),
                       "hybrid": bool(r["mulai"] >= AWAL_PRAKIRAAN)} for _, r in musim.iterrows()],
            "tanggal_cuaca": {"min": str((self.d["tanggal"].min() + pd.Timedelta(days=WINDOW)).date()),
                              "maks": str((self.d["tanggal"].max() + pd.Timedelta(days=1)).date()),
                              "data_akhir": str(self.d["tanggal"].max().date())},
            "parameter_cuaca": [{"kode": c, "nama": LABEL_CUACA[c][0], "satuan": LABEL_CUACA[c][1]} for c in CUACA],
            "metrik": self.metrik,
        }

    @staticmethod
    def _status(mulai: pd.Timestamp) -> str:
        if mulai <= BATAS_LATIH:
            return "latih"
        return "berjalan" if mulai >= pd.Timestamp("2025-10-01") else "uji"

    # ------------------------------------------------------------------ E15 cuaca
    def cuaca(self, id_lokasi: str, tanggal: str) -> dict:
        g = self.seri[id_lokasi]
        t = pd.Timestamp(tanggal)
        idx = int(np.searchsorted(g["tanggal"].to_numpy(), np.datetime64(t)))
        if idx < WINDOW:
            raise ValueError("Tanggal terlalu awal: butuh 90 hari data sebelumnya.")
        if t > g["tanggal"].max() + pd.Timedelta(days=1):
            raise ValueError("Tanggal melewati data terakhir + 1 hari.")
        win = g.iloc[idx - WINDOW: idx]
        nm = self.e15_ck["norm"]
        x = win[CUACA].astype(float).copy()
        x["curah_hujan"] = np.log1p(x["curah_hujan"].clip(lower=0))
        z = ((x - pd.Series(nm["mean"])) / pd.Series(nm["std"]))[CUACA].to_numpy(np.float32)
        doy = win["tanggal"].dt.dayofyear.to_numpy()
        oh = np.zeros((WINDOW, len(self.lokasi)), np.float32)
        oh[:, self.e15_ck["lokasi"].index(id_lokasi)] = 1
        inp = np.concatenate([z, np.sin(2 * np.pi * doy / 365.25)[:, None], np.cos(2 * np.pi * doy / 365.25)[:, None],
                              oh], 1)[None].astype(np.float32)
        with torch.no_grad():
            pz = self.e15(torch.tensor(inp)).numpy()[0]
        hari = pd.date_range(t, periods=HORIZON)
        klim = target_blok(self.klim15[id_lokasi][hari.dayofyear.to_numpy().clip(max=365) - 1], 0)
        pred = (pz * self.e15_ck["target_std"] + self.e15_ck["target_mean"]).reshape(N_BLOK, len(CUACA)) + klim
        pred[:, 0] = np.clip(pred[:, 0], 0, None)
        akt_df = g[(g["tanggal"] >= t) & (g["tanggal"] < t + pd.Timedelta(days=HORIZON))]
        blok = []
        for k in range(N_BLOK):
            a0, a1 = t + pd.Timedelta(days=BLOK * k), t + pd.Timedelta(days=BLOK * (k + 1) - 1)
            b = akt_df[(akt_df["tanggal"] >= a0) & (akt_df["tanggal"] <= a1)]
            aktual = None
            if len(b) == BLOK:
                aktual = b[CUACA].mean().to_dict()
                aktual["curah_hujan"] = float(b["curah_hujan"].sum())
            blok.append({"mulai": str(a0.date()), "akhir": str(a1.date()),
                         "lstm": {c: _r(pred[k, j]) for j, c in enumerate(CUACA)},
                         "klimatologi": {c: _r(klim[k, j]) for j, c in enumerate(CUACA)},
                         "aktual": None if aktual is None else {c: _r(aktual[c]) for c in CUACA}})
        agg_p, agg_k = agregat_musim(pred[None])[0], agregat_musim(klim[None])[0]
        agg_a = None
        if all(b["aktual"] for b in blok):
            arr = np.array([[b["aktual"][c] for c in CUACA] for b in blok])[None]
            agg_a = agregat_musim(arr)[0]
        return {
            "lokasi": self._lok(id_lokasi), "tanggal": str(t.date()),
            "riwayat": {"tanggal": [str(x.date()) for x in win["tanggal"]],
                        **{c: [_r(v) for v in win[c]] for c in CUACA}},
            "blok": blok,
            "musim": [{"kode": c, "nama": LABEL_MUSIM[c][0], "satuan": LABEL_MUSIM[c][1], "lstm": _r(agg_p[j]),
                       "klimatologi": _r(agg_k[j]), "aktual": None if agg_a is None else _r(agg_a[j])}
                      for j, c in enumerate(AGG)],
            "dalam_data_latih": bool(t + pd.Timedelta(days=HORIZON - 1) <= E15_TRAIN_AKHIR),
        }

    # ------------------------------------------------------------------ varietas
    def _lok(self, id_lokasi: str) -> dict:
        r = self.info_lokasi.loc[id_lokasi]
        return {"id": id_lokasi, "kecamatan": r["kecamatan"], "kabupaten": r["kabupaten"]}

    def _baris_musim(self, id_lokasi: str, musim: str) -> pd.DataFrame:
        r = self.m[(self.m["id_lokasi"] == id_lokasi) & (self.m["musim_tanam"] == musim)]
        if r.empty:
            raise ValueError(f"Musim {musim} tidak tersedia untuk {id_lokasi}.")
        return r

    def _tanah(self, id_lokasi: str, ubah: dict | None) -> tuple[np.ndarray, dict]:
        base = self.info_lokasi.loc[id_lokasi]
        raw = {k: base[k] for k in TANAH_NUM + ["tekstur_tanah", "drainase", "resiko_bencana_hama"]}
        for k, v in (ubah or {}).items():
            if k in raw and v not in (None, ""):
                raw[k] = float(v) if k in TANAH_NUM else str(v)
        vec = [(float(raw[c]) - self.tanah_mu[c]) / self.tanah_sd[c] for c in TANAH_NUM]
        vec += [float(raw["tekstur_tanah"] == t) for t in ("Pasir", "Lanau", "Lempung")]
        vec += [float(raw["drainase"] == "Rusak"),
                {"Rendah": 0.0, "Sedang": 0.5, "Tinggi": 1.0}[raw["resiko_bencana_hama"]]]
        return np.array(vec, float), {k: (v if isinstance(v, str) else float(v)) for k, v in raw.items()}

    def _fitur_rf(self, r: pd.DataFrame, tanah_vec: np.ndarray) -> pd.DataFrame:
        X = fitur_cuaca_sebelum(self.d, r)
        for c, v in zip(self.tanah_std.columns, tanah_vec):
            X[c] = v
        X["musim_mt_ii"] = float(r["mt_ii"].iloc[0])
        return X

    def _proba_rf(self, bundle: dict, X: pd.DataFrame) -> np.ndarray:
        rf = bundle["model"]
        p = np.zeros(len(VARIETAS_URUT))
        p[[VARIETAS_URUT.index(c) for c in rf.classes_]] = rf.predict_proba(X[bundle["fitur"]])[0]
        return p

    def varietas(self, model: str, id_lokasi: str, musim: str, tanah: dict | None = None, varian: str = "2") -> dict:
        r = self._baris_musim(id_lokasi, musim)
        mulai = r["mulai"].iloc[0]
        vec, tanah_raw = self._tanah(id_lokasi, tanah)
        tambahan: dict[str, Any] = {}
        if model == "lstm":
            akhir = mulai - pd.Timedelta(days=1)
            w = self.seri16[id_lokasi].loc[akhir - pd.Timedelta(days=WINDOW - 1): akhir].to_numpy(np.float32)
            statis = np.concatenate([vec, [float(r["mt_ii"].iloc[0])]]).astype(np.float32)
            x = np.concatenate([w, np.tile(statis, (WINDOW, 1))], 1)[None]
            with torch.no_grad():
                p = torch.softmax(self.lstm16(torch.tensor(x)), 1).numpy()[0]
        elif model == "rf":
            p = self._proba_rf(self.rf17, self._fitur_rf(r, vec))
        elif model == "hybrid":
            if mulai < AWAL_PRAKIRAAN:
                raise ValueError("Hybrid tersedia mulai MT II 2017 (butuh 1 tahun riwayat untuk prakiraan).")
            varian = "5" if str(varian) == "5" else "2"
            b = self.rf18[varian]
            pr = self.prak[(self.prak["id_lokasi"] == id_lokasi) & (self.prak["mulai"] == mulai)].iloc[0]
            X = self._fitur_rf(r, vec)
            for c in b["parameter_musim"]:
                X[f"lstm_{c}"] = pr[f"lstm_{c}"]
            p = self._proba_rf(b, X)
            akt = fitur_cuaca_aktual_musim(self.d, r).iloc[0].to_numpy()
            tambahan["prakiraan"] = [
                {"kode": c, "nama": LABEL_MUSIM[c][0], "satuan": LABEL_MUSIM[c][1], "lstm": _r(pr[f"lstm_{c}"]),
                 "klimatologi": _r(pr[f"klim_{c}"]), "aktual": _r(akt[j]), "dipakai": c in b["parameter_musim"]}
                for j, c in enumerate(AGG)]
            tambahan["varian"] = varian
        else:
            raise ValueError("model harus lstm, rf, atau hybrid")

        urut = np.argsort(-p, kind="mergesort")
        daftar = []
        for i in urut:
            n = VARIETAS_URUT[i]
            v = self.tabel_var.loc[n]
            daftar.append({"nama": n, "komoditas": KOMODITAS[n], "prob": round(float(p[i]), 4),
                           "umur_panen_hari": str(v["umur_panen_hari"]),
                           "potensi_hasil_ton_ha": str(v["potensi_hasil_ton_ha"]),
                           "ketahanan_hama": v["ketahanan_hama"], "kebutuhan_air": v["kebutuhan_air"]})
        sk = self.skor[(self.skor["id_lokasi"] == id_lokasi) & (self.skor["musim_tanam"] == musim)].sort_values(
            "peringkat")
        status = self._status(mulai)
        return {
            "lokasi": self._lok(id_lokasi), "musim": musim, "mulai": str(mulai.date()), "status": status,
            "jendela_cuaca": [str((mulai - pd.Timedelta(days=WINDOW)).date()), str((mulai - pd.Timedelta(days=1)).date())],
            "tanah": tanah_raw, "tanah_diubah": bool(tanah),
            "rekomendasi": daftar,
            "jawaban_dataset": {"varietas": r["target_varietas"].iloc[0], "komoditas": r["target_komoditas"].iloc[0],
                                "top3": sk["nama_varietas"].head(3).tolist(),
                                "sebagian": status == "berjalan"},
            **tambahan,
        }
