"""Data bersama untuk E15-E17 (dataset gabungan harian 10 kecamatan, 2016-2025).

Sumber: data/raw/dummy_gabungan_10_kecamatan/dataset_gabungan_harian.csv
(cuaca riil multisumber + tanah dummy Tabel 3.2 + label varietas Tabel 3.7 per musim tanam).

Aturan anti-bocor:
- Statistik normalisasi dihitung dari data TRAIN saja (tanggal <= 2023-09-30).
- Prediksi varietas untuk sebuah musim hanya memakai cuaca SEBELUM musim itu dimulai (jendela 90 hari),
  karena label dibuat dari cuaca SELAMA musim tersebut.
- Pembagian kronologis per musim tanam:
    train : musim yang mulai Apr 2016 .. Apr 2023 (MT II 2016 .. MT II 2023)        -> 15 musim x 10 kecamatan
    val   : MT I 2023/2024, MT II 2024                                              ->  2 musim x 10
    test  : MT I 2024/2025, MT II 2025                                              ->  2 musim x 10
  MT I 2015/2016 dibuang (tidak ada cuaca sebelumnya); MT I 2025/2026 dibuang (musim baru berjalan 3 bulan,
  labelnya dihitung dari cuaca yang belum lengkap).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

DATA = "data/raw/dummy_gabungan_10_kecamatan/dataset_gabungan_harian.csv"
CUACA = ["curah_hujan", "suhu_rata_rata", "suhu_maksimal", "suhu_minimum", "kelembaban_rata_rata", "lama_penyinaran"]
TANAH_NUM = ["ph_tanah", "nitrogen_mg_kg", "fosfor_mg_kg", "kalium_mg_kg", "karbon_organik_persen", "elevasi_mdpl"]
WINDOW = 90
KOMODITAS = {"Ciherang": "Padi", "IR64": "Padi", "Inpari-32": "Padi", "Inpari-42": "Padi", "BISI-18": "Jagung",
             "NK-212": "Jagung", "Pioneer P-27": "Jagung", "Anjasmoro": "Kedelai", "Grobogan": "Kedelai",
             "Argomulyo": "Kedelai"}
VARIETAS_URUT = list(KOMODITAS)  # urutan Tabel 3.7
SEED_LIST = [42, 7, 123, 2024, 99]

TRAIN_AKHIR_MULAI = pd.Timestamp("2023-04-01")   # musim terakhir train dimulai pada tanggal ini
VAL_AKHIR_MULAI = pd.Timestamp("2024-04-01")
TEST_AKHIR_MULAI = pd.Timestamp("2025-04-01")


def baca() -> pd.DataFrame:
    d = pd.read_csv(DATA, parse_dates=["tanggal"])
    return d.sort_values(["id_lokasi", "tanggal"]).reset_index(drop=True)


def normalisasi_cuaca(d: pd.DataFrame, batas_train: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Hujan log1p, lalu Z-score dengan statistik train. Tambah sin/cos hari-dalam-tahun."""
    x = d[CUACA].astype(float).copy()
    x["curah_hujan"] = np.log1p(x["curah_hujan"].clip(lower=0))
    fit = d["tanggal"] <= batas_train
    mu, sd = x[fit].mean(), x[fit].std(ddof=0)
    z = ((x - mu) / sd).add_prefix("z_")
    doy = d["tanggal"].dt.dayofyear
    z["z_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    z["z_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    stat = {"mean": mu.round(4).to_dict(), "std": sd.round(4).to_dict(), "catatan": "curah_hujan dalam skala log1p"}
    return pd.concat([d, z], axis=1), stat


def mulai_musim(musim: str) -> pd.Timestamp:
    """'MT I 2016/2017' -> 2016-10-01; 'MT II 2017' -> 2017-04-01."""
    if musim.startswith("MT II "):
        return pd.Timestamp(f"{musim[6:10]}-04-01")
    return pd.Timestamp(f"{musim[5:9]}-10-01")


def daftar_musim(d: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per (kecamatan, musim) dengan label, tanggal mulai, dan bagian (train/val/test)."""
    m = d.drop_duplicates(["id_lokasi", "musim_tanam"])[
        ["id_lokasi", "kecamatan", "kabupaten", "musim_tanam", "target_komoditas", "target_varietas"]].copy()
    m["mulai"] = m["musim_tanam"].map(mulai_musim)
    m["mt_ii"] = m["musim_tanam"].str.startswith("MT II").astype(int)
    awal_data = d["tanggal"].min()
    m = m[(m["mulai"] - pd.Timedelta(days=WINDOW) >= awal_data) & (m["mulai"] <= TEST_AKHIR_MULAI)]
    m["bagian"] = np.where(m["mulai"] <= TRAIN_AKHIR_MULAI, "train",
                           np.where(m["mulai"] <= VAL_AKHIR_MULAI, "val", "test"))
    return m.sort_values(["mulai", "id_lokasi"]).reset_index(drop=True)


def fitur_tanah(d: pd.DataFrame, lokasi_train: list[str]) -> pd.DataFrame:
    """Fitur tanah statis per kecamatan: numerik ter-standar + one-hot tekstur + drainase + risiko ordinal."""
    t = d.drop_duplicates("id_lokasi").set_index("id_lokasi")
    out = pd.DataFrame(index=t.index)
    num = t[TANAH_NUM].astype(float)
    mu, sd = num.loc[lokasi_train].mean(), num.loc[lokasi_train].std(ddof=0).replace(0, 1)
    out[[f"t_{c}" for c in TANAH_NUM]] = ((num - mu) / sd).to_numpy()
    for tek in ["Pasir", "Lanau", "Lempung"]:
        out[f"t_tekstur_{tek.lower()}"] = (t["tekstur_tanah"] == tek).astype(float)
    out["t_drainase_rusak"] = (t["drainase"] == "Rusak").astype(float)
    out["t_risiko"] = t["resiko_bencana_hama"].map({"Rendah": 0.0, "Sedang": 0.5, "Tinggi": 1.0})
    return out


def jendela_sebelum(dz: pd.DataFrame, lokasi: str, mulai: pd.Timestamp, mundur: int = 0) -> pd.DataFrame:
    """Cuaca harian [mulai - mundur - WINDOW, mulai - mundur) untuk satu kecamatan."""
    akhir = mulai - pd.Timedelta(days=mundur)
    g = dz[(dz["id_lokasi"] == lokasi) & (dz["tanggal"] < akhir) & (dz["tanggal"] >= akhir - pd.Timedelta(days=WINDOW))]
    assert len(g) == WINDOW, (lokasi, mulai, len(g))
    return g


def metrik_klasifikasi(y_true: np.ndarray, proba: np.ndarray, kelas: list[str], komoditas: dict[str, str]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    pred = np.array(kelas)[proba.argmax(1)]
    top3 = np.argsort(-proba, axis=1, kind="mergesort")[:, :3]
    idx = {k: i for i, k in enumerate(kelas)}
    benar3 = [idx.get(y, -1) in row for y, row in zip(y_true, top3)]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "top3_accuracy": float(np.mean(benar3)),
        "komoditas_tepat": float(np.mean([komoditas[a] == komoditas[b] for a, b in zip(y_true, pred)])),
    }


def baseline_varietas(m: pd.DataFrame, kelas: list[str], bag: pd.Series | None = None) -> dict[str, np.ndarray]:
    """Tebakan tanpa model untuk data test: probabilitas (n_test x n_kelas). Train+val dipakai sebagai riwayat."""
    bag = m["bagian"] if bag is None else bag
    tr, te = m[bag.isin(["train", "val"])], m[bag == "test"]
    idx = {k: i for i, k in enumerate(kelas)}

    def dari_hitungan(vc: pd.Series) -> np.ndarray:
        p = np.zeros(len(kelas))
        for k, v in vc.items():
            p[idx[k]] = v
        # pemecah seri kecil agar urutan Top-3 stabil: frekuensi global train
        return p + 1e-3 * glob

    glob = np.zeros(len(kelas))
    for k, v in tr["target_varietas"].value_counts().items():
        glob[idx[k]] = v / len(tr)
    mayoritas = np.tile(glob, (len(te), 1))
    per_lok = np.vstack([dari_hitungan(tr[tr["id_lokasi"] == l]["target_varietas"].value_counts()) for l in te["id_lokasi"]])
    per_lok_musim = np.vstack([
        dari_hitungan(tr[(tr["id_lokasi"] == l) & (tr["mt_ii"] == s)]["target_varietas"].value_counts())
        for l, s in zip(te["id_lokasi"], te["mt_ii"])])
    return {"Mayoritas global (selalu varietas terbanyak)": mayoritas,
            "Mayoritas per kecamatan": per_lok,
            "Mayoritas per kecamatan & jenis musim": per_lok_musim}


def folder_run(kode: str, nama: str) -> str:
    from datetime import datetime
    base = os.environ.get("HASIL_DIR", "results")
    f = os.path.join(base, "eksperimen", kode, datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + nama)
    os.makedirs(f, exist_ok=True)
    return f


def tabel_md(df: pd.DataFrame, desimal: int = 3) -> str:
    """DataFrame -> tabel Markdown (tanpa dependensi tabulate)."""
    kol = [str(df.index.name or "")] + [str(c) for c in df.columns]
    baris = ["| " + " | ".join(kol) + " |", "|" + "---|" * len(kol)]
    for i, r in df.iterrows():
        sel = [f"{v:.{desimal}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r]
        baris.append("| " + " | ".join([str(i)] + sel) + " |")
    return "\n".join(baris)


def lipatan_berjalan(m: pd.DataFrame, tahun_uji=range(2020, 2026)) -> list[tuple[str, pd.Series]]:
    """Evaluasi berjalan (walk-forward). Untuk tahun uji Y: test = MT I (Y-1)/Y + MT II Y,
    val = dua musim sebelumnya, train = semua musim sebelum val. Mengembalikan [(nama, bagian), ...]."""
    out = []
    for y in tahun_uji:
        uji_awal = pd.Timestamp(f"{y - 1}-10-01")
        val_awal = pd.Timestamp(f"{y - 2}-10-01")
        bag = pd.Series("buang", index=m.index)
        bag[m["mulai"] < val_awal] = "train"
        bag[(m["mulai"] >= val_awal) & (m["mulai"] < uji_awal)] = "val"
        bag[(m["mulai"] >= uji_awal) & (m["mulai"] <= pd.Timestamp(f"{y}-04-01"))] = "test"
        out.append((f"uji {y - 1}/{y}", bag))
    return out


def evaluasi(m: pd.DataFrame, prediktor: dict, kelas: list[str] | None = None) -> dict:
    """Evaluasi semua prediktor + baseline pada (a) pembagian utama dan (b) evaluasi berjalan 2020-2025.

    prediktor: {nama: fungsi(bag) -> list proba per seed, masing-masing (n_test x n_kelas)}.
    Mengembalikan tabel_utama, tabel_berjalan (prediksi semua lipatan digabung, 120 kecamatan-musim),
    dan akurasi_per_tahun."""
    kelas = kelas or VARIETAS_URUT
    lipatan = [("utama", m["bagian"])] + lipatan_berjalan(m)
    simpan: dict = {}
    for nama_lip, bag in lipatan:
        y = m.loc[bag == "test", "target_varietas"].to_numpy()
        hasil = {k: [p] for k, p in baseline_varietas(m, kelas, bag).items()}
        for nama, fn in prediktor.items():
            print(f"    {nama_lip:15s} {nama}")
            hasil[nama] = fn(bag)
        simpan[nama_lip] = (y, hasil)

    def ringkas(pasangan):
        baris = {}
        for nama in pasangan[0][1]:
            n_seed = len(pasangan[0][1][nama])
            per_seed = []
            for s in range(n_seed):
                y = np.concatenate([yy for yy, _ in pasangan])
                p = np.vstack([h[nama][s] for _, h in pasangan])
                per_seed.append(metrik_klasifikasi(y, p, kelas, KOMODITAS))
            ps = pd.DataFrame(per_seed)
            baris[nama] = ps.mean()
            if n_seed > 1:
                baris[nama + " (sd antar seed)"] = ps.std(ddof=0)
        t = pd.DataFrame(baris).T
        return t

    tabel_utama = ringkas([simpan["utama"]])
    tabel_utama.index.name = "model (test utama: MT I 2024/2025 + MT II 2025, n=20)"
    tabel_berjalan = ringkas([v for k, v in simpan.items() if k != "utama"])
    tabel_berjalan.index.name = "model (evaluasi berjalan 2020-2025, n=120)"
    per_tahun = pd.DataFrame({k: ringkas([v])["accuracy"] for k, v in simpan.items() if k != "utama"}).T
    per_tahun = per_tahun[[c for c in per_tahun.columns if "(sd" not in c]]
    per_tahun.index.name = "tahun uji (accuracy)"
    return {"tabel_utama": tabel_utama, "tabel_berjalan": tabel_berjalan, "per_tahun": per_tahun, "mentah": simpan}
