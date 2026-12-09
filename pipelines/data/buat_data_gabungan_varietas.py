"""Buat dataset gabungan HARIAN cuaca + tanah + varietas untuk 10 kecamatan (2016-2025).

Format meniru DatasetVarietas.csv (satu baris = satu kecamatan per hari, kolom tanah tetap, satu label),
dengan perbaikan: label berlaku untuk SATU MUSIM TANAM, tidak berganti harian.

  Cuaca  (RIIL)  : data/raw/cuaca_10_kecamatan/sumber/ — curah hujan CHIRPS, suhu & kelembaban ERA5-Land,
                   lama penyinaran ERA5 (jam/hari). Lihat KETERANGAN.txt di folder itu.
  Tanah  (DUMMY) : variabel Tabel 3.2 proposal, tetap per kecamatan, kisaran wajar lahan pertanian Aceh.
  Varietas       : 10 varietas Tabel 3.7 proposal (umur panen, potensi hasil, ketahanan hama, kebutuhan air).
  Label  (DUMMY) : per (kecamatan, musim tanam) setiap varietas diberi skor kecocokan 0-100 dari fungsi kontinu
                   (tanpa if-else yang memilih varietas); varietas dengan skor tertinggi menjadi target_varietas.
                   Musim tanam: MT I = Okt-Mar (rendeng), MT II = Apr-Sep (gadu).

Label dipilih dua tahap:
  Tahap 1 (komoditas): skor_lahan = s_air^0,30 x s_suhu^0,15 x s_ph^0,15 x s_hara^0,15 x s_drainase^0,10
                       x s_hama^0,10 x s_hasil^0,05 x s_pola^0,05; kelayakan komoditas = skor_lahan varietas terbaiknya.
  Tahap 2 (varietas) : skor_var = s_air^0,30 x s_umur^0,30 x s_hama^0,10 x s_hasil^0,05 x s_adopsi^0,60
  skor_kecocokan = 100 x kelayakan komoditas x skor_var / skor_var terbaik sekomoditas + noise (sd 2)
  s_air     kebutuhan air varietas vs rata-rata hujan bulanan musim itu (+30 mm/bulan irigasi untuk padi sawah)
  s_suhu    suhu optimum komoditas vs rata-rata suhu musim itu
  s_ph      pH optimum komoditas vs pH tanah
  s_hara    kecukupan N, P, K tanah terhadap kebutuhan komoditas
  s_drainase, s_hama  kondisi lahan vs komoditas & ketahanan hama varietas
  s_hasil   potensi hasil relatif di dalam komoditasnya
  s_pola    pola tanam setempat: porsi luas panen komoditas di kabupaten itu (Distanbun Aceh, ATAP 2024)
  s_umur    umur panen vs pola hujan: hujan cepat habis di akhir musim -> varietas genjah lebih cocok
  s_adopsi  porsi adopsi varietas di kecamatan itu (sekitar angka provinsi, mis. Ciherang ~69% sawah irigasi)
Semua angka optimum adalah ASUMSI dan wajib divalidasi pakar.

Output (data/raw/dummy_gabungan_10_kecamatan/):
  dataset_gabungan_harian.csv     36.530 baris (format seperti DatasetVarietas.csv)
  skor_varietas_per_musim.csv     skor ke-10 varietas untuk setiap kecamatan-musim (untuk Top-K)
  tanah_lokasi.csv                fitur tanah per kecamatan
  varietas_tabel_3_7.csv          10 varietas sesuai Tabel 3.7

Jalankan: python -m pipelines.data.buat_data_gabungan_varietas
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from pipelines.data.fetch_cuaca_kecamatan import LOKASI

SRC = "data/raw/cuaca_10_kecamatan/sumber"
OUT = "data/raw/dummy_gabungan_10_kecamatan"
SEED = 42

# Tabel 3.7 proposal
VARIETAS = pd.DataFrame([
    (1, "Ciherang", "Padi", "116", "7", "Tahan", "Tinggi"),
    (2, "IR64", "Padi", "110", "6,5", "Sedang", "Tinggi"),
    (3, "Inpari-32", "Padi", "114-119", "6,0-6,9", "Tahan", "Tinggi"),
    (4, "Inpari-42", "Padi", "108-115", "7,0-9,5", "Tahan", "Sedang"),
    (5, "BISI-18", "Jagung", "100", "10,5", "Tahan", "Sedang"),
    (6, "NK-212", "Jagung", "95-100", "9-11", "Tahan", "Sedang"),
    (7, "Pioneer P-27", "Jagung", "100-105", "10-13", "Tahan", "Tinggi"),
    (8, "Anjasmoro", "Kedelai", "82-92", "2,0-3,2", "Tahan", "Sedang"),
    (9, "Grobogan", "Kedelai", "76-78", "2,5-3,4", "Tahan", "Rendah"),
    (10, "Argomulyo", "Kedelai", "85-90", "1,5-2,5", "Tahan", "Sedang"),
], columns=["id_varietas", "nama_varietas", "komoditas", "umur_panen_hari", "potensi_hasil_ton_ha",
            "ketahanan_hama", "kebutuhan_air"])

# ---------------------------------------------------------------- asumsi agronomi (perlu validasi pakar)
AIR_OPT = {"Tinggi": (230.0, 85.0), "Sedang": (160.0, 70.0), "Rendah": (110.0, 60.0)}   # mm/bulan
SUHU_OPT = {"Padi": (26.5, 2.5), "Jagung": (27.0, 3.0), "Kedelai": (26.5, 2.5)}            # °C
PH_OPT = {"Padi": (5.8, 0.9), "Jagung": (6.2, 0.9), "Kedelai": (6.4, 0.8)}
HARA_PERLU = {"Padi": (1500, 12, 120), "Jagung": (1800, 15, 150), "Kedelai": (900, 18, 140)}  # N, P, K mg/kg
DRAINASE = {("Padi", "Baik"): 0.95, ("Padi", "Rusak"): 1.0, ("Jagung", "Baik"): 1.0, ("Jagung", "Rusak"): 0.6,
            ("Kedelai", "Baik"): 1.0, ("Kedelai", "Rusak"): 0.55}
RISIKO = {"Rendah": 0.0, "Sedang": 1.0, "Tinggi": 2.0}
TAHAN = {"Tahan": 1.0, "Sedang": 0.5}
BOBOT = {"s_air": 0.30, "s_suhu": 0.15, "s_ph": 0.15, "s_hara": 0.15, "s_drainase": 0.10, "s_hama": 0.10, "s_hasil": 0.05,
         "s_pola": 0.05}
# Tahap 2 (memilih varietas DI DALAM komoditas yang sama; tidak mengubah komoditas mana yang terbaik)
# memakai bobotnya sendiri (faktor tanah/suhu/pola sama untuk semua varietas sekomoditas, jadi tidak ikut).
BOBOT_VARIETAS = {"s_air": 0.30, "s_umur": 0.30, "s_hama": 0.10, "s_hasil": 0.05, "s_adopsi": 0.60}

# Sawah di 10 kecamatan ini sebagian besar beririgasi: air irigasi (mm/bulan) ditambahkan ke hujan untuk padi saja.
IRIGASI_PADI = 30.0

# Pola tanam setempat: luas panen 2024 (ha) per kabupaten, Distanbun Aceh "Kompilasi Data ATAP TPH 2024"
# (Tabel 2.1 padi KSA BPS, Tabel 2.11 jagung, Tabel 2.16 kedelai). Dipakai sebagai s_pola = porsi komoditas
# di kabupaten itu (dihaluskan, relatif terhadap komoditas terbesar), supaya sebaran label mengikuti kenyataan.
LUAS_PANEN_2024 = {
    "Aceh Utara": {"Padi": 61388.4, "Jagung": 5429.0, "Kedelai": 4099.0},
    "Aceh Timur": {"Padi": 28474.4, "Jagung": 1206.0, "Kedelai": 52.0},
    "Bireuen":    {"Padi": 26385.8, "Jagung": 8061.5, "Kedelai": 113.0},
    "Pidie Jaya": {"Padi": 15204.8, "Jagung": 2285.0, "Kedelai": 106.0},
    "Aceh Besar": {"Padi": 34410.6, "Jagung": 1664.1, "Kedelai": 412.0},
}
POLA_HALUS = 0.10  # porsi minimum agar komoditas kecil tetap bisa terpilih bila kondisi musim sangat cocok

# Adopsi varietas di Aceh (porsi di dalam komoditasnya). Data adopsi per kecamatan tidak tersedia, jadi ini
# ASUMSI yang diarahkan sumber berikut:
#   Padi   : survei BPTP Aceh - Ciherang menguasai ~69% sawah irigasi Aceh; IR64 varietas lama, mulai rentan;
#            Inpari-32 dan Inpari-42 varietas baru anjuran (Inpari-32 lebih dulu dan lebih luas dipakai).
#   Jagung : BISI-18 hibrida paling lama beredar dan jadi pembanding uji di Bireuen; Pioneer & NK menyusul.
#   Kedelai: Anjasmoro varietas unggul paling luas dikembangkan (termasuk Aceh), lalu Grobogan, Argomulyo.
# Setiap kecamatan mendapat porsi sendiri di sekitar angka ini (Dirichlet, tetap per kecamatan).
ADOPSI = {"Ciherang": 0.45, "Inpari-32": 0.25, "IR64": 0.15, "Inpari-42": 0.15,
          "BISI-18": 0.40, "Pioneer P-27": 0.35, "NK-212": 0.25,
          "Anjasmoro": 0.50, "Grobogan": 0.30, "Argomulyo": 0.20}
ADOPSI_KONSENTRASI = 2.0  # kecil = preferensi tiap kecamatan beragam (mis. ikut benih bantuan yang diterima)


def _angka(teks: str) -> float:
    parts = [float(x.replace(",", ".")) for x in str(teks).split("-") if x.strip()]
    return float(np.mean(parts))


def tanah_dummy() -> pd.DataFrame:
    """Fitur tanah Tabel 3.2, dummy tetap per kecamatan (diturunkan dari hash ID agar selalu sama)."""
    rows = []
    for lid, kec, kab, lat, lon, _ in LOKASI:
        rng = np.random.default_rng(int(hashlib.md5(lid.encode()).hexdigest()[:8], 16))
        rows.append({
            "id_lokasi": lid, "kecamatan": kec, "kabupaten": kab,
            "tekstur_tanah": rng.choice(["Pasir", "Lanau", "Lempung"], p=[0.25, 0.35, 0.40]),
            "ph_tanah": round(float(rng.uniform(4.9, 6.8)), 1),
            "nitrogen_mg_kg": int(rng.uniform(800, 2600)),
            "fosfor_mg_kg": round(float(rng.uniform(6, 35)), 1),
            "kalium_mg_kg": int(rng.uniform(60, 260)),
            "karbon_organik_persen": round(float(rng.uniform(0.9, 3.8)), 2),
            "drainase": rng.choice(["Baik", "Rusak"], p=[0.7, 0.3]),
            "resiko_bencana_hama": rng.choice(["Rendah", "Sedang", "Tinggi"], p=[0.4, 0.4, 0.2]),
        })
    return pd.DataFrame(rows)


def adopsi_lokal() -> pd.DataFrame:
    """Porsi adopsi tiap varietas di tiap kecamatan (dummy di sekitar ADOPSI, tetap per kecamatan)."""
    rows = []
    for lid, *_ in LOKASI:
        rng = np.random.default_rng(int(hashlib.md5(("adopsi" + lid).encode()).hexdigest()[:8], 16))
        for kom in ["Padi", "Jagung", "Kedelai"]:
            nama = VARIETAS.loc[VARIETAS["komoditas"] == kom, "nama_varietas"].tolist()
            porsi = rng.dirichlet([ADOPSI_KONSENTRASI * ADOPSI[n] for n in nama])
            rows += [{"id_lokasi": lid, "nama_varietas": n, "porsi_adopsi": float(x)} for n, x in zip(nama, porsi)]
    return pd.DataFrame(rows)


def cuaca_harian() -> pd.DataFrame:
    ch = pd.read_csv(os.path.join(SRC, "chirps_harian.csv"))
    el = pd.read_csv(os.path.join(SRC, "era5_land_harian.csv"))
    e5 = pd.read_csv(os.path.join(SRC, "era5_harian.csv"))
    d = ch.rename(columns={"curah_hujan_chirps": "curah_hujan"}).merge(
        el[["id_lokasi", "tanggal", "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
            "relative_humidity_2m_mean", "grid_elevasi"]], on=["id_lokasi", "tanggal"]).merge(
        e5[["id_lokasi", "tanggal", "sunshine_duration"]], on=["id_lokasi", "tanggal"])
    d = d.rename(columns={"temperature_2m_mean": "suhu_rata_rata", "temperature_2m_max": "suhu_maksimal",
                          "temperature_2m_min": "suhu_minimum", "relative_humidity_2m_mean": "kelembaban_rata_rata",
                          "grid_elevasi": "elevasi_mdpl"})
    d["lama_penyinaran"] = (d.pop("sunshine_duration") / 3600.0).round(2)
    t = pd.to_datetime(d["tanggal"])
    d["musim_tanam"] = np.where(t.dt.month >= 10, "MT I " + t.dt.year.astype(str) + "/" + (t.dt.year + 1).astype(str),
                       np.where(t.dt.month <= 3, "MT I " + (t.dt.year - 1).astype(str) + "/" + t.dt.year.astype(str),
                                "MT II " + t.dt.year.astype(str)))
    return d


def gauss(x, opt, lebar):
    return np.exp(-(((x - opt) / lebar) ** 2))


def skor_musim(cuaca: pd.DataFrame, tanah: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    musim = cuaca.assign(bulan=pd.to_datetime(cuaca["tanggal"]).dt.to_period("M")).groupby(
        ["id_lokasi", "musim_tanam"]).agg(
        hari=("tanggal", "size"), hujan_total=("curah_hujan", "sum"), suhu_musim=("suhu_rata_rata", "mean"),
        n_bulan=("bulan", "nunique")).reset_index()
    musim["hujan_bulanan_musim"] = musim["hujan_total"] / musim["n_bulan"]
    # kering_akhir: seberapa turun hujan di paruh akhir musim dibanding paruh awal (0 = stabil, 1 = kering total)
    bln = cuaca.assign(bulan=pd.to_datetime(cuaca["tanggal"]).dt.to_period("M")).groupby(
        ["id_lokasi", "musim_tanam", "bulan"])["curah_hujan"].sum().reset_index().sort_values("bulan")

    def _kering(g):
        h = g["curah_hujan"].to_numpy()
        awal, akhir = h[: max(1, len(h) // 2)].mean(), h[len(h) // 2:].mean()
        return float(np.clip(1 - akhir / max(awal, 1.0), 0, 1))
    musim = musim.merge(bln.groupby(["id_lokasi", "musim_tanam"]).apply(_kering, include_groups=False)
                        .rename("kering_akhir").reset_index(), on=["id_lokasi", "musim_tanam"])
    v = VARIETAS.assign(potensi=VARIETAS["potensi_hasil_ton_ha"].map(_angka))
    v["hasil_relatif"] = v["potensi"] / v.groupby("komoditas")["potensi"].transform("max")
    v["umur"] = v["umur_panen_hari"].map(_angka)
    umin, umax = v.groupby("komoditas")["umur"].transform("min"), v.groupby("komoditas")["umur"].transform("max")
    v["umur_relatif"] = (v["umur"] - umin) / (umax - umin)   # 0 = paling genjah, 1 = paling dalam (per komoditas)
    df = musim.merge(tanah, on="id_lokasi").merge(v, how="cross")
    df = df.merge(adopsi_lokal(), on=["id_lokasi", "nama_varietas"])

    air = np.array([AIR_OPT[k] for k in df["kebutuhan_air"]])
    suhu = np.array([SUHU_OPT[k] for k in df["komoditas"]])
    ph = np.array([PH_OPT[k] for k in df["komoditas"]])
    perlu = np.array([HARA_PERLU[k] for k in df["komoditas"]])
    air_tersedia = df["hujan_bulanan_musim"] + np.where(df["komoditas"] == "Padi", IRIGASI_PADI, 0.0)
    df["s_air"] = gauss(air_tersedia, air[:, 0], air[:, 1])
    df["s_suhu"] = gauss(df["suhu_musim"], suhu[:, 0], suhu[:, 1])
    df["s_ph"] = gauss(df["ph_tanah"], ph[:, 0], ph[:, 1])
    cukup = np.minimum(1.0, df[["nitrogen_mg_kg", "fosfor_mg_kg", "kalium_mg_kg"]].to_numpy() / perlu)
    df["s_hara"] = (0.4 + 0.6 * cukup).prod(axis=1) ** (1 / 3)
    df["s_drainase"] = [DRAINASE[(k, d)] for k, d in zip(df["komoditas"], df["drainase"])]
    df["s_hama"] = 1.0 - 0.15 * df["resiko_bencana_hama"].map(RISIKO) * (1 - df["ketahanan_hama"].map(TAHAN))
    df["s_hama"] -= 0.03 * df["resiko_bencana_hama"].map(RISIKO)
    df["s_hasil"] = df["hasil_relatif"]
    porsi = pd.DataFrame(LUAS_PANEN_2024).T
    porsi = porsi.div(porsi.sum(axis=1), axis=0) + POLA_HALUS
    porsi = porsi.div(porsi.max(axis=1), axis=0)
    df["s_pola"] = [porsi.loc[k, c] for k, c in zip(df["kabupaten"], df["komoditas"])]
    df["s_adopsi"] = df["porsi_adopsi"] / df.groupby(["id_lokasi", "musim_tanam", "komoditas"])[
        "porsi_adopsi"].transform("max")
    # musim yang hujannya cepat habis cocok untuk varietas genjah; musim yang stabil cocok untuk umur dalam
    df["s_umur"] = gauss(df["umur_relatif"], 1 - df["kering_akhir"], 0.6)
    # Tahap 1: skor kelayakan komoditas = skor varietas terbaiknya berdasarkan faktor lahan & cuaca.
    # Tahap 2: di dalam komoditas, varietas diurutkan ulang dengan menambah adopsi & kecocokan umur panen.
    # Varietas teratas tiap komoditas tetap mendapat skor kelayakan komoditasnya, sehingga sebaran komoditas
    # (padi dominan, sesuai luas panen) tidak berubah oleh faktor tahap 2.
    kunci = ["id_lokasi", "musim_tanam", "komoditas"]
    skor_lahan = pd.Series(np.prod([df[k] ** w for k, w in BOBOT.items()], axis=0), index=df.index)
    skor_var = pd.Series(np.prod([df[k] ** w for k, w in BOBOT_VARIETAS.items()], axis=0), index=df.index)
    skor = 100.0 * skor_lahan.groupby([df[k] for k in kunci]).transform("max") * (
        skor_var / skor_var.groupby([df[k] for k in kunci]).transform("max"))
    df["skor_kecocokan"] = np.clip(skor + rng.normal(0, 2.0, len(df)), 0, 100).round(2)
    df["peringkat"] = df.groupby(["id_lokasi", "musim_tanam"])["skor_kecocokan"].rank(
        ascending=False, method="first").astype(int)
    kolom = ["id_lokasi", "kecamatan", "musim_tanam", "hari", "hujan_bulanan_musim", "suhu_musim", "kering_akhir",
             "id_varietas",
             "nama_varietas", "komoditas", "kebutuhan_air", "ketahanan_hama", "s_air", "s_suhu", "s_ph", "s_hara",
             "s_drainase", "s_hama", "s_hasil", "s_pola", "s_adopsi", "s_umur", "skor_kecocokan", "peringkat"]
    out = df[kolom].copy()
    out[["hujan_bulanan_musim", "suhu_musim", "kering_akhir"]] = out[
        ["hujan_bulanan_musim", "suhu_musim", "kering_akhir"]].round(2)
    s_kol = list(dict.fromkeys([*BOBOT, *BOBOT_VARIETAS]))
    out[s_kol] = out[s_kol].round(4)
    return out.sort_values(["id_lokasi", "musim_tanam", "peringkat"]).reset_index(drop=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    tanah = tanah_dummy()
    cuaca = cuaca_harian()
    skor = skor_musim(cuaca, tanah)
    terbaik = skor[skor["peringkat"] == 1][["id_lokasi", "musim_tanam", "nama_varietas", "komoditas"]].rename(
        columns={"nama_varietas": "target_varietas", "komoditas": "target_komoditas"})

    d = cuaca.merge(tanah, on="id_lokasi").merge(terbaik, on=["id_lokasi", "musim_tanam"])
    d["ketinggian_tempat"] = np.where(d["elevasi_mdpl"] >= 400, "Dataran tinggi", "Dataran rendah")
    kolom = ["tanggal", "id_lokasi", "kecamatan", "kabupaten",
             "curah_hujan", "suhu_rata_rata", "suhu_maksimal", "suhu_minimum", "kelembaban_rata_rata", "lama_penyinaran",
             "tekstur_tanah", "ph_tanah", "nitrogen_mg_kg", "fosfor_mg_kg", "kalium_mg_kg", "karbon_organik_persen",
             "drainase", "ketinggian_tempat", "elevasi_mdpl", "resiko_bencana_hama",
             "musim_tanam", "target_komoditas", "target_varietas"]
    d = d[kolom].sort_values(["id_lokasi", "tanggal"]).reset_index(drop=True)
    d["curah_hujan"] = d["curah_hujan"].round(2)  # CHIRPS asli bertipe float panjang; dibulatkan setelah skor dihitung
    assert len(d) == len(cuaca) and not d.isna().any().any()

    d.to_csv(os.path.join(OUT, "dataset_gabungan_harian.csv"), index=False)
    skor.to_csv(os.path.join(OUT, "skor_varietas_per_musim.csv"), index=False)
    tanah.to_csv(os.path.join(OUT, "tanah_lokasi.csv"), index=False)
    VARIETAS.to_csv(os.path.join(OUT, "varietas_tabel_3_7.csv"), index=False)

    m = d.drop_duplicates(["id_lokasi", "musim_tanam"])
    print(f"[OK] {len(d)} baris harian, {d['id_lokasi'].nunique()} kecamatan, {m.shape[0]} kecamatan-musim -> {OUT}/")
    print("Komoditas terbaik (kecamatan-musim):", m["target_komoditas"].value_counts().to_dict())
    print("Varietas terbaik (kecamatan-musim):", m["target_varietas"].value_counts().to_dict())


if __name__ == "__main__":
    main()
