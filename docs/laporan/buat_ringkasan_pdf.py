"""Membuat PDF ringkasan hasil penelitian 4 model (dataset gabungan 10 kecamatan; kode repo E15-E18).

Semua angka dibaca dari results/eksperimen/ dan data/raw/dummy_gabungan_10_kecamatan/, sehingga PDF bisa dibuat
ulang setelah eksperimen dijalankan ulang. HTML dicetak ke PDF dengan Chrome/Edge headless.

Jalankan: python docs/laporan/buat_ringkasan_pdf.py
Output  : docs/laporan/Ringkasan_Hasil_Penelitian_10_Kecamatan.pdf
"""

from __future__ import annotations

import glob
import io
import logging
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "laporan" / "Ringkasan_Hasil_Penelitian_10_Kecamatan.pdf"
OUT_LENGKAP = ROOT / "docs" / "laporan" / "Laporan_Lengkap_Hasil_Penelitian_10_Kecamatan.pdf"
DATA = ROOT / "data" / "raw" / "dummy_gabungan_10_kecamatan"
BROWSER = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium"]

INK, INK2, RULE, ACCENT, GRAY = "#1d2520", "#5b625c", "#ddd6c8", "#2d5b3f", "#b9bdb5"
BETTER, WORSE = "#257de0", "#ec4647"
C_LSTM, C_KLIM = "#257de0", "#f47230"
plt.rcParams.update({"svg.fonttype": "none", "font.family": "IBM Plex Sans", "font.size": 9,
                     "axes.edgecolor": RULE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def terbaru(kode: str, nama: str) -> pd.DataFrame:
    f = sorted(glob.glob(str(ROOT / "results" / "eksperimen" / kode / "*" / nama)))
    if not f:
        sys.exit(f"Hasil {kode}/{nama} tidak ada. Jalankan eksperimennya dulu.")
    return pd.read_csv(f[-1], index_col=0)


def angka(v, d=1):
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v, d=1):
    return angka(v * 100, d) + "%"


def svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


def tabel(header: list[str], rows: list[list], num_from: int = 1, sorot: set[int] | None = None,
          redup: set[int] | None = None, num_cols: set[int] | None = None, kelas: str = "") -> str:
    def isnum(i):
        return i in num_cols if num_cols is not None else i >= num_from
    th = "".join(f'<th class="{"num" if isnum(i) else ""}">{h}</th>' for i, h in enumerate(header))
    body = ""
    for r_i, r in enumerate(rows):
        cls = "sorot" if sorot and r_i in sorot else ("redup" if redup and r_i in redup else "")
        body += f'<tr class="{cls}">' + "".join(
            f'<td class="{"num" if isnum(i) else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
    return f'<table class="{kelas}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


# ---------------------------------------------------------------- data
def kumpulkan() -> dict:
    d = pd.read_csv(DATA / "dataset_gabungan_harian.csv")
    musim = d.drop_duplicates(["id_lokasi", "musim_tanam"])
    lok = pd.read_csv(ROOT / "data" / "raw" / "cuaca_10_kecamatan" / "lokasi.csv") if (
        ROOT / "data" / "raw" / "cuaca_10_kecamatan" / "lokasi.csv").exists() else None
    tanah = pd.read_csv(DATA / "tanah_lokasi.csv")
    elev = d.drop_duplicates("id_lokasi").set_index("id_lokasi")["elevasi_mdpl"]
    return {
        "n_hari": len(d), "n_musim": len(musim), "n_lok": d["id_lokasi"].nunique(),
        "komoditas": musim["target_komoditas"].value_counts(),
        "varietas": musim.groupby(["target_komoditas", "target_varietas"]).size(),
        "tanah": tanah, "elev": elev, "lok": lok,
        "e15": terbaru("E15_lstm_cuaca", "mae_ringkas_test.csv"),
        "e16": terbaru("E16_lstm_varietas", "metrik_evaluasi_berjalan.csv"),
        "e17": terbaru("E17_rf_varietas", "metrik_evaluasi_berjalan.csv"),
        "e18": terbaru("E18_hybrid_lstm_rf", "metrik_evaluasi_berjalan.csv"),
        "e18u": terbaru("E18_hybrid_lstm_rf", "metrik_test_utama.csv"),
        "e18q": terbaru("E18_hybrid_lstm_rf", "kualitas_prakiraan_musim.csv"),
        "e17imp": terbaru("E17_rf_varietas", "importance_fitur.csv"),
        "uji": _uji_beda(),
    }


def _uji_beda():
    f = sorted(glob.glob(str(ROOT / "results" / "eksperimen" / "ANALISIS_lanjutan" / "*" / "uji_beda.csv")))
    return pd.read_csv(f[-1]) if f else None


def p_uji(k, a, b):
    u = k.get("uji")
    if u is None:
        return ""
    r = u[(u["model_A"].str.startswith(a)) & (u["model_B"].str.startswith(b))]
    return "" if r.empty else angka(r["p_permutasi"].iloc[0], 2)


# ---------------------------------------------------------------- grafik
def grafik_label(k) -> str:
    v = k["varietas"]
    urut = [("Padi", ["Ciherang", "IR64", "Inpari-32", "Inpari-42"]), ("Jagung", ["Pioneer P-27", "BISI-18", "NK-212"]),
            ("Kedelai", ["Anjasmoro", "Argomulyo", "Grobogan"])]
    nama, nilai, warna = [], [], []
    for kom, vs in urut:
        for x in vs:
            nama.append(f"{x}  ·  {kom.lower()}")
            nilai.append(int(v.get((kom, x), 0)))
            warna.append(ACCENT)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    y = range(len(nama))[::-1]
    ax.barh(list(y), nilai, color=warna, height=0.62)
    ax.set_yticks(list(y), nama)
    for yi, n in zip(y, nilai):
        ax.text(n + 1.5, yi, str(n), va="center", color=INK, fontsize=8.5)
    ax.set_xlabel("jumlah kecamatan-musim (dari 210)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ebe6db", linewidth=0.6)
    ax.set_axisbelow(True)
    return svg(fig)


def grafik_e15(k) -> str:
    e = k["e15"]
    nama = {"curah_hujan": "Curah hujan", "suhu_rata_rata": "Suhu rata-rata", "suhu_maksimal": "Suhu maksimum",
            "suhu_minimum": "Suhu minimum", "kelembaban_rata_rata": "Kelembaban", "lama_penyinaran": "Lama penyinaran"}
    s = e["LSTM anomali vs klim %"]
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    y = list(range(len(s)))[::-1]
    ax.barh(y, s.values, color=[BETTER if x > 0 else WORSE for x in s.values], height=0.58)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, [nama[i] for i in s.index])
    for yi, x in zip(y, s.values):
        ax.text(x + (0.5 if x > 0 else -0.5), yi, ("+" if x > 0 else "") + angka(x, 1) + "%", va="center",
                ha="left" if x > 0 else "right", fontsize=8.5, color=INK)
    ax.set_xlim(min(s.min() - 5, -18), max(s.max() + 5, 8))
    ax.set_xlabel("selisih MAE terhadap klimatologi (%)")
    ax.text(0.02, 1.02, "← LSTM lebih buruk", transform=ax.transAxes, fontsize=8, color=INK2)
    ax.text(0.98, 1.02, "LSTM lebih baik →", transform=ax.transAxes, fontsize=8, color=INK2, ha="right")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return svg(fig)


def grafik_akurasi(k) -> str:
    e = k["e18"]
    tebak = e.loc["Mayoritas per kecamatan & jenis musim", "accuracy"]
    atas = e.loc["Batas atas: RF + cuaca AKTUAL musim (bocor)", "accuracy"]
    dasar = e.loc["RF dasar (= E17: cuaca 90 hari + tanah + musim)", "accuracy"]
    pasang = [("+ 11 parameter", "RF + parameter musim klimatologi", "Hybrid: RF + parameter musim prakiraan LSTM"),
              ("+ 5 parameter", "RF + klimatologi 5 ringkasan musim", "Hybrid 5: RF + LSTM 5 ringkasan musim"),
              ("+ 2 parameter", "RF + klimatologi ringkas (hujan, kering_akhir)",
               "Hybrid ringkas: RF + LSTM (hujan, kering_akhir)")]
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    lo, hi = 0.695, 0.765
    for x, nama in ((tebak, "tebakan mayoritas"), (atas, "batas atas")):
        ax.vlines(x, -0.6, 3.35, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.text(x, 3.55, nama + "\n" + pct(x), ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.scatter([dasar], [3], s=50, color=INK, zorder=3, edgecolor="white", linewidth=1.5)
    ax.text(dasar + 0.0012, 3, pct(dasar), ha="left", va="center", fontsize=8, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    for i, (nama, kk, kl) in enumerate(pasang):
        y = 2 - i
        vk, vl = e.loc[kk, "accuracy"], e.loc[kl, "accuracy"]
        ax.plot([vk, vl], [y, y], color=RULE, linewidth=2, zorder=1)
        for v, c, lab in ((vk, C_KLIM, "klimatologi"), (vl, C_LSTM, "LSTM")):
            ax.scatter([v], [y], s=50, color=c, zorder=3, edgecolor="white", linewidth=1.5,
                       label=lab if i == 0 else None)
        for v, kiri in ((min(vk, vl), True), (max(vk, vl), False)):
            ax.text(v + (-0.0012 if kiri else 0.0012), y, pct(v), ha="right" if kiri else "left", va="center",
                    fontsize=8, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks([3, 2, 1, 0], ["Model 3 saja", "+ 11 parameter", "+ 5 parameter", "+ 2 parameter"])
    ax.set_ylim(-0.6, 4.1)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_xlabel("akurasi, evaluasi berjalan 2020–2025 (120 kecamatan-musim)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8, handletextpad=0.2,
              borderaxespad=0.1)
    return svg(fig)


# ---------------------------------------------------------------- isi
def html(k: dict, lampiran: str = "") -> str:
    lengkap = bool(lampiran)
    e15, e16, e17, e18, e18u, q = k["e15"], k["e16"], k["e17"], k["e18"], k["e18u"], k["e18q"]
    kom = k["komoditas"]
    n_m = k["n_musim"]
    tebak = e18.loc["Mayoritas per kecamatan & jenis musim"]
    rf17 = e17.loc["RF (cuaca 90 hari sebelum + tanah + musim)"]
    rf_tc = e17.loc["RF (tanah + musim saja, tanpa cuaca)"]
    atas17 = e17.loc["Batas atas: RF + cuaca AKTUAL musim (bocor)"]
    lstm16 = e16.iloc[3]
    rf_d = e18.loc["RF dasar (= E17: cuaca 90 hari + tanah + musim)"]
    h11 = e18.loc["Hybrid: RF + parameter musim prakiraan LSTM"]
    h5 = e18.loc["Hybrid 5: RF + LSTM 5 ringkasan musim"]
    h2 = e18.loc["Hybrid ringkas: RF + LSTM (hujan, kering_akhir)"]
    k2 = e18.loc["RF + klimatologi ringkas (hujan, kering_akhir)"]
    k5 = e18.loc["RF + klimatologi 5 ringkasan musim"]
    k11 = e18.loc["RF + parameter musim klimatologi"]
    atas = e18.loc["Batas atas: RF + cuaca AKTUAL musim (bocor)"]
    imp = k["e17imp"].iloc[:, 0]
    imp_cuaca = imp[imp.index.str.startswith("c_")].sum()
    imp_tanah = imp[imp.index.str.startswith("t_")].sum()

    nama_par = {"curah_hujan": "Curah hujan", "suhu_rata_rata": "Suhu rata-rata", "suhu_maksimal": "Suhu maksimum",
                "suhu_minimum": "Suhu minimum", "kelembaban_rata_rata": "Kelembaban", "lama_penyinaran": "Lama penyinaran"}
    sat = {"curah_hujan": "mm/30 hari", "suhu_rata_rata": "°C", "suhu_maksimal": "°C", "suhu_minimum": "°C",
           "kelembaban_rata_rata": "%", "lama_penyinaran": "jam/hari"}
    rows15 = []
    for p in e15.index:
        dd = 1 if p == "curah_hujan" else 2
        vals = [e15.loc[p, c] for c in ("LSTM langsung", "LSTM anomali", "Klimatologi", "Persistence")]
        best = min(vals)
        rows15.append([f"{nama_par[p]} <span class='u'>{sat[p]}</span>"] +
                      [f"<b>{angka(v, dd)}</b>" if v == best else angka(v, dd) for v in vals])

    nq = {"hujan_bulanan_musim": "Hujan per bulan (mm)", "suhu_musim": "Suhu (°C)", "kelembaban_musim": "Kelembaban (%)",
          "penyinaran_musim": "Penyinaran (jam/hari)", "kering_akhir": "Turunnya hujan di akhir musim (0–1)"}
    rows_q = [[nq[p], angka(q.loc[p, "MAE LSTM"], 2), angka(q.loc[p, "MAE klimatologi"], 2),
               angka(q.loc[p, "korelasi LSTM-aktual"], 2), angka(q.loc[p, "korelasi klim-aktual"], 2)] for p in q.index]

    def baris_m(nama, r):
        return [nama, pct(r["accuracy"]), angka(r["f1_macro"], 2), angka(r["f1_weighted"], 2), pct(r["top3_accuracy"]),
                pct(r["komoditas_tepat"])]
    rows_v = [
        baris_m("Mayoritas global (selalu Ciherang)", e18.loc["Mayoritas global (selalu varietas terbanyak)"]),
        baris_m("Mayoritas per kecamatan & jenis musim", tebak),
        baris_m("Model 2 · LSTM Varietas", lstm16),
        baris_m("Model 3 · Random Forest", rf17),
        baris_m("Model 3 tanpa data cuaca", rf_tc),
        baris_m("Batas atas · RF + cuaca musim aktual*", atas17),
    ]
    rows_h = [
        baris_m("Model 3 saja (tanpa ramalan)", rf_d),
        baris_m("+ 11 parameter · klimatologi", k11), baris_m("+ 11 parameter · LSTM", h11),
        baris_m("+ 5 parameter · klimatologi", k5), baris_m("+ 5 parameter · LSTM", h5),
        baris_m("+ 2 parameter · klimatologi", k2), baris_m("+ 2 parameter · LSTM = Model 4 (usulan)", h2),
        baris_m("Batas atas · cuaca musim aktual*", atas),
    ]
    t = k["tanah"]
    rows_lok = []
    for _, r in t.iterrows():
        rows_lok.append([r["kecamatan"], r["kabupaten"], angka(k["elev"][r["id_lokasi"]], 0), r["tekstur_tanah"],
                         angka(r["ph_tanah"], 1), r["drainase"], r["resiko_bencana_hama"]])
    hari_ini = date.today()
    bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
             "November", "Desember"][hari_ini.month - 1]
    tanggal = f"{hari_ini.day} {bulan} {hari_ini.year}"
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = "-"

    css = (Path(__file__).parent / "ringkasan_pdf.css").read_text(encoding="utf-8")
    css_lengkap = (' @page { @bottom-left { content: "Laporan lengkap hasil penelitian · Hybrid LSTM–RF · '
                   '10 kecamatan Aceh"; } } @page :first { @bottom-left { content: none; } }')
    return f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=block" rel="stylesheet">
<style>{css}{css_lengkap if lengkap else ""}</style></head><body>

<header class="cover">
  <p class="kicker">{"Laporan lengkap hasil penelitian · Bagian I: ringkasan" if lengkap else "Ringkasan hasil penelitian · prototipe"}</p>
  <h1>Rekomendasi varietas tanaman pangan dengan Hybrid LSTM–Random Forest di sepuluh kecamatan Aceh</h1>
  <p class="meta">{tanggal} · data harian 2016–2025 · 4 model · commit <span class="mono">{commit}</span></p>
</header>

<section class="model4">
  <h2>Empat model dalam penelitian ini</h2>
  {tabel(["Model", "Tugas", "Masukan", "Keluaran"], [
    ["<b>Model 1</b> · LSTM Cuaca", "Meramal cuaca 6 bulan ke depan", "Cuaca harian 90 hari terakhir",
     "6 parameter cuaca per 30 hari"],
    ["<b>Model 2</b> · LSTM Varietas", "Memilih varietas untuk satu kecamatan dan musim",
     "Cuaca harian 90 hari sebelum musim, tanah, jenis musim", "Varietas terbaik (10 kelas)"],
    ["<b>Model 3</b> · Random Forest", "Sama dengan Model 2", "Ringkasan cuaca 90 hari sebelum musim, tanah, jenis musim",
     "Varietas terbaik (10 kelas)"],
    ["<b>Model 4</b> · Hybrid LSTM + RF", "Sama dengan Model 2", "Masukan Model 3 + ramalan musim dari Model 1",
     "Varietas terbaik (10 kelas)"]], num_cols=set())}
</section>

<section class="pokok">
  <h2>Temuan pokok</h2>
  <ol>
    <li><b>Model 1 · LSTM Cuaca.</b> LSTM yang meramal enam periode 30 hari ke depan memberi hasil
      <b>setara klimatologi</b> (rata-rata periode yang sama pada tahun-tahun sebelumnya): sedikit lebih baik untuk
      curah hujan, kelembaban, dan penyinaran; sedikit lebih buruk untuk suhu.</li>
    <li><b>Model 2 dan 3 · Prediksi varietas.</b> Random Forest (Model 3) mencapai akurasi <b>{pct(rf17["accuracy"])}</b> dan
      Top-3 <b>{pct(rf17["top3_accuracy"])}</b>; LSTM Varietas (Model 2) {pct(lstm16["accuracy"])}. Tebakan tanpa model
      “varietas yang biasa menang di kecamatan dan musim itu” sudah mencapai {pct(tebak["accuracy"])}: RF hanya sedikit
      di atasnya dan LSTM masih di bawahnya.</li>
    <li><b>Batas atas rendah.</b> Bahkan bila cuaca selama musim diketahui sempurna, RF hanya mencapai
      {pct(atas17["accuracy"])}. Label dummy ternyata lebih banyak ditentukan oleh kecamatan (tanah dan kebiasaan
      varietas) daripada oleh cuaca.</li>
    <li><b>Model 4 · Hybrid LSTM + RF.</b> Menambahkan 11 parameter ramalan justru menurunkan akurasi
      ({pct(h11["accuracy"])}). Versi ringkas dua parameter (hujan per bulan dan turunnya hujan di akhir musim)
      mencapai <b>{pct(h2["accuracy"])}</b>, hampir menyamai batas atas pada pengaturan yang sama ({pct(atas["accuracy"])}),
      tetapi klimatologi dengan dua parameter yang
      sama memberi {pct(k2["accuracy"])}. Manfaatnya berasal dari informasi “musim seperti apa yang biasa terjadi”,
      belum dari kemampuan LSTM meramal.</li>
    <li><b>Implikasi.</b> Selisih antarmodel berada di kisaran 1–3 poin (1 poin ≈ 1 dari 120 sampel), belum dapat
      diklaim berbeda nyata: uji permutasi berpasangan memberi p = {p_uji(k, "Model 4", "Model 3 saja")} untuk Model 4
      vs Model 3 dan p = {p_uji(k, "Model 4", "Mayoritas")} untuk Model 4 vs tebakan mayoritas (Lampiran G laporan
      lengkap). Untuk menguji manfaat LSTM secara adil, label perlu diganti data lapangan atau dibuat
      lebih bergantung pada cuaca.</li>
  </ol>
</section>

<section>
  <h2><span class="no">1</span>Data</h2>
  <p><b>Lokasi.</b> Sepuluh kecamatan di lima kabupaten. Titik koordinat diambil di bagian kecamatan yang berada di
  bawah 100 mdpl (tempat sawah), bukan titik tengah administratif, karena beberapa kecamatan mencakup
  pegunungan.</p>
  {tabel(["Kecamatan", "Kabupaten", "Elevasi (m)", "Tekstur", "pH", "Drainase", "Risiko hama"], rows_lok, num_cols={2, 4})}
  <p class="cap">Tabel 1. Lokasi penelitian dan data tanah (tanah = dummy, Tabel 3.2 proposal).</p>

  <p><b>Cuaca (riil).</b> {angka(k["n_hari"], 0)} baris harian (10 kecamatan × 3.653 hari, 1 Jan 2016 – 31 Des 2025)
  dari tiga sumber terbuka: curah hujan <i>CHIRPS v2.0</i> (resolusi ±5 km), suhu rata-rata/maksimum/minimum dan
  kelembaban <i>ERA5-Land</i> (±9 km), lama penyinaran <i>ERA5</i>. NASA POWER (dipakai sebelumnya) hanya memberi
  lima deret berbeda untuk sepuluh kecamatan karena resolusinya kasar (±50 km).</p>

  <p><b>Varietas.</b> Sepuluh varietas Tabel 3.7 proposal: padi (Ciherang, IR64, Inpari-32, Inpari-42), jagung
  (BISI-18, NK-212, Pioneer P-27), dan kedelai (Anjasmoro, Grobogan, Argomulyo).</p>

  <p><b>Label (dummy).</b> Satu label untuk setiap kecamatan per musim tanam (MT I = Okt–Mar, MT II = Apr–Sep),
  sehingga ada {n_m} kecamatan-musim berlabel. Model memakai 190 di antaranya
  (MT II 2016 – MT II 2025), karena musim pertama dan terakhir hanya terisi sebagian. Label dipilih dua tahap dari skor kecocokan kontinu:</p>
  <ul>
    <li><b>Komoditas</b> dipilih dari kecocokan air (hujan musim + irigasi padi 30 mm/bulan), suhu, pH, hara NPK,
      drainase, ketahanan hama, potensi hasil, dan <b>pola tanam setempat</b> = porsi luas panen 2024 per kabupaten
      (Distanbun Aceh, ATAP 2024; padi 82% luas panen provinsi).</li>
    <li><b>Varietas</b> di dalam komoditas dipilih dari kebutuhan air, kecocokan umur panen dengan turunnya hujan di
      akhir musim, ketahanan hama, dan <b>adopsi varietas</b> per kecamatan (Ciherang ±69% sawah irigasi Aceh menurut
      survei BPTP Aceh).</li>
  </ul>
  <p>Hasilnya: padi {kom.get("Padi", 0)} ({pct(kom.get("Padi", 0) / n_m, 0)}), jagung {kom.get("Jagung", 0)},
  kedelai {kom.get("Kedelai", 0)}; seluruh sepuluh varietas muncul (Gambar 1).</p>
  <figure>{grafik_label(k)}<figcaption>Gambar 1. Sebaran label varietas terbaik per kecamatan-musim.</figcaption></figure>
</section>

<section>
  <h2><span class="no">2</span>Metode evaluasi</h2>
  <ul>
    <li><b>Tanpa kebocoran.</b> Label dihitung dari cuaca <i>selama</i> musim, sehingga model prediksi varietas hanya
      boleh melihat cuaca <b>90 hari sebelum musim dimulai</b> ditambah data tanah. Statistik normalisasi hanya dari
      data latih.</li>
    <li><b>Pembagian kronologis.</b> Latih: musim MT II 2016 – MT II 2023; validasi: MT I 2023/2024 dan MT II 2024;
      uji utama: MT I 2024/2025 dan MT II 2025 (20 kecamatan-musim).</li>
    <li><b>Evaluasi berjalan 2020–2025.</b> Karena 20 sampel uji terlalu sedikit (satu kesalahan = 5 poin),
      setiap tahun 2020–2025 diuji dengan model yang hanya belajar dari tahun-tahun sebelumnya: <b>120
      kecamatan-musim</b>. Angka di ringkasan ini berasal dari evaluasi berjalan, rata-rata lima seed.</li>
    <li><b>Pembanding tanpa model.</b> Untuk cuaca: klimatologi dan <i>persistence</i> (30 hari terakhir dianggap
      berulang). Untuk varietas: mayoritas global dan mayoritas per kecamatan dan jenis musim.</li>
    <li><b>Metrik.</b> Akurasi (rekomendasi pertama tepat), F1 macro (rata-rata per varietas, adil untuk varietas
      jarang), F1 weighted, Top-3 (jawaban ada di tiga teratas), dan ketepatan komoditas.</li>
  </ul>
</section>

<section>
  <h2><span class="no">3</span>Model 1 · LSTM Cuaca (prakiraan cuaca)</h2>
  <p>Masukan: cuaca harian 90 hari terakhir (6 parameter, sin/cos hari, kode kecamatan). Arsitektur proposal
  LSTM 128 → 64 → Dense 32, keluaran 6 periode × 30 hari × 6 parameter. Dua varian: <i>langsung</i> meramal nilai
  cuaca, dan <i>anomali</i> meramal selisih terhadap klimatologi. Varian anomali terpilih di data validasi. Diuji pada
  2.780 ramalan yang dimulai Okt 2024 – Jul 2025.</p>
  {tabel(["Parameter", "LSTM langsung", "LSTM anomali", "Klimatologi", "Persistence"], rows15)}
  <p class="cap">Tabel 2. Rata-rata kesalahan mutlak (MAE) ramalan 6 × 30 hari pada data uji; tebal = terkecil.</p>
  <figure>{grafik_e15(k)}<figcaption>Gambar 2. Selisih MAE LSTM anomali terhadap klimatologi.</figcaption></figure>
  <p>Persistence jauh lebih buruk, sedangkan LSTM dan klimatologi hampir sama. Pada skala satu musim, pola cuaca
  di wilayah ini lebih banyak dijelaskan oleh kalender daripada oleh cuaca 90 hari sebelumnya.</p>
</section>

<section>
  <h2><span class="no">4</span>Model 2 dan Model 3 · Prediksi varietas</h2>
  <p><b>Model 2 · LSTM Varietas</b> membaca urutan cuaca harian 90 hari sebelum musim (90 × 20 kolom: cuaca, tanah, jenis musim)
  dengan arsitektur yang sama dan keluaran softmax 10 varietas. <b>Model 3 · Random Forest</b> membaca 44 ringkasan cuaca
  90 hari (rata-rata, simpangan, minimum, maksimum, tiga periode 30 hari, jumlah dan hari hujan), 11 fitur tanah,
  dan jenis musim; hiperparameter dipilih di data validasi.</p>
  {tabel(["Model", "Akurasi", "F1 macro", "F1 weighted", "Top-3", "Komoditas"], rows_v, sorot={3}, redup={5})}
  <p class="cap">Tabel 3. Evaluasi berjalan 2020–2025 (120 kecamatan-musim). *Batas atas memakai cuaca aktual selama
  musim (bocor); hanya untuk diagnosis.</p>
  <p>Data cuaca menaikkan RF dari {pct(rf_tc["accuracy"])} menjadi {pct(rf17["accuracy"])} (p =
  {p_uji(k, "Model 3 · Random Forest", "Model 3 tanpa")}, belum nyata pada α 5%); total kepentingan fitur
  cuaca {pct(imp_cuaca, 0)} dan tanah {pct(imp_tanah, 0)}. LSTM sedikit di bawah RF dan hasilnya lebih bervariasi
  antar-seed.</p>
</section>

<section>
  <h2><span class="no">5</span>Model 4 · Hybrid LSTM + RF (ramalan Model 1 sebagai masukan Model 3)</h2>
  <p>Untuk setiap awal musim (Apr 2017 – Apr 2025, 17 kali) Model 1 dilatih ulang <b>hanya dengan data
  sebelum tanggal itu</b>, lalu meramal kondisi musim. Cara <i>pseudo-real-time</i> ini mencegah ramalan musim latih
  terlihat lebih akurat daripada ramalan musim uji. Ringkasan ramalan ditambahkan ke fitur Model 3 dalam tiga ukuran:
  11 parameter (5 ringkasan musim + hujan tiap periode 30 hari), 5 ringkasan musim (hujan per bulan, suhu,
  kelembaban, penyinaran, turunnya hujan di akhir musim), dan 2 parameter (hujan per bulan dan turunnya hujan di
  akhir musim). Setiap versi dibandingkan dengan klimatologi berukuran sama.</p>
  {tabel(["Parameter musim", "MAE LSTM", "MAE klim.", "r LSTM", "r klim."], rows_q)}
  <p class="cap">Tabel 4. Kualitas ramalan parameter musim pseudo-real-time (170 kecamatan-musim).</p>
  {tabel(["Model", "Akurasi", "F1 macro", "F1 weighted", "Top-3", "Komoditas"], rows_h, sorot={6}, redup={7})}
  <p class="cap">Tabel 5. Evaluasi berjalan 2020–2025. Baris pertama = Model 3 yang dilatih ulang pada musim yang sama (mulai MT II
  2017), sehingga angkanya sedikit berbeda dari Tabel 3. Uji utama (n = 20): Model 4 (2 parameter) {pct(e18u.loc["Hybrid ringkas: RF + LSTM (hujan, kering_akhir)", "accuracy"], 0)},
  5 parameter {pct(e18u.loc["Hybrid 5: RF + LSTM 5 ringkasan musim", "accuracy"], 0)},
  Model 3 saja {pct(e18u.loc["RF dasar (= E17: cuaca 90 hari + tanah + musim)", "accuracy"], 0)}.</p>
  <figure>{grafik_akurasi(k)}<figcaption>Gambar 3. Akurasi Model 3 setelah diberi parameter musim dari ramalan Model 1
  (biru; inilah Model 4) dan dari klimatologi (oranye). Garis putus-putus: tebakan mayoritas per kecamatan dan musim, dan batas atas
  dengan cuaca musim aktual.</figcaption></figure>
</section>

<section>
  <h2><span class="no">6</span>Pembahasan</h2>
  <ul>
    <li><b>Lebih sedikit lebih baik.</b> Parameter ramalan yang tidak dipakai rumus label (kelembaban, penyinaran)
      atau yang berulang (hujan per periode) hanya menambah gangguan bagi RF dengan sekitar 150 sampel latih;
      versi 2 parameter paling stabil.</li>
    <li><b>Ruang perbaikan kecil.</b> Selisih Model 3 ({pct(rf_d["accuracy"])}) dengan batas atas
      ({pct(atas["accuracy"])}) hanya {angka((atas["accuracy"] - rf_d["accuracy"]) * 100, 1)} poin, sehingga
      ramalan cuaca sebaik apa pun tidak dapat menaikkan akurasi secara berarti pada label ini.</li>
    <li><b>LSTM belum mengungguli klimatologi.</b> LSTM pseudo-real-time sering berhenti pada epoch 1–2, tanda bahwa
      pola di luar rata-rata kalender sulit ditemukan dari 6–9 tahun data.</li>
    <li><b>Rekomendasi untuk Bab IV.</b> Gunakan Model 4 dengan 2 parameter sebagai model usulan dengan klimatologi
      2 parameter dan tebakan mayoritas sebagai pembanding wajib; laporkan evaluasi berjalan, bukan hanya 20 sampel
      uji utama.</li>
  </ul>
</section>

<section>
  <h2><span class="no">7</span>Keterbatasan dan langkah berikutnya</h2>
  <ul>
    <li>Data tanah dan label varietas masih <b>dummy</b>; porsi adopsi varietas adalah asumsi yang diarahkan sumber
      (BPTP Aceh, Distanbun Aceh) dan perlu divalidasi pakar.</li>
    <li>Semua titik lokasi berada di dataran rendah (2–78 mdpl), sehingga variabel ketinggian tempat tidak
      membedakan lokasi.</li>
    <li>Lama penyinaran ERA5 (±9 jam/hari) kemungkinan lebih tinggi dari pengamatan BMKG (5–7 jam/hari);
      curah hujan CHIRPS cenderung lebih rendah dari ERA5/NASA POWER.</li>
    <li>Langkah berikutnya: (a) mengganti label dengan data lapangan (rekomendasi penyuluh atau catatan tanam per
      musim), atau menurunkan bobot adopsi pada label dummy agar pengaruh cuaca lebih besar; (b) menambah data tanah
      riil (SoilGrids atau uji laboratorium); (c) memvalidasi asumsi agronomi dengan pakar.</li>
  </ul>
</section>

{lampiran}
<section class="lampiran">
  <h2>{'<span class="no">L</span>' if lengkap else 'Lampiran · '}Reproduksi</h2>
  <table class="kode"><tbody>
    <tr><td>Data cuaca</td><td class="mono">python -m pipelines.data.fetch_cuaca_multisumber; python -m pipelines.data.gabung_cuaca_multisumber</td></tr>
    <tr><td>Dataset gabungan</td><td class="mono">python -m pipelines.data.buat_data_gabungan_varietas</td></tr>
    <tr><td>Model 1–4</td><td class="mono">python run_all.py --hanya E15 E16 E17 E18</td></tr>
    <tr><td>Web demo</td><td class="mono">python -m pipelines.gabungan.buat_bundle_demo; python -m apps.app_demo_gabungan</td></tr>
    <tr><td>Analisis lampiran</td><td class="mono">python -m pipelines.gabungan.analisis_lanjutan</td></tr>
    <tr><td>Dokumen ini</td><td class="mono">python docs/laporan/buat_ringkasan_pdf.py; python docs/laporan/buat_ringkasan_docx.py</td></tr>
  </tbody></table>
  <p><b>Nama model di laporan vs kode folder di repo</b> (kode hanya untuk menjalankan ulang, tidak berhubungan
  dengan eksperimen minggu lalu):</p>
  {tabel(["Nama di laporan", "Kode folder / skrip"], [
      ["Model 1 · LSTM Cuaca", "<span class='mono'>E15_lstm_cuaca</span>"],
      ["Model 2 · LSTM Varietas", "<span class='mono'>E16_lstm_varietas</span>"],
      ["Model 3 · Random Forest", "<span class='mono'>E17_rf_varietas</span>"],
      ["Model 4 · Hybrid LSTM + RF", "<span class='mono'>E18_hybrid_lstm_rf</span>"]], num_cols=set())}
  <p>Rincian setiap eksperimen: <span class="mono">docs/03_katalog_eksperimen.md</span>; hasil mentah:
  <span class="mono">results/eksperimen/E15_lstm_cuaca … E18_hybrid_lstm_rf</span>; keterangan data:
  <span class="mono">data/raw/dummy_gabungan_10_kecamatan/KETERANGAN.txt</span>.</p>
</section>
</body></html>"""


def cetak(isi: str, OUT: Path = OUT) -> None:
    exe = next((b for b in BROWSER if os.path.exists(b) or b.isalpha()), None)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "ringkasan.html"
        f.write_text(isi, encoding="utf-8")
        for b in BROWSER:
            try:
                subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                                "--virtual-time-budget=15000", "--run-all-compositor-stages-before-draw",
                                f"--print-to-pdf={OUT}", f.as_uri()], check=True, capture_output=True, timeout=120)
                print(f"[OK] {OUT} ({OUT.stat().st_size // 1024} KB) via {Path(b).name}")
                return
            except (OSError, subprocess.SubprocessError):
                continue
    sys.exit(f"Chrome/Edge tidak ditemukan. HTML: simpan isi lalu cetak manual. ({exe})")


def svg_lampiran(fig) -> str:
    return svg(fig)


if __name__ == "__main__":
    import lampiran_teknis as LT

    k = kumpulkan()
    cetak(html(k), OUT)
    cetak(html(k, LT.bangun(k, LT.kumpulkan(), sys.modules[__name__], svg_lampiran)), OUT_LENGKAP)
