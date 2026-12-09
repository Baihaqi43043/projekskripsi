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
    ax.set_xlabel("jumlah unit kecamatan-musim (dari 210)")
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
    ax.text(0.02, 1.02, "← LSTM kurang akurat", transform=ax.transAxes, fontsize=8, color=INK2)
    ax.text(0.98, 1.02, "LSTM lebih akurat →", transform=ax.transAxes, fontsize=8, color=INK2, ha="right")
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
    for x, nama in ((tebak, "baseline mayoritas"), (atas, "batas atas")):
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
    ax.set_yticks([3, 2, 1, 0], ["Model 3 tanpa ramalan", "+ 11 parameter", "+ 5 parameter", "+ 2 parameter"])
    ax.set_ylim(-0.6, 4.1)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_xlabel("akurasi pada evaluasi walk-forward 2020–2025 (120 unit kecamatan-musim)")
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
                "suhu_minimum": "Suhu minimum", "kelembaban_rata_rata": "Kelembapan", "lama_penyinaran": "Lama penyinaran"}
    sat = {"curah_hujan": "mm/30 hari", "suhu_rata_rata": "°C", "suhu_maksimal": "°C", "suhu_minimum": "°C",
           "kelembaban_rata_rata": "%", "lama_penyinaran": "jam/hari"}
    rows15 = []
    for p in e15.index:
        dd = 1 if p == "curah_hujan" else 2
        vals = [e15.loc[p, c] for c in ("LSTM langsung", "LSTM anomali", "Klimatologi", "Persistence")]
        best = min(vals)
        rows15.append([f"{nama_par[p]} <span class='u'>{sat[p]}</span>"] +
                      [f"<b>{angka(v, dd)}</b>" if v == best else angka(v, dd) for v in vals])

    nq = {"hujan_bulanan_musim": "Curah hujan bulanan (mm)", "suhu_musim": "Suhu (°C)", "kelembaban_musim": "Kelembapan (%)",
          "penyinaran_musim": "Lama penyinaran (jam/hari)", "kering_akhir": "Penurunan curah hujan pada akhir musim (0–1)"}
    rows_q = [[nq[p], angka(q.loc[p, "MAE LSTM"], 2), angka(q.loc[p, "MAE klimatologi"], 2),
               angka(q.loc[p, "korelasi LSTM-aktual"], 2), angka(q.loc[p, "korelasi klim-aktual"], 2)] for p in q.index]

    def baris_m(nama, r):
        return [nama, pct(r["accuracy"]), angka(r["f1_macro"], 2), angka(r["f1_weighted"], 2), pct(r["top3_accuracy"]),
                pct(r["komoditas_tepat"])]
    rows_v = [
        baris_m("<i>Baseline</i> mayoritas global (selalu Ciherang)", e18.loc["Mayoritas global (selalu varietas terbanyak)"]),
        baris_m("<i>Baseline</i> mayoritas per kecamatan dan jenis musim", tebak),
        baris_m("Model 2 · LSTM Varietas", lstm16),
        baris_m("Model 3 · Random Forest", rf17),
        baris_m("Model 3 tanpa data cuaca", rf_tc),
        baris_m("Batas atas · RF dengan cuaca musim aktual*", atas17),
    ]
    rows_h = [
        baris_m("Model 3 tanpa parameter ramalan", rf_d),
        baris_m("+ 11 parameter · klimatologi", k11), baris_m("+ 11 parameter · LSTM", h11),
        baris_m("+ 5 parameter · klimatologi", k5), baris_m("+ 5 parameter · LSTM", h5),
        baris_m("+ 2 parameter · klimatologi", k2), baris_m("+ 2 parameter · LSTM (Model 4, usulan)", h2),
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
  <h1>Rekomendasi Varietas Tanaman Pangan Menggunakan Model Hybrid LSTM–Random Forest di Sepuluh Kecamatan, Provinsi Aceh</h1>
  <p class="meta">{tanggal} · data harian 2016–2025 · empat model · <i>commit</i> <span class="mono">{commit}</span></p>
</header>

<section class="model4">
  <h2>Empat model dalam penelitian ini</h2>
  {tabel(["Model", "Tugas", "Masukan", "Keluaran"], [
    ["<b>Model 1</b> · LSTM Cuaca", "Meramalkan cuaca enam bulan ke depan", "Data cuaca harian 90 hari terakhir",
     "Enam parameter cuaca untuk setiap periode 30 hari"],
    ["<b>Model 2</b> · LSTM Varietas", "Menentukan varietas yang paling sesuai untuk satu kecamatan pada satu musim tanam",
     "Data cuaca harian 90 hari sebelum musim tanam, data tanah, dan jenis musim", "Varietas terbaik (10 kelas)"],
    ["<b>Model 3</b> · Random Forest", "Sama dengan Model 2", "Ringkasan statistik cuaca 90 hari sebelum musim tanam, data tanah, dan jenis musim",
     "Varietas terbaik (10 kelas)"],
    ["<b>Model 4</b> · Hybrid LSTM–RF", "Sama dengan Model 2", "Masukan Model 3 ditambah parameter musim hasil ramalan Model 1",
     "Varietas terbaik (10 kelas)"]], num_cols=set())}
</section>

<section class="pokok">
  <h2>Temuan utama</h2>
  <ol>
    <li><b>Model 1 · LSTM Cuaca.</b> Ramalan LSTM untuk enam periode 30 hari ke depan menghasilkan <i>error</i> yang
      <b>setara dengan klimatologi</b>, yaitu rata-rata periode yang sama pada tahun-tahun sebelumnya. <i>Error</i> LSTM
      sedikit lebih kecil untuk curah hujan, kelembapan, dan lama penyinaran, tetapi sedikit lebih besar untuk suhu.</li>
    <li><b>Model 2 dan Model 3 · Prediksi varietas.</b> Random Forest (Model 3) mencapai akurasi
      <b>{pct(rf17["accuracy"])}</b> dan akurasi Top-3 <b>{pct(rf17["top3_accuracy"])}</b>, sedangkan LSTM Varietas
      (Model 2) mencapai akurasi {pct(lstm16["accuracy"])}. <i>Baseline</i> tanpa pemodelan, yaitu varietas yang paling sering
      menjadi label pada kecamatan dan jenis musim yang sama, telah mencapai akurasi {pct(tebak["accuracy"])}. Dengan
      demikian, Model 3 hanya sedikit lebih tinggi daripada <i>baseline</i> tersebut, sedangkan Model 2 masih lebih rendah.</li>
    <li><b>Batas atas akurasi rendah.</b> Meskipun cuaca selama musim tanam diketahui secara sempurna, Random Forest
      hanya mencapai akurasi {pct(atas17["accuracy"])}. Hal ini menunjukkan bahwa label sintetis lebih banyak
      ditentukan oleh karakteristik kecamatan (kondisi tanah dan kebiasaan penggunaan varietas) daripada oleh cuaca.</li>
    <li><b>Model 4 · Hybrid LSTM–RF.</b> Penambahan 11 parameter hasil ramalan justru menurunkan akurasi menjadi
      {pct(h11["accuracy"])}. Versi ringkas dengan dua parameter, yaitu curah hujan bulanan dan penurunan curah hujan
      pada akhir musim, mencapai akurasi <b>{pct(h2["accuracy"])}</b>; nilai ini mendekati batas atas pada pengaturan
      yang sama ({pct(atas["accuracy"])}). Namun, klimatologi dengan dua parameter yang sama menghasilkan akurasi
      {pct(k2["accuracy"])}. Artinya, peningkatan tersebut berasal dari informasi pola musim yang umum terjadi, bukan
      dari kemampuan LSTM dalam meramalkan cuaca.</li>
    <li><b>Implikasi.</b> Selisih akurasi antarmodel berkisar 1–3 poin persentase (1 poin setara dengan 1 dari 120
      sampel) dan belum dapat dinyatakan berbeda secara statistik. Uji permutasi berpasangan menghasilkan
      p = {p_uji(k, "Model 4", "Model 3 saja")} untuk perbandingan Model 4 dengan Model 3 dan
      p = {p_uji(k, "Model 4", "Mayoritas")} untuk perbandingan Model 4 dengan <i>baseline</i> mayoritas (Lampiran G laporan
      lengkap). Untuk menguji manfaat LSTM secara adil, label perlu diganti dengan data lapangan atau disusun agar
      lebih bergantung pada kondisi cuaca.</li>
  </ol>
</section>

<section>
  <h2><span class="no">1</span>Data</h2>
  <p><b>Lokasi.</b> Penelitian mencakup sepuluh kecamatan di lima kabupaten. Titik koordinat setiap kecamatan
  ditetapkan pada wilayah dengan ketinggian di bawah 100 mdpl (area persawahan), bukan pada titik tengah wilayah
  administratif, karena sebagian kecamatan mencakup daerah pegunungan.</p>
  {tabel(["Kecamatan", "Kabupaten", "Elevasi (m)", "Tekstur", "pH", "Drainase", "Risiko hama"], rows_lok, num_cols={2, 4})}
  <p class="cap">Tabel 1. Lokasi penelitian dan data tanah (data tanah bersifat sintetis, mengacu pada Tabel 3.2 proposal).</p>

  <p><b>Data cuaca (data riil).</b> Data terdiri atas {angka(k["n_hari"], 0)} baris harian (10 kecamatan × 3.653 hari,
  1 Januari 2016–31 Desember 2025) yang berasal dari tiga sumber terbuka, yaitu curah hujan dari <i>CHIRPS v2.0</i>
  (resolusi ±5 km); suhu rata-rata, maksimum, dan minimum serta kelembapan dari <i>ERA5-Land</i> (±9 km); dan lama
  penyinaran dari <i>ERA5</i>. Data NASA POWER yang digunakan sebelumnya hanya menghasilkan lima deret yang berbeda
  untuk sepuluh kecamatan karena resolusinya kasar (±50 km).</p>

  <p><b>Varietas.</b> Penelitian menggunakan sepuluh varietas pada Tabel 3.7 proposal, yaitu padi (Ciherang, IR64,
  Inpari-32, dan Inpari-42), jagung (BISI-18, NK-212, dan Pioneer P-27), serta kedelai (Anjasmoro, Grobogan, dan
  Argomulyo).</p>

  <p><b>Label (data sintetis).</b> Setiap kecamatan memperoleh satu label untuk setiap musim tanam (MT I: Oktober–Maret;
  MT II: April–September) sehingga terdapat {n_m} unit kecamatan-musim berlabel. Dari jumlah tersebut, 190 unit
  (MT II 2016–MT II 2025) digunakan dalam pemodelan karena musim pertama dan musim terakhir hanya terisi sebagian.
  Label ditentukan melalui dua tahap berdasarkan skor kecocokan kontinu sebagai berikut.</p>
  <ul>
    <li><b>Tahap komoditas</b> mempertimbangkan kecocokan ketersediaan air (curah hujan musim ditambah irigasi padi
      30 mm/bulan), suhu, pH, hara NPK, drainase, ketahanan terhadap hama, potensi hasil, dan <b>pola tanam
      setempat</b>, yaitu proporsi luas panen tahun 2024 per kabupaten (Distanbun Aceh, ATAP 2024; padi mencakup 82%
      luas panen provinsi).</li>
    <li><b>Tahap varietas</b> di dalam komoditas mempertimbangkan kebutuhan air, kecocokan umur panen dengan penurunan
      curah hujan pada akhir musim, ketahanan terhadap hama, dan <b>tingkat adopsi varietas</b> di setiap kecamatan
      (Ciherang mencakup ±69% sawah irigasi di Aceh berdasarkan survei BPTP Aceh).</li>
  </ul>
  <p>Hasilnya, label padi berjumlah {kom.get("Padi", 0)} ({pct(kom.get("Padi", 0) / n_m, 0)}), jagung
  {kom.get("Jagung", 0)}, dan kedelai {kom.get("Kedelai", 0)}; kesepuluh varietas muncul sebagai label (Gambar 1).</p>
  <figure>{grafik_label(k)}<figcaption>Gambar 1. Sebaran label varietas terbaik per unit kecamatan-musim.</figcaption></figure>
</section>

<section>
  <h2><span class="no">2</span>Metode evaluasi</h2>
  <ul>
    <li><b>Pencegahan kebocoran data.</b> Label dihitung dari cuaca <i>selama</i> musim tanam. Oleh karena itu, model
      prediksi varietas hanya menggunakan data cuaca <b>90 hari sebelum musim tanam dimulai</b> beserta data tanah.
      Statistik normalisasi dihitung hanya dari data latih.</li>
    <li><b>Pembagian data secara kronologis.</b> Data latih mencakup MT II 2016–MT II 2023; data validasi mencakup
      MT I 2023/2024 dan MT II 2024; data uji utama mencakup MT I 2024/2025 dan MT II 2025 (20 unit kecamatan-musim).</li>
    <li><b>Evaluasi <i>walk-forward</i> 2020–2025.</b> Data uji utama yang hanya berjumlah 20 sampel
      terlalu sedikit karena satu kesalahan setara dengan 5 poin persentase. Oleh karena itu, setiap tahun pada periode
      2020–2025 diuji menggunakan model yang hanya dilatih dengan data tahun-tahun sebelumnya sehingga diperoleh
      <b>120 unit kecamatan-musim</b>. Seluruh angka pada ringkasan ini berasal dari evaluasi <i>walk-forward</i> dan merupakan
      rata-rata dari lima <i>seed</i>.</li>
    <li><b><i>Baseline</i> (tanpa pemodelan).</b> Untuk ramalan cuaca digunakan klimatologi dan
      <i>persistence</i> (cuaca 30 hari terakhir diasumsikan berulang). Untuk prediksi varietas digunakan <i>baseline</i>
      mayoritas global serta <i>baseline</i> mayoritas per kecamatan dan jenis musim.</li>
    <li><b>Metrik.</b> Metrik yang digunakan adalah akurasi (rekomendasi pertama tepat), <i>F1 macro</i> (rata-rata F1 per
      varietas sehingga varietas yang jarang muncul memiliki bobot yang sama), <i>F1 weighted</i>, akurasi Top-3 (label
      terdapat di antara tiga rekomendasi teratas), dan ketepatan komoditas.</li>
  </ul>
</section>

<section>
  <h2><span class="no">3</span>Model 1 · LSTM Cuaca (prakiraan cuaca)</h2>
  <p>Masukan model berupa data cuaca harian 90 hari terakhir (enam parameter, sinus dan kosinus hari dalam tahun,
  serta kode kecamatan). Arsitektur mengikuti proposal, yaitu LSTM 128 → LSTM 64 → <i>Dense</i> 32, dengan keluaran
  6 periode × 30 hari × 6 parameter. Dua varian diuji: varian <i>langsung</i> meramalkan nilai cuaca, sedangkan varian
  <i>anomali</i> meramalkan selisih terhadap klimatologi. Varian anomali dipilih berdasarkan kinerja pada data
  validasi. Pengujian dilakukan terhadap 2.780 ramalan dengan tanggal awal Oktober 2024–Juli 2025.</p>
  {tabel(["Parameter", "LSTM langsung", "LSTM anomali", "Klimatologi", "<i>Persistence</i>"], rows15)}
  <p class="cap">Tabel 2. <i>Mean absolute error</i> (MAE) ramalan 6 × 30 hari pada data uji; angka tebal menunjukkan nilai terkecil.</p>
  <figure>{grafik_e15(k)}<figcaption>Gambar 2. Selisih MAE LSTM varian anomali terhadap klimatologi.</figcaption></figure>
  <p><i>Error</i> metode <i>persistence</i> jauh lebih besar, sedangkan <i>error</i> LSTM dan klimatologi hampir sama. Pada skala
  satu musim, pola cuaca di wilayah penelitian lebih banyak dijelaskan oleh waktu dalam tahun (musiman) daripada
  oleh kondisi cuaca 90 hari sebelumnya.</p>
</section>

<section>
  <h2><span class="no">4</span>Model 2 dan Model 3 · Prediksi varietas</h2>
  <p><b>Model 2 · LSTM Varietas</b> menerima urutan data cuaca harian 90 hari sebelum musim tanam (90 × 20 kolom yang
  terdiri atas cuaca, tanah, dan jenis musim) dengan arsitektur yang sama dan lapisan keluaran <i>softmax</i> untuk
  10 varietas. <b>Model 3 · Random Forest</b> menerima 44 ringkasan statistik cuaca 90 hari (rata-rata, simpangan
  baku, minimum, maksimum, nilai tiga periode 30 hari, serta jumlah curah hujan dan jumlah hari hujan), 11 fitur
  tanah, dan jenis musim. Hiperparameter dipilih berdasarkan data validasi.</p>
  {tabel(["Model", "Akurasi", "<i>F1 macro</i>", "<i>F1 weighted</i>", "Top-3", "Komoditas"], rows_v, sorot={3}, redup={5})}
  <p class="cap">Tabel 3. Hasil evaluasi <i>walk-forward</i> 2020–2025 (120 unit kecamatan-musim). *Batas atas menggunakan
  cuaca aktual selama musim tanam sehingga mengandung kebocoran data; nilai ini hanya digunakan untuk diagnosis.</p>
  <p>Penambahan data cuaca meningkatkan akurasi Random Forest dari {pct(rf_tc["accuracy"])} menjadi
  {pct(rf17["accuracy"])}, tetapi peningkatan ini belum signifikan pada taraf α = 5%
  (p = {p_uji(k, "Model 3 · Random Forest", "Model 3 tanpa")}). Total tingkat kepentingan fitur cuaca sebesar
  {pct(imp_cuaca, 0)} dan fitur tanah sebesar {pct(imp_tanah, 0)}. Akurasi LSTM sedikit lebih rendah daripada Random
  Forest dan lebih bervariasi antar-<i>seed</i>.</p>
</section>

<section>
  <h2><span class="no">5</span>Model 4 · Hybrid LSTM–RF (ramalan Model 1 sebagai masukan Model 3)</h2>
  <p>Pada setiap awal musim tanam (April 2017–April 2025, sebanyak 17 kali), Model 1 dilatih ulang <b>hanya dengan
  data sebelum tanggal tersebut</b>, kemudian digunakan untuk meramalkan kondisi musim. Pendekatan
  <i>pseudo-real-time</i> ini mencegah ramalan untuk musim latih tampak lebih akurat daripada ramalan untuk musim uji.
  Ringkasan hasil ramalan ditambahkan ke fitur Model 3 dalam tiga ukuran, yaitu 11 parameter (5 ringkasan musim
  ditambah curah hujan setiap periode 30 hari), 5 ringkasan musim (curah hujan bulanan, suhu, kelembapan, lama
  penyinaran, dan penurunan curah hujan pada akhir musim), serta 2 parameter (curah hujan bulanan dan penurunan curah
  hujan pada akhir musim). Setiap versi dibandingkan dengan klimatologi yang berukuran sama.</p>
  {tabel(["Parameter musim", "MAE LSTM", "MAE klimatologi", "r LSTM", "r klimatologi"], rows_q)}
  <p class="cap">Tabel 4. Kualitas ramalan parameter musim secara <i>pseudo-real-time</i> (170 unit kecamatan-musim).</p>
  {tabel(["Model", "Akurasi", "<i>F1 macro</i>", "<i>F1 weighted</i>", "Top-3", "Komoditas"], rows_h, sorot={6}, redup={7})}
  <p class="cap">Tabel 5. Hasil evaluasi <i>walk-forward</i> 2020–2025. Baris pertama adalah Model 3 yang dilatih ulang pada
  rentang musim yang sama (mulai MT II 2017) sehingga nilainya sedikit berbeda dari Tabel 3. Pada uji utama (n = 20),
  akurasi Model 4 (2 parameter) sebesar {pct(e18u.loc["Hybrid ringkas: RF + LSTM (hujan, kering_akhir)", "accuracy"], 0)},
  versi 5 parameter sebesar {pct(e18u.loc["Hybrid 5: RF + LSTM 5 ringkasan musim", "accuracy"], 0)}, dan Model 3
  tanpa parameter ramalan sebesar {pct(e18u.loc["RF dasar (= E17: cuaca 90 hari + tanah + musim)", "accuracy"], 0)}.</p>
  <figure>{grafik_akurasi(k)}<figcaption>Gambar 3. Akurasi Model 3 setelah ditambah parameter musim dari ramalan
  Model 1 (biru; Model 4) dan dari klimatologi (oranye). Garis putus-putus menunjukkan <i>baseline</i> mayoritas per kecamatan
  dan jenis musim serta batas atas dengan cuaca musim aktual.</figcaption></figure>
</section>

<section>
  <h2><span class="no">6</span>Pembahasan</h2>
  <ul>
    <li><b>Jumlah parameter yang lebih sedikit memberikan hasil lebih baik.</b> Parameter ramalan yang tidak digunakan
      dalam rumus label (kelembapan dan lama penyinaran) atau yang bersifat redundan (curah hujan per periode) hanya
      menambah derau bagi Random Forest yang dilatih dengan sekitar 150 sampel. Versi dua parameter memberikan hasil
      yang paling stabil.</li>
    <li><b>Ruang peningkatan terbatas.</b> Selisih akurasi Model 3 ({pct(rf_d["accuracy"])}) dengan batas atas
      ({pct(atas["accuracy"])}) hanya {angka((atas["accuracy"] - rf_d["accuracy"]) * 100, 1)} poin persentase.
      Dengan demikian, ramalan cuaca yang sangat akurat sekalipun tidak dapat meningkatkan akurasi secara berarti
      pada label ini.</li>
    <li><b>LSTM belum mengungguli klimatologi.</b> Pelatihan LSTM secara <i>pseudo-real-time</i> sering berhenti pada
      <i>epoch</i> ke-1 atau ke-2. Hal ini menunjukkan bahwa pola di luar rata-rata musiman sulit dipelajari dari data
      sepanjang 6–9 tahun.</li>
    <li><b>Rekomendasi untuk Bab IV.</b> Model 4 dengan dua parameter disarankan sebagai model usulan, dengan
      klimatologi dua parameter dan <i>baseline</i> mayoritas sebagai pembanding wajib. Hasil yang dilaporkan sebaiknya
      berasal dari evaluasi <i>walk-forward</i>, tidak hanya dari 20 sampel uji utama.</li>
  </ul>
</section>

<section>
  <h2><span class="no">7</span>Keterbatasan dan saran penelitian lanjutan</h2>
  <ul>
    <li>Data tanah dan label varietas masih bersifat <b>sintetis</b> (<i>dummy</i>). Proporsi adopsi varietas
      merupakan asumsi yang disusun berdasarkan sumber BPTP Aceh dan Distanbun Aceh sehingga perlu divalidasi oleh
      pakar.</li>
    <li>Seluruh titik lokasi berada di dataran rendah (2–78 mdpl) sehingga variabel ketinggian tempat tidak
      membedakan lokasi.</li>
    <li>Lama penyinaran dari ERA5 (±9 jam/hari) kemungkinan lebih tinggi daripada hasil pengamatan BMKG (5–7 jam/hari),
      sedangkan curah hujan CHIRPS cenderung lebih rendah daripada ERA5 dan NASA POWER.</li>
    <li>Penelitian lanjutan disarankan untuk (a) mengganti label dengan data lapangan, seperti rekomendasi penyuluh atau
      catatan tanam per musim, atau menurunkan bobot adopsi pada label sintetis agar pengaruh cuaca lebih besar;
      (b) menggunakan data tanah riil, misalnya dari SoilGrids atau uji laboratorium; dan (c) memvalidasi asumsi
      agronomi bersama pakar.</li>
  </ul>
</section>

{lampiran}
<section class="lampiran">
  <h2>{'<span class="no">L</span>' if lengkap else 'Lampiran · '}Reproduksi hasil</h2>
  <table class="kode"><tbody>
    <tr><td>Data cuaca</td><td class="mono">python -m pipelines.data.fetch_cuaca_multisumber; python -m pipelines.data.gabung_cuaca_multisumber</td></tr>
    <tr><td>Dataset gabungan</td><td class="mono">python -m pipelines.data.buat_data_gabungan_varietas</td></tr>
    <tr><td>Model 1–4</td><td class="mono">python run_all.py --hanya E15 E16 E17 E18</td></tr>
    <tr><td>Aplikasi demo web</td><td class="mono">python -m pipelines.gabungan.buat_bundle_demo; python -m apps.app_demo_gabungan</td></tr>
    <tr><td>Analisis lanjutan</td><td class="mono">python -m pipelines.gabungan.analisis_lanjutan</td></tr>
    <tr><td>Dokumen ini</td><td class="mono">python docs/laporan/buat_ringkasan_pdf.py; python docs/laporan/buat_ringkasan_docx.py</td></tr>
  </tbody></table>
  <p><b>Padanan nama model dalam laporan dengan kode folder di repositori.</b> Kode folder hanya digunakan untuk
  menjalankan ulang eksperimen dan tidak berkaitan dengan eksperimen E01–E14.</p>
  {tabel(["Nama dalam laporan", "Kode folder/skrip"], [
      ["Model 1 · LSTM Cuaca", "<span class='mono'>E15_lstm_cuaca</span>"],
      ["Model 2 · LSTM Varietas", "<span class='mono'>E16_lstm_varietas</span>"],
      ["Model 3 · Random Forest", "<span class='mono'>E17_rf_varietas</span>"],
      ["Model 4 · Hybrid LSTM–RF", "<span class='mono'>E18_hybrid_lstm_rf</span>"]], num_cols=set())}
  <p>Rincian setiap eksperimen terdapat pada <span class="mono">docs/03_katalog_eksperimen.md</span>; hasil mentah terdapat pada
  <span class="mono">results/eksperimen/E15_lstm_cuaca … E18_hybrid_lstm_rf</span>; keterangan data terdapat pada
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
