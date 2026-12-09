"""Lampiran teknis untuk laporan lengkap (dipanggil oleh buat_ringkasan_pdf.py dan buat_ringkasan_docx.py).

Semua angka dibaca dari:
  results/eksperimen/E15..E18 (hasil eksperimen), results/eksperimen/ANALISIS_lanjutan (uji signifikansi,
  per varietas, prediksi per sampel), data/raw/dummy_gabungan_10_kecamatan (data & skor label),
  dan konstanta di pipelines/data/buat_data_gabungan_varietas.py (rumus label).
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "raw" / "dummy_gabungan_10_kecamatan"
INK, INK2, RULE, ACCENT, GRAY = "#1d2520", "#5b625c", "#ddd6c8", "#2d5b3f", "#b9bdb5"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # slot kategorikal 1-3 (palet tervalidasi)
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEBAKAN = "Mayoritas per kecamatan & jenis musim"
CONTOH = ("K01", "MT I 2024/2025")
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def _folder(kode: str) -> Path:
    f = sorted(glob.glob(str(ROOT / "results" / "eksperimen" / kode / "*")))
    if not f:
        sys.exit(f"Folder hasil {kode} tidak ada. Jalankan: python -m pipelines.gabungan.analisis_lanjutan")
    return Path(f[-1])


def kumpulkan() -> dict:
    from pipelines.data import buat_data_gabungan_varietas as L
    from pipelines.gabungan._data import baca, daftar_musim

    a = _folder("ANALISIS_lanjutan")
    d = baca()
    m = daftar_musim(d)
    return {
        "L": L, "d": d, "m": m, "dir": a,
        "tanah": pd.read_csv(DATA / "tanah_lokasi.csv"),
        "var": pd.read_csv(DATA / "varietas_tabel_3_7.csv"),
        "skor": pd.read_csv(DATA / "skor_varietas_per_musim.csv"),
        "ci": pd.read_csv(a / "akurasi_ci.csv"),
        "uji": pd.read_csv(a / "uji_beda.csv"),
        "pv": pd.read_csv(a / "metrik_per_varietas.csv"),
        "cm3": pd.read_csv(a / "confusion_Model_3.csv", index_col=0),
        "cm4": pd.read_csv(a / "confusion_Model_4.csv", index_col=0),
        "rfp": pd.read_csv(a / "param_rf_per_lipatan.csv"),
        "pred": pd.read_csv(a / "prediksi_per_sampel.csv"),
        "berA": pd.read_csv(a / "metrik_berjalan_A.csv", index_col=0),
        "berB": pd.read_csv(a / "metrik_berjalan_B.csv", index_col=0),
        "utA": pd.read_csv(a / "metrik_utama_A.csv", index_col=0),
        "utB": pd.read_csv(a / "metrik_utama_B.csv", index_col=0),
        "thA": pd.read_csv(a / "akurasi_per_tahun_A.csv", index_col=0),
        "thB": pd.read_csv(a / "akurasi_per_tahun_B.csv", index_col=0),
        "info": json.load(open(a / "info_run.json")),
        "e15info": json.load(open(_folder("E15_lstm_cuaca") / "info_run.json")),
        "e15blok": {n: pd.read_csv(_folder("E15_lstm_cuaca") / f"mae_per_blok_{n}.csv", index_col=0)
                    for n in ("LSTM anomali", "Klimatologi", "Persistence", "LSTM langsung")},
        "e15musim": pd.read_csv(_folder("E15_lstm_cuaca") / "mae_parameter_musim_test.csv", index_col=0),
        "e17info": json.load(open(_folder("E17_rf_varietas") / "info_run.json")),
    }


# ---------------------------------------------------------------- grafik
def _gaya(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#ebe6db", linewidth=0.6)
        ax.set_axisbelow(True)


def gambar_alur():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    W, H = 0.30, 0.14

    def kotak(x, y, teks, jenis, judul=None):
        warna = {"in": ("#ffffff", GRAY), "model": ("#e3ebe2", ACCENT), "out": ("#f4f1ea", INK2)}[jenis]
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    facecolor=warna[0], edgecolor=warna[1], linewidth=0.9))
        if judul:
            ax.text(x, y + 0.026, judul, ha="center", va="center", fontsize=7.4, color=INK, fontweight="bold")
            ax.text(x, y - 0.03, teks, ha="center", va="center", fontsize=6.7, color=INK2, linespacing=1.25)
        else:
            ax.text(x, y, teks, ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.25)

    def panah(x0, y0, x1, y1, label=None, rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2,
                                     linewidth=0.8, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
        if label:
            ax.text((x0 + x1) / 2 + 0.01, (y0 + y1) / 2, label, fontsize=7, color=ACCENT, va="center", ha="left")

    xi, xm, xo = 0.155, 0.50, 0.845
    yM2, yM3, yM4, yM1 = 0.86, 0.64, 0.42, 0.12
    kotak(xi, yM3, "Cuaca 90 hari sebelum musim\n+ 11 fitur tanah\n+ jenis musim (MT I / MT II)", "in")
    kotak(xi, yM1, "Cuaca harian 90 hari terakhir\n(hujan, suhu, kelembaban,\npenyinaran)", "in")
    kotak(xm, yM2, "urutan harian 90 × 20 kolom", "model", "Model 2 · LSTM Varietas")
    kotak(xm, yM3, "56 fitur ringkasan", "model", "Model 3 · Random Forest")
    kotak(xm, yM4, "56 fitur + 2 parameter ramalan", "model", "Model 4 · Hybrid LSTM+RF")
    kotak(xm, yM1, "ramal 6 periode × 30 hari", "model", "Model 1 · LSTM Cuaca")
    kotak(xo, yM3, "Varietas terbaik\nTop-3 dari 10 varietas", "out")
    kotak(xo, yM1, "Ramalan cuaca\n6 parameter × 6 periode", "out")
    for y in (yM2, yM3, yM4):
        panah(xi + W / 2, yM3 + (y - yM3) * 0.25, xm - W / 2, y)
        panah(xm + W / 2, y, xo - W / 2, yM3 + (y - yM3) * 0.25)
    panah(xi + W / 2, yM1, xm - W / 2, yM1)
    panah(xm + W / 2, yM1, xo - W / 2, yM1)
    panah(xm, yM1 + H / 2, xm, yM4 - H / 2, "hujan per bulan &\nturunnya hujan di akhir musim")
    return fig


def gambar_iklim(d: pd.DataFrame):
    t = pd.to_datetime(d["tanggal"])
    b = d.assign(th=t.dt.year, bl=t.dt.month).groupby(["id_lokasi", "th", "bl"])["curah_hujan"].sum().reset_index()
    per = b.groupby(["id_lokasi", "bl"])["curah_hujan"].mean().unstack(0)
    rata, lo, hi = per.mean(1), per.min(1), per.max(1)
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    x = np.arange(1, 13)
    for a0, a1 in ((0.5, 3.5), (9.5, 12.5)):
        ax.axvspan(a0, a1, color="#f4f1ea", zorder=0, linewidth=0)
    ax.fill_between(x, lo, hi, color=C1, alpha=0.15, linewidth=0)
    ax.plot(x, rata, color=C1, linewidth=2, marker="o", markersize=4)
    ax.set_xticks(x, BULAN)
    ax.set_xlim(0.5, 12.5)
    ax.set_ylabel("mm per bulan", color=INK2)
    ax.text(2, hi.max() * 1.02, "MT I", ha="center", fontsize=8, color=INK2)
    ax.text(11, hi.max() * 1.02, "MT I", ha="center", fontsize=8, color=INK2)
    ax.text(6.5, hi.max() * 1.02, "MT II", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0, hi.max() * 1.12)
    _gaya(ax, "y")
    return fig


def gambar_horizon(blok: dict):
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3))
    ser = [("LSTM anomali", "Model 1 (LSTM anomali)", C1, "-"), ("Klimatologi", "Klimatologi", C2, "-"),
           ("Persistence", "Persistence", GRAY, "--")]
    for ax, (par, judul, sat) in zip(axs, (("curah_hujan", "Curah hujan", "mm / 30 hari"),
                                           ("suhu_rata_rata", "Suhu rata-rata", "°C"))):
        for kunci, nama, c, ls in ser:
            v = blok[kunci].loc[par, [f"blok{i}" for i in range(1, 7)]].to_numpy()
            ax.plot(range(1, 7), v, color=c, linewidth=2 if kunci != "Persistence" else 1.2, linestyle=ls,
                    marker="o", markersize=3.5, label=nama)
        ax.set_title(judul, fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(1, 7), [str(i) for i in range(1, 7)], fontsize=7.5)
        ax.set_xlabel("periode 30 hari ke-", color=INK2, fontsize=8)
        ax.set_ylabel(f"MAE ({sat})", color=INK2, fontsize=8)
        ax.set_ylim(0, None)
        _gaya(ax, "y")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h_, l_, frameon=False, fontsize=7.5, loc="upper left", ncol=3, bbox_to_anchor=(0.06, 1.0))
    return fig


def gambar_confusion(cm3: pd.DataFrame, cm4: pd.DataFrame):
    pendek = {"Pioneer P-27": "P-27", "Anjasmoro": "Anjasm.", "Argomulyo": "Argom.", "Grobogan": "Grob.",
              "Inpari-32": "Inp-32", "Inpari-42": "Inp-42", "Ciherang": "Cihrg"}
    lab = [pendek.get(v, v) for v in cm3.index]
    cmap = matplotlib.colors.ListedColormap(SEQ)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.4))
    vmax = max(cm3.to_numpy().max(), cm4.to_numpy().max())
    norm = matplotlib.colors.BoundaryNorm([0, 0.5, 1.5, 2.5, 4.5, 8.5, 20, 50, vmax + 1], cmap.N)
    for ax, cm, judul in ((axs[0], cm3, "Model 3 · Random Forest"), (axs[1], cm4, "Model 4 · Hybrid")):
        v = cm.to_numpy()
        ax.imshow(v, cmap=cmap, norm=norm)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if v[i, j]:
                    ax.text(j, i, str(v[i, j]), ha="center", va="center", fontsize=6.8,
                            color="white" if v[i, j] > 8 else INK, fontweight="bold" if i == j else "normal")
        for k in (3.5, 6.5):
            ax.axhline(k, color=INK2, linewidth=0.6)
            ax.axvline(k, color=INK2, linewidth=0.6)
        ax.set_xticks(range(10), lab, rotation=60, ha="right", fontsize=6.5)
        ax.set_yticks(range(10), lab, fontsize=6.5)
        ax.tick_params(length=0)
        ax.set_title(judul, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("prediksi", fontsize=7.5, color=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("aktual", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return fig


def gambar_per_tahun(thA: pd.DataFrame, thB: pd.DataFrame):
    th = [int(i.split("/")[1]) for i in thA.index]
    ser = [(thA[TEBAKAN], "Tebakan mayoritas", GRAY, "--"), (thA["Model 2 · LSTM Varietas"], "Model 2", C1, "-"),
           (thA["Model 3 · Random Forest"], "Model 3", C2, "-"),
           (thB["Model 4 · Hybrid (2 parameter)"], "Model 4", C3, "-")]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for v, nama, c, ls in ser:
        ax.plot(th, v.to_numpy(), color=c, linewidth=2 if ls == "-" else 1.2, linestyle=ls, marker="o",
                markersize=4, label=nama, markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xticks(th, [f"{t - 1}/{str(t)[2:]}" for t in th])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_xlabel("tahun uji (MT I tahun sebelumnya + MT II), 20 kecamatan-musim per tahun", color=INK2, fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    _gaya(ax, "y")
    return fig


# ---------------------------------------------------------------- isi
def bangun(k: dict, a: dict, R, render) -> str:
    L, d, m = a["L"], a["d"], a["m"]
    tabel, angka, pct = R.tabel, R.angka, R.pct
    h = []
    add = h.append

    add('<div class="halaman-baru"></div><header class="bagian-lampiran"><p class="kicker">Bagian II</p>'
        '<h1>Lampiran teknis</h1><p>Rincian data, rumus label, pengaturan model, uji statistik, dan hasil per '
        'varietas, per tahun, dan per kecamatan. Semua angka dibaca langsung dari folder hasil eksperimen.</p>'
        '</header>')

    # A ------------------------------------------------------------
    add('<section><h2><span class="no">A</span>Alur penelitian dan empat model</h2>')
    add(f'<figure>{render(gambar_alur())}<figcaption>Gambar A.1. Alur data dan empat model. Model 2, 3, dan 4 '
        'menjawab pertanyaan yang sama (varietas apa yang paling cocok untuk satu kecamatan pada satu musim tanam) '
        'dengan masukan yang berbeda. Model 1 berdiri sendiri sebagai peramal cuaca dan menjadi pemasok fitur '
        'untuk Model 4.</figcaption></figure>')
    add('<p>Satuan pengamatan untuk Model 2–4 adalah <b>kecamatan-musim</b>. Dataset berisi 10 kecamatan × 21 '
        'musim berlabel (MT I 2015/2016 – MT I 2025/2026) = 210, tetapi musim pertama dan terakhir hanya terisi '
        'sebagian (data mulai 1 Jan 2016 dan berakhir 31 Des 2025) dan musim pertama tidak punya cuaca 90 hari '
        f'sebelumnya, sehingga model memakai 10 × {len(m) // 10} musim (MT II 2016 – MT II 2025) = {len(m)} '
        'sampel. Satuan pengamatan Model 1 adalah satu tanggal awal ramalan '
        f'per kecamatan; dengan langkah 3 hari diperoleh {angka(a["e15info"]["n_train"], 0)} sampel latih, '
        f'{angka(a["e15info"]["n_val"], 0)} validasi, dan {angka(a["e15info"]["n_test"], 0)} uji.</p></section>')

    # B ------------------------------------------------------------
    add('<section><h2><span class="no">B</span>Data penelitian secara lengkap</h2>')
    add('<h3>B.1 Data tanah per kecamatan (dummy, Tabel 3.2 proposal)</h3>')
    t = a["tanah"].merge(d.drop_duplicates("id_lokasi")[["id_lokasi", "elevasi_mdpl"]], on="id_lokasi")
    rows = [[r.kecamatan, r.tekstur_tanah, angka(r.ph_tanah, 1), angka(r.nitrogen_mg_kg, 0), angka(r.fosfor_mg_kg, 1),
             angka(r.kalium_mg_kg, 0), angka(r.karbon_organik_persen, 2), r.drainase, r.resiko_bencana_hama,
             angka(r.elevasi_mdpl, 0)] for r in t.itertuples()]
    add(tabel(["Kecamatan", "Tekstur", "pH", "N (mg/kg)", "P (mg/kg)", "K (mg/kg)", "C-org (%)", "Drainase",
               "Risiko hama", "Elevasi (m)"], rows, num_cols={2, 3, 4, 5, 6, 9}))
    add('<p class="cap">Tabel B.1. Nilai tanah dibangkitkan sekali per kecamatan dari rentang wajar tanah sawah '
        'Aceh (pH 4,9–6,8; N 800–2.600; P 6–35; K 60–260 mg/kg; C-organik 0,9–3,8%) dan tetap sama sepanjang '
        'tahun. Elevasi berasal dari grid ERA5-Land.</p>')

    add('<h3>B.2 Ringkasan iklim 2016–2025 per kecamatan (data riil)</h3>')
    tt = pd.to_datetime(d["tanggal"])
    dd = d.assign(th=tt.dt.year, mt1=tt.dt.month.isin([10, 11, 12, 1, 2, 3]))
    thn = dd.groupby(["kecamatan", "th"])["curah_hujan"].sum().groupby("kecamatan").mean()
    bl = dd.assign(bl=tt.dt.to_period("M")).groupby(["kecamatan", "bl", "mt1"])["curah_hujan"].sum().reset_index()
    mt = bl.groupby(["kecamatan", "mt1"])["curah_hujan"].mean().unstack()
    ag = dd.groupby("kecamatan")[["suhu_rata_rata", "suhu_maksimal", "suhu_minimum", "kelembaban_rata_rata",
                                  "lama_penyinaran"]].mean()
    urut = list(a["tanah"]["kecamatan"])
    rows = [[kc, angka(thn[kc], 0), angka(mt.loc[kc, True], 0), angka(mt.loc[kc, False], 0),
             angka(ag.loc[kc, "suhu_rata_rata"], 1), angka(ag.loc[kc, "suhu_minimum"], 1),
             angka(ag.loc[kc, "suhu_maksimal"], 1), angka(ag.loc[kc, "kelembaban_rata_rata"], 0),
             angka(ag.loc[kc, "lama_penyinaran"], 1)] for kc in urut]
    add(tabel(["Kecamatan", "Hujan/tahun (mm)", "Hujan/bln MT I", "Hujan/bln MT II", "Suhu (°C)", "Min", "Maks",
               "RH (%)", "Penyinaran (jam)"], rows))
    add('<p class="cap">Tabel B.2. Rata-rata 2016–2025. Curah hujan dari CHIRPS v2.0; suhu dan kelembaban dari '
        'ERA5-Land; lama penyinaran dari ERA5.</p>')
    add(f'<figure>{render(gambar_iklim(d))}<figcaption>Gambar B.1. Curah hujan bulanan rata-rata 2016–2025: garis '
        '= rata-rata sepuluh kecamatan, pita = kecamatan terkering hingga terbasah. Latar krem = MT I '
        '(Oktober–Maret).</figcaption></figure>')

    add('<h3>B.3 Varietas (Tabel 3.7 proposal) dan asumsi adopsi</h3>')
    v = a["var"]
    semua = d.drop_duplicates(["id_lokasi", "musim_tanam"])
    lab = semua["target_varietas"].value_counts()
    rows = [[r.nama_varietas, r.komoditas, r.umur_panen_hari, r.potensi_hasil_ton_ha, r.ketahanan_hama,
             r.kebutuhan_air, pct(L.ADOPSI[r.nama_varietas], 0), str(int(lab.get(r.nama_varietas, 0)))]
            for r in v.itertuples()]
    add(tabel(["Varietas", "Komoditas", "Umur (hari)", "Potensi (t/ha)", "Ketahanan hama", "Kebutuhan air",
               "Prior adopsi", "Jumlah label"], rows, num_cols={2, 3, 6, 7}))
    add(f'<p class="cap">Tabel B.3. Prior adopsi = porsi varietas di dalam komoditasnya (jumlah 100% per komoditas), '
        f'diarahkan oleh survei BPTP Aceh (Ciherang ±69% sawah irigasi Aceh) dan informasi sebaran benih. Tiap '
        f'kecamatan mendapat porsinya sendiri yang ditarik dari distribusi Dirichlet di sekitar prior ini '
        f'(konsentrasi {angka(L.ADOPSI_KONSENTRASI, 0)}). Jumlah label dari {len(semua)} kecamatan-musim (sama '
        f'dengan Gambar 1).</p>')

    add('<h3>B.4 Pola tanam setempat: luas panen 2024</h3>')
    lp = pd.DataFrame(L.LUAS_PANEN_2024).T
    porsi = lp.div(lp.sum(1), axis=0)
    rows = [[kab, angka(r["Padi"], 0), angka(r["Jagung"], 0), angka(r["Kedelai"], 0), pct(porsi.loc[kab, "Padi"]),
             pct(porsi.loc[kab, "Jagung"]), pct(porsi.loc[kab, "Kedelai"])] for kab, r in lp.iterrows()]
    add(tabel(["Kabupaten", "Padi (ha)", "Jagung (ha)", "Kedelai (ha)", "% padi", "% jagung", "% kedelai"], rows))
    add('<p class="cap">Tabel B.4. Luas panen 2024 (Distanbun Aceh, Kompilasi Data ATAP TPH 2024: padi dari KSA '
        'BPS, jagung Tabel 2.11, kedelai Tabel 2.16). Porsi ini menjadi faktor s_pola pada tahap 1 label.</p>')

    add('<h3>B.5 Sebaran label per kecamatan</h3>')
    ct = pd.crosstab(semua["kecamatan"], semua["target_varietas"]).reindex(index=urut, columns=list(L.ADOPSI.keys()),
                                                                   fill_value=0)
    ct = ct[[c for c in v["nama_varietas"]]]
    modal = ct.max(1) / ct.sum(1)
    rows = [[kc] + [str(x) if x else "·" for x in ct.loc[kc]] + [pct(modal[kc], 0)] for kc in urut]
    pend = {"Pioneer P-27": "P-27", "Anjasmoro": "Anjas.", "Argomulyo": "Argo.", "Grobogan": "Grob.",
            "Inpari-32": "Inp-32", "Inpari-42": "Inp-42", "Ciherang": "Cihrg.", "BISI-18": "BISI"}
    add(tabel(["Kecamatan"] + [pend.get(c, c) for c in ct.columns] + ["Label terbanyak"], rows,
              num_cols=set(range(1, 12)), kelas="kecil"))
    sama = (semua.groupby("kecamatan")["target_varietas"].transform(lambda s: s.value_counts().index[0])
            == semua["target_varietas"]).mean()
    add(f'<p class="cap">Tabel B.5. Jumlah musim (dari {len(semua) // 10}) setiap varietas menjadi label terbaik di tiap kecamatan. '
        f'Kolom terakhir: porsi musim yang labelnya sama dengan varietas terbanyak kecamatan itu. Rata-rata '
        f'{pct(sama, 0)} musim berlabel sama dengan varietas terbanyak kecamatannya. Inilah sebab tebakan '
        f'mayoritas per kecamatan sudah sangat kuat.</p></section>')

    # C ------------------------------------------------------------
    add('<section><h2><span class="no">C</span>Rumus pembuatan label varietas (dummy)</h2>')
    add('<p>Untuk setiap kecamatan-musim dan setiap varietas dihitung beberapa skor kecocokan bernilai 0–1. Skor '
        'cuaca memakai cuaca <b>selama</b> musim itu (data riil), skor tanah memakai Tabel B.1. Label = varietas '
        'dengan skor akhir tertinggi.</p>')
    add('<p class="rumus">skor_lahan = Π s<sub>i</sub><sup>w<sub>i</sub></sup> (8 faktor, bobot tahap 1)<br>'
        'skor_var = Π s<sub>j</sub><sup>w<sub>j</sub></sup> (5 faktor, bobot tahap 2)<br>'
        'skor = 100 × max<sub>komoditas</sub>(skor_lahan) × skor_var / max<sub>komoditas</sub>(skor_var) + ε, '
        'ε ~ N(0; 2)</p>')
    add('<p>Tahap 1 menentukan <b>komoditas</b> yang paling layak (faktor yang sama untuk semua varietas '
        'sekomoditas); tahap 2 mengurutkan <b>varietas di dalam komoditas</b>. Dengan begitu porsi komoditas '
        'mengikuti luas panen nyata (padi dominan) dan pilihan varietas mengikuti kebiasaan setempat serta kondisi '
        'musim.</p>')
    ket = {"s_air": "Air tersedia (hujan/bulan musim + irigasi 30 mm untuk padi) dibanding kebutuhan air varietas",
           "s_suhu": "Suhu rata-rata musim dibanding suhu optimum komoditas",
           "s_ph": "pH tanah dibanding pH optimum komoditas",
           "s_hara": "Kecukupan N, P, K tanah terhadap kebutuhan komoditas (rata-rata geometrik)",
           "s_drainase": "Kecocokan drainase (jagung/kedelai turun di drainase rusak)",
           "s_hama": "Risiko hama kecamatan × ketahanan varietas",
           "s_hasil": "Potensi hasil relatif terhadap varietas terbaik sekomoditas",
           "s_pola": "Porsi luas panen komoditas di kabupaten (Tabel B.4), dihaluskan +0,10",
           "s_umur": "Kecocokan umur panen dengan turunnya hujan di akhir musim (genjah untuk musim yang cepat kering)",
           "s_adopsi": "Porsi adopsi varietas di kecamatan relatif terhadap varietas paling populer sekomoditas"}
    rows = [[f"<span class='mono'>{f}</span>", ket[f], angka(L.BOBOT.get(f, 0), 2) if f in L.BOBOT else "–",
             angka(L.BOBOT_VARIETAS[f], 2) if f in L.BOBOT_VARIETAS else "–"] for f in ket]
    add(tabel(["Faktor", "Arti", "Bobot tahap 1", "Bobot tahap 2"], rows, num_cols={2, 3}))
    add('<p class="cap">Tabel C.1. Faktor dan bobot. Skor parsial memakai fungsi Gauss '
        'exp(−((x − optimum)/lebar)²).</p>')
    rows = [[f"Kebutuhan air {k.lower()}", f"{angka(o, 0)} mm/bulan", f"± {angka(w, 0)}"] for k, (o, w) in
            L.AIR_OPT.items()]
    rows += [[f"Suhu {k.lower()}", f"{angka(o, 1)} °C", f"± {angka(w, 1)}"] for k, (o, w) in L.SUHU_OPT.items()]
    rows += [[f"pH {k.lower()}", angka(o, 1), f"± {angka(w, 1)}"] for k, (o, w) in L.PH_OPT.items()]
    rows += [[f"Hara {k.lower()} (N, P, K)", " / ".join(angka(x, 0) for x in v_) + " mg/kg", "batas cukup"]
             for k, v_ in L.HARA_PERLU.items()]
    add(tabel(["Parameter", "Optimum", "Lebar"], rows, num_cols=set()))
    add('<p class="cap">Tabel C.2. Asumsi agronomi (perlu divalidasi pakar). Umur panen: '
        's_umur = Gauss(umur relatif; 1 − kering_akhir; 0,6), umur relatif 0 = paling genjah sekomoditas.</p>')
    add(f'<p><b>Mengapa label didominasi lokasi.</b> Bobot adopsi pada tahap 2 ({angka(L.BOBOT_VARIETAS["s_adopsi"], 2)}) '
        'lebih besar dari bobot air dan umur panen digabung. Karena porsi adopsi tetap per kecamatan, varietas '
        'yang populer di suatu kecamatan hampir selalu menang di dalam komoditasnya. Cuaca hanya mengubah label '
        'bila musimnya cukup ekstrem untuk menggeser komoditas (tahap 1) atau umur panen yang cocok.</p>')

    s = a["skor"]
    c = s[(s["id_lokasi"] == CONTOH[0]) & (s["musim_tanam"] == CONTOH[1])].sort_values("peringkat")
    kc = c["kecamatan"].iloc[0]
    add(f'<div class="utuh"><h3>C.1 Contoh perhitungan: {kc}, {CONTOH[1]}</h3>')
    add(f'<p>Kondisi musim: hujan {angka(c["hujan_bulanan_musim"].iloc[0], 0)} mm/bulan, suhu '
        f'{angka(c["suhu_musim"].iloc[0], 1)} °C, turunnya hujan di akhir musim '
        f'{angka(c["kering_akhir"].iloc[0], 2)}.</p>')
    kol = ["s_air", "s_suhu", "s_ph", "s_hara", "s_drainase", "s_hama", "s_pola", "s_umur", "s_adopsi"]
    rows = [[str(r.peringkat), r.nama_varietas] + [angka(getattr(r, f), 2) for f in kol] +
            [angka(r.skor_kecocokan, 1)] for r in c.itertuples()]
    add(tabel(["#", "Varietas"] + [f.replace("s_", "") for f in kol] + ["Skor"], rows,
              num_cols=set(range(2, 12)), sorot={0}, kelas="kecil"))
    add('<p class="cap">Tabel C.3. Skor parsial dan skor akhir tiap varietas; baris tersorot = label. Skor IR64 '
        'bernilai 0 karena porsi adopsinya di kecamatan ini hampir nol.</p></div></section>')

    # D ------------------------------------------------------------
    add('<section><h2><span class="no">D</span>Fitur masukan setiap model</h2>')
    rows = [
        ["Model 1 · LSTM Cuaca", "90 hari × 18 kolom",
         "6 parameter cuaca harian (hujan di-log1p, semua dinormalisasi z-score dari data latih), sin/cos hari dalam "
         "tahun, kode kecamatan one-hot (10)"],
        ["Model 2 · LSTM Varietas", "90 hari × 20 kolom",
         "6 parameter cuaca harian + sin/cos hari (8) dan 11 fitur tanah + jenis musim yang diulang di setiap hari"],
        ["Model 3 · Random Forest", "56 angka",
         "44 ringkasan cuaca 90 hari sebelum musim + 11 fitur tanah + jenis musim"],
        ["Model 4 · Hybrid", "58 angka", "56 fitur Model 3 + 2 parameter musim ramalan Model 1"],
    ]
    add(tabel(["Model", "Ukuran masukan", "Isi"], rows, num_cols=set()))
    add('<p class="cap">Tabel D.1. Ringkasan masukan.</p>')
    rows = [["Cuaca (44)", "Untuk tiap 6 parameter: rata-rata, simpangan baku, minimum, maksimum, dan nilai tiga "
             "periode 30 hari (jumlah untuk hujan, rata-rata untuk lainnya) = 42; ditambah total hujan 90 hari dan "
             "jumlah hari hujan (> 1 mm)"],
            ["Tanah (11)", "pH, N, P, K, C-organik, elevasi (z-score dari kecamatan latih); tekstur pasir/lanau/"
             "lempung (one-hot, 3); drainase rusak (0/1); risiko hama (0; 0,5; 1)"],
            ["Musim (1)", "0 = MT I (Okt–Mar), 1 = MT II (Apr–Sep)"],
            ["Ramalan musim (2 / 5 / 11)", "hujan per bulan selama musim; turunnya hujan di akhir musim "
             "(kering_akhir = 1 − hujan paruh akhir / hujan paruh awal, dibatasi 0–1); varian 5 menambah suhu, "
             "kelembaban, penyinaran; varian 11 menambah hujan tiap periode 30 hari (6)"]]
    add(tabel(["Kelompok", "Rincian"], rows, num_cols=set()))
    add('<p class="cap">Tabel D.2. Rincian fitur Random Forest (Model 3 dan 4).</p></section>')

    # E ------------------------------------------------------------
    add('<section><h2><span class="no">E</span>Pengaturan pelatihan</h2>')
    e15 = a["e15info"]
    rows = [
        ["Arsitektur", "LSTM 128 → Dropout 0,2 → LSTM 64 → Dropout 0,2 → Dense 32 (ReLU) → keluaran", "sama", "–"],
        ["Keluaran", "216 nilai (6 periode × 6 parameter, dinormalisasi)", "softmax 10 varietas", "10 kelas"],
        ["Fungsi rugi", "MSE", "cross-entropy", "Gini"],
        ["Optimizer", "Adam, lr 0,001, ReduceLROnPlateau (×0,5)", "Adam, lr 0,001", "–"],
        ["Batch / epoch maks.", "64 / 60", "16 / 150", "–"],
        ["Henti dini", "patience 8 (loss validasi)", "patience 15 (loss validasi), lalu latih ulang train+val "
         "dengan epoch terbaik", "parameter dipilih di validasi, lalu latih ulang train+val"],
        ["Augmentasi", "–", "jendela digeser 0/7/14/21/28 hari", "–"],
        ["Jumlah pohon", "–", "–", "200 saat memilih parameter, 500 model akhir"],
        ["Seed", ", ".join(str(x) for x in e15["seeds"]), "42, 7, 123, 2024, 99", "42, 7, 123, 2024, 99"],
    ]
    add(tabel(["", "Model 1", "Model 2", "Model 3 & 4"], rows, num_cols=set()))
    add(f'<p class="cap">Tabel E.1. Pengaturan pelatihan. Model 1 memilih varian “anomali” (meramal selisih '
        f'terhadap klimatologi) karena MAE validasi relatifnya {angka(e15["mae_val_relatif"]["LSTM anomali"], 3)} '
        f'dibanding {angka(e15["mae_val_relatif"]["LSTM langsung"], 3)} untuk varian langsung. Untuk Model 4, '
        f'Model 1 dilatih ulang pada setiap awal musim (maks. 40 epoch, patience 6, 15% data terakhir sebelum '
        f'musim untuk validasi).</p>')
    add('<p>Ruang pencarian Random Forest: max_depth ∈ {tanpa batas, 8}, min_samples_leaf ∈ {1, 3}, '
        'max_features ∈ {√p, 0,5}, class_weight ∈ {tidak ada, balanced_subsample}; 16 kombinasi, dipilih dari rata-'
        'rata akurasi, F1 macro, dan Top-3 di data validasi.</p>')
    rf = a["rfp"]
    ep = a["info"].get("epoch_lstm_varietas_per_lipatan", {})
    ep_by = {}
    for k_, v_ in ep.items():
        y = int(k_.split("/")[1]) if "/" in k_ else int(k_.split()[-1])
        ep_by[f"uji {y - 1}/{y}"] = v_
    rows = []
    for lip in [f"uji {y - 1}/{y}" for y in range(2020, 2026)]:
        cari = "utama" if lip == "uji 2024/2025" else lip   # lipatan 2024/2025 identik dengan pembagian utama
        r3 = rf[(rf["model"] == "Model 3") & (rf["lipatan"] == cari)]
        r4 = rf[(rf["model"] == "Model 4") & (rf["lipatan"] == cari)]

        def ps(r):
            if r.empty:
                return "–"
            r = r.iloc[0]
            md = "∞" if pd.isna(r["max_depth"]) else str(int(r["max_depth"]))
            cw = "seimbang" if isinstance(r["class_weight"], str) else "–"
            return f"depth {md} · leaf {int(r['min_samples_leaf'])} · feat {r['max_features']} · {cw}"
        e_ = ep_by.get(lip)
        rows.append([lip.replace("uji ", "uji "), str(int(r3.iloc[0]["n_train"])) if not r3.empty else "–", ps(r3),
                     ps(r4), ", ".join(map(str, e_)) if e_ else "–"])
    add(tabel(["Lipatan", "n latih", "Parameter Model 3", "Parameter Model 4", "Epoch Model 2 (5 seed)"], rows,
              num_cols={1}, kelas="kecil"))
    add('<p class="cap">Tabel E.2. Parameter Random Forest terpilih dan epoch terbaik LSTM Varietas pada setiap '
        'lipatan evaluasi berjalan (n latih = musim latih Model 3; validasi selalu 20 kecamatan-musim). Lipatan '
        '2024/2025 identik dengan pembagian uji utama.</p></section>')

    # F ------------------------------------------------------------
    add('<section><h2><span class="no">F</span>Hasil rinci Model 1 (LSTM Cuaca)</h2>')
    add(f'<figure>{render(gambar_horizon(a["e15blok"]))}<figcaption>Gambar F.1. Kesalahan ramalan menurut jarak ke '
        'depan (MAE per periode 30 hari, data uji; periode 1 = hari 1–30, periode 6 = hari 151–180). Garis putus-putus '
        '= persistence.</figcaption></figure>')
    bl = a["e15blok"]
    nama_par = {"curah_hujan": "Curah hujan (mm/30 hari)", "suhu_rata_rata": "Suhu rata-rata (°C)",
                "suhu_maksimal": "Suhu maks. (°C)", "suhu_minimum": "Suhu min. (°C)",
                "kelembaban_rata_rata": "Kelembaban (%)", "lama_penyinaran": "Penyinaran (jam/hari)"}
    rows = []
    for p_, nm in nama_par.items():
        dd_ = 1 if p_ == "curah_hujan" else 2
        rows.append([nm] + [angka(bl["LSTM anomali"].loc[p_, f"blok{i}"], dd_) + " / " +
                            angka(bl["Klimatologi"].loc[p_, f"blok{i}"], dd_) for i in range(1, 7)])
    add(tabel(["Parameter", "1–30", "31–60", "61–90", "91–120", "121–150", "151–180"], rows, kelas="kecil"))
    add('<p class="cap">Tabel F.1. MAE per periode: Model 1 / klimatologi.</p>')
    em = a["e15musim"]
    nm2 = {"hujan_bulanan_musim": "Hujan per bulan (mm)", "suhu_musim": "Suhu (°C)", "kelembaban_musim": "Kelembaban (%)",
           "penyinaran_musim": "Penyinaran (jam/hari)", "kering_akhir": "Turunnya hujan di akhir musim"}
    rows = [[nm2[i], angka(r["LSTM anomali"], 3), angka(r["Klimatologi"], 3)] for i, r in em.iterrows()]
    add(tabel(["Parameter musim", "MAE Model 1", "MAE klimatologi"], rows))
    add('<p class="cap">Tabel F.2. Kesalahan lima parameter ringkasan musim pada awal musim uji (Okt 2024 dan '
        'Apr 2025, 20 kecamatan-musim).</p></section>')

    # G ------------------------------------------------------------
    add('<section><h2><span class="no">G</span>Ketidakpastian dan uji signifikansi</h2>')
    add('<p>Evaluasi berjalan memberi 120 kecamatan-musim. Untuk setiap model dihitung (1) simpangan baku '
        'akurasi antar-seed, (2) selang kepercayaan 95% dengan bootstrap 10.000 kali atas sampel, dan (3) uji beda '
        'berpasangan antarmodel: bootstrap selisih, uji permutasi tanda, dan uji McNemar eksak atas prediksi '
        'gabungan lima seed.</p>')
    ci = a["ci"]

    def sd_of(st, model):
        ber = a["berA"] if st == "A" else a["berB"]
        kunci = model + " (sd antar seed)"
        return ber.loc[kunci, "accuracy"] if kunci in ber.index else 0.0
    urut_ci = [("A", "Mayoritas global (selalu varietas terbanyak)"), ("A", "Mayoritas per kecamatan"), ("A", TEBAKAN),
               ("A", "Model 2 · LSTM Varietas"), ("A", "Model 3 tanpa data cuaca"), ("A", "Model 3 · Random Forest"),
               ("A", "Batas atas (cuaca musim aktual)"), ("B", TEBAKAN), ("B", "Model 3 saja"), ("B", "+11 LSTM"),
               ("B", "+5 LSTM"), ("B", "+2 klimatologi"), ("B", "Model 4 · Hybrid (2 parameter)"),
               ("B", "Batas atas (cuaca musim aktual)")]
    rows, sor = [], set()
    for i, (st, mo) in enumerate(urut_ci):
        r = ci[(ci["setting"] == st) & (ci["model"] == mo)].iloc[0]
        nm = {"+11 LSTM": "+ 11 parameter LSTM", "+5 LSTM": "+ 5 parameter LSTM",
              "+2 klimatologi": "+ 2 parameter klimatologi"}.get(mo, mo)
        rows.append([("I · " if st == "A" else "II · ") + nm, pct(r["akurasi"]), angka(sd_of(st, mo) * 100, 1),
                     f"{pct(r['ci_bawah'])} – {pct(r['ci_atas'])}", pct(r["akurasi_ensembel"])])
        if mo in ("Model 3 · Random Forest", "Model 4 · Hybrid (2 parameter)"):
            sor.add(i)
    add(tabel(["Model (pengaturan)", "Akurasi", "sd seed (poin)", "95% CI (bootstrap)", "Akurasi gabungan 5 seed"],
              rows, sorot=sor))
    add('<p class="cap">Tabel G.1. Akurasi dengan ketidakpastiannya. Pengaturan I = musim mulai MT II 2016 (Model 2 '
        'dan 3); pengaturan II = musim mulai MT II 2017 (Model 4, karena ramalan Model 1 butuh riwayat satu tahun). '
        'Akurasi gabungan = akurasi bila probabilitas lima seed dirata-rata dulu.</p>')
    u = a["uji"]
    nm_u = {"Model 3 · Random Forest": "Model 3", "Model 2 · LSTM Varietas": "Model 2", TEBAKAN: "tebakan mayoritas",
            "Model 3 tanpa data cuaca": "Model 3 tanpa cuaca", "Batas atas (cuaca musim aktual)": "batas atas",
            "Model 4 · Hybrid (2 parameter)": "Model 4", "Model 3 saja": "Model 3 (pengaturan II)",
            "+2 klimatologi": "RF + 2 klimatologi", "+11 LSTM": "RF + 11 parameter LSTM"}
    rows = []
    for r in u.itertuples():
        nyata = "ya" if r.p_permutasi < 0.05 else "tidak"
        rows.append([f"{nm_u[r.model_A]} − {nm_u[r.model_B]}", ("+" if r.selisih >= 0 else "") + angka(r.selisih * 100, 1),
                     f"{angka(r.ci_bawah * 100, 1)} – {angka(r.ci_atas * 100, 1)}", angka(r.p_permutasi, 3),
                     f"{r.hanya_A_benar} / {r.hanya_B_benar}", angka(r.p_mcnemar, 3), nyata])
    add(tabel(["Perbandingan (A − B)", "Selisih (poin)", "95% CI", "p permutasi", "Hanya A / hanya B benar",
               "p McNemar", "Nyata (α 5%)"], rows, num_cols={1, 2, 3, 4, 5}))
    ny = u[u["p_permutasi"] < 0.05]
    ket_ny = "; ".join(f"{nm_u[r.model_A]} − {nm_u[r.model_B]} (p permutasi {angka(r.p_permutasi, 3)}, p McNemar "
                       f"{angka(r.p_mcnemar, 3)})" for r in ny.itertuples())
    add(f'<p class="cap">Tabel G.2. Uji beda berpasangan pada 120 kecamatan-musim. Kolom “nyata” memakai uji '
        f'permutasi; kolom “hanya A / hanya B benar” adalah sampel yang dijawab benar oleh satu model saja (dasar '
        f'uji McNemar). {len(ny)} dari {len(u)} perbandingan nyata pada α = 5%'
        + (f': {ket_ny}.' if len(ny) else '.') + '</p>')
    m4 = u[(u["model_A"] == "Model 4 · Hybrid (2 parameter)")]
    add('<p><b>Kesimpulan statistik.</b> Dengan 120 sampel, selang kepercayaan akurasi setiap model selebar ±7–8 '
        'poin, sehingga selisih 1–3 poin antarmodel tidak dapat dibedakan dari kebetulan. Model 4 tidak berbeda '
        f'nyata dari Model 3 (p {angka(m4[m4["model_B"] == "Model 3 saja"]["p_permutasi"].iloc[0], 2)}), dari '
        f'klimatologi dengan parameter yang sama (p {angka(m4[m4["model_B"] == "+2 klimatologi"]["p_permutasi"].iloc[0], 2)}), '
        f'maupun dari tebakan mayoritas (p {angka(m4[m4["model_B"] == TEBAKAN]["p_permutasi"].iloc[0], 2)}). '
        'Satu-satunya selisih yang nyata (menurut uji permutasi, tetapi tidak menurut McNemar) adalah bahwa versi 2 '
        'parameter lebih baik daripada versi 11 parameter, sejalan dengan pembahasan “lebih sedikit lebih baik”. Untuk mendeteksi selisih 3 poin '
        'secara andal dibutuhkan jauh lebih banyak kecamatan-musim, atau label yang lebih bergantung pada cuaca.'
        '</p></section>')

    # H ------------------------------------------------------------
    add('<section><h2><span class="no">H</span>Kinerja per varietas</h2>')
    pv = a["pv"]
    mods = [TEBAKAN, "Model 2 · LSTM Varietas", "Model 3 · Random Forest", "Model 4 · Hybrid (2 parameter)"]
    rows = []
    for vv in pv["varietas"].unique():
        g = pv[pv["varietas"] == vv].set_index("model")
        n_ = int(g.loc["Model 3 · Random Forest", "jumlah_sampel"])
        rows.append([f"{vv} <span class='u'>{g['komoditas'].iloc[0].lower()}</span>", str(n_)] +
                    [angka(g.loc[mo, "f1"], 2) if g.loc[mo, "f1"] > 0 else "0" for mo in mods] +
                    [angka(g.loc["Model 3 · Random Forest", "precision"], 2),
                     angka(g.loc["Model 3 · Random Forest", "recall"], 2)])
    add(tabel(["Varietas", "n uji", "F1 tebakan", "F1 Model 2", "F1 Model 3", "F1 Model 4", "Presisi M3",
               "Recall M3"], rows))
    add('<p class="cap">Tabel H.1. F1, presisi, dan recall per varietas pada 120 kecamatan-musim evaluasi berjalan '
        '(prediksi gabungan lima seed). Model 4 dihitung pada pengaturan II, jumlah sampel per varietas sama karena '
        'tahun ujinya sama.</p>')
    add(f'<figure>{render(gambar_confusion(a["cm3"], a["cm4"]))}<figcaption>Gambar H.1. Confusion matrix (baris = '
        'label aktual, kolom = prediksi). Garis membagi padi | jagung | kedelai; angka di luar kotak diagonal '
        'besar berarti salah komoditas.</figcaption></figure>')
    g3 = pv[pv["model"] == "Model 3 · Random Forest"]
    nol = g3[(g3["jumlah_sampel"] > 0) & (g3["f1"] == 0)]["varietas"].tolist()
    cm = a["cm3"].to_numpy()
    padi_salah = int(cm[1:4, 0].sum())
    salah_kom = int(sum(cm[i, j] for i in range(10) for j in range(10)
                        if (i < 4) != (j < 4) or (4 <= i < 7) != (4 <= j < 7)))
    add(f'<p>Pada Model 3, {padi_salah} sampel varietas padi lain (IR64, Inpari-32, Inpari-42) ditebak Ciherang, '
        f'dan {salah_kom} sampel salah komoditas (terutama jagung yang jarang, ditebak padi, serta BISI-18 yang '
        f'tertukar dengan Anjasmoro). Varietas {", ".join(nol)} tidak pernah ditebak benar oleh Model 3. Karena '
        'F1 macro merata-ratakan semua varietas dengan bobot sama, varietas jarang inilah yang menekan F1 macro, '
        'sementara akurasi tetap tinggi karena Ciherang mendominasi.</p></section>')

    # I ------------------------------------------------------------
    add('<section><h2><span class="no">I</span>Akurasi per tahun uji</h2>')
    add(f'<figure>{render(gambar_per_tahun(a["thA"], a["thB"]))}<figcaption>Gambar I.1. Akurasi per tahun pada '
        'evaluasi berjalan (rata-rata lima seed).</figcaption></figure>')
    thA, thB = a["thA"], a["thB"]
    rows = []
    for i_ in thA.index:
        rows.append([i_.replace("uji ", ""), pct(thA.loc[i_, TEBAKAN], 0), pct(thA.loc[i_, "Model 2 · LSTM Varietas"], 0),
                     pct(thA.loc[i_, "Model 3 · Random Forest"], 0), pct(thB.loc[i_, "Model 3 saja"], 0),
                     pct(thB.loc[i_, "Model 4 · Hybrid (2 parameter)"], 0),
                     pct(thA.loc[i_, "Batas atas (cuaca musim aktual)"], 0)])
    add(tabel(["Tahun uji", "Tebakan", "Model 2", "Model 3", "Model 3 (II)", "Model 4", "Batas atas"], rows))
    add('<p class="cap">Tabel I.1. Akurasi per tahun (20 kecamatan-musim per tahun, sehingga satu sampel = 5 '
        'poin).</p></section>')

    # J ------------------------------------------------------------
    add('<section><h2><span class="no">J</span>Uji utama: MT I 2024/2025 dan MT II 2025</h2>')
    utA, utB = a["utA"], a["utB"]

    def bu(nama, r):
        return [nama, pct(r["accuracy"], 0), angka(r["f1_macro"], 2), angka(r["f1_weighted"], 2),
                pct(r["top3_accuracy"], 0), pct(r["komoditas_tepat"], 0)]
    rows = [bu("Mayoritas global", utA.loc["Mayoritas global (selalu varietas terbanyak)"]),
            bu("Mayoritas per kecamatan & musim", utA.loc[TEBAKAN]),
            bu("Model 2 · LSTM Varietas", utA.loc["Model 2 · LSTM Varietas"]),
            bu("Model 3 · Random Forest", utA.loc["Model 3 · Random Forest"]),
            bu("Model 3 tanpa data cuaca", utA.loc["Model 3 tanpa data cuaca"]),
            bu("Model 3 (pengaturan II)", utB.loc["Model 3 saja"]),
            bu("Model 4 · Hybrid (2 parameter)", utB.loc["Model 4 · Hybrid (2 parameter)"]),
            bu("Batas atas (pengaturan I)", utA.loc["Batas atas (cuaca musim aktual)"])]
    add(tabel(["Model", "Akurasi", "F1 macro", "F1 weighted", "Top-3", "Komoditas"], rows, sorot={6}, redup={7}))
    add('<p class="cap">Tabel J.1. Uji utama (n = 20). Satu kesalahan = 5 poin, sehingga tabel ini hanya '
        'pelengkap evaluasi berjalan.</p>')
    pr = a["pred"]
    ut = pr[pr["lipatan"] == "utama"]

    def ambil(st, mo):
        return ut[(ut["setting"] == st) & (ut["model"] == mo)].set_index(["id_lokasi", "musim_tanam"])
    p2, p3, p4 = ambil("A", "Model 2 · LSTM Varietas"), ambil("A", "Model 3 · Random Forest"), \
        ambil("B", "Model 4 · Hybrid (2 parameter)")
    rows = []
    for (lid, mus), r in p3.sort_values(["musim_tanam", "id_lokasi"]).iterrows():
        def sel(p):
            x = p.loc[(lid, mus)]
            ok = "✓" if x["pred_ensembel"] == x["target"] else "✗"
            return f"{x['pred_ensembel']} {ok}"
        rows.append([r["kecamatan"], mus.replace("MT I 2024/2025", "MT I 24/25").replace("MT II 2025", "MT II 25"),
                     r["target"], sel(p2), sel(p3), sel(p4)])
    add(tabel(["Kecamatan", "Musim", "Label", "Model 2", "Model 3", "Model 4"], rows, num_cols=set(),
              kelas="kecil"))
    add('<p class="cap">Tabel J.2. Rekomendasi pertama tiap model untuk 20 kecamatan-musim uji utama (prediksi '
        'gabungan lima seed; ✓ = sama dengan label).</p></section>')

    # K ------------------------------------------------------------
    add(f'<section><h2><span class="no">K</span>Contoh prediksi lengkap: {kc}, {CONTOH[1]}</h2>')
    lbl = c.iloc[0]["nama_varietas"]
    rows = []
    for nama, p in (("Model 2 · LSTM Varietas", p2), ("Model 3 · Random Forest", p3), ("Model 4 · Hybrid", p4)):
        x = p.loc[CONTOH]
        rows.append([nama] + [f"{x[t_]} ({pct(x[pp], 0)})" for t_, pp in
                              (("pred_ensembel", "p1"), ("top2", "p2"), ("top3", "p3"))])
    rows.append(["Label (skor tertinggi)"] + [f"{r.nama_varietas} ({angka(r.skor_kecocokan, 1)})"
                                              for r in c.head(3).itertuples()])
    add(tabel(["", "Rekomendasi 1", "Rekomendasi 2", "Rekomendasi 3"], rows, num_cols=set(), redup={3}))
    add(f'<p class="cap">Tabel K.1. Top-3 rekomendasi dengan probabilitasnya (rata-rata lima seed), dibandingkan '
        f'dengan tiga skor label tertinggi (Tabel C.3). Label musim ini: {lbl}.</p>')
    add('<p>Probabilitas yang tersebar (bukan mendekati 100%) wajar karena beberapa varietas mempunyai skor label '
        'yang berdekatan; karena itu aplikasi menampilkan Top-3, bukan hanya satu jawaban.</p></section>')
    return "\n".join(h)
