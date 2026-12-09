"""Versi Word (.docx) dari PDF ringkasan hasil penelitian.

Isi diambil dari HTML yang sama dengan buat_ringkasan_pdf.py (angka dibaca dari results/eksperimen/), lalu
diterjemahkan ke paragraf, tabel, dan gambar Word. Grafik disimpan sebagai PNG resolusi tinggi.

Jalankan: python docs/laporan/buat_ringkasan_docx.py
Output  : docs/laporan/Ringkasan_Hasil_Penelitian_10_Kecamatan.docx
Butuh   : python-docx
"""

from __future__ import annotations

import io
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).parent))
import buat_ringkasan_pdf as R  # noqa: E402

OUT = R.OUT.with_suffix(".docx")
SANS, SERIF, MONO = "Calibri", "Cambria", "Consolas"
INK, INK2, MUTED, ACCENT = "1D2520", "5B625C", "8A8F87", "2D5B3F"
BOX, SOROT, GARIS = "F4F1EA", "E3EBE2", "DDD6C8"

# grafik: tangkap PNG, sisipkan penanda di HTML
GAMBAR: list[bytes] = []


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    GAMBAR.append(buf.getvalue())
    return f'<img data-fig="{len(GAMBAR) - 1}">'


R.svg = _png
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


# ---------------------------------------------------------------- bantu OXML
def rgb(h):
    return RGBColor.from_string(h)


def shading(el, warna):
    pr = el.get_or_add_tcPr() if el.tag.endswith("}tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), warna)
    pr.append(shd)


def batas_paragraf(p, **sisi):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    for s, (sz, warna, spasi) in sisi.items():
        e = OxmlElement(f"w:{s}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), str(spasi))
        e.set(qn("w:color"), warna)
        bdr.append(e)
    pPr.append(bdr)


def batas_sel(cell, **sisi):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for s in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{s}")
        if s in sisi:
            sz, warna = sisi[s]
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), warna)
        else:
            e.set(qn("w:val"), "nil")
        b.append(e)
    tcPr.append(b)


def margin_sel(table, atas=50, kiri=90):
    tblPr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for s, v in (("top", atas), ("bottom", atas), ("left", kiri), ("right", kiri)):
        e = OxmlElement(f"w:{s}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblPr.append(m)


def ulang_header(row):
    trPr = row._tr.get_or_add_trPr()
    for tag in ("w:tblHeader", "w:cantSplit"):
        e = OxmlElement(tag)
        trPr.append(e)


def field(run, instr):
    for t, extra in (("begin", None), ("instr", instr), ("separate", None), ("end", None)):
        if t == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = extra
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), t)
        run._r.append(e)


# ---------------------------------------------------------------- HTML -> Word
class KeWord(HTMLParser):
    BLOK = {"h1", "h2", "h3", "p", "li", "figcaption", "td", "th"}

    def __init__(self, doc):
        super().__init__()
        self.doc = doc
        self.stack: list[tuple[str, set[str]]] = []
        self.runs: list[tuple[str, dict]] = []
        self.di_blok = None
        self.tabel = None  # {"kelas":..., "baris":[{"kelas":..., "sel":[(runs, kelas, th)]}]}
        self.daftar: list[str] = []
        self.di_style = False
        self.bagian_ke = 0

    # --- status
    def kelas(self, nama):
        return any(nama in k for _, k in self.stack)

    def dalam(self, tag):
        return any(t == tag for t, _ in self.stack)

    def fmt(self):
        f = {"b": self.dalam("b"), "i": self.dalam("i"), "mono": self.kelas("mono"), "u": self.kelas("u"),
             "no": self.kelas("no"), "sub": self.dalam("sub"), "sup": self.dalam("sup")}
        return f

    # --- parser
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        k = set((a.get("class") or "").split())
        if tag == "style":
            self.di_style = True
            return
        if tag == "br" and self.di_blok is not None:
            self.runs.append(("\n", self.fmt()))
            return
        if tag in ("br", "meta", "link"):
            return
        if tag == "div" and "halaman-baru" in k:
            self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            return
        if tag == "img" and "data-fig" in a:
            self.gambar(int(a["data-fig"]))
            return
        self.stack.append((tag, k))
        if tag == "section" and "pokok" not in k and "lampiran" not in k and "model4" not in k:
            self.bagian_ke += 1
            if self.bagian_ke == 1:  # Data mulai halaman baru, seperti PDF
                self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        if tag in ("ul", "ol"):
            self.daftar.append(tag)
        if tag == "table":
            self.tabel = {"kelas": k, "baris": []}
        if tag == "tr" and self.tabel is not None:
            self.tabel["baris"].append({"kelas": k, "sel": []})
        if tag in self.BLOK:
            self.di_blok = (tag, k | set().union(*(kk for _, kk in self.stack[:-1])))
            self.runs = []

    def handle_endtag(self, tag):
        if tag == "style":
            self.di_style = False
            return
        if tag in self.BLOK and self.di_blok:
            self.tutup_blok(tag)
        if tag in ("ul", "ol") and self.daftar:
            self.daftar.pop()
        if tag == "table" and self.tabel is not None:
            self.buat_tabel(self.tabel)
            self.tabel = None
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break

    def handle_data(self, data):
        if self.di_style or self.di_blok is None:
            return
        t = re.sub(r"\s+", " ", data)
        if t:
            f = self.fmt()
            if f["no"]:
                t = t.strip() + ".  "
            self.runs.append((t, f))

    # --- keluaran
    def rapikan(self):
        r = [(t, f) for t, f in self.runs if t]
        while r and r[0][0] == "\n":
            r.pop(0)
        if r and r[0][0] != "\n" and r[-1][0] != "\n":
            r[0] = (r[0][0].lstrip(), r[0][1])
            r[-1] = (r[-1][0].rstrip(), r[-1][1])
        return [(t, f) for t, f in r if t]

    def isi_runs(self, p, runs, ukuran=10.5, warna=INK, font=SANS, tebal=False, miring=False):
        habis_baris = False
        for t, f in runs:
            if t == "\n":
                p.add_run().add_break()
                habis_baris = True
                continue
            if habis_baris:
                t, habis_baris = t.lstrip(), False
            run = p.add_run(t)
            run.font.subscript = f.get("sub") or None
            run.font.superscript = f.get("sup") or None
            run.font.name = MONO if f["mono"] else font
            run.font.size = Pt(ukuran * (0.88 if f["mono"] else 1) * (0.85 if f["u"] else 1))
            run.font.bold = tebal or f["b"] or None
            run.font.italic = miring or f["i"] or None
            run.font.color.rgb = rgb(MUTED if f["u"] else (ACCENT if f["no"] else warna))

    def tutup_blok(self, tag):
        _, k = self.di_blok
        runs = self.rapikan()
        self.di_blok = None
        if tag in ("td", "th"):
            self.tabel["baris"][-1]["sel"].append((runs, k, tag == "th"))
            return
        doc = self.doc
        pokok = "pokok" in k
        if tag == "h1":
            p = doc.add_paragraph()
            self.isi_runs(p, runs, ukuran=22, font=SERIF)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.05
        elif tag == "h2":
            p = doc.add_paragraph(style="Heading 1")
            self.isi_runs(p, runs, ukuran=14, font=SERIF)
        elif tag == "h3":
            p = doc.add_paragraph(style="Heading 2")
            self.isi_runs(p, runs, ukuran=10.5, warna=ACCENT, tebal=True)
        elif "rumus" in k:
            p = doc.add_paragraph()
            self.isi_runs(p, runs, ukuran=9, font=MONO)
            shading(p._p, BOX)
            batas_paragraf(p, left=(16, ACCENT, 8))
            p.paragraph_format.left_indent = Cm(0.3)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(8)
        elif tag == "li":
            gaya = "List Number" if self.daftar and self.daftar[-1] == "ol" else "List Bullet"
            p = doc.add_paragraph(style=gaya)
            self.isi_runs(p, runs)
            p.paragraph_format.space_after = Pt(4)
        elif tag == "figcaption" or "cap" in k:
            p = doc.add_paragraph()
            self.isi_runs(p, runs, ukuran=8.5, warna=INK2)
            p.paragraph_format.space_after = Pt(10)
        elif "kicker" in k:
            p = doc.add_paragraph()
            self.isi_runs(p, [(t.upper(), f) for t, f in runs], ukuran=8, warna=ACCENT)
            for r in p.runs:
                r.font.name = MONO
            p.paragraph_format.space_after = Pt(6)
        elif "meta" in k:
            p = doc.add_paragraph()
            self.isi_runs(p, runs, ukuran=9, warna=INK2)
            batas_paragraf(p, bottom=(12, INK, 8))
            p.paragraph_format.space_after = Pt(14)
        else:
            p = doc.add_paragraph()
            self.isi_runs(p, runs)
            p.paragraph_format.space_after = Pt(6)
        if pokok:
            shading(p._p, BOX)
            batas_paragraf(p, left=(24, ACCENT, 10))
            p.paragraph_format.left_indent = Cm(0.9 if tag == "li" else 0.3)
            p.paragraph_format.right_indent = Cm(0.3)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            if tag == "h2":
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4)
            if tag == "li":
                p.paragraph_format.first_line_indent = Cm(-0.6)
                for r in p.runs:  # sedikit ruang antar-poin tanpa memutus kotak
                    pass
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(5)

    def buat_tabel(self, t):
        baris = t["baris"]
        kode = "kode" in t["kelas"]
        kecil = "kecil" in t["kelas"]
        ncol = max(len(b["sel"]) for b in baris)
        tb = self.doc.add_table(rows=len(baris), cols=ncol)
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        margin_sel(tb)
        for i, b in enumerate(baris):
            row = tb.rows[i]
            if any(th for _, _, th in b["sel"]):
                ulang_header(row)
            for j, (runs, k, th) in enumerate(b["sel"]):
                c = row.cells[j]
                p = c.paragraphs[0]
                num = "num" in k
                sorot, redup = "sorot" in b["kelas"], "redup" in b["kelas"]
                if num:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    runs = [(x, dict(f, mono=not th)) for x, f in runs]
                self.isi_runs(p, runs, ukuran=(7 if kecil else 8) if th else (8 if kode else (7.5 if kecil else 9)),
                              warna=INK2 if (th or (kode and j == 0)) else (MUTED if redup else INK),
                              tebal=th or sorot, miring=redup)
                if kode and j == 1:
                    for r in p.runs:
                        r.font.name = MONO
                        r.font.size = Pt(7.5)
                if sorot:
                    shading(c._tc, SOROT)
                batas_sel(c, bottom=(8, INK) if th else (4, GARIS))
        if kode:
            for row in tb.rows:
                row.cells[0].width = Cm(3.4)
                row.cells[1].width = Cm(13.6)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(0)
        sp.paragraph_format.line_spacing = Pt(4)

    def gambar(self, i):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(io.BytesIO(GAMBAR[i]), width=Cm(16.0))


# ---------------------------------------------------------------- dokumen
def siapkan_dokumen(judul: str = "Ringkasan hasil penelitian"):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = SANS, Pt(10.5)
    st.font.color.rgb = rgb(INK)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), SANS)
    st.paragraph_format.line_spacing = 1.2
    h = doc.styles["Heading 1"]
    h.font.name, h.font.size, h.font.bold = SERIF, Pt(14), False
    h.font.color.rgb = rgb(INK)
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(16), Pt(6)
    h.paragraph_format.keep_with_next = True
    h2 = doc.styles["Heading 2"]
    h2.font.name, h2.font.size, h2.font.bold = SANS, Pt(10.5), True
    h2.font.color.rgb = rgb(ACCENT)
    h2.paragraph_format.space_before, h2.paragraph_format.space_after = Pt(10), Pt(4)
    h2.paragraph_format.keep_with_next = True
    for nama in ("List Bullet", "List Number"):
        doc.styles[nama].font.name = SANS
        doc.styles[nama].font.size = Pt(10.5)
    doc.core_properties.title = "Ringkasan hasil penelitian: Hybrid LSTM–Random Forest, 10 kecamatan Aceh"
    doc.core_properties.author = ""

    # footer: judul singkat + nomor halaman
    sec.different_first_page_header_footer = True
    p = sec.footer.paragraphs[0]
    p.text = ""
    r = p.add_run(judul + " · Hibrida LSTM–RF · 10 kecamatan Aceh\t\t")
    r.font.size, r.font.color.rgb = Pt(8), rgb(MUTED)
    for instr, teks in (("PAGE", None), (None, " / "), ("NUMPAGES", None)):
        r = p.add_run(teks or "")
        r.font.size, r.font.color.rgb = Pt(8), rgb(MUTED)
        if instr:
            field(r, instr)
    _ = WD_SECTION
    return doc


def simpan(isi: str, out: Path, judul: str = "Ringkasan hasil penelitian") -> None:
    isi = isi[isi.index("<body>"):]
    doc = siapkan_dokumen(judul)
    KeWord(doc).feed(isi)
    first = doc.paragraphs[0]   # buang paragraf kosong pertama bawaan template
    if not first.text and not first.runs:
        first._p.getparent().remove(first._p)
    doc.save(out)
    print(f"[OK] {out} ({out.stat().st_size // 1024} KB)")


def main():
    import lampiran_teknis as LT

    k = R.kumpulkan()
    simpan(R.html(k), OUT)
    simpan(R.html(k, LT.bangun(k, LT.kumpulkan(), R, _png)), R.OUT_LENGKAP.with_suffix(".docx"),
           "Laporan lengkap hasil penelitian")


if __name__ == "__main__":
    main()
