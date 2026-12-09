"use strict";

const PAGE = (location.pathname.replace(/\//g, "") || "cuaca");
const $ = (s, el = document) => el.querySelector(s);

const TEKS = {
  cuaca: {
    kicker: "E15 · LSTM prakiraan cuaca",
    judul: "Cuaca enam bulan ke depan, dari sembilan puluh hari terakhir",
    lead: "Model membaca cuaca harian 90 hari sebelum tanggal yang dipilih, lalu meramal enam periode 30 hari ke depan — kira-kira satu musim tanam. Ramalannya dibandingkan dengan klimatologi (rata-rata periode yang sama di tahun-tahun sebelumnya) dan dengan data aktual bila sudah ada.",
    langkah: ["<b>Masukan</b> — hujan, suhu rata-rata/maks/min, kelembaban, penyinaran; 90 hari", "<b>LSTM 128 → 64 → 32</b> — meramal selisih terhadap klimatologi", "<b>Keluaran</b> — 6 parameter × 6 periode 30 hari"],
  },
  lstm: {
    kicker: "E16 · LSTM prediksi varietas",
    judul: "Varietas untuk musim tanam berikutnya, dibaca dari urutan cuaca harian",
    lead: "Sebelum musim dimulai, LSTM membaca urutan cuaca harian 90 hari terakhir bersama kondisi tanah kecamatan, lalu memberi peluang untuk tiap varietas pada Tabel 3.7.",
    langkah: ["<b>Masukan</b> — 90 hari cuaca harian + 11 fitur tanah + jenis musim", "<b>LSTM 128 → 64 → 32</b> — langsung ke softmax 10 varietas", "<b>Keluaran</b> — peluang tiap varietas, Top-3"],
  },
  rf: {
    kicker: "E17 · Random Forest",
    judul: "Varietas untuk musim tanam berikutnya, dari ringkasan cuaca dan tanah",
    lead: "Cuaca 90 hari sebelum musim diringkas menjadi angka-angka sederhana (rata-rata, sebaran, jumlah hujan, tiga periode 30 hari). Bersama data tanah, angka itu masuk ke 500 pohon keputusan yang memilih varietas.",
    langkah: ["<b>Masukan</b> — 44 ringkasan cuaca 90 hari + 11 fitur tanah + jenis musim", "<b>Random Forest</b> — 500 pohon, dipilih di data validasi", "<b>Keluaran</b> — peluang tiap varietas, Top-3"],
  },
  hybrid: {
    kicker: "E18 · LSTM + Random Forest",
    judul: "Ramalan cuaca musim dari LSTM, keputusan varietas oleh Random Forest",
    lead: "LSTM (halaman 01) meramal kondisi musim yang akan datang. Ringkasan ramalannya ditambahkan ke masukan Random Forest (halaman 03). Ramalan dibuat seperti di dunia nyata: untuk setiap musim, LSTM hanya dilatih dengan data sebelum musim itu.",
    langkah: ["<b>LSTM</b> — ramal hujan, suhu, kelembaban, penyinaran, dan turunnya hujan di akhir musim", "<b>Random Forest</b> — fitur halaman 03 + 2 atau 5 parameter ramalan", "<b>Keluaran</b> — peluang tiap varietas, Top-3"],
  },
};

const STATUS = {
  uji: ["uji", "Data uji · belum pernah dilihat model"],
  latih: ["latih", "Data latih · model sudah pernah melihat musim ini"],
  berjalan: ["berjalan", "Musim berjalan · jawaban dataset baru Okt–Des 2025"],
};

const nf = {};
function fmt(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  nf[d] = nf[d] || new Intl.NumberFormat("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
  return nf[d].format(v);
}
const pct = (v, d = 0) => (v === null || v === undefined ? "–" : fmt(v * 100, d) + "%");
const tgl = (s, opt = { day: "numeric", month: "short", year: "numeric" }) =>
  new Date(s + "T00:00:00").toLocaleDateString("id-ID", opt);
const cssv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

let META = null;
const charts = {};
const state = { lokasi: "K01", tanggal: "2025-04-01", param: "curah_hujan", musim: "MT I 2024/2025", varian: "2", tanah: null };

/* ------------------------------------------------------------------ setup */
function intro() {
  const t = TEKS[PAGE];
  document.title = t.kicker.split("·")[1].trim() + " — Varietas Aceh";
  $("#kicker").textContent = t.kicker;
  $("#judul").textContent = t.judul;
  $("#lead").textContent = t.lead;
  $("#langkah").innerHTML = t.langkah.map((l) => `<li><span>${l}</span></li>`).join("");
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("aktif", a.dataset.page === PAGE));
}

function selectLokasi() {
  const opts = META.lokasi.map((l) => `<option value="${l.id}">${esc(l.kecamatan)} — ${esc(l.kabupaten)}</option>`).join("");
  return `<div class="field"><label for="lokasi">Kecamatan</label><select id="lokasi">${opts}</select></div>`;
}

function kontrolCuaca() {
  const tc = META.tanggal_cuaca;
  const PENDEK = { curah_hujan: "Hujan", suhu_rata_rata: "Suhu rata2", suhu_maksimal: "Suhu maks", suhu_minimum: "Suhu min",
    kelembaban_rata_rata: "Kelembaban", lama_penyinaran: "Penyinaran" };
  const seg = META.parameter_cuaca.map((p) =>
    `<button type="button" data-p="${p.kode}" aria-pressed="${p.kode === state.param}">${PENDEK[p.kode]}</button>`).join("");
  $("#kontrol").innerHTML = `
    ${selectLokasi()}
    <div class="field"><label for="tanggal">Tanggal awal ramalan</label>
      <input type="date" id="tanggal" min="${tc.min}" max="${tc.maks}" value="${state.tanggal}">
      <p class="hint">Data aktual tersedia sampai ${tgl(tc.data_akhir)}.</p>
      <button type="button" class="linkbtn" data-t="2024-10-01">1 Okt 2024</button> ·
      <button type="button" class="linkbtn" data-t="2025-04-01">1 Apr 2025</button> ·
      <button type="button" class="linkbtn" data-t="2026-01-01">1 Jan 2026</button>
    </div>
    <div class="field"><span class="label">Parameter di grafik</span><div class="seg wrap6" id="param">${seg}</div></div>`;
  $("#lokasi").value = state.lokasi;
  $("#lokasi").onchange = (e) => { state.lokasi = e.target.value; jalan(); };
  $("#tanggal").onchange = (e) => { if (e.target.value) { state.tanggal = e.target.value; jalan(); } };
  document.querySelectorAll("[data-t]").forEach((b) => b.onclick = () => { state.tanggal = b.dataset.t; $("#tanggal").value = b.dataset.t; jalan(); });
  $("#param").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.param = b.dataset.p;
    document.querySelectorAll("#param button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    if (state.lastCuaca) renderCuaca(state.lastCuaca);
  };
}

function kontrolVarietas() {
  const grup = { berjalan: "Musim berjalan", uji: "Musim uji (belum dilihat model)", latih: "Musim latih" };
  const daftar = [...META.musim].reverse();
  let opts = "";
  for (const g of ["berjalan", "uji", "latih"]) {
    const isi = daftar.filter((m) => m.status === g)
      .map((m) => `<option value="${esc(m.nama)}" ${PAGE === "hybrid" && !m.hybrid ? "disabled" : ""}>${esc(m.nama)}</option>`).join("");
    if (isi) opts += `<optgroup label="${grup[g]}">${isi}</optgroup>`;
  }
  const varian = PAGE === "hybrid" ? `
    <div class="field"><span class="label">Parameter ramalan yang masuk RF</span>
      <div class="seg" id="varian">
        <button type="button" data-v="2" aria-pressed="${state.varian === "2"}">2 parameter</button>
        <button type="button" data-v="5" aria-pressed="${state.varian === "5"}">5 parameter</button>
      </div>
      <p class="hint">2 = hujan per bulan &amp; turunnya hujan di akhir musim. 5 = ditambah suhu, kelembaban, penyinaran.</p>
    </div>` : "";
  $("#kontrol").innerHTML = `
    ${selectLokasi()}
    <div class="field"><label for="musim">Musim tanam</label><select id="musim">${opts}</select>
      <p class="hint">MT I = Okt–Mar (rendeng), MT II = Apr–Sep (gadu).</p></div>
    ${varian}
    <details class="lahan" id="lahan"><summary>Kondisi lahan</summary><div id="lahan-isi"></div></details>`;
  $("#lokasi").value = state.lokasi;
  $("#musim").value = state.musim;
  $("#lokasi").onchange = (e) => { state.lokasi = e.target.value; state.tanah = null; isiLahan(); jalan(); };
  $("#musim").onchange = (e) => { state.musim = e.target.value; jalan(); };
  if ($("#varian")) $("#varian").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.varian = b.dataset.v;
    document.querySelectorAll("#varian button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    jalan(); trust();
  };
  isiLahan();
}

const LAHAN = [
  ["tekstur_tanah", "Tekstur", ["Pasir", "Lanau", "Lempung"]],
  ["ph_tanah", "pH", [0, 14, 0.1]],
  ["nitrogen_mg_kg", "N (mg/kg)", [0, 5000, 10]],
  ["fosfor_mg_kg", "P (mg/kg)", [0, 100, 0.1]],
  ["kalium_mg_kg", "K (mg/kg)", [0, 600, 1]],
  ["karbon_organik_persen", "C-organik (%)", [0, 10, 0.01]],
  ["drainase", "Drainase", ["Baik", "Rusak"]],
  ["resiko_bencana_hama", "Risiko hama", ["Rendah", "Sedang", "Tinggi"]],
];

function isiLahan() {
  const asli = META.lokasi.find((l) => l.id === state.lokasi).tanah;
  const now = { ...asli, ...(state.tanah || {}) };
  $("#lahan-isi").innerHTML = `<div class="grid2">${LAHAN.map(([k, nama, o]) => {
    const inp = typeof o[0] === "string"
      ? `<select data-k="${k}">${o.map((x) => `<option ${x === now[k] ? "selected" : ""}>${x}</option>`).join("")}</select>`
      : `<input type="number" data-k="${k}" min="${o[0]}" max="${o[1]}" step="${o[2]}" value="${now[k]}">`;
    return `<div class="field"><label>${nama}</label>${inp}</div>`;
  }).join("")}</div>
  <p class="hint">Nilai awal = data tanah kecamatan (dummy). Ubah untuk melihat pengaruhnya.</p>
  <button type="button" class="linkbtn" id="reset-lahan">Kembalikan ke data kecamatan</button>`;
  document.querySelectorAll("#lahan-isi [data-k]").forEach((el) => el.onchange = () => {
    const t = {};
    document.querySelectorAll("#lahan-isi [data-k]").forEach((x) => {
      const v = x.tagName === "SELECT" ? x.value : parseFloat(x.value);
      if (v !== asli[x.dataset.k] && !(typeof v === "number" && Number.isNaN(v))) t[x.dataset.k] = v;
    });
    state.tanah = Object.keys(t).length ? t : null;
    jalan();
  });
  $("#reset-lahan").onclick = () => { state.tanah = null; isiLahan(); jalan(); };
}

/* ------------------------------------------------------------------ data */
let seq = 0;
async function jalan() {
  const my = ++seq;
  try {
    let r;
    if (PAGE === "cuaca") {
      r = await fetch(`/api/cuaca?lokasi=${state.lokasi}&tanggal=${state.tanggal}`);
    } else {
      r = await fetch("/api/varietas", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: PAGE, id_lokasi: state.lokasi, musim_tanam: state.musim, varian: state.varian, tanah: state.tanah }),
      });
    }
    const d = await r.json();
    if (my !== seq) return;
    if (!r.ok) { $("#hasil").innerHTML = `<p class="err">${esc(d.error || "Gagal memuat.")}</p>`; return; }
    if (PAGE === "cuaca") { state.lastCuaca = d; renderCuaca(d); } else renderVarietas(d);
  } catch (e) {
    $("#hasil").innerHTML = `<p class="err">Server tidak menjawab. Pastikan aplikasi masih berjalan.</p>`;
  }
}

/* ------------------------------------------------------------------ charts */
function baseOpts() {
  const ink2 = cssv("--ink-2"), grid = cssv("--grid");
  Chart.defaults.font.family = cssv("--sans");
  Chart.defaults.color = ink2;
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: cssv("--panel"), titleColor: cssv("--ink"), bodyColor: cssv("--ink"),
        borderColor: cssv("--rule"), borderWidth: 1, padding: 10, boxPadding: 4, usePointStyle: true,
      },
    },
    scales: {
      x: { grid: { display: false }, border: { color: cssv("--rule") }, ticks: { maxRotation: 0, autoSkipPadding: 14 } },
      y: { grid: { color: grid }, border: { display: false }, ticks: { padding: 6 } },
    },
  };
}
function gambar(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($("#" + id), cfg);
}

/* ------------------------------------------------------------------ cuaca */
function renderCuaca(d) {
  const p = META.parameter_cuaca.find((x) => x.kode === state.param);
  const satuan = p.kode === "curah_hujan" ? "mm per 30 hari" : p.satuan;
  const dec = p.kode === "curah_hujan" ? 0 : 1;
  const adaAktual = d.blok.some((b) => b.aktual);
  const semuaAktual = d.blok.every((b) => b.aktual);
  const akhir = d.blok[d.blok.length - 1].akhir;
  const badge = d.dalam_data_latih ? STATUS.latih
    : semuaAktual ? ["uji", "Data uji · bisa dibandingkan dengan aktual"] : ["berjalan", adaAktual ? "Sebagian data aktual sudah ada" : "Ramalan ke depan · data aktual belum ada"];
  const label = d.blok.map((b) => `${tgl(b.mulai, { day: "numeric", month: "short" })}–${tgl(b.akhir, { day: "numeric", month: "short" })}`);

  const baris = d.blok.map((b, i) => `<tr><td>${label[i]}</td><td class="num">${fmt(b.lstm[p.kode], dec)}</td><td class="num">${fmt(b.klimatologi[p.kode], dec)}</td><td class="num">${b.aktual ? fmt(b.aktual[p.kode], dec) : "–"}</td></tr>`).join("");
  const musim = d.musim.map((m) => {
    const dd = m.kode === "kering_akhir" ? 2 : m.kode === "hujan_bulanan_musim" ? 0 : 1;
    let cls = ["", "", ""];
    if (m.aktual !== null) {
      const eL = Math.abs(m.lstm - m.aktual), eK = Math.abs(m.klimatologi - m.aktual);
      cls = eL < eK ? ["best", "", ""] : eK < eL ? ["", "best", ""] : ["", "", ""];
    }
    return `<tr><td>${esc(m.nama)} <span class="hint">${esc(m.satuan)}</span></td><td class="num ${cls[0]}">${fmt(m.lstm, dd)}</td><td class="num ${cls[1]}">${fmt(m.klimatologi, dd)}</td><td class="num">${fmt(m.aktual, dd)}</td></tr>`;
  }).join("");

  $("#hasil").innerHTML = `
    <div class="strip"><h2>${esc(d.lokasi.kecamatan)}</h2>
      <span class="meta">Kab. ${esc(d.lokasi.kabupaten)} · ramalan ${tgl(d.tanggal)} – ${tgl(akhir)}</span>
      <span class="badge ${badge[0]}">${badge[1]}</span></div>
    <div class="block">
      <div class="block-head"><div><h3>${esc(p.nama)}, enam periode 30 hari</h3><p class="sub">${esc(satuan)}</p></div>
        <div class="legend"><span><i class="key" style="background:var(--series-lstm)"></i>LSTM</span>
          <span><i class="key" style="background:var(--series-klim)"></i>Klimatologi</span>
          ${adaAktual ? '<span><i class="key" style="background:var(--series-aktual)"></i>Aktual</span>' : ""}</div></div>
      <div class="chart-box"><canvas id="c-ramal" aria-label="Grafik ramalan ${esc(p.nama)}"></canvas></div>
      <details class="angka"><summary>Lihat angka</summary>
        <table><thead><tr><th>Periode</th><th class="num">LSTM</th><th class="num">Klimatologi</th><th class="num">Aktual</th></tr></thead><tbody>${baris}</tbody></table>
      </details>
    </div>
    <div class="two">
      <div class="block"><div class="block-head"><div><h3>Masukan: 90 hari terakhir</h3>
        <p class="sub">${esc(p.nama)} harian, ${tgl(d.riwayat.tanggal[0])} – ${tgl(d.riwayat.tanggal[d.riwayat.tanggal.length - 1])}</p></div></div>
        <div class="chart-box short"><canvas id="c-input" aria-label="Grafik cuaca 90 hari terakhir"></canvas></div></div>
      <div class="block"><div class="block-head"><div><h3>Ringkasan satu musim</h3>
        <p class="sub">Yang lebih dekat ke aktual ditebalkan</p></div></div>
        <table><thead><tr><th></th><th class="num">LSTM</th><th class="num">Klim.</th><th class="num">Aktual</th></tr></thead><tbody>${musim}</tbody></table></div>
    </div>`;

  const o = baseOpts();
  o.scales.y.title = { display: false };
  o.plugins.tooltip.callbacks = { label: (c) => ` ${c.dataset.label}: ${fmt(c.parsed.y, dec)}` };
  const ds = [
    { label: "LSTM", data: d.blok.map((b) => b.lstm[p.kode]), borderColor: cssv("--series-lstm"), backgroundColor: cssv("--series-lstm") },
    { label: "Klimatologi", data: d.blok.map((b) => b.klimatologi[p.kode]), borderColor: cssv("--series-klim"), backgroundColor: cssv("--series-klim") },
  ];
  if (adaAktual) ds.push({ label: "Aktual", data: d.blok.map((b) => (b.aktual ? b.aktual[p.kode] : null)), borderColor: cssv("--series-aktual"), backgroundColor: cssv("--series-aktual"), pointStyle: "rectRot" });
  ds.forEach((x) => Object.assign(x, { borderWidth: 2, pointRadius: 4, pointHoverRadius: 6, pointBorderWidth: 2, pointBorderColor: cssv("--panel"), tension: 0, spanGaps: false }));
  gambar("c-ramal", { type: "line", data: { labels: label, datasets: ds }, options: o });

  const o2 = baseOpts();
  o2.plugins.tooltip.callbacks = { label: (c) => ` ${fmt(c.parsed.y, p.kode === "curah_hujan" ? 1 : 1)} ${p.satuan}` };
  o2.scales.x.ticks.maxTicksLimit = 4;
  o2.scales.x.ticks.callback = function (v) { return tgl(this.getLabelForValue(v), { day: "numeric", month: "short" }); };
  const isRain = p.kode === "curah_hujan";
  gambar("c-input", {
    type: isRain ? "bar" : "line",
    data: { labels: d.riwayat.tanggal, datasets: [{ label: p.nama, data: d.riwayat[p.kode], borderColor: cssv("--ink-2"), backgroundColor: cssv("--ink-2"), borderWidth: isRain ? 0 : 1.5, pointRadius: 0, barPercentage: 0.9, categoryPercentage: 1, borderRadius: isRain ? { topLeft: 2, topRight: 2 } : 0 }] },
    options: o2,
  });
}

/* ------------------------------------------------------------------ varietas */
function renderVarietas(d) {
  const [cls, teks] = STATUS[d.status];
  const top = d.rekomendasi.slice(0, 3);
  const jw = d.jawaban_dataset;
  const posisi = d.rekomendasi.findIndex((r) => r.nama === jw.varietas) + 1;
  let verdict;
  if (posisi === 1) verdict = ["ok", `Cocok. Rekomendasi pertama sama dengan jawaban dataset: <strong>${esc(jw.varietas)}</strong>.`];
  else if (posisi <= 3) verdict = ["near", `Jawaban dataset, <strong>${esc(jw.varietas)}</strong>, ada di urutan ke-${posisi}.`];
  else verdict = ["miss", `Meleset. Jawaban dataset, <strong>${esc(jw.varietas)}</strong>, ada di urutan ke-${posisi} dari 10.`];
  const catatan = d.status === "latih" ? "Musim ini dipakai saat melatih model, jadi cocok di sini tidak membuktikan apa-apa."
    : d.status === "berjalan" ? "Musim baru berjalan tiga bulan; jawaban dataset dihitung dari cuaca Okt–Des 2025 saja."
    : "Model belum pernah melihat musim ini.";

  const rank = top.map((r, i) => `<li>
      <span class="pos">${i + 1}</span>
      <span class="nm">${esc(r.nama)}<small>${esc(r.komoditas)}</small></span>
      <span class="pct">${pct(r.prob, 0)}</span>
      <span class="spec"><span>${esc(r.umur_panen_hari)} hari</span><span>${esc(r.potensi_hasil_ton_ha)} t/ha</span><span>air ${esc(r.kebutuhan_air.toLowerCase())}</span><span>${r.ketahanan_hama === "Tahan" ? "tahan hama" : "ketahanan hama sedang"}</span></span>
      <span class="meter"><i style="width:${Math.max(1, r.prob * 100)}%"></i></span>
    </li>`).join("");

  const asli = META.lokasi.find((l) => l.id === d.lokasi.id).tanah;
  const nama = Object.fromEntries(LAHAN.map(([k, n]) => [k, n]));
  const kv = LAHAN.map(([k]) => {
    const v = d.tanah[k], ubah = asli[k] !== v;
    return `<dt>${nama[k]}</dt><dd class="${ubah ? "changed" : ""}">${typeof v === "number" ? fmt(v, k === "ph_tanah" ? 1 : k === "karbon_organik_persen" ? 2 : k === "fosfor_mg_kg" ? 1 : 0) : esc(v)}${ubah ? " (diubah)" : ""}</dd>`;
  }).join("");

  let prak = "";
  if (d.prakiraan) {
    const rows = d.prakiraan.map((m) => {
      const dd = m.kode === "kering_akhir" ? 2 : m.kode === "hujan_bulanan_musim" ? 0 : 1;
      return `<tr class="${m.dipakai ? "" : "off"}"><td>${esc(m.nama)} <span class="hint">${esc(m.satuan)}</span></td>
        <td class="num">${fmt(m.lstm, dd)}</td><td class="num">${fmt(m.klimatologi, dd)}</td><td class="num">${fmt(m.aktual, dd)}</td>
        <td>${m.dipakai ? "masuk RF" : "tidak dipakai"}</td></tr>`;
    }).join("");
    prak = `<div class="block"><div class="block-head"><div><h3>Ramalan musim dari LSTM</h3>
      <p class="sub">Dibuat dengan LSTM yang hanya melihat data sebelum ${tgl(d.mulai)}. Kolom aktual hanya untuk pembanding; tidak dipakai model.</p></div></div>
      <table><thead><tr><th>Parameter</th><th class="num">LSTM</th><th class="num">Klimatologi</th><th class="num">Aktual</th><th>Varian ${d.varian} parameter</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  const semua = d.rekomendasi.map((r) => `<tr><td>${esc(r.nama)}${r.nama === jw.varietas ? ' <span class="badge">jawaban dataset</span>' : ""}</td><td>${esc(r.komoditas)}</td><td class="num">${pct(r.prob, 1)}</td></tr>`).join("");

  $("#hasil").innerHTML = `
    <div class="strip"><h2>${esc(d.lokasi.kecamatan)} · ${esc(d.musim)}</h2>
      <span class="meta">Kab. ${esc(d.lokasi.kabupaten)} · mulai ${tgl(d.mulai)} · cuaca masukan ${tgl(d.jendela_cuaca[0], { day: "numeric", month: "short" })} – ${tgl(d.jendela_cuaca[1])}</span>
      <span class="badge ${cls}">${teks}</span></div>
    <div class="two">
      <div class="block"><div class="block-head"><div><h3>Rekomendasi</h3><p class="sub">Tiga varietas dengan peluang tertinggi</p></div></div>
        <ol class="rank">${rank}</ol></div>
      <div class="block"><div class="block-head"><div><h3>Dibandingkan dengan dataset</h3><p class="sub">Label dummy hasil rumus kecocokan</p></div></div>
        <p class="verdict ${verdict[0]}">${verdict[1]}<span class="small">${catatan}</span></p>
        <dl class="kv">${kv}</dl>
        ${d.tanah_diubah ? '<p class="hint">Kondisi lahan diubah manual; jawaban dataset tetap mengikuti lahan asli.</p>' : ""}
      </div>
    </div>
    ${prak}
    <div class="block"><div class="block-head"><div><h3>Peluang kesepuluh varietas</h3><p class="sub">Tabel 3.7 proposal</p></div></div>
      <div class="chart-box" style="height:320px"><canvas id="c-prob" aria-label="Peluang tiap varietas"></canvas></div>
      <details class="angka"><summary>Lihat angka</summary><table><thead><tr><th>Varietas</th><th>Komoditas</th><th class="num">Peluang</th></tr></thead><tbody>${semua}</tbody></table></details>
    </div>`;

  const o = baseOpts();
  o.indexAxis = "y";
  o.interaction = { mode: "nearest", axis: "y", intersect: false };
  o.scales = {
    x: { min: 0, max: 1, grid: { color: cssv("--grid") }, border: { display: false }, ticks: { callback: (v) => pct(v), maxTicksLimit: 6 } },
    y: { grid: { display: false }, border: { color: cssv("--rule") }, ticks: { color: cssv("--ink"), font: { size: 13 } } },
  };
  o.plugins.tooltip.callbacks = { label: (c) => ` ${pct(c.parsed.x, 1)} · ${d.rekomendasi[c.dataIndex].komoditas}` };
  gambar("c-prob", {
    type: "bar",
    data: {
      labels: d.rekomendasi.map((r) => r.nama),
      datasets: [{ data: d.rekomendasi.map((r) => r.prob), backgroundColor: cssv("--bar"), borderRadius: { topRight: 4, bottomRight: 4 }, borderSkipped: "left", barPercentage: 0.62, categoryPercentage: 0.9 }],
    },
    options: o,
  });
}

/* ------------------------------------------------------------------ trust */
function trust() {
  const el = $("#kepercayaan");
  if (PAGE === "cuaca") {
    const m = META.metrik.cuaca;
    if (!m) { el.innerHTML = ""; return; }
    const rows = m.map((r) => {
      const best = Math.min(r.lstm, r.klimatologi, r.persistence);
      const c = (v) => (v === best ? "best" : "");
      const d = r.satuan.startsWith("mm") ? 1 : 2;
      return `<tr><td>${esc(r.parameter)} <span class="hint">${esc(r.satuan)}</span></td><td class="num ${c(r.lstm)}">${fmt(r.lstm, d)}</td><td class="num ${c(r.klimatologi)}">${fmt(r.klimatologi, d)}</td><td class="num ${c(r.persistence)}">${fmt(r.persistence, d)}</td></tr>`;
    }).join("");
    el.innerHTML = `<h2>Seberapa akurat?</h2>
      <p>Diuji pada 2.780 ramalan yang dimulai Okt 2024 – Jul 2025 di 10 kecamatan. Angka = rata-rata selisih dengan data aktual (MAE), makin kecil makin baik. Persistence = menganggap 30 hari terakhir akan berulang. Hasilnya: LSTM setara klimatologi — sedikit lebih baik untuk hujan, kelembaban, dan penyinaran, sedikit lebih buruk untuk suhu.</p>
      <div class="block" style="max-width:760px"><table><thead><tr><th>Parameter</th><th class="num">LSTM</th><th class="num">Klimatologi</th><th class="num">Persistence</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    return;
  }
  const kunci = PAGE === "hybrid" ? "hybrid_" + state.varian : PAGE;
  const m = META.metrik[kunci];
  if (!m) { el.innerHTML = ""; return; }
  const fig = (v, l, k) => {
    const f = k === "f1_macro" ? (x) => fmt(x, 2) : (x) => pct(x, 0);
    return `<div class="fig"><div class="v">${f(v)}</div><div class="l">${l}</div><div class="c">tebakan: ${f(m.tebakan[k])}</div></div>`;
  };
  const kalimat = {
    lstm: "LSTM sedikit di bawah tebakan sederhana pada akurasi, dan hasilnya berubah-ubah antar pelatihan (selisih sampai 5 poin).",
    rf: "Random Forest sedikit di atas tebakan sederhana. Tanpa data cuaca akurasinya turun ke 68%, jadi cuaca sebelum musim memang membantu.",
    hybrid_2: "Varian 2 parameter hampir menyamai batas atas (75%, bila cuaca musim diketahui sempurna). Klimatologi dengan 2 parameter yang sama memberi hasil serupa, jadi kenaikannya belum bisa diklaim berasal dari kemampuan LSTM meramal.",
    hybrid_5: "Varian 5 parameter lebih rendah dari Random Forest saja: kelembaban dan penyinaran adalah parameter yang paling meleset diramal LSTM, sehingga hanya menambah gangguan.",
  }[kunci];
  el.innerHTML = `<h2>Seberapa bisa dipercaya?</h2>
    <p>Evaluasi berjalan 2020–2025: setiap tahun diuji dengan model yang hanya belajar dari tahun-tahun sebelumnya (120 kecamatan-musim). “Tebakan” = varietas yang paling sering menang di kecamatan dan jenis musim yang sama — pembanding tanpa model. ${kalimat}</p>
    <div class="figs">${fig(m.model.accuracy, "Akurasi (rekomendasi pertama tepat)", "accuracy")}${fig(m.model.top3_accuracy, "Jawaban ada di Top-3", "top3_accuracy")}${fig(m.model.komoditas_tepat, "Komoditas tepat", "komoditas_tepat")}${fig(m.model.f1_macro, "F1 macro, 0–1 (adil untuk varietas jarang)", "f1_macro")}</div>`;
}

/* ------------------------------------------------------------------ start */
(async function () {
  if (!TEKS[PAGE]) { location.href = "/cuaca"; return; }
  intro();
  try {
    META = await (await fetch("/api/meta")).json();
  } catch (e) {
    $("#hasil").innerHTML = `<p class="err">Tidak bisa memuat data dari server.</p>`; return;
  }
  if (PAGE === "cuaca") kontrolCuaca(); else kontrolVarietas();
  trust();
  jalan();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => jalan());
})();
