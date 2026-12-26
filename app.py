"""Demo klasifikasi slot parkir (Kosong / Terisi) · MobileNetV2 · CNRPark+EXT.

Jalankan:  streamlit run app.py
"""
import base64
import html
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE = Path(__file__).parent
MODEL_FILES = {
    "M1": BASE / "model" / "model_S1_M1.keras",
    "M2": BASE / "model" / "model_S1_M2.keras",
}
HASIL = BASE / "hasil"
CONTOH = BASE / "contoh"
IMAGE_SIZE = (224, 224)
MAKS_UNGGAH = 24
# macro-F1 validasi seed wakil (Tabel 9 dan 11 laporan)
VALIDASI_MACRO_F1 = {"M1": 94.20, "M2": 96.66}
LINK_GITHUB = "https://github.com/kelviin020803/slot-parkir-streamlit"
LINK_CODEOCEAN = ""          # isi dengan tautan capsule setelah dipublikasikan
PENULIS = "Kelvin Pratama · Erwin Dinata"

st.set_page_config(page_title="Slot Parkir · MobileNetV2", page_icon="🅿️", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--bg:#fbfbfd;--card:#ffffff;--ink:#1d1d1f;--mut:#6e6e73;--line:#e5e5ea;--blue:#0071e3;--grn:#1a7f37;--red:#c4231c;
--sf:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.stApp{background:var(--bg)}
.stApp,.stApp p,.stApp label,.stApp button,.stApp input,.stApp li,.stApp td,.stApp th,.stApp h2,.stApp h3{font-family:var(--sf)}
[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1080px;padding-top:1.2rem;padding-bottom:4rem}
.nav{display:flex;justify-content:space-between;align-items:center;padding:.4rem .2rem 1rem;font-size:.85rem;color:var(--mut)}
.nav b{color:var(--ink);font-weight:600;letter-spacing:-.01em}
.nav a{color:var(--blue);text-decoration:none;margin-left:1.2rem}
.hero{text-align:center;padding:3.2rem 0 1.6rem}
.eyebrow{font-size:.9rem;font-weight:600;color:var(--blue);letter-spacing:.01em;margin-bottom:.9rem}
.h1{font-size:clamp(2.3rem,6vw,4.3rem);font-weight:700;letter-spacing:-.035em;line-height:1.04;color:var(--ink)}
.grad{background:linear-gradient(90deg,#0071e3 0%,#7a5cff 55%,#d6409f 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{font-size:clamp(1.05rem,2.2vw,1.4rem);color:var(--mut);max-width:680px;margin:1.2rem auto 0;line-height:1.45}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:2.2rem 0 .4rem;text-align:center}
.stat{padding:1.2rem .6rem}
.stat .num{font-size:clamp(2.2rem,5vw,3.4rem);font-weight:700;letter-spacing:-.03em;color:var(--ink);line-height:1.05}
.stat .cap{font-size:.95rem;font-weight:500;color:var(--ink);margin-top:.35rem}
.stat .sub{font-size:.8rem;color:var(--mut);margin-top:.15rem}
.statnote{text-align:center;font-size:.78rem;color:var(--mut);margin-bottom:.4rem}
.stTabs [data-baseweb="tab-list"]{gap:4px;background:#ececf1;border-radius:980px;padding:4px;width:fit-content;margin:1.4rem auto 1.2rem}
.stTabs [data-baseweb="tab"]{height:auto;padding:.45rem 1.5rem;border-radius:980px;background:transparent;font-weight:500}
.stTabs [aria-selected="true"]{background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.14)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.card{background:var(--card);border-radius:24px;padding:1.5rem 1.7rem;box-shadow:0 1px 2px rgba(0,0,0,.04),0 10px 30px rgba(0,0,0,.05);margin:.6rem 0 1.2rem}
.card.note{background:#f5f5f7;box-shadow:none;font-size:.92rem;color:var(--mut);line-height:1.5}
.card.note b{color:var(--ink)}
.sec{font-size:1.7rem;font-weight:700;letter-spacing:-.02em;color:var(--ink);margin:1.6rem 0 .2rem}
.secsub{font-size:1rem;color:var(--mut);margin-bottom:.8rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:20px;margin-top:1rem}
.photo-card{background:var(--card);border-radius:22px;padding:14px;box-shadow:0 1px 2px rgba(0,0,0,.04),0 8px 24px rgba(0,0,0,.06)}
.photo-card img{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:14px;display:block}
.fname{font-size:.72rem;color:var(--mut);margin:.55rem 0 .7rem;word-break:break-all}
.pred{margin-bottom:.8rem}
.pred-top{display:flex;align-items:center;gap:8px}
.mdl{font-weight:600;font-size:.85rem;color:var(--ink);min-width:1.5rem}
.pill{font-size:.8rem;font-weight:600;padding:.15rem .7rem;border-radius:980px}
.pill.kosong{background:#e6f6ea;color:var(--grn)}
.pill.terisi{background:#fdeceb;color:var(--red)}
.yakin{margin-left:auto;font-size:.85rem;color:var(--mut);font-variant-numeric:tabular-nums}
.chk{font-size:.7rem;font-weight:700;width:1.25rem;height:1.25rem;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;color:#fff}
.chk.ya{background:#34c759}
.chk.tdk{background:#ff3b30}
.bar{height:6px;background:#ececf1;border-radius:99px;margin:.45rem 0 .2rem;overflow:hidden}
.bar i{display:block;height:100%;background:var(--blue);border-radius:99px}
.sub{font-size:.72rem;color:var(--mut)}
.truth{font-size:.78rem;color:var(--mut);border-top:1px solid var(--line);padding-top:.55rem}
.cmps{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;margin:.8rem 0 1.2rem}
.cmp{background:var(--card);border-radius:24px;padding:1.6rem 1.7rem;box-shadow:0 1px 2px rgba(0,0,0,.04),0 10px 30px rgba(0,0,0,.05)}
.cmp.utama{background:#1d1d1f;color:#f5f5f7}
.cmp.utama .kv span,.cmp.utama .cmp-cap,.cmp.utama .cmp-title{color:#a1a1a6}
.cmp.utama .kv{border-color:#3a3a3c}
.cmp.utama .kv b{color:#f5f5f7}
.cmp-title{font-size:.9rem;font-weight:600;color:var(--mut)}
.cmp-big{font-size:3.4rem;font-weight:700;letter-spacing:-.035em;line-height:1.05;margin-top:.3rem}
.cmp-cap{font-size:.85rem;color:var(--mut);margin-bottom:1rem}
.kv{display:flex;justify-content:space-between;padding:.5rem 0;border-top:1px solid var(--line);font-size:.95rem}
.kv span{color:var(--mut)}
.kv b{font-weight:600;font-variant-numeric:tabular-nums}
table.t{width:100%;border-collapse:collapse;font-size:.92rem}
table.t th{text-align:left;font-weight:600;color:var(--mut);font-size:.78rem;padding:.55rem .6rem;border-bottom:1px solid var(--line)}
table.t td{padding:.6rem;border-bottom:1px solid #f0f0f3;font-variant-numeric:tabular-nums}
table.t tr.hl td{background:#fff6e5;font-weight:600}
.tscroll{overflow-x:auto}
.tentang h3{font-size:1.15rem;font-weight:600;margin:1.2rem 0 .3rem;color:var(--ink)}
.tentang p,.tentang li{font-size:.98rem;color:#424245;line-height:1.55}
.foot{text-align:center;color:var(--mut);font-size:.78rem;margin-top:3rem;line-height:1.6}
.foot a{color:var(--blue);text-decoration:none}
[data-testid="stImage"] img{border-radius:18px}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:1px dashed #c7c7cc;border-radius:18px}
.stButton>button{border-radius:980px;padding:.45rem 1.4rem;font-weight:500}
@media (max-width:640px){.hero{padding-top:1.6rem}.card{padding:1.1rem}}
</style>
"""


def fmt(x, nd=2):
    """Angka berformat Indonesia (koma desimal)."""
    return f"{x:.{nd}f}".replace(".", ",")


def h(x):
    return html.escape(str(x))


def baca_csv(nama, **kw):
    f = HASIL / nama
    return pd.read_csv(f, **kw) if f.is_file() else None


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(nama):
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_FILES[nama], compile=False)


def siapkan(data):
    """Byte berkas -> 224x224 float32 (piksel 0-255, bilinear).

    Memakai dekoder TensorFlow yang sama dengan saat pelatihan dan evaluasi, supaya prediksi
    sama dengan hasil Colab (dekoder JPEG lain bisa menggeser piksel sedikit).
    """
    import tensorflow as tf
    rgb = tf.io.decode_image(data, channels=3, expand_animations=False)
    return tf.image.resize(rgb, IMAGE_SIZE, method="bilinear").numpy()


def prediksi(nama, batch):
    """Mengembalikan p(Kosong) untuk setiap citra dalam batch."""
    return muat_model(nama)(batch, training=False).numpy().ravel()


def label_dari_nama(nama_berkas):
    n = nama_berkas.lower()
    if n.startswith("kosong"):
        return "Kosong"
    if n.startswith("terisi"):
        return "Terisi"
    return None


def thumb_b64(img, ukuran=360):
    im = img.convert("RGB")
    im.thumbnail((ukuran, ukuran))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def kartu_html(nama, img, asli, hasil, model_dipilih, ambang):
    """Satu kartu foto dengan prediksi tiap model (HTML satu baris, tanpa baris kosong)."""
    baris = []
    for m in model_dipilih:
        pk = float(hasil[m])
        kosong = pk >= ambang
        label = "Kosong" if kosong else "Terisi"
        yakin = pk if kosong else 1 - pk
        tanda = ""
        if asli is not None:
            tanda = '<span class="chk ya">✓</span>' if label == asli else '<span class="chk tdk">✕</span>'
        baris.append(
            f'<div class="pred"><div class="pred-top"><span class="mdl">{m}</span>'
            f'<span class="pill {"kosong" if kosong else "terisi"}">{label}</span>'
            f'<span class="yakin">{fmt(yakin * 100, 1)}%</span>{tanda}</div>'
            f'<div class="bar"><i style="width:{min(max(pk, 0.0), 1.0) * 100:.1f}%"></i></div>'
            f'<div class="sub">p(Kosong) = {fmt(pk, 3)}</div></div>'
        )
    truth = f'<div class="truth">Label asli: <b>{h(asli)}</b></div>' if asli else ""
    return (f'<div class="photo-card"><img src="data:image/jpeg;base64,{thumb_b64(img)}" alt="{h(nama)}"/>'
            f'<div class="fname">{h(nama)}</div>{"".join(baris)}{truth}</div>')


def tabel_html(kepala, baris, sorot=None):
    th = "".join(f"<th>{h(k)}</th>" for k in kepala)
    tr = []
    for i, r in enumerate(baris):
        cls = ' class="hl"' if sorot is not None and i == sorot else ""
        tr.append(f"<tr{cls}>" + "".join(f"<td>{h(c)}</td>" for c in r) + "</tr>")
    return f'<div class="tscroll"><table class="t"><tr>{th}</tr>{"".join(tr)}</table></div>'


def html_hero():
    nav_link = f'<a href="{LINK_GITHUB}" target="_blank">GitHub</a>' if LINK_GITHUB else ""
    if LINK_CODEOCEAN:
        nav_link += f'<a href="{LINK_CODEOCEAN}" target="_blank">Code Ocean</a>'
    return (
        f'<div class="nav"><b>Slot Parkir</b><span>{nav_link}</span></div>'
        '<div class="hero"><div class="eyebrow">MobileNetV2 · CNRPark+EXT</div>'
        '<div class="h1">Sekilas, tahu mana<br><span class="grad">yang kosong.</span></div>'
        '<div class="lead">Model klasifikasi gambar yang menilai potongan foto satu slot parkir: '
        'kosong atau terisi. Dilatih dengan transfer learning, lalu disetel lebih lanjut dengan fine-tuning.</div></div>'
    )


def html_statistik():
    uji, waktu = baca_csv("metrik_uji.csv"), baca_csv("waktu_inferensi.csv")
    item = []
    if uji is not None and {"M1", "M2"} <= set(uji["model"]):
        m1 = uji[uji["model"] == "M1"].iloc[0]
        m2 = uji[uji["model"] == "M2"].iloc[0]
        item.append((f"{fmt(m2.macro_f1)}%", "Macro-F1 pada data uji", "model M2"))
        item.append((f"{int(m2.FP)}", "Terisi salah dikira kosong", f"turun dari {int(m1.FP)} pada M1"))
    if waktu is not None:
        w = waktu[(waktu["model"] == "M2") & (waktu["perangkat"] == "CPU")]
        if len(w):
            item.append((f"{fmt(float(w['median_ms_per_slot'].iloc[0]), 0)} ms", "Median waktu per slot", "CPU, diukur di Colab"))
    if not item:
        return ""
    blok = "".join(f'<div class="stat"><div class="num">{h(n)}</div><div class="cap">{h(c)}</div>'
                   f'<div class="sub">{h(s)}</div></div>' for n, c, s in item)
    return (f'<div class="stats">{blok}</div>'
            '<div class="statnote">Satu lokasi, satu dataset, empat tanggal pengujian. Hasil validasi dan uji tidak bisa dibandingkan langsung.</div>')


def html_perbandingan(uji):
    kartu = []
    for m, judul, cls in (("M1", "M1 · kepala klasifikasi", ""), ("M2", "M2 · fine-tuning", " utama")):
        r = uji[uji["model"] == m].iloc[0]
        kv = [("Akurasi", f"{fmt(r.accuracy)}%"), ("ROC-AUC", f"{fmt(r.roc_auc)}%"),
              ("Presisi Kosong", f"{fmt(r.presisi_kosong)}%"), ("Recall Kosong", f"{fmt(r.recall_kosong)}%"),
              ("Terisi dikira kosong (FP)", f"{int(r.FP):,}".replace(",", ".")),
              ("Kosong dikira terisi (FN)", f"{int(r.FN):,}".replace(",", "."))]
        baris = "".join(f'<div class="kv"><span>{h(k)}</span><b>{h(v)}</b></div>' for k, v in kv)
        kartu.append(f'<div class="cmp{cls}"><div class="cmp-title">{judul} · seed {int(r.seed)}</div>'
                     f'<div class="cmp-big">{fmt(r.macro_f1)}%</div><div class="cmp-cap">Macro-F1</div>{baris}</div>')
    return f'<div class="cmps">{"".join(kartu)}</div>'


# ================================================================== tampilan
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(html_hero() + html_statistik(), unsafe_allow_html=True)

tab_coba, tab_hasil, tab_tentang = st.tabs(["Coba", "Hasil", "Tentang"])

# ---------------------------------------------------------------- coba
with tab_coba:
    st.markdown('<div class="sec">Coba sendiri</div>'
                '<div class="secsub">Unggah potongan foto satu slot parkir, atau pakai contoh dari data uji.</div>'
                '<div class="card note"><b>Penting:</b> model menerima potongan <b>satu slot</b> (data asli 150×150 piksel), '
                'bukan foto seluruh area parkir. Foto yang berisi banyak slot menghasilkan prediksi yang tidak bermakna.</div>',
                unsafe_allow_html=True)
    k1, k2 = st.columns(2)
    with k1:
        pilihan = st.radio("Model", ["Bandingkan M1 dan M2", "M2 (fine-tuning)", "M1 (dasar)"], horizontal=True)
    with k2:
        ambang = st.slider("Ambang p(Kosong)", 0.05, 0.95, 0.50, 0.05,
                           help="Evaluasi di tab Hasil memakai ambang 0,50. Mengubahnya hanya memengaruhi demo ini.")
    model_dipilih = {"M2 (fine-tuning)": ["M2"], "M1 (dasar)": ["M1"]}.get(pilihan, ["M1", "M2"])
    sumber = st.radio("Sumber citra", ["Unggah foto", "Contoh dari data uji"], horizontal=True)

    items = []
    if sumber == "Unggah foto":
        berkas = st.file_uploader(f"Unggah JPG atau PNG (maksimal {MAKS_UNGGAH} berkas)",
                                  type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if len(berkas) > MAKS_UNGGAH:
            st.warning(f"Hanya {MAKS_UNGGAH} berkas pertama yang diproses.")
        for f in berkas[:MAKS_UNGGAH]:
            data = f.getvalue()
            items.append((f.name, Image.open(io.BytesIO(data)), label_dari_nama(f.name), data))
    else:
        semua = sorted(p for p in CONTOH.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not semua:
            st.info("Folder contoh/ masih kosong. Isi dengan potongan citra uji; nama berkas yang diawali "
                    "kosong_ atau terisi_ dibaca sebagai label asli.")
        else:
            n = st.slider("Jumlah contoh", 1, min(12, len(semua)), min(8, len(semua)))
            if st.button("Ambil contoh acak") or "seed_contoh" not in st.session_state:
                st.session_state["seed_contoh"] = random.randrange(10**6)
            pilih = random.Random(st.session_state["seed_contoh"]).sample(semua, n)
            for p in pilih:
                data = p.read_bytes()
                items.append((p.name, Image.open(io.BytesIO(data)), label_dari_nama(p.name), data))

    if items:
        with st.spinner("Memuat model dan memprediksi ..."):
            batch = np.stack([siapkan(d) for _, _, _, d in items])
            hasil = {m: prediksi(m, batch) for m in model_dipilih}
        kartu = [kartu_html(nama, img, asli, {m: hasil[m][i] for m in model_dipilih}, model_dipilih, ambang)
                 for i, (nama, img, asli, _) in enumerate(items)]
        st.markdown('<div class="grid">' + "".join(kartu) + "</div>", unsafe_allow_html=True)
    elif sumber == "Unggah foto":
        st.caption("Belum ada citra. Unggah satu atau beberapa potongan slot untuk melihat prediksinya.")

# ---------------------------------------------------------------- hasil
with tab_hasil:
    uji = baca_csv("metrik_uji.csv")
    st.markdown('<div class="sec">Hasil pada data uji</div>'
                '<div class="secsub">25.872 citra dari empat tanggal. Kelas Kosong adalah kelas positif.</div>',
                unsafe_allow_html=True)
    if uji is None or not {"M1", "M2"} <= set(uji["model"]):
        st.info("Berkas hasil/metrik_uji.csv tidak ditemukan.")
    else:
        st.markdown(html_perbandingan(uji), unsafe_allow_html=True)
        st.markdown(
            f'<div class="card note"><b>Catatan:</b> macro-F1 validasi adalah M1 {fmt(VALIDASI_MACRO_F1["M1"])}% dan '
            f'M2 {fmt(VALIDASI_MACRO_F1["M2"])}%, lebih rendah daripada hasil uji. Selisih itu <b>bukan peningkatan model</b>: '
            'data validasi dan uji berasal dari tanggal dan komposisi kelas yang berbeda (validasi 76% slot terisi, uji sekitar 56%). '
            'Perbandingan yang sah adalah antar-model pada data yang sama. FP adalah slot terisi yang diprediksi kosong, '
            'kesalahan yang paling merugikan pengendara.</div>', unsafe_allow_html=True)

    if (HASIL / "confusion_matrix_uji.png").is_file():
        st.markdown('<div class="sec" style="font-size:1.2rem">Confusion matrix</div>', unsafe_allow_html=True)
        st.image(str(HASIL / "confusion_matrix_uji.png"))
    waktu = baca_csv("waktu_inferensi.csv")
    if waktu is not None:
        st.markdown('<div class="sec" style="font-size:1.2rem">Waktu inferensi per slot</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">' + tabel_html(
            ["Model", "Perangkat", "Median (ms)", "P95 (ms)"],
            [[r.model, r.perangkat, fmt(r.median_ms_per_slot, 1), fmt(r.p95_ms_per_slot, 1)] for r in waktu.itertuples()]
        ) + '<div class="sub" style="margin-top:.8rem">Parameter: '
            + f'{int(waktu["parameter"].iloc[0]):,}'.replace(",", ".")
            + f' · ukuran berkas ≈ {fmt(waktu["ukuran_berkas_MB"].iloc[0], 2)} MB. '
            'Diukur di Google Colab (batch 1); belum diuji di perangkat tepi.</div></div>', unsafe_allow_html=True)

    kam = baca_csv("kesalahan_per_kamera.csv", dtype={"camera": "string"})
    if kam is not None:
        st.markdown('<div class="sec" style="font-size:1.2rem">Kesalahan menurut kamera</div>', unsafe_allow_html=True)
        sorot = int(kam["FP_M2"].values.argmax())
        st.markdown('<div class="card">' + tabel_html(
            ["Kamera", "Citra", "Terisi", "Kosong", "FP M1", "FP M2", "FN M1", "FN M2"],
            [[r.camera, r.citra, r.terisi, r.kosong, r.FP_M1, r.FP_M2, r.FN_M1, r.FN_M2] for r in kam.itertuples()],
            sorot=sorot) + f'<div class="sub" style="margin-top:.8rem">Kamera {h(kam["camera"].iloc[sorot])} menyumbang '
            f'{int(kam["FP_M2"].iloc[sorot])} dari {int(kam["FP_M2"].sum())} FP model M2, jadi performa tidak merata antar-kamera.</div></div>',
            unsafe_allow_html=True)

    if (HASIL / "contoh_kesalahan_M2.png").is_file():
        st.markdown('<div class="sec" style="font-size:1.2rem">Kesalahan paling yakin dari M2</div>'
                    '<div class="secsub">Baris atas: FP (terisi dikira kosong). Baris bawah: FN (kosong dikira terisi).</div>',
                    unsafe_allow_html=True)
        st.image(str(HASIL / "contoh_kesalahan_M2.png"))

# ---------------------------------------------------------------- tentang
with tab_tentang:
    tautan = ""
    if LINK_GITHUB:
        tautan += f'<a href="{LINK_GITHUB}" target="_blank">Kode di GitHub</a>'
    if LINK_CODEOCEAN:
        tautan += f' · <a href="{LINK_CODEOCEAN}" target="_blank">Capsule Code Ocean</a>'
    st.markdown(
        '<div class="sec">Tentang proyek</div>'
        '<div class="card tentang">'
        '<h3>Tugas</h3><p>Klasifikasi biner potongan citra satu slot parkir: <b>Kosong</b> atau <b>Terisi</b>.</p>'
        '<h3>Data</h3><p>CNRPark+EXT, satu lokasi (Pisa, Italia). Data dibagi per tanggal (113.149 latih, 18.492 validasi, '
        '25.872 uji) dan 36 citra duplikat dikeluarkan, sehingga citra dari tanggal yang sama tidak muncul di dua kelompok.</p>'
        '<h3>Model</h3><p>MobileNetV2 berbobot ImageNet. <b>M1</b>: ekstraktor fitur dibekukan, hanya kepala klasifikasi dilatih '
        '(seed 84). <b>M2</b>: M1 dilanjutkan dengan fine-tuning 10 lapisan akhir, learning rate 1e-5, batch normalization tetap beku '
        '(seed 42). Seed wakil dipilih dari median macro-F1 validasi; data uji dievaluasi satu kali.</p>'
        '<h3>Keterbatasan</h3><ul>'
        '<li>Satu lokasi dan satu dataset. Performa di tempat parkir lain belum diuji.</li>'
        '<li>Data uji hanya empat tanggal, dengan cuaca cerah (S) dan hujan (R); tidak ada cuaca mendung (O).</li>'
        '<li>M2 mendapat pelatihan tambahan dibanding M1, jadi selisihnya mencerminkan prosedur fine-tuning, bukan semata arsitektur.</li>'
        '<li>Waktu inferensi diukur di Colab, bukan di perangkat sasaran.</li>'
        '<li>Model hanya mengklasifikasikan satu potongan slot. Pemotongan slot dari foto kamera penuh tidak termasuk dalam demo ini.</li>'
        '</ul></div>'
        '<div class="foot">Dataset: CNRPark+EXT, University of Pisa / CNR (cnrpark.it). '
        'Amato dkk. (2017), Expert Systems with Applications 72, 327-334.<br>'
        f'{tautan}</div>', unsafe_allow_html=True)

st.markdown(f'<div class="foot">Final Project Machine Learning · {h(PENULIS)}</div>', unsafe_allow_html=True)
