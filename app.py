"""Demo klasifikasi slot parkir (Kosong / Terisi) · MobileNetV2 · CNRPark+EXT.

Jalankan:  streamlit run app.py
"""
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
MODEL_INFO = {
    "M1": "MobileNetV2 beku + kepala klasifikasi (seed 84)",
    "M2": "M1 + fine-tuning 10 lapisan akhir (seed 42)",
}
HASIL = BASE / "hasil"
CONTOH = BASE / "contoh"
IMAGE_SIZE = (224, 224)
MAKS_UNGGAH = 24
# macro-F1 validasi seed wakil (Tabel 9 dan 11 laporan)
VALIDASI_MACRO_F1 = {"M1": 94.20, "M2": 96.66}

st.set_page_config(page_title="Demo Slot Parkir", page_icon="🅿️", layout="wide")


def fmt(x, nd=2):
    """Angka berformat Indonesia (koma desimal)."""
    return f"{x:.{nd}f}".replace(".", ",")


def baca_csv(nama, **kw):
    f = HASIL / nama
    return pd.read_csv(f, **kw) if f.is_file() else None


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(nama):
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_FILES[nama], compile=False)


def siapkan(img):
    """RGB -> 224x224 float32 (piksel 0-255, bilinear), sama seperti saat pelatihan."""
    import tensorflow as tf
    arr = np.asarray(img.convert("RGB"))
    return tf.image.resize(arr, IMAGE_SIZE, method="bilinear").numpy()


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


def tampilkan_grid(items, model_dipilih, ambang, kolom=4):
    """items: daftar (nama, citra PIL, label_asli atau None)."""
    batch = np.stack([siapkan(img) for _, img, _ in items])
    p = {m: prediksi(m, batch) for m in model_dipilih}
    for awal in range(0, len(items), kolom):
        cols = st.columns(kolom)
        for col, i in zip(cols, range(awal, min(awal + kolom, len(items)))):
            nama, img, asli = items[i]
            with col:
                st.image(img, caption=nama, width=200)
                for m in model_dipilih:
                    pk = float(p[m][i])
                    kosong = pk >= ambang
                    label = "Kosong" if kosong else "Terisi"
                    yakin = pk if kosong else 1 - pk
                    warna = "green" if kosong else "red"
                    status = ""
                    if asli is not None:
                        status = "  ✅" if label == asli else "  ❌"
                    st.markdown(f"**{m}** · :{warna}[{label}] · {fmt(yakin * 100, 1)}%{status}")
                    st.progress(min(max(pk, 0.0), 1.0), text=f"p(Kosong) = {fmt(pk, 3)}")
                if asli is not None:
                    st.caption(f"Label asli: {asli}")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    pilihan = st.radio(
        "Model",
        ["M2 (fine-tuning)", "M1 (dasar)", "Bandingkan M1 dan M2"],
        index=2,
    )
    model_dipilih = {"M2 (fine-tuning)": ["M2"], "M1 (dasar)": ["M1"]}.get(pilihan, ["M1", "M2"])
    ambang = st.slider("Ambang p(Kosong)", 0.05, 0.95, 0.50, 0.05)
    st.caption(
        "Evaluasi di tab *Hasil evaluasi* memakai ambang 0,50. "
        "Mengubah ambang di sini hanya memengaruhi demo, bukan angka evaluasi."
    )
    st.divider()
    for m in ("M1", "M2"):
        st.caption(f"**{m}**: {MODEL_INFO[m]}")

st.title("🅿️ Deteksi Ketersediaan Slot Parkir")
st.caption("Final Project Machine Learning · MobileNetV2 · dataset CNRPark+EXT")

tab_coba, tab_hasil, tab_tentang = st.tabs(["Coba model", "Hasil evaluasi", "Tentang dan keterbatasan"])

# ---------------------------------------------------------------- coba model
with tab_coba:
    st.info(
        "Model menerima **potongan foto satu slot parkir** (data asli berukuran 150×150 piksel), "
        "bukan foto seluruh area parkir. Foto yang berisi banyak slot akan menghasilkan prediksi yang tidak bermakna."
    )
    sumber = st.radio("Sumber citra", ["Unggah foto", "Contoh dari folder `contoh/`"], horizontal=True)

    items = []
    if sumber == "Unggah foto":
        berkas = st.file_uploader(
            f"Unggah potongan slot (JPG/PNG, maksimal {MAKS_UNGGAH} berkas)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if len(berkas) > MAKS_UNGGAH:
            st.warning(f"Hanya {MAKS_UNGGAH} berkas pertama yang diproses.")
        for f in berkas[:MAKS_UNGGAH]:
            items.append((f.name, Image.open(f), label_dari_nama(f.name)))
    else:
        semua = sorted(p for p in CONTOH.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not semua:
            st.warning(
                "Folder `contoh/` masih kosong. Isi dengan potongan citra uji "
                "(lihat README.md, bagian *Contoh citra*). Nama berkas yang diawali `kosong_` atau "
                "`terisi_` akan dibaca sebagai label asli."
            )
        else:
            n = st.slider("Jumlah contoh", 1, min(12, len(semua)), min(8, len(semua)))
            if st.button("Ambil contoh acak") or "seed_contoh" not in st.session_state:
                st.session_state["seed_contoh"] = random.randrange(10**6)
            pilih = random.Random(st.session_state["seed_contoh"]).sample(semua, n)
            items = [(p.name, Image.open(p), label_dari_nama(p.name)) for p in pilih]

    if items:
        tampilkan_grid(items, model_dipilih, ambang)
    elif sumber == "Unggah foto":
        st.caption("Belum ada citra. Unggah satu atau beberapa potongan slot untuk melihat prediksinya.")

# ---------------------------------------------------------------- hasil evaluasi
with tab_hasil:
    st.subheader("Hasil pada data uji (25.872 citra, 4 tanggal)")
    uji = baca_csv("metrik_uji.csv")
    if uji is None:
        st.info("Berkas hasil/metrik_uji.csv tidak ditemukan.")
    else:
        m1 = uji[uji["model"] == "M1"].iloc[0]
        m2 = uji[uji["model"] == "M2"].iloc[0]
        c = st.columns(4)
        c[0].metric("Macro-F1 · M2", f"{fmt(m2.macro_f1)}%", f"{fmt(m2.macro_f1 - m1.macro_f1)} poin vs M1")
        c[1].metric("Akurasi · M2", f"{fmt(m2.accuracy)}%", f"{fmt(m2.accuracy - m1.accuracy)} poin vs M1")
        c[2].metric("Terisi dikira kosong (FP) · M2", f"{int(m2.FP):,}".replace(",", "."),
                    f"{int(m2.FP - m1.FP)} vs M1", delta_color="inverse")
        c[3].metric("Kosong dikira terisi (FN) · M2", f"{int(m2.FN):,}".replace(",", "."),
                    f"{int(m2.FN - m1.FN)} vs M1", delta_color="inverse")

        tabel = pd.DataFrame({
            "Model": [f"{r.model} (seed {r.seed})" for r in uji.itertuples()],
            "Akurasi (%)": [fmt(v) for v in uji["accuracy"]],
            "Macro-F1 (%)": [fmt(v) for v in uji["macro_f1"]],
            "ROC-AUC (%)": [fmt(v) for v in uji["roc_auc"]],
            "Presisi Kosong (%)": [fmt(v) for v in uji["presisi_kosong"]],
            "Recall Kosong (%)": [fmt(v) for v in uji["recall_kosong"]],
            "FP": uji["FP"], "FN": uji["FN"],
        })
        st.dataframe(tabel, hide_index=True)
        st.caption(
            "Kelas Kosong adalah kelas positif. FP = slot terisi yang diprediksi kosong "
            "(kesalahan yang paling merugikan pengendara)."
        )
        st.warning(
            f"Hasil validasi (macro-F1) adalah M1 {fmt(VALIDASI_MACRO_F1['M1'])}% dan "
            f"M2 {fmt(VALIDASI_MACRO_F1['M2'])}%, lebih rendah daripada hasil uji di atas. Selisih ini jangan dibaca "
            "sebagai peningkatan model: data validasi dan data uji berasal dari tanggal dan komposisi kelas yang "
            "berbeda (validasi 76% slot terisi, uji sekitar 56%), sehingga angkanya tidak bisa dibandingkan langsung. "
            "Perbandingan yang sah adalah antar-model pada data yang sama."
        )

    kiri, kanan = st.columns(2)
    with kiri:
        if (HASIL / "confusion_matrix_uji.png").is_file():
            st.image(str(HASIL / "confusion_matrix_uji.png"), caption="Confusion matrix data uji")
    with kanan:
        waktu = baca_csv("waktu_inferensi.csv")
        if waktu is not None:
            st.markdown("**Waktu inferensi per slot (batch 1)**")
            st.dataframe(pd.DataFrame({
                "Model": waktu["model"], "Perangkat": waktu["perangkat"],
                "Median (ms)": [fmt(v, 1) for v in waktu["median_ms_per_slot"]],
                "P95 (ms)": [fmt(v, 1) for v in waktu["p95_ms_per_slot"]],
            }), hide_index=True)
            ukuran = waktu["ukuran_berkas_MB"].iloc[0]
            st.caption(f"Parameter: {int(waktu['parameter'].iloc[0]):,}".replace(",", ".")
                       + f" · ukuran berkas ≈ {fmt(ukuran, 2)} MB. "
                       "Diukur di Google Colab (Tesla T4 dan CPU 2 inti), belum diuji di perangkat tepi.")

    st.markdown("**Kesalahan menurut kamera (seed wakil, data uji)**")
    kam = baca_csv("kesalahan_per_kamera.csv", dtype={"camera": "string"})
    if kam is not None:
        st.dataframe(kam.rename(columns={
            "camera": "Kamera", "citra": "Citra", "terisi": "Terisi", "kosong": "Kosong",
            "FP_M2_%_dari_terisi": "FP M2 (% dari terisi)"}), hide_index=True)
        st.caption("Sebagian besar FP M2 berasal dari kamera 07 (78 dari 142), jadi performa tidak merata antar-kamera.")

    if (HASIL / "contoh_kesalahan_M2.png").is_file():
        st.image(str(HASIL / "contoh_kesalahan_M2.png"),
                 caption="Contoh kesalahan paling yakin dari M2 (baris atas: FP, baris bawah: FN)")

# ---------------------------------------------------------------- tentang
with tab_tentang:
    st.markdown(
        """
**Tugas.** Klasifikasi biner potongan citra satu slot parkir: *Kosong* atau *Terisi*.

**Data.** CNRPark+EXT, satu lokasi (Pisa, Italia). Pembagian data per tanggal (113.149 latih, 18.492 validasi,
25.872 uji) dengan 36 citra duplikat dikeluarkan, sehingga citra dari tanggal yang sama tidak muncul di dua kelompok.

**Model.** MobileNetV2 berbobot ImageNet.
- **M1:** ekstraktor fitur dibekukan, hanya kepala klasifikasi yang dilatih.
- **M2:** M1 dilanjutkan dengan fine-tuning 10 lapisan akhir (learning rate 1e-5, batch normalization tetap beku).

Seed wakil dipilih dari median macro-F1 validasi (M1 seed 84, M2 seed 42). Data uji dievaluasi satu kali.

**Keterbatasan**
- Hanya satu lokasi dan satu dataset. Performa di tempat parkir lain belum diuji.
- Data uji hanya empat tanggal, dengan cuaca cerah (S) dan hujan (R); tidak ada cuaca mendung (O).
- M2 mendapat pelatihan tambahan dibanding M1, jadi selisihnya mencerminkan prosedur fine-tuning, bukan semata arsitektur.
- Waktu inferensi diukur di Colab, bukan di perangkat sasaran.
- Model hanya mengklasifikasikan satu potongan slot. Pemotongan slot dari foto kamera penuh tidak termasuk dalam demo ini.
        """
    )
