# Demo Klasifikasi Slot Parkir (Kosong / Terisi) · MobileNetV2 · CNRPark+EXT

Aplikasi Streamlit untuk mendemokan dua model klasifikasi potongan citra satu slot parkir:

- **M1:** MobileNetV2 berbobot ImageNet, ekstraktor fitur dibekukan, hanya kepala klasifikasi dilatih (seed 84).
- **M2:** M1 dilanjutkan dengan fine-tuning 10 lapisan akhir (seed 42).

Tab aplikasi: **Coba model** (unggah potongan slot atau pakai 24 contoh citra uji), **Hasil evaluasi** (metrik data uji,
waktu inferensi, kesalahan per kamera), dan **Tentang dan keterbatasan**.

## Menjalankan di komputer

Gunakan Python 3.12.

```
pip install -r requirements.txt
streamlit run app.py
```

## Struktur

| Lokasi | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `model/` | `model_S1_M1.keras`, `model_S1_M2.keras` |
| `hasil/` | Hasil evaluasi data uji (CSV dan gambar) |
| `contoh/` | 24 potongan citra uji dan `contoh_prediksi.csv` |

## Catatan

- Model menerima potongan satu slot (data asli 150x150 piksel), bukan foto seluruh area parkir.
- Hasil validasi (macro-F1: M1 94,20%, M2 96,66%) lebih rendah daripada hasil uji karena komposisi data berbeda. Selisih itu
  bukan peningkatan model.
- Satu lokasi dan satu dataset; performa di tempat parkir lain belum diuji.
- Kode, model, dan bukti evaluasi yang dapat direproduksi: Code Ocean capsule "Klasifikasi Slot Parkir MobileNetV2"
  (tautan akan ditambahkan setelah dipublikasikan).

## Sumber data

CNRPark+EXT (University of Pisa / CNR): http://cnrpark.it · https://github.com/fabiocarrara/deep-parking
Sitasi: Amato, G., Carrara, F., Falchi, F., Gennaro, C., Meghini, C., & Vairo, C. (2017). Deep learning for decentralized
parking lot occupancy detection. Expert Systems with Applications, 72, 327-334.
Dataset lengkap tidak disertakan; hanya 24 potongan citra contoh untuk keperluan demo.
