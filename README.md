# ♻️ Smart Bank Sampah

**Klasifikasi citra sampah daur ulang berbasis transfer learning EfficientNet-B0 untuk sistem penerimaan setoran bank sampah.**
Tugas Besar Deep Learning: mini project berbasis studi kasus bisnis nyata.

| | |
|---|---|
| **Masalah bisnis** | Di bank sampah, petugas masih mengidentifikasi dan memilah setoran secara manual. Prosesnya lambat dan rawan salah pilah, padahal material yang tercampur dihargai lebih rendah oleh pengepul. |
| **Tugas DL** | Klasifikasi citra 10 kelas: baterai (B3), organik, kaca cokelat, kardus, kaca hijau, logam, kertas, plastik, residu, kaca bening. |
| **Baseline** | CNN 4 blok, dilatih dari nol |
| **Usulan** | EfficientNet-B0 pretrained ImageNet dengan transfer learning dua tahap (warm-up kepala, lalu fine-tuning) |
| **Prototipe** | REST API FastAPI, antarmuka petugas Streamlit, pencatatan setoran SQLite, dan Docker |

Hasil lengkap (rerata ± simpangan baku dari 3 seed) ada di [`reports/results/ringkasan_mean_std.csv`](reports/results/ringkasan_mean_std.csv) dan di notebook.

## Struktur repositori

```
smart-bank-sampah/
├── app/
│   ├── api.py                 # REST API FastAPI (/predict, /explain, /setoran, /kelas, /health)
│   ├── streamlit_app.py       # antarmuka petugas bank sampah
│   └── harga_sampah.json      # harga acuan & instruksi penanganan per kelas
├── data/
│   ├── images/<kelas>/*.jpg   # dataset 10 kelas yang sudah dibersihkan (8.195 citra)
│   ├── splits.csv             # pembagian train/val/test (stratified-group, bebas kebocoran)
│   └── dedup_report.csv       # berkas duplikat yang dibuang
├── models/deploy/             # model terbaik untuk prototipe (model.pt + model_meta.json)
├── notebooks/Smart_Bank_Sampah.ipynb   # notebook MANDIRI (semua kode di dalamnya): data → EDA → pelatihan → evaluasi → dampak bisnis
├── reports/
│   ├── figures/               # semua gambar untuk laporan
│   └── results/               # semua tabel & metrik (CSV/JSON) + log per run
├── laporan/                   # laporan jurnal (DOCX & PDF)
├── scripts/
│   ├── prepare_data.py        # unduh-zip → bersihkan → split
│   ├── build_notebook.py      # regenerasi notebook
│   ├── run_notebook.py        # eksekusi notebook headless
│   ├── eval_prototype.py      # uji fungsional + latensi API
│   ├── make_diagrams.py       # diagram laporan
│   └── build_report.py        # susun laporan DOCX/PDF dari hasil eksperimen
├── src/                       # modul yang sama dengan isi notebook, dipakai oleh prototipe (API/Streamlit)
├── tests/test_api.py          # uji fungsional API (pytest)
├── Dockerfile
└── requirements.txt
```

## Cara menjalankan

### 1. Instalasi
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # atau /whl/cpu
pip install -r requirements.txt
```

### 2. Data
Folder `data/images` dan `data/splits.csv` sudah disertakan. Untuk membangun ulang dari sumber aslinya:
```bash
curl -L -o garbage_classification.zip https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes/resolve/main/garbage_classification.zip
python scripts/prepare_data.py --zip garbage_classification.zip
```
Sumber data: *Garbage Classification (12 classes)* karya Mostafa Mohamed, Kaggle 2021, lisensi ODbL v1.0. Kelas *clothes* dan *shoes* tidak dipakai.

### 3. Notebook (reproduksi seluruh eksperimen)
Notebook bersifat **mandiri**: semua kode ada di dalam notebook, termasuk unduh dan pembersihan data bila `data/splits.csv` belum ada. Buka `notebooks/Smart_Bank_Sampah.ipynb` lalu jalankan semua sel, atau secara headless:
```bash
python scripts/run_notebook.py
```
- Hasil yang sudah ada di `reports/results/` dimuat otomatis. Set `FORCE_RETRAIN = True` di notebook untuk melatih ulang. Pelatihan penuh 5 eksperimen × 3 seed memakan waktu ±4–5 jam di GTX 1650.
- Uji cepat (1 epoch, 1 seed, keluaran ke `_quick/`): `SBS_QUICK=1 python scripts/run_notebook.py`
- Mixed precision sengaja dimatikan karena menghasilkan NaN di GPU seri GTX 16xx.

### 4. Prototipe
```bash
uvicorn app.api:app --port 8000          # terminal 1 (opsional: SBS_DEVICE=cpu)
streamlit run app/streamlit_app.py       # terminal 2, buka http://localhost:8501
```
Dokumentasi API interaktif tersedia di http://localhost:8000/docs.

Dengan Docker:
```bash
docker build -t smart-bank-sampah .
docker run -p 8000:8000 -p 8501:8501 smart-bank-sampah
```

### 5. Pengujian
```bash
pytest -q                          # uji fungsional API
python scripts/eval_prototype.py   # uji fungsional + latensi -> reports/results/uji_prototipe.json
```

### 6. Laporan
```bash
python scripts/make_diagrams.py
python scripts/build_report.py --pdf   # perlu Microsoft Word untuk ekspor PDF
```

## Protokol eksperimen (ringkas)
- **Split:** stratified-group 70/15/15. Citra yang nyaris identik (dHash, jarak Hamming ≤ 4) selalu berada di split yang sama.
- **Pra-pemrosesan:** resize sisi pendek 256 → center crop 224, normalisasi ImageNet.
- **Augmentasi:** dikerjakan di GPU, meliputi random resized crop, rotasi ±20°, flip horizontal/vertikal, dan color jitter ±20%.
- **Pelatihan:** loss CE + label smoothing 0,1, optimizer AdamW, cosine LR, batch 32, early stopping pada macro-F1 validasi, 3 seed (42, 123, 2024).
- **Ablasi:** tanpa augmentasi, tanpa fine-tuning (backbone beku), dan backbone MobileNetV3-Large.
- **Evaluasi:** accuracy, macro precision/recall/F1, uji McNemar, confusion matrix, Grad-CAM, waktu inferensi GPU/CPU.
- **Human-in-the-loop:** prediksi dengan keyakinan < τ ditandai "perlu cek manual". Nilai τ dipilih pada data validasi.

## Tim

| Peran | Anggota |
|---|---|
| Data engineer | Willyansyah |
| Model engineer | Ahmad Zacky Albaqri |
| Model engineer (eksperimen & ablasi) | Nama Anggota 3 |
| Evaluator | Nama Anggota 4 |
| System engineer | Triztan Fairuz Portanio Herangga |

> Harga di `app/harga_sampah.json` bersifat ilustratif. Sesuaikan dengan daftar harga pengepul setempat.
