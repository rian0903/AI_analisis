# Sistem Deteksi Konten Gambar Multi-Fitur

Sistem moderasi gambar dengan tiga kelas: `Safe`, `Violence`, dan `NSFW`. Model memakai arsitektur MobileNetV2 dan menggabungkan konteks gambar penuh (*global context*), area subjek manusia (*human crop*), pose tubuh (*pose landmarks*), serta hubungan spasial antar-orang (*spatial relationships*). Antarmuka tersedia sebagai aplikasi desktop (CustomTkinter), web dashboard (Streamlit), dan REST API Flask.

## Arsitektur dan Kelas

| Kelas | Label | Contoh umum |
| --- | ---: | --- |
| `Safe` | 0 | aktivitas normal, lanskap, makanan, olahraga, hewan, objek |
| `Violence` | 1 | perkelahian, senjata, ledakan, kekerasan fisik, luka berdarah |
| `NSFW` | 2 | ketelanjangan, pornografi, atau konten dewasa eksplisit |

### Fitur yang Dipadukan (*Multi-Feature Fusion*):

1. **Global image branch**: MobileNetV2 membaca konteks gambar penuh (1.280 dimensi).
2. **Human appearance branch**: detektor manusia membuat *crop* dengan padding 15%, kemudian MobileNetV2 membaca area tersebut (1.280 dimensi).
3. **Pose landmarks**: 12 landmark sendi tubuh utama menjadi fitur numerik (36 dimensi).
4. **Spatial relationships**: jarak relatif, IoU overlap, dan posisi horizontal hingga 3 orang (18 dimensi).
5. **Modality Dropout (Branch Dropout)**: Dropout terstruktur (`rate=0.15, noise_shape=(None, 1)`) pada cabang manusia dan pose saat pelatihan. Teknik ini melatih *classification head* agar tangguh mengenali konten murni dari konteks global ketika pose tidak terdeteksi (seperti pada ilustrasi 2D/anime atau gambar tanpa manusia).
6. **Feature fusion**: seluruh fitur dipadukan (2.626 dimensi) melalui *Gated Feature Fusion* menuju *Classification Head* (Dense 512 + BN + ReLU + Dropout, Dense 256 + ReLU + Dropout, Dense 3 Softmax).

| Pipeline Aktif | Kondisi Input |
| --- | --- |
| `global+human+pose` | Manusia dan pose terdeteksi secara valid |
| `global+human` | Manusia terdeteksi, pose tubuh tidak lengkap/tidak terdeteksi |
| `global_fallback` | Tidak ada manusia terdeteksi (lanskap, objek, atau ilustrasi non-humanoid) |

### Preprocessing & Precompute Feature Caching

- **Preprocessing Terintegrasi**: `DatasetLoader` dan `ImagePredictor` memasok tensor RGB dalam rentang `[0, 1]`. Arsitektur model memasukkan lapisan `Rescaling` (`scale=2.0, offset=-1.0`) yang mengubahnya menjadi `[-1, 1]` langsung di dalam file `.keras`.
- **Appearance-Only Augmentation**: Augmentasi gambar difokuskan pada domain pencahayaan dan warna (`RandomContrast`, `RandomBrightness`, `random_hue`, `random_saturation`, `random_grayscale`). Transformasi geometris rotasi dan pembalikan vertikal dihilangkan agar koordinat pose dan *bounding box* tetap sinkron 100%.
- **High-Speed Offline Feature Caching**: Fitur MediaPipe (crop, landmark, relasi) dapat diekstrak sekali di awal dan disimpan ke `features_cache/{split}_features.npz`. Ini mempercepat pelatihan **10x hingga 20x** serta mengeliminasi beban komputasi CPU berlebih.

---

## Prasyarat dan Instalasi

Gunakan Python 3.9 atau lebih baru (direkomendasikan Python 3.10–3.12). Jalankan perintah dari direktori utama proyek:

```powershell
cd D:\skripsi
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika PowerShell menolak aktivasi skrip, jalankan perintah ini sekali pada sesi terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Verifikasi instalasi dan integritas pipeline multi-input:

```powershell
python test_pipeline.py
```

---

## Struktur Dataset

Alur utama proyek memakai struktur tiga *split* pada `dataset_large/`:

```text
dataset_large/
├── train/
│   ├── Safe/
│   ├── Violence/
│   └── NSFW/
├── validation/
│   ├── Safe/
│   ├── Violence/
│   └── NSFW/
└── test/
    ├── Safe/
    ├── Violence/
    └── NSFW/
```

Nama folder kelas harus persis `Safe`, `Violence`, dan `NSFW`.

---

## Alur Kerja Pelatihan yang Direkomendasikan (End-to-End)

### Langkah 1: Uji Integritas Pipeline
```powershell
python test_pipeline.py
```

### Langkah 2: Audit Kualitas Dataset
Periksa gambar rusak, duplikasi byte-identik, *near-duplicate*, dan kebocoran antar-split:
```powershell
python audit_dataset.py --dataset_dir dataset_large > dataset_audit.json
```

### Langkah 3: Karantina Duplikasi (Opsional jika ada data duplikat)
```powershell
# Uji coba karantina tanpa mengubah file:
python quarantine_duplicates.py --dataset-dir dataset_large

# Eksekusi karantina (file dipindah ke dataset_large_excluded_duplicates/):
python quarantine_duplicates.py --dataset-dir dataset_large --execute
```

### Langkah 4: Pra-Ekstraksi Cache Fitur MediaPipe (Sangat Disarankan)
Ekstraksi fitur MediaPipe satu kali ke folder `features_cache/` untuk mempercepat training:
```powershell
python precompute_cache.py --dataset_dir dataset_large
```

### Langkah 5: Pelatihan Model Dua Fase (Two-Phase Training)
```powershell
python src/train.py --dataset_dir dataset_large --batch_size 32 --epochs 12 --fine_tune_epochs 10
```
- **Fase 1**: Membekukan backbone MobileNetV2 dan melatih *fusion head* ($lr = 1\times 10^{-4}$).
- **Fase 2**: Membuka 30 layer konvolusi teratas backbone dengan learning rate rendah ($lr = 1\times 10^{-5}$) dan tetap membekukan BatchNorm.
- **Pemilihan Checkpoint Otomatis**: Sistem membandingkan akurasi validasi terbaik antara Fase 1 dan Fase 2, lalu menyimpan checkpoint terbaik sebagai `models/final_model.keras`.

Hasil pelatihan:
- `models/best_model_phase1.keras`
- `models/best_model_phase2.keras`
- `models/final_model.keras`
- `models/training_history.csv`
- `models/phase_comparison.csv`
- `models/accuracy_curve.png`
- `models/loss_curve.png`

### Langkah 6: Evaluasi Model Menyeluruh
```powershell
python src/evaluate.py --model_path models/final_model.keras --dataset_dir dataset_large
```
Menghasilkan metrik akurasi, presisi, recall, F1-score, *confusion matrix*, kurva ROC (One-vs-Rest), laporan Excel, serta visualisasi sampel salah klasifikasi di `models/evaluation/`.

### Langkah 7: Eksperimen Ambang Batas Keputusan (*Threshold Tuning*)
```powershell
python run_threshold_experiment.py --model_path models/final_model.keras --dataset_dir dataset_large
```
Menghasilkan analisis kompromi *Precision vs Recall* pada berbagai ambang kepercayaan di `models/threshold_sweep.csv`.

---

## Menjalankan Aplikasi

Aplikasi otomatis memuat `models/final_model.keras`.

### 1. Aplikasi Desktop GUI (CustomTkinter)
Klik dua kali `run_desktop_app.bat`, atau jalankan:
```powershell
python app_container.py
```
atau GUI desktop native:
```powershell
python desktop_app.py
```

### 2. Dashboard Web Streamlit
```powershell
python -m streamlit run streamlit_app.py
```
Menyediakan fitur unggah gambar interaktif, probabilitas kelas, informasi pipeline aktif, deteksi landmark, dan visualisasi Grad-CAM.

### 3. REST API Flask
```powershell
python api/app.py
```
cd d:\skripsi
.venv\Scripts\Activate.ps1
python api/app.py
```
Tersedia endpoint:
- `GET /health` : Status layanan dan model.
- `GET /classes` : Daftar kelas terdaftar.
- `GET /model_info` : Metadata arsitektur model.
- `POST /predict` : Inferensi gambar via multipart `file`.

Contoh pengujian API via curl:
```powershell
curl.exe -X POST http://127.0.0.1:5000/predict -F "file=@sample.jpg"
```

---

## Struktur Direktori Utama

```text
├── src/
│   ├── config.py            # Konfigurasi parameter, dimensi, dan ambang
│   ├── dataset.py           # Loader dataset, caching .npz, dan augmentasi
│   ├── human_analyzer.py    # MediaPipe pose, crop manusia, dan geometri spasial
│   ├── model.py             # Arsitektur Multi-Feature MobileNetV2 + Modality Dropout
│   ├── train.py             # Pelatihan dua fase & pemilihan checkpoint terbaik
│   ├── evaluate.py          # Evaluasi komprehensif, confusion matrix, ROC
│   ├── evaluate_bias.py     # Pengujian bias visual & jalan pintas warna merah
│   ├── predict.py           # Engine inferensi gambar tunggal & folder
│   ├── thresholds.py        # Algoritma sweeping ambang batas kepercayaan
│   ├── decision_utils.py    # Perhitungan margin, entropi, dan status REVIEW
│   └── utils.py             # Grad-CAM heatmap, visualisasi, dan logging
├── api/app.py               # REST API Flask
├── desktop_app.py           # Antarmuka Desktop Modern CustomTkinter
├── streamlit_app.py         # Dashboard Web Interaktif
├── precompute_cache.py      # Utilitas pra-ekstraksi fitur ke disk (.npz)
├── audit_dataset.py         # Audit kualitas dataset dan pencegahan kebocoran
├── quarantine_duplicates.py # Karantina file duplikat byte-identik
├── run_threshold_experiment.py # Eksperimen pemilihan ambang batas optimal
└── test_pipeline.py         # Uji sanity instalasi dan alur inferensi model
```
