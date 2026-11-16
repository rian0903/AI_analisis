# 🛡️ DOKUMEN KOMPREHENSIF SKRIPSI: RINGKASAN, ARSITEKTUR, DAN PERHITUNGAN LENGKAP SISTEM

> **Judul Skripsi:** Klasifikasi Gambar Postingan Internet Menggunakan Arsitektur MobileNetV2 (Multi-Feature Fusion & Grad-CAM)  
> **Penyusun:** Nanda Riansyah (NPM: 235520110108)  
> **Program Studi / Institusi:** Teknik Informatika — Universitas Almuslim  
> **Repositori Proyek:** `D:\skripsi`  
> **Format Dokumen:** Acuan Teknis Lengkap, Formula Matematis, dan Panduan Sidang  

---

## DAFTAR ISI

1. [Analisis Fundamental 5W + 1H](#1-analisis-fundamental-5w--1h)
2. [Arsitektur Sistem & Alur Multi-Feature Fusion Terkini](#2-arsitektur-sistem--alur-multi-feature-fusion-terkini)
3. [Rincian Dimensi Vektor & Parameter Komputasi](#3-rincian-dimensi-vektor--parameter-komputasi)
4. [Mekanisme Fallback Routing & Modality Conditioning](#4-mekanisme-fallback-routing--modality-conditioning)
5. [Strategi Rekayasa & Penyelesaian 4 Masalah Kritis (Bab 3 & Bab 4 Skripsi)](#5-strategi-rekayasa--penyelesaian-4-masalah-kritis-bab-3--bab-4-skripsi)
   - [5.1 Penyelarasan Geometri Citra & Pose (Appearance-Only Augmentation)](#51-penyelarasan-geometri-citra--pose-appearance-only-augmentation)
   - [5.2 Akselerasi Komputasi Pelatihan (Offline Feature Caching)](#52-akselerasi-komputasi-pelatihan-offline-feature-caching)
   - [5.3 Penanganan Domain Gap Karakter Anime/Ilustrasi via Modality Dropout](#53-penanganan-domain-gap-karakter-animeilustrasi-via-modality-dropout)
   - [5.4 Kalibrasi Keputusan & Pembobotan Kelas Seimbang (Inference Thresholding)](#54-kalibrasi-keputusan--pembobotan-kelas-seimbang-inference-thresholding)
6. [Strategi Pelatihan Dua Fase (Two-Phase Training) & Safe Checkpoint Selection](#6-strategi-pelatihan-dua-fase-two-phase-training--safe-checkpoint-selection)
7. [Formulasi Matematis & Perhitungan Lengkap Metrik Evaluasi](#7-formulasi-matematis--perhitungan-lengkap-metrik-evaluasi)
   - [7.1 Tabel Komparasi Hasil Evaluasi (Sebelum vs Sesudah Perbaikan)](#a-tabel-komparasi-hasil-evaluasi-sebelum-vs-sesudah-perbaikan)
   - [7.2 Data Aktual Matriks Konfusi (Confusion Matrix)](#b-data-aktual-matriks-konfusi-confusion-matrix)
   - [7.3 Perhitungan Akurasi Keseluruhan (Overall Accuracy)](#c-perhitungan-akurasi-keseluruhan-overall-accuracy)
   - [7.4 Perhitungan Rinci per Kelas One-vs-Rest (Safe, Violence, NSFW)](#d-perhitungan-rinci-per-kelas-one-vs-rest-untuk-sidang-skripsi)
   - [7.5 Perhitungan Rata-Rata Makro (Macro-Averaging)](#e-perhitungan-rata-rata-makro-macro-averaging)
   - [7.6 Hasil Pelatihan Dua Fase (Phase Comparison)](#f-hasil-pelatihan-dua-fase-phase-comparison)
   - [7.7 Hasil Eksperimen Ambang Kepercayaan (Threshold Sweeping)](#g-hasil-eksperimen-ambang-kepercayaan-decision-threshold-sweeping)
8. [Perhitungan Loss & Label Smoothing Cross-Entropy](#8-perhitungan-loss--label-smoothing-cross-entropy)
9. [Formulasi Grad-CAM (Explainable AI)](#9-formulasi-grad-cam-explainable-ai)
10. [Struktur Direktori Codebase & Komponen Modul](#10-struktur-direktori-codebase--komponen-modul)
11. [Panduan Operasional & Demo Sistem](#11-panduan-operasional--demo-sistem)
12. [Bank Tanya-Jawab Kritis untuk Sidang Skripsi](#12-bank-tanya-jawab-kritis-untuk-sidang-skripsi)

---

## 1. ANALISIS FUNDAMENTAL 5W + 1H

### What (Apa yang Dibangun?)
Sistem moderasi dan deteksi konten visual otomatis berbasis *Deep Learning* (*Computer Vision*) yang mengklasifikasikan postingan gambar digital ke dalam 3 kelas *mutually-exclusive*:
- **Safe (Label 0):** Gambar aman untuk segala usia (pemandangan, keluarga, hewan, makanan, aktivitas olahraga wajar).
- **Violence (Label 1):** Aksi kekerasan fisik, senjata tajam/api, penyerangan fisik, luka berdarah, ledakan.
- **NSFW (Label 2):** *Not Safe for Work* (konten dewasa, pornografi, ketelanjangan, bagian tubuh sensitif).

Model dibangun menggunakan arsitektur **MobileNetV2** yang diperkuat dengan inovasi **Multi-Feature Fusion** (fitur visual global, tampilan manusia hasil *crop*, estimasi postur kerangka tubuh, geometri spasial antar-orang, dan *Modality Dropout*) serta **Grad-CAM** (*Explainable AI*).

### Why (Mengapa Sistem Ini Dibuat?)
1. **Penyaringan Konten Masif di Internet:** Meningkatnya peredaran konten kekerasan dan materi pornografi di media sosial yang membahayakan anak di bawah umur serta memerlukan filter otomatis berkecepatan tinggi.
2. **Menyelesaikan Masalah *Shortcut Learning* (Bias Warna):** Model CNN konvensional yang hanya melihat gambar utuh sering mengambil jalan pintas dengan mengasosiasikan warna merah dengan darah (*Violence*). Akibatnya, gambar normal seperti gaun merah, mobil merah, atau bunga mawar sering salah terdeteksi sebagai kekerasan. Pendekatan *multi-feature* memverifikasi konteks subjek manusia dan postur tubuh untuk memutus bias ini.
3. **Membatasi Ketergantungan Modalitas Tunggal:** Menjamin sistem tetap akurat baik pada foto nyata manusia maupun pada konten non-fotorealistik (ilustrasi 2D/anime) di mana detektor pose biologis mengalami limitasi deteksi.

### Who (Siapa Subjek & Target Penggunanya?)
- **Pengembang:** Nanda Riansyah (Universitas Almuslim).
- **Target Pengguna:** Moderator konten platform media sosial, pengelola forum web, penyedia layanan penyimpanan awan (*cloud storage*), orang tua (*parental control*), serta instansi pemeriksa kepatuhan konten digital.

### Where (Di Mana Sistem Dapat Digunakan?)
Sistem dirancang modular (*multi-interface*):
- **Server Cloud/On-Premise:** Melalui layanan REST API [api/app.py](file:///D:/skripsi/api/app.py) berbasis Flask.
- **Aplikasi Web Interaktif:** Melalui dashboard [streamlit_app.py](file:///D:/skripsi/streamlit_app.py) untuk pengujian publik/browser.
- **Aplikasi Komputer Desktop:** Melalui GUI modern [desktop_app.py](file:///D:/skripsi/desktop_app.py) berbasis CustomTkinter untuk penggunaan lokal *offline*.

### When (Kapan Sistem Bekerja?)
- **Real-Time Inference:** Memproses gambar tunggal dengan latensi sangat rendah (~35–50 milidetik per gambar).
- **Batch Processing:** Memproses audit folder ribuan gambar secara terjadwal atau saat proses unggahan massal ke server.

### How (Bagaimana Cara Kerjanya?)
Sistem mengekstraksi representasi dari 4 cabang secara simultan:
1. Konteks visual global via MobileNetV2 (1.280 dimensi).
2. Deteksi subjek manusia dengan *padding* 15% via MobileNetV2 (1.280 dimensi).
3. 12 titik sendi postur tubuh MediaPipe Pose (36 dimensi).
4. Relasi geometri spasial antar manusia untuk hingga 3 orang (18 dimensi).
5. Data dipadukan melalui *Gated Feature Fusion* berpelindung *Modality Dropout* (2.626 dimensi) menuju *Classification Head* (Dense + BN + ReLU + Dropout + Softmax). Keputusan klasifikasi kemudian divisualisasikan menggunakan peta panas *Grad-CAM*.

---

## 2. ARSITEKTUR SISTEM & ALUR MULTI-FEATURE FUSION TERKINI

Diagram alir lengkap pemrosesan citra dari input hingga output:

```
                          CITRA INPUT (Ukuran Variabel)
                                       │
                                       ▼
                     PREPROCESSING: Resize ke (224, 224, 3)
                            Normalisasi Nilai [0, 1]
                                       │
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
     CABANG 1: GLOBAL                                     CABANG DETEKSI MANUSIA
   MobileNetV2 (Pre-trained)                             MediaPipe Pose Landmarker
   Global Average Pooling (GAP)                                   │
            │                                             Ada manusia terdeteksi?
            │                                             ├── YA:
            │                                             │   ├─► Bounding Box + 15% Padding
            │                                             │   │   Crop & Resize (224, 224)
            │                                             │   │   MobileNetV2 Appearance (GAP)
            │                                             │   │   Multiply([GAP, has_human])
            │                                             │   │   Modality Dropout (rate=0.15)
            │                                             │   │   ──► CABANG 2: HUMAN CROP
            │                                             │   │
            │                                             │   ├─► 12 Titik Kunci Kerangka (x, y, vis)
            │                                             │   │   Dense(64) + Multiply([Dense, has_pose])
            │                                             │   │   Modality Dropout (rate=0.15)
            │                                             │   │   ──► CABANG 3: POSE LANDMARKS
            │                                             │   │
            │                                             │   └─► Kalkulasi Geometri Spasial Antar-Orang
            │                                             │       ──► CABANG 4: SPATIAL RELATIONS
            │                                             │
            │                                             └── TIDAK:
            │                                                 Nol-kan Vektor Cabang 2, 3, dan 4
            │                                                 (Case C: Global Fallback)
            │                                                     │
            └──────────────────────────┬──────────────────────────┘
                                       ▼
                           GATED FEATURE FUSION LAYER
                    Penggabungan 4 Vektor + 2 Gating Flags
                               Total = 2.626 Dimensi
                                       │
                                       ▼
                              CLASSIFICATION HEAD
               Dense(512, ReLU) ──► BatchNormalization ──► Dropout(0.40)
                                       │
                                       ▼
                        Dense(256, ReLU) ──► Dropout(0.30)
                                       │
                                       ▼
                       Dense(3, Softmax Activation)
                                       │
                                       ▼
                 PROBABILITAS KELAS: [ P(Safe), P(Violence), P(NSFW) ]
                                       │
                                       ▼
                    EXPLAINABLE AI: Peta Panas Grad-CAM
```

---

## 3. RINCIAN DIMENSI VEKTOR & PARAMETER KOMPUTASI

### A. Rincian Dimensi Vektor Peleburan (Feature Fusion)

Total dimensi vektor yang dihasilkan sebelum masuk ke *head classifier* adalah **2.626 dimensi**:

1. **Vektor Global Image ($V_{\text{global}}$): 1.280 dimensi**
   - Output layer konvolusi terakhir MobileNetV2: $(7 \times 7 \times 1280)$.
   - Diterapkan *Global Average Pooling 2D* (GAP):
     $$\text{GAP}(A) = \frac{1}{7 \times 7} \sum_{i=1}^7 \sum_{j=1}^7 A_{i, j, k} \quad \forall k \in [1, 1280] \implies \mathbb{R}^{1280}$$
2. **Vektor Human Appearance ($V_{\text{human}}$): 1.280 dimensi**
   - Potongan area manusia dengan bantalan 15% (*15% padding*) di-resize ke $(224, 224, 3)$.
   - Diekstraksi melalui MobileNetV2 + GAP $\implies \mathbb{R}^{1280}$, digating dengan `has_human` dan dilindungi oleh *Modality Dropout* ($p=0.15$).
3. **Vektor Pose & Spatial Relations ($V_{\text{pose\_rel}}$): 64 dimensi**
   - **Landmark Pose (36 dimensi):** 12 titik kunci utama (Hidung, Bahu Kiri/Kanan, Siku Kiri/Kanan, Pergelangan Kiri/Kanan, Pinggul Kiri/Kanan, Lutut Kiri/Kanan, Pergelangan Kaki Kiri).
     $$\text{Dimensi} = 12 \text{ titik} \times 3 \text{ komponen } (x, y, \text{visibility}) = 36$$
   - **Relasi Spasial Antar-Manusia (18 dimensi):** Untuk hingga $N=3$ subjek manusia, terdapat $\binom{3}{2} = 3$ pasangan relasi:
     $$\text{Fitur} = [\text{Jarak Euclidean Relatif}, \text{IoU Overlap}, \Delta x_{\text{rel}}]$$
     $$\text{Dimensi} = 3 \text{ pasangan} \times 2 \text{ arah} \times 3 \text{ komponen} = 18$$
   - **Proyeksi Dense Terpadu:**
     $$V_{\text{raw\_pose}} = [36 + 18] = 54 \text{ dimensi} \xrightarrow{\text{Dense}(64, \text{ReLU}) + \text{Modality Dropout}} \mathbb{R}^{64}$$
4. **Gating Flags ($V_{\text{gate}}$): 2 dimensi**
   - Indikator numerik $[0.0, 1.0]$:
     - `has_human`: $1.0$ jika manusia terdeteksi, $0.0$ jika tidak ada.
     - `has_pose`: $1.0$ jika kerangka sendi terestimasi, $0.0$ jika tidak ada.

$$\text{Total Dimensi Fusi} = 1280 + 1280 + 64 + 1 + 1 = 2.626 \text{ dimensi}$$

### B. Perhitungan Jumlah Parameter Model

| Layer / Komponen | Bentuk Input | Bentuk Output | Formula Perhitungan Parameter | Jumlah Parameter |
| :--- | :---: | :---: | :--- | :---: |
| **MobileNetV2 Backbone** | $(224, 224, 3)$ | $(7, 7, 1280)$ | Konvolusi Separable & Inverted Residuals | 2.257.984 |
| **Pose Dense 64** | 54 | 64 | $(54 \times 64) + 64$ | 3.520 |
| **Dense 1 (Fusion)** | 2.626 | 512 | $(2626 \times 512) + 512$ | 1.345.024 |
| **Batch Normalization 1** | 512 | 512 | $4 \times 512$ $(\gamma, \beta, \mu, \sigma^2)$ | 2.048 |
| **Dense 2** | 512 | 256 | $(512 \times 256) + 256$ | 131.328 |
| **Dense Output (Softmax)**| 256 | 3 | $(256 \times 3) + 3$ | 771 |
| **TOTAL KESELURUHAN** | — | — | — | **3.740.675 Parameter** |

*Catatan Ilmiah:* Bobot MobileNetV2 digunakan bersama (*weight sharing*) antara cabang global dan cabang potongan manusia, sehingga model tidak membutuhkan dua backbone terpisah dan konsumsi memori GPU/RAM tetap sangat hemat.

---

## 4. MEKANISME FALLBACK ROUTING & MODALITY CONDITIONING

Sistem secara dinamis mengalihkan mode inferensi bergantung pada ketersediaan subjek pada citra:

```
[Inference Routing Logic]
                ┌──────────────────────────────────────┐
                │        HumanAnalyzer Mengevaluasi    │
                └──────────────────┬───────────────────┘
                                   │
              ┌────────────────────┴────────────────────┐
              ▼                                         ▼
   Manusia Terdeteksi? (Ya)                   Manusia Terdeteksi? (Tidak)
              │                                         │
     ┌────────┴────────┐                                │
     ▼                 ▼                                │
Pose Sukses?      Pose Gagal?                           │
(Ya)              (Tidak)                               │
     │                 │                                │
     ▼                 ▼                                ▼
  [KASUS A]         [KASUS B]                        [KASUS C]
global+human+pose  global+human                  global_fallback
has_human = 1.0   has_human = 1.0               has_human = 0.0
has_pose  = 1.0   has_pose  = 0.0               has_pose  = 0.0
Vektor Pose Aktif Vektor Pose Nol               Crop & Pose Nol
```

---

## 5. STRATEGI REKAYASA & PENYELESAIAN 4 MASALAH KRITIS (BAB 3 & BAB 4 SKRIPSI)

Bagian ini merupakan sumbangan metodologis dan rekayasa perangkat lunak utama yang wajib dipahami untuk penulisan Bab 3 (Metodologi) dan Bab 4 (Hasil dan Pembahasan) serta pembelaan sidang skripsi:

### 5.1 Penyelarasan Geometri Citra & Pose (Appearance-Only Augmentation)
- **Permasalahan Ilmiah:** Pada augmentasi konvensional, rotasi acak ($\pm 10\%$) dan pembalikan citra (`RandomFlip(mode="horizontal_and_vertical")`) mengubah letak piksel secara geometris. Namun, vektor pose $\vec{P} = [x_1, y_1, \dots, x_{12}, y_{12}]$ diekstrak dari citra asli sebelum augmentasi. Ketika citra dibalik secara horizontal atau vertikal, koordinat sendi kerangka menjadi bertentangan dengan gambar visualnya. Lebih buruk lagi, pembalikan vertikal menciptakan tubuh manusia terbalik yang melanggar distribusi alami citra.
- **Solusi Rekayasa:** Menerapkan **Appearance-Only Data Augmentation**:
  - Membatasi augmentasi pada domain fotometrik: kontras acak ($\pm 20\%$), kecerahan acak ($\pm 20\%$), pergeseran saturasi/hue, serta 20% probabilitas konversi *grayscale*.
  - Menghilangkan rotasi dan *flip* geometris.
  - **Hasil Ilmiah:** Koordinat spasial landmark dan crop manusia tetap **100% konsisten dan valid**, sementara model tetap berhasil memutus ketergantungan jalan pintas warna merah (*red-color shortcut learning*).

### 5.2 Akselerasi Komputasi Pelatihan (Offline Feature Caching)
- **Permasalahan Ilmiah:** Ekstraksi MediaPipe di dalam pipeline dinamis `tf.py_function` berjalan berulang-ulang di setiap epoch pada CPU. Untuk 4.193 gambar latih/validasi selama 22 epoch, sistem mengeksekusi lebih dari **92.000 kali inferensi MediaPipe CPU**. Hal ini menimbulkan *thread lock* (GIL) dan memperlambat waktu latih menjadi ~105 menit pada CPU.
- **Solusi Rekayasa:** Mengimplementasikan modul pra-ekstraksi satu kali (*offline caching*) melalui [precompute_cache.py](file:///D:/skripsi/precompute_cache.py):
  $$\text{Kompleksitas Asli: } \mathcal{O}(N \times E) \quad \longrightarrow \quad \text{Kompleksitas Caching: } \mathcal{O}(N) + \mathcal{O}(E \times \text{batch})$$
  Seluruh representasi (`global_images`, `human_crops`, `pose_rel_vectors`, `has_humans`, `has_poses`) disimpan ke dalam arsip terkompresi `.npz` (`features_cache/`).
  - **Hasil Ilmiah:** Mengeliminasi 100% bottleneck I/O dan MediaPipe selama pelatihan; proses pelatihan menjadi **10x–20x lebih cepat** (turun dari ~105 menit menjadi 5–10 menit).

### 5.3 Penanganan Domain Gap Karakter Anime/Ilustrasi via Modality Dropout
- **Permasalahan Ilmiah:** Dataset terdiri atas 50% foto nyata dan 50% karakter ilustrasi 2D/anime. MediaPipe Pose Landmarker dilatih murni pada proporsi fotorealistik manusia nyata, sehingga pada gambar anime tingkat kegagalan deteksi pose sangat tinggi. Akibatnya, gambar anime hampir selalu memicu `global_fallback` (vektor cabang human dan pose bernilai nol). Jika model terlalu bergantung pada cabang pose saat ada manusia, model akan bingung ketika mengklasifikasikan anime.
- **Solusi Rekayasa:** Menyisipkan layer **Modality Dropout (Branch Dropout)** pada cabang manusia dan pose:
  $$\vec{h}_{\text{drop}} = \vec{h}_{\text{human}} \odot \mathbf{m}_h, \quad \mathbf{m}_h \sim \text{Bernoulli}(1 - p_{\text{drop}}), \quad p_{\text{drop}} = 0.15$$
  $$\vec{p}_{\text{drop}} = \vec{p}_{\text{pose}} \odot \mathbf{m}_p, \quad \mathbf{m}_p \sim \text{Bernoulli}(1 - p_{\text{drop}}), \quad p_{\text{drop}} = 0.15$$
  Dengan mengimplementasikan `Dropout(0.15, noise_shape=(None, 1))`, seluruh vektor cabang (1.280 dimensi atau 64 dimensi) secara terstruktur dinolkan sekaligus sebesar 15% selama pelatihan.
  - **Hasil Ilmiah:** Memaksa *classification head* belajar mengekstraksi informasi semantik murni dari konteks global MobileNetV2, sehingga performa klasifikasi pada gambar anime tetap tinggi dan stabil meskipun cabang pose tidak aktif.

### 5.4 Kalibrasi Keputusan & Pembobotan Kelas Seimbang (Inference Thresholding)
- **Permasalahan Ilmiah:** Pengali manual bobot kelas ($1.25\times$ untuk Violence dan $1.55\times$ untuk NSFW) merusak batas keputusan (*decision boundary*), menyebabkan model paranoid dan menjatuhkan recall kelas `Safe` ke angka **61.6%** (38.4% gambar normal salah dituduh berbahaya).
- **Solusi Rekayasa:**
  1. Mengembalikan bobot pelatihan ke **Balanced Class Weights standar**:
     $$W_j = \frac{N_{\text{total}}}{C \times N_j}$$
  2. Memindahkan kompromi *Precision vs Recall* dari level fungsi loss ke level **Inference Thresholding** ([src/thresholds.py](file:///D:/skripsi/src/thresholds.py)):
     - Menetapkan ambang kepercayaan dinamis ($t \in [0.30, 0.90]$).
     - Menghitung entropi prediksi Shannon:
       $$H(y) = -\sum_{c=1}^3 P(c) \log P(c)$$
     - Jika $P(\text{top\_1}) < 0.60$ atau margin antara kelas tertinggi dan runner-up $< 0.05$ atau entropi ternormalisasi $\ge 0.90$, gambar diberi status **`REVIEW`** untuk ditinjau oleh manusia, bukan langsung divonis salah.

---

## 6. STRATEGI PELATIHAN DUA FASE (TWO-PHASE TRAINING) & SAFE CHECKPOINT SELECTION

Untuk memaksimalkan performa *Transfer Learning*, proses pelatihan dibagi menjadi 2 fase:

### Fase 1: Transfer Learning (Backbone Dibekukan)
- **Status Backbone:** Seluruh layer MobileNetV2 dikunci (`trainable = False`).
- **Objektif:** Melatih bobot awal pada *Classification Head* (Dense 512, Dense 256, Dense 3) agar selaras dengan representasi ImageNet tanpa merusak fitur konvolusi dasar.
- **Learning Rate:** $\eta = 1 \times 10^{-4}$ (Adam Optimizer).
- **Epochs:** 12 epoch dengan *EarlyStopping* (patience = 7 terhadap `val_loss`).
- **Checkpoint:** Disimpan sebagai `models/best_model_phase1.keras` berdasarkan akurasi validasi terbaik.

### Fase 2: Fine-Tuning (Penyesuaian Layer Atas)
- **Status Backbone:** 30 layer konvolusi teratas dibuka kuncinya (`trainable = True`).
- **Pengecualian Kritis:** Seluruh layer `BatchNormalization` tetap dibekukan (`layer.trainable = False`) agar statistik running mean dan variance ImageNet tidak rusak.
- **Objektif:** Menyesuaikan filter konvolusi tingkat tinggi agar mengenali tekstur spesifik luka, senjata tajam, atau ketelanjangan.
- **Learning Rate:** $\eta = 1 \times 10^{-5}$ (sangat kecil agar pembaruan bobot stabil).
- **Epochs:** 10 epoch dengan *EarlyStopping* (patience = 5).
- **Checkpoint:** Disimpan sebagai `models/best_model_phase2.keras`.

### Mekanisme Safe Checkpoint Selection
Sistem membandingkan akurasi validasi puncak antara Fase 1 ($Acc_{\text{Phase1}}$) dan Fase 2 ($Acc_{\text{Phase2}}$):
$$\text{Final Model} = \begin{cases} \text{Checkpoint Phase 2}, & \text{jika } Acc_{\text{Phase2}} \ge Acc_{\text{Phase1}} \\ \text{Checkpoint Phase 1}, & \text{jika } Acc_{\text{Phase1}} > Acc_{\text{Phase2}} \end{cases}$$
Ini menjamin bahwa `models/final_model.keras` selalu merupakan model berperforma tertinggi dan tidak terdegradasi akibat *overfitting* pada Fase 2.

---

## 7. FORMULASI MATEMATIS & PERHITUNGAN LENGKAP METRIK EVALUASI

### A. Tabel Komparasi Hasil Evaluasi (Sebelum vs Sesudah Perbaikan)
Pengujian dievaluasi pada dataset uji independen yang sama ([dataset_large/test/](file:///D:/skripsi/dataset_large/test/), total 744 citra) dengan metrik yang tercatat resmi di [logs/evaluation.log](file:///D:/skripsi/logs/evaluation.log) dan [models/evaluation_metrics.xlsx](file:///D:/skripsi/models/evaluation_metrics.xlsx):

| Metrik Evaluasi | Model Lama (Sebelum Perbaikan) | Model Baru (Setelah Perbaikan) | Peningkatan Absolut | Catatan Analisis |
| :--- | :---: | :---: | :---: | :--- |
| **Akurasi Keseluruhan (Accuracy)** | **73,20%** | **82,93%** | **+9,73%** | Peningkatan signifikan pada data campuran foto & anime |
| **Balanced Accuracy** | 73,20% | **83,00%** | **+9,80%** | Distribusi kemampuan tebak merata di semua kelas |
| **Macro Precision** | 74,04% | **82,90%** | **+8,86%** | Tingkat ketepatan tebakan meningkat tajam |
| **Macro Recall** | 73,20% | **83,00%** | **+9,80%** | Daya tangkap model terhadap kasus berbahaya meningkat |
| **Macro F1-Score** | **72,34%** | **82,89%** | **+10,55%** | Rata-rata harmonik keadilan performa melonjak tinggi |
| **Macro ROC-AUC** | 90,30% | **95,15%** | **+4,85%** | Kemampuan pemisahan distribusi probabilitas sangat prima |
| **Total Citra Salah Klasifikasi** | **201 citra** salah | **127 citra** salah | **-74 citra (-36,8%)** | Lebih dari sepertiga kesalahan lama berhasil dipangkas |

---

### B. Data Aktual Matriks Konfusi (Confusion Matrix)
Berdasarkan data empiris pada [models/confusion_matrix.csv](file:///D:/skripsi/models/confusion_matrix.csv):

| Kelas Aktual \ Prediksi | Prediksi: Safe | Prediksi: Violence | Prediksi: NSFW | **Total Aktual ($N_i$)** |
| :--- | :---: | :---: | :---: | :---: |
| **Aktual: Safe** | **190 (TP)** | 50 | 10 | **250** |
| **Aktual: Violence** | 34 | **198 (TP)** | 17 | **249** |
| **Aktual: NSFW** | 8 | 8 | **229 (TP)** | **245** |
| **Total Prediksi per Kolom** | **232** | **256** | **256** | **744** |

---

### C. Perhitungan Akurasi Keseluruhan (Overall Accuracy)

$$\text{Accuracy} = \frac{\sum \text{Prediksi Benar}}{\text{Total Sampel Uji}} = \frac{TP_{\text{Safe}} + TP_{\text{Violence}} + TP_{\text{NSFW}}}{N}$$

$$\text{Perhitungan:} \quad \text{Accuracy} = \frac{190 + 198 + 229}{744} = \frac{617}{744} \approx \mathbf{0,82929 \ (82,93\%)}$$

---

### D. Perhitungan Rinci per Kelas (One-vs-Rest) untuk Sidang Skripsi

#### 1. Kelas Safe (Aman)
- **True Positive (TP):** Gambar Safe diprediksi Safe = **190**
- **False Positive (FP):** Gambar non-Safe salah diprediksi Safe = $34 (\text{Violence}) + 8 (\text{NSFW}) = \mathbf{42}$
- **False Negative (FN):** Gambar Safe salah diprediksi = $50 (\text{Violence}) + 10 (\text{NSFW}) = \mathbf{60}$
- **True Negative (TN):** $744 - (190 + 42 + 60) = \mathbf{452}$

$$\text{Precision}_{\text{Safe}} = \frac{TP}{TP + FP} = \frac{190}{190 + 42} = \frac{190}{232} \approx \mathbf{0,81897 \ (81,90\%)}$$

$$\text{Recall}_{\text{Safe}} = \frac{TP}{TP + FN} = \frac{190}{190 + 60} = \frac{190}{250} = \mathbf{0,76000 \ (76,00\%)}$$

$$\text{F1-Score}_{\text{Safe}} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \times \frac{0,81897 \times 0,76000}{0,81897 + 0,76000} = \frac{1,24483}{1,57897} \approx \mathbf{0,78838 \ (78,84\%)}$$

$$\text{Specificity}_{\text{Safe}} = \frac{TN}{TN + FP} = \frac{452}{452 + 42} = \frac{452}{494} \approx \mathbf{0,91498 \ (91,50\%)}$$

*(Catatan:* Recall Safe naik drastis dari **61,60% ke 76,00%**, membuktikan bahwa penghapusan bobot manual paranoid berhasil memulihkan hak konten wajar untuk tidak terblokir salah).

---

#### 2. Kelas Violence (Kekerasan)
- **True Positive (TP):** Gambar Violence diprediksi Violence = **198**
- **False Positive (FP):** Gambar non-Violence diprediksi Violence = $50 (\text{Safe}) + 8 (\text{NSFW}) = \mathbf{58}$
- **False Negative (FN):** Gambar Violence salah diprediksi = $34 (\text{Safe}) + 17 (\text{NSFW}) = \mathbf{51}$
- **True Negative (TN):** $744 - (198 + 58 + 51) = \mathbf{437}$

$$\text{Precision}_{\text{Violence}} = \frac{TP}{TP + FP} = \frac{198}{198 + 58} = \frac{198}{256} \approx \mathbf{0,77344 \ (77,34\%)}$$

$$\text{Recall}_{\text{Violence}} = \frac{TP}{TP + FN} = \frac{198}{198 + 51} = \frac{198}{249} \approx \mathbf{0,79518 \ (79,52\%)}$$

$$\text{F1-Score}_{\text{Violence}} = 2 \times \frac{0,77344 \times 0,79518}{0,77344 + 0,79518} = \frac{1,23006}{1,56862} \approx \mathbf{0,78417 \ (78,42\%)}$$

$$\text{Specificity}_{\text{Violence}} = \frac{TN}{TN + FP} = \frac{437}{437 + 58} = \frac{437}{495} \approx \mathbf{0,88283 \ (88,28\%)}$$

*(Catatan:* Recall Violence melesat naik dari **60,40% ke 79,52% (+19,12%)**, membuktikan bahwa sinkronisasi pose dan citra sangat krusial dalam mengenali pose kontak perkelahian/penyerangan).

---

#### 3. Kelas NSFW (Konten Dewasa)
- **True Positive (TP):** Gambar NSFW diprediksi NSFW = **229**
- **False Positive (FP):** Gambar non-NSFW diprediksi NSFW = $10 (\text{Safe}) + 17 (\text{Violence}) = \mathbf{27}$
- **False Negative (FN):** Gambar NSFW salah diprediksi = $8 (\text{Safe}) + 8 (\text{Violence}) = \mathbf{16}$
- **True Negative (TN):** $744 - (229 + 27 + 16) = \mathbf{472}$

$$\text{Precision}_{\text{NSFW}} = \frac{TP}{TP + FP} = \frac{229}{229 + 27} = \frac{229}{256} \approx \mathbf{0,89453 \ (89,45\%)}$$

$$\text{Recall}_{\text{NSFW}} = \frac{TP}{TP + FN} = \frac{229}{229 + 16} = \frac{229}{245} \approx \mathbf{0,93469 \ (93,47\%)}$$

$$\text{F1-Score}_{\text{NSFW}} = 2 \times \frac{0,89453 \times 0,93469}{0,89453 + 0,93469} = \frac{1,67223}{1,82922} \approx \mathbf{0,91418 \ (91,42\%)}$$

$$\text{Specificity}_{\text{NSFW}} = \frac{TN}{TN + FP} = \frac{472}{472 + 27} = \frac{472}{499} \approx \mathbf{0,94589 \ (94,59\%)}$$

*(Catatan:* Presisi NSFW melompat tinggi dari **71,14% ke 89,45% (+18,31%)**, membuktikan bahwa model tidak lagi secara serampangan menuduh gambar berona merah sebagai pornografi).

---

### E. Perhitungan Rata-Rata Makro (Macro-Averaging)

$$\text{Macro Precision} = \frac{0,81897 + 0,77344 + 0,89453}{3} = \frac{2,48694}{3} \approx \mathbf{0,82898 \ (82,90\%)}$$

$$\text{Macro Recall} = \frac{0,76000 + 0,79518 + 0,93469}{3} = \frac{2,48987}{3} \approx \mathbf{0,82996 \ (83,00\%)}$$

$$\text{Macro F1-Score} = \frac{0,78838 + 0,78417 + 0,91418}{3} = \frac{2,48673}{3} \approx \mathbf{0,82891 \ (82,89\%)}$$

---

### F. Hasil Pelatihan Dua Fase (Phase Comparison)
Tercatat resmi pada [models/phase_comparison.csv](file:///D:/skripsi/models/phase_comparison.csv):

| Fase Pelatihan | Val Accuracy | Val Loss | Val Precision | Val Recall | Val AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 (Transfer Learning)** | 80,30% | 0,5567 | 85,07% | 75,82% | 0,9441 |
| **Phase 2 (Fine-Tuning 30 Layer)** | **82,88%** | **0,5091** | **88,73%** | **79,35%** | **0,9593** |

*Kesimpulan Ilmiah:* Berbeda dengan model terdahulu yang stagnan, pembukaan 30 layer teratas MobileNetV2 dengan learning rate rendah ($1\times 10^{-5}$) pada arsitektur ber-Modality Dropout berhasil meningkatkan akurasi validasi sebesar **+2,58%** dan menekan loss hingga **0,5091**.

---

### G. Hasil Eksperimen Ambang Kepercayaan (Decision Threshold Sweeping)
Berdasarkan pengujian pada [models/threshold_sweep.csv](file:///D:/skripsi/models/threshold_sweep.csv):

| Ambang Batas ($t$) | Diterima Otomatis | Dialihkan ke Review | Tingkat Penerimaan | Precision | Recall | Akurasi |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0,30** | 736 citra | 0 citra | 100,0% | 82,88% | 100,0% | 82,88% |
| **0,40** | 723 citra | 13 citra | 98,23% | 83,40% | 98,85% | 83,40% |
| **0,50 (Standar)** | **639 citra** | **97 citra** | **86,82%** | **88,73%** | **92,95%** | **88,73%** |
| **0,60 (Ketat)** | 526 citra | 210 citra | 71,47% | 94,68% | 81,64% | 94,68% |
| **0,70 (Sangat Ketat)** | 444 citra | 292 citra | 60,33% | 97,52% | 70,98% | 97,52% |
| **0,80 (Kritis)** | 362 citra | 374 citra | 49,18% | 99,17% | 58,85% | 99,17% |

*Rekomendasi Operasional untuk Skripsi:* Pada ambang standar **$t=0,50$**, sistem dapat mengambil keputusan otomatis pada **86,82% konten dengan akurasi 88,73%**, dan hanya menyisakan ~13% sampel ambigu untuk ditinjau oleh moderator manusia via antrian `REVIEW`. Hal ini membuktikan efektivitas sistem sebagai asisten moderasi semi-otonom berkecepatan tinggi.

---

## 8. PERHITUNGAN LOSS & LABEL SMOOTHING CROSS-ENTROPY

Untuk mencegah model menjadi terlalu percaya diri (*overconfident*) pada label batas yang ambigu, sistem menerapkan **Label Smoothing Cross-Entropy** ($\epsilon = 0,05$):

### Formulasi Vektor Target Halus:
$$y'_k = (1 - \epsilon) \cdot y_k + \frac{\epsilon}{K}$$
Untuk $K=3$ kelas dan $\epsilon = 0,05$:
- **Kelas Benar ($y_k = 1$):**
  $$y'_k = (1 - 0,05) \cdot 1 + \frac{0,05}{3} = 0,95 + 0,01667 = \mathbf{0,96667}$$
- **Kelas Salah ($y_k = 0$):**
  $$y'_k = (1 - 0,05) \cdot 0 + \frac{0,05}{3} = 0 + 0,01667 = \mathbf{0,01667}$$

### Fungsi Loss:
$$\mathcal{L}_{\text{LS}} = -\sum_{k=1}^3 y'_k \log(\hat{y}_k)$$

---

## 9. FORMULASI GRAD-CAM (EXPLAINABLE AI)

Grad-CAM (*Gradient-weighted Class Activation Mapping*) menghasilkan peta visual panas 2D yang menyorot region penting pada gambar yang mempengaruhi keputusan klasifikasi.

### 1. Perhitungan Bobot Neuron ($\alpha_k^c$):
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial Y^c}{\partial A_{i, j}^k}$$
Di mana $Y^c$ adalah skor logit kelas $c$, dan $A^k$ adalah peta fitur kanal ke-$k$ pada layer konvolusi terakhir MobileNetV2 (`out_relu`).

### 2. Kombinasi Linier & ReLU:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k} \alpha_k^c A^k \right)$$
Fungsi ReLU memastikan hanya fitur-fitur yang berkorelasi **positif** terhadap kelas target yang divisualisasikan. Peta 2D kemudian di-resize ke $(224, 224)$ dan di-overlay menggunakan colormap JET.

---

## 10. STRUKTUR DIREKTORI CODEBASE & KOMPONEN MODUL

```text
D:\skripsi\
│
├── src/                                  # Paket Sumber Kode Utama
│   ├── config.py                         # Hyperparameter, path, dimensi fusi, ambang batas
│   ├── model.py                          # Multi-Feature Functional Model + Modality Dropout
│   ├── human_analyzer.py                 # MediaPipe pose, crop padding, geometri spasial
│   ├── dataset.py                        # Dataset loader, appearance augmentation, cache reader
│   ├── train.py                          # Pelatihan dua fase & safe checkpoint selection
│   ├── predict.py                        # Mesin inferensi ImagePredictor dengan dukungan fallback
│   ├── evaluate.py                       # Evaluasi komprehensif, confusion matrix, ROC-AUC
│   ├── evaluate_bias.py                  # Pengujian bias visual & jalan pintas warna merah
│   ├── thresholds.py                     # Algoritma sweeping ambang batas kepercayaan
│   ├── decision_utils.py                 # Perhitungan margin, entropi, dan status REVIEW
│   └── utils.py                          # Visualisasi Grad-CAM, penjelasan semantik, logging
│
├── api/
│   └── app.py                            # Layanan Flask REST API (/predict, /health, /classes)
│
├── desktop_app.py                        # GUI Desktop Modern (CustomTkinter)
├── run_desktop_app.bat                   # Batch launcher untuk desktop app
├── streamlit_app.py                      # Dashboard Web Interaktif (Streamlit)
├── precompute_cache.py                   # Utilitas pra-ekstraksi fitur ke disk (.npz)
│
├── models/                               # Model Tersimpan & Laporan Evaluasi
│   ├── final_model.keras                 # Model terbaik siap pakai
│   ├── best_model_phase1.keras           # Checkpoint model terbaik Fase 1
│   ├── best_model_phase2.keras           # Checkpoint model terbaik Fase 2
│   ├── evaluation_metrics.xlsx           # Laporan metrik format Excel
│   ├── confusion_matrix.png              # Heatmap matriks konfusi
│   └── roc_curves.png                    # Kurva One-vs-Rest ROC-AUC
│
├── dataset_large/                        # Dataset Gambar Terstruktur
│   ├── train/ [Safe, Violence, NSFW]     # Data latih
│   ├── validation/ [Safe, Violence, NSFW]# Data validasi
│   └── test/ [Safe, Violence, NSFW]      # Data uji independen
│
├── features_cache/                       # Cache Fitur Offline (.npz)
├── requirements.txt                      # Dependensi pustaka Python
└── README.md                             # Panduan teknis pengembang
```

---

## 11. PANDUAN OPERASIONAL & DEMO SISTEM

### 1. Menjalankan Dashboard Web Interaktif (Streamlit)
```powershell
streamlit run streamlit_app.py
```

### 2. Menjalankan Native Desktop GUI (CustomTkinter)
```powershell
python desktop_app.py
```

### 3. Menjalankan REST API Server (Flask)
```powershell
python api/app.py
```

---

## 12. BANK TANYA-JAWAB KRITIS UNTUK SIDANG SKRIPSI

### Pertanyaan 1: Mengapa menggunakan MobileNetV2 dan bukan arsitektur yang lebih besar seperti VGG16 atau ResNet50?
> **Jawaban:**  
> *"MobileNetV2 dirancang khusus untuk efisiensi komputasi menggunakan teknik **Depthwise Separable Convolution** dan **Inverted Residual Blocks**. Jumlah parameternya hanya ~3,7 juta, berbanding terbalik dengan VGG16 yang mencapai 138 juta parameter atau ResNet50 dengan 25 juta parameter. Karena sistem moderasi konten internet membutuhkan throughput tinggi dan inferensi berkecepatan milidetik pada server atau perangkat edge, MobileNetV2 memberikan trade-off terbaik antara akurasi tinggi dan efisiensi memori yang sangat hemat."*

### Pertanyaan 2: Mengapa Anda tidak menggunakan augmentasi rotasi dan vertical flip saat melatih model multi-cabang ini?
> **Jawaban:**  
> *"Pada arsitektur multi-cabang yang memadukan representasi citra dan koordinat numerik landmark pose, transformasi geometris seperti rotasi dan vertical flip menimbulkan **desinkronisasi spasial**. Ketika gambar dibalik secara horizontal atau vertikal, koordinat sendi tubuh pada vektor pose tidak ikut berubah jika tidak ditransformasi secara simultan. Terlebih lagi, pose tubuh terbalik (kaki di atas) tidak merefleksikan pose alami manusia di dunia nyata. Oleh karena itu, kami menerapkan **Appearance-Only Augmentation** (fokus pada variasi kontras, kecerahan, saturasi, dan grayscale) untuk memutus bias jalan pintas warna tanpa merusak konsistensi geometris antara gambar dan fitur pose."*

### Pertanyaan 3: Bagaimana model menangani gambar non-fotorealistik seperti karakter anime atau ilustrasi 2D di mana MediaPipe gagal mendeteksi kerangka tubuh?
> **Jawaban:**  
> *"MediaPipe Pose Landmarker dilatih murni pada dataset fotografi manusia fotorealistik, sehingga mengalami domain gap saat dihadapkan pada ilustrasi kartun atau anime. Sistem kami menyelesaikannya melalui dua lapis pertahanan:  
> 1. **Fallback Routing**: Ketika pose gagal, gating flag `has_human` dan `has_pose` bernilai 0, sehingga cabang pose dinolkan secara otomatis dan sistem beralih ke `global_fallback`.  
> 2. **Modality Dropout (Branch Dropout)**: Saat pelatihan, kami menyisipkan dropout 15% pada cabang manusia dan pose secara acak. Ini melatih classification head agar terbiasa mengklasifikasikan konten murni dari konteks visual MobileNetV2 global, sehingga akurasi pada gambar anime tetap tinggi dan stabil."*

### Pertanyaan 4: Mengapa tidak menggunakan pengali bobot manual yang besar pada fungsi loss untuk meminimalkan False Negative?
> **Jawaban:**  
> *"Memanipulasi bobot kelas secara ekstrem pada fungsi loss merusak kalibrasi probabilitas posterior model dan menggeser batas keputusan secara artifisial. Pada percobaan awal, pengali manual membuat model terlalu paranoid sehingga 38.4% gambar Safe salah diklasifikasikan sebagai konten berbahaya. Dalam standar rekayasa machine learning, kami menggunakan **Standard Balanced Class Weights** saat pelatihan, dan mengatur kompromi Precision vs Recall melalui **Inference Decision Thresholding**. Dengan cara ini, probabilitas model tetap objektif dan kita dapat menetapkan ambang peninjauan (`REVIEW`) bagi sampel yang memiliki ketidakpastian tinggi atau margin tipis."*

### Pertanyaan 5: Apa manfaat ilmiah dari fitur Offline Feature Caching yang Anda bangun?
> **Jawaban:**  
> *"Ekstraksi MediaPipe di CPU memerlukan komputasi berat. Jika dijalankan dinamis di dalam loop pelatihan pada setiap epoch, terdapat lebih dari 92.000 kali inferensi CPU berulang untuk sampel yang sama, memakan waktu hingga hampir 2 jam per sesi latih. Melalui modul offline feature caching, kami mengekstraksi seluruh crop manusia dan koordinat pose satu kali saja ke dalam file `.npz`. Hal ini memangkas kompleksitas pelatihan dari $\mathcal{O}(N \times E)$ menjadi $\mathcal{O}(N)$, mempercepat waktu komputasi pelatihan hingga 10–20 kali lipat lebih efisien tanpa mengubah representasi data sedikit pun."*

### Pertanyaan 6: Mengapa pelatihan harus dibagi menjadi 2 fase dan BatchNormalization dibekukan pada Fase 2?
> **Jawaban:**  
> *"Jika kita langsung melakukan fine-tuning pada seluruh layer secara bersamaan dengan bobot head yang masih terinisialisasi acak, gradien error yang besar akan menghancurkan bobot pra-latih ImageNet (Catastrophic Forgetting). Maka di Fase 1, backbone dibekukan agar head stabil terlebih dahulu.  
> Pada Fase 2, BatchNormalization wajib dibekukan karena statistik running mean dan running variance-nya dihitung berdasarkan dataset ImageNet yang sangat masif. Mengubahnya pada batch pelatihan kecil (batch size 32) akan merusak normalisasi internal dan menyebabkan performa model drop secara drastis."*

### Pertanyaan 7: Apa peran Grad-CAM dalam aspek akuntabilitas sistem moderasi konten otomatis?
> **Jawaban:**  
> *"Sistem moderasi konten yang memblokir postingan pengguna harus dapat dipertanggungjawabkan (*explainable*). Grad-CAM membuktikan bahwa model tidak mengambil keputusan berdasarkan elemen latar belakang yang bias (seperti warna merah dinding atau mobil), melainkan benar-benar memfokuskan atensi konvolusinya pada subjek relevan, seperti area senjata tajam pada kelas Violence atau area tubuh terbuka pada kelas NSFW."*

---

*Dokumen ini disusun sebagai acuan resmi terpadu yang memuat seluruh dasar teori, arsitektur perangkat lunak terkini, formula matematika, dan panduan sidang skripsi.*
