# Dokumen Perancangan Lengkap: DFD, UML, Flowchart, Arsitektur Sistem, dan BPMN

> **Judul Skripsi:** Klasifikasi Gambar Postingan Internet Menggunakan Arsitektur MobileNetV2 (Multi-Feature Fusion & Grad-CAM)  
> **Penyusun:** Nanda Riansyah (NPM: 235520110108)  
> **Program Studi:** Teknik Informatika — Universitas Almuslim  
> **Repositori Proyek:** `D:\skripsi`  
> **Direktori Berkas Gambar:** `D:\skripsi\assets\`  

---

## Daftar Isi
1. [Data Flow Diagram (DFD)](#1-data-flow-diagram-dfd)
   - 1.1 DFD Level 0 (Diagram Konteks)
   - 1.2 DFD Level 1 (Dekomposisi Proses Utama)
   - 1.3 DFD Level 2 (Dekomposisi Proses Ekstraksi & Inferensi)
2. [Unified Modeling Language (UML) Diagrams](#2-unified-modeling-language-uml-diagrams)
   - 2.1 Use Case Diagram & Tabel Skenario
   - 2.2 Activity Diagram (Aktivitas Inferensi & Evaluasi)
   - 2.3 Sequence Diagram (Interaksi Antar-Objek Inferensi)
   - 2.4 Class Diagram (Struktur Kelas OOP)
3. [Flowchart (Diagram Alir)](#3-flowchart-diagram-alir)
   - 3.1 Flowchart Alur Pelatihan (Two-Phase Training & Checkpoint Selection)
   - 3.2 Flowchart Alur Inferensi & Decision Review (Pipeline Branching)
4. [System Architecture Diagram](#4-system-architecture-diagram)
   - 4.1 Diagram Arsitektur Berlapis (Layered Architecture)
5. [Business Process Model and Notation (BPMN)](#5-business-process-model-and-notation-bpmn)
   - 5.1 BPMN 2.0 Moderasi Konten Gambar Otomatis & Terbimbing (Human-in-the-Loop)

---

## 1. Data Flow Diagram (DFD)

Data Flow Diagram (DFD) menggambarkan aliran data logis melalui sistem, transformasi data dari entitas eksternal, proses-proses transformasi, hingga penyimpanan data (*data store*).

### 1.1 DFD Level 0 (Diagram Konteks)

Diagram konteks memposisikan sistem secara utuh (*black-box*) dalam hubungannya dengan tiga entitas eksternal: **Pengguna / Content Creator**, **Moderator Konten / Reviewer**, dan **Administrator / Pengembang Sistem**.

![DFD Level 0 Diagram Konteks](assets/dfd_level_0_diagram_konteks.png)

```mermaid
flowchart TD
    subgraph External_Entities["Entitas Eksternal"]
        User["Pengguna / Platform Uploader"]
        Moderator["Moderator Konten / Reviewer"]
        Admin["Administrator / Pengembang Model"]
    end

    System(("0.0<br/>Sistem Deteksi Konten<br/>Gambar Multi-Fitur<br/>(MobileNetV2 + MediaPipe)"))

    User -->|"Unggah Gambar Postingan (.jpg, .png, .webp)"| System
    System -->|"Hasil Moderasi (Safe/Violence/NSFW, Probabilitas, Status)"| User

    System -->|"Item Status 'REVIEW' (Ambang Ragu/Margin Rendah) & Heatmap Grad-CAM"| Moderator
    Moderator -->|"Keputusan Manual Moderasi & Verifikasi Ground Truth"| System

    Admin -->|"Dataset Latih, Konfigurasi Hiperparameter & Bobot Model"| System
    System -->|"Laporan Evaluasi (Confusion Matrix, ROC, Metrik F1-Score)"| Admin
```

---

### 1.2 DFD Level 1 (Dekomposisi Proses Sistem)

Dekomposisi menjadi 5 proses inti:
1. **P1: Penerimaan & Validasi Citra**
2. **P2: Ekstraksi Fitur Multi-Modal (Visual, Pose, Spasial)**
3. **P3: Inferensi Klasifikasi Multi-Feature Fusion**
4. **P4: Analisis Ambang Batas (Thresholding) & Explainability Grad-CAM**
5. **P5: Pelatihan & Evaluasi Model**

![DFD Level 1 Dekomposisi Sistem](assets/dfd_level_1_dekomposisi_sistem.png)

```mermaid
flowchart TD
    User["Pengguna / Uploader"]
    Moderator["Moderator Konten"]
    Admin["Administrator / Pengembang"]

    subgraph Data_Stores["Data Stores"]
        DS_Raw[("D1: File Gambar Mentah / Buffer")]
        DS_Cache[("D2: Cache Fitur MediaPipe (.npz)")]
        DS_Models[("D3: Model Weights (.keras)")]
        DS_Logs[("D4: Log Prediksi & Riwayat Aktivitas")]
        DS_Dataset[("D5: Dataset Terstruktur (dataset_large)")]
    end

    P1(("1.0<br/>Penerimaan &<br/>Validasi Citra"))
    P2(("2.0<br/>Ekstraksi Multi-Fitur<br/>(MediaPipe & Rescaling)"))
    P3(("3.0<br/>Inferensi Multi-Feature<br/>Fusion Network"))
    P4(("4.0<br/>Analisis Keputusan<br/>& Grad-CAM"))
    P5(("5.0<br/>Pelatihan &<br/>Evaluasi Model"))

    User -->|"File Citra Input"| P1
    P1 -->|"Simpan buffer gambar valid"| DS_Raw
    P1 -->|"Tensor RGB [0, 1] (224x224)"| P2

    P2 <-->|"Baca / Tulis Cache Fitur (.npz)"| DS_Cache
    P2 -->|"Vektor Global, Crop Manusia, 12 Landmark, Geometri Spasial"| P3

    DS_Models -->|"Bobot Model (.keras)"| P3
    P3 -->|"Distribusi Probabilitas & Feature Maps"| P4

    P4 -->|"Heatmap Grad-CAM & Status 'REVIEW' jika ragu"| Moderator
    Moderator -->|"Verifikasi Label Manusia"| DS_Logs
    P4 -->|"Hasil Klasifikasi Akhir & Label"| User
    P4 -->|"Catatan Waktu & Hasil Inferensi"| DS_Logs

    Admin -->|"Trigger Training / Evaluasi"| P5
    DS_Dataset -->|"Batch Data Latih & Uji"| P5
    P5 -->|"Update Checkpoint Model Terbaik"| DS_Models
    P5 -->|"Laporan Metrik (Akurasi, F1, ROC-AUC)"| Admin
```

---

### 1.3 DFD Level 2 (Dekomposisi Proses 2.0 & 3.0: Ekstraksi & Inferensi)

Menjelaskan secara mendalam bagaimana tensor input dipecah ke dalam cabang *Global*, *Human Crop*, *Pose Estimation*, dan *Spatial Relationship*.

![DFD Level 2 Ekstraksi Inferensi](assets/dfd_level_2_ekstraksi_inferensi.png)

```mermaid
flowchart LR
    InImg["Citra Input (RGB)"] --> P21(("2.1<br/>Rescaling Global<br/>(224x224x3)"))
    InImg --> P22(("2.2<br/>MediaPipe Pose<br/>& Person Detection"))

    P22 -->|"Crop Manusia (Padding 15%)"| P23(("2.3<br/>Rescaling Human Crop<br/>(224x224x3)"))
    P22 -->|"12 Sendi Tubuh Utama"| P24(("2.4<br/>Normalisasi Landmark<br/>(36 Dimensi)"))
    P22 -->|"Jarak, IoU, Relasi Horizontal"| P25(("2.5<br/>Ekstraksi Spasial<br/>(18 Dimensi)"))

    P21 -->|"Tensor Global"| P31(("3.1<br/>MobileNetV2 Global<br/>(GAP 1280)"))
    P23 -->|"Tensor Human"| P32(("3.2<br/>MobileNetV2 Human<br/>(GAP 1280)"))
    P24 -->|"Vektor Pose"| P33(("3.3<br/>Dense Landmark<br/>(64 Dimensi)"))
    P25 -->|"Vektor Spasial"| P34(("3.4<br/>Dense Spasial<br/>(18 Dimensi)"))

    P31 --> P35(("3.5<br/>Gated Feature Fusion<br/>& Modality Dropout"))
    P32 --> P35
    P33 --> P35
    P34 --> P35

    P35 --> P36(("3.6<br/>Classification Head<br/>(Dense 512-256-3 Softmax)"))
    P36 --> OutPred["Probabilitas Kelas: [P_Safe, P_Violence, P_NSFW]"]
```

---

## 2. Unified Modeling Language (UML) Diagrams

### 2.1 Use Case Diagram

Diagram use case mendeskripsikan interaksi fungsional antara pengguna (User, Moderator, Administrator) dengan sistem.

![UML Use Case Diagram](assets/uml_use_case_diagram.png)

```mermaid
flowchart LR
    subgraph Aktor
        U["Pengguna (User)"]
        M["Moderator Konten"]
        A["Administrator / Data Scientist"]
    end

    subgraph Boundary["Sistem Deteksi Konten Multi-Fitur"]
        UC1(["UC-01: Unggah Gambar Tunggal"])
        UC2(["UC-02: Unggah Batch / Folder Gambar"])
        UC3(["UC-03: Lihat Prediksi & Distribusi Probabilitas"])
        UC4(["UC-04: Lihat Visualisasi Grad-CAM Heatmap"])
        UC5(["UC-05: Verifikasi Status 'REVIEW' (Ambang Ragu)"])
        UC6(["UC-06: Mengatur Threshold Keputusan"])
        UC7(["UC-07: Ekstraksi Cache Fitur Offline (.npz)"])
        UC8(["UC-08: Menjalankan Two-Phase Training"])
        UC9(["UC-09: Menjalankan Evaluasi & Export Metrik"])
        UC10(["UC-10: Akses REST API (/predict, /health)"])
    end

    U --> UC1
    U --> UC2
    U --> UC3
    U --> UC4
    U --> UC10

    M --> UC3
    M --> UC4
    M --> UC5
    M --> UC6

    A --> UC6
    A --> UC7
    A --> UC8
    A --> UC9
```

#### Tabel Deskripsi Skenario Use Case Utama

| Use Case ID | Nama Use Case | Aktor Utama | Prekondisi | Deskripsi & Pasca-kondisi |
| :--- | :--- | :--- | :--- | :--- |
| **UC-01** | Unggah Gambar Tunggal | Pengguna, Moderator | Aplikasi Desktop / Web Streamlit aktif | Mengunggah gambar format JPG/PNG; sistem memvalidasi dan menampilkan preview. |
| **UC-03** | Lihat Prediksi & Probabilitas | Pengguna, Moderator | Citra terunggah, model terinisialisasi | Menampilkan label (`Safe`, `Violence`, `NSFW`), persentase kepercayaan, dan status keputusan. |
| **UC-04** | Lihat Visualisasi Grad-CAM | Pengguna, Moderator | Inferensi sukses | Menghasilkan peta panas aktivasi layer konvolusi terakhir (`Conv_1`) untuk explainability visual. |
| **UC-05** | Verifikasi Status 'REVIEW' | Moderator | Nilai confidence < threshold atau margin rendah | Moderator memeriksa secara manual gambar yang dikategorikan ambigu oleh sistem. |
| **UC-08** | Menjalankan Two-Phase Training | Administrator | Dataset `dataset_large` siap | Melatih model: Fase 1 (Frozen Backbone) + Fase 2 (Fine-tuning konvolusi atas). |

---

### 2.2 Activity Diagram (Aktivitas Inferensi Citra)

Diagram aktivitas menggambarkan alur eksekusi proses inferensi citra dari sisi pengguna hingga sistem mengembalikan hasil klasifikasi dan Grad-CAM.

![UML Activity Diagram](assets/uml_activity_diagram.png)

```mermaid
flowchart TD
    Start([Mulai]) --> A1["Pengguna Memilih Citra via GUI / Web / API"]
    A1 --> A2["Sistem Memvalidasi Format & Integritas File"]
    
    A2 --> Decision1{"File Valid & Ekstensi Didukung?"}
    Decision1 -- Tidak --> A3["Tampilkan Pesan Error: Format Tidak Valid"] --> EndFailed([Selesai])
    Decision1 -- Ya --> A4["Konversi Citra ke Matriks RGB & Resize (224, 224, 3)"]
    
    A4 --> A5["Ekstraksi MediaPipe: Deteksi Manusia & Pose Landmark"]
    A5 --> Decision2{"Apakah Manusia & Pose Terdeteksi?"}
    
    Decision2 -- Ya --> A6["Pipeline Aktif: 'global+human+pose'<br/>Crop Manusia + 12 Landmark + Relasi Spasial"]
    Decision2 -- Hanya Manusia --> A7["Pipeline Aktif: 'global+human'<br/>Crop Manusia + Zero Vector Pose & Spasial"]
    Decision2 -- Tidak Ada Manusia --> A8["Pipeline Aktif: 'global_fallback'<br/>Zero Vector Human, Pose, dan Spasial"]
    
    A6 --> A9["Forward Pass Multi-Feature Model"]
    A7 --> A9
    A8 --> A9
    
    A9 --> A10["Dapatkan Vektor Probabilitas Softmax"]
    A10 --> A11["Hitung Margin Keputusan & Entropi Prediksi"]
    
    A11 --> Decision3{"Confidence >= Threshold & Margin Cukup?"}
    Decision3 -- Ya --> A12["Status: 'AUTO-DECISION' (Safe / Violence / NSFW)"]
    Decision3 -- Tidak --> A13["Status: 'REVIEW' (Ragu-ragu / Butuh Verifikasi)"]
    
    A12 --> A14["Kalkulasi Grad-CAM Aktivasi Layer Conv_1"]
    A13 --> A14
    
    A14 --> A15["Sajikan Visualisasi Heatmap, Probabilitas, dan Log Hasil"]
    A15 --> EndSuccess([Selesai])
```

---

### 2.3 Sequence Diagram (Interaksi Antar-Objek saat Inferensi)

Sequence diagram menampilkan urutan pesan sinkron/asinkron antar-komponen perangkat lunak saat eksekusi `predict_image()`.

![UML Sequence Diagram](assets/uml_sequence_diagram.png)

```mermaid
sequenceDiagram
    autonumber
    actor User as Pengguna / Client
    participant UI as DesktopApp / Streamlit / API
    participant Pred as ImagePredictor (predict.py)
    participant HA as HumanAnalyzer (human_analyzer.py)
    participant Model as MultiFeatureModel (model.py)
    participant Dec as DecisionEngine (decision_utils.py)
    participant CAM as GradCAMExplainer (utils.py)

    User->>UI: Input file gambar (path / byte stream)
    UI->>Pred: predict_image(image_input, return_features=True)
    
    activate Pred
    Pred->>Pred: Membaca & Memvalidasi Citra (cv2.imread / PIL)
    
    Pred->>HA: extract_features(rgb_image)
    activate HA
    HA->>HA: Detect Persons (MediaPipe Pose Detector)
    HA->>HA: Compute 12 Landmarks & Spatial Relations
    HA-->>Pred: Dictionary {human_crop, pose_vector, spatial_vector, active_pipeline}
    deactivate HA

    Pred->>Model: predict([global_img, human_crop, pose_vec, spatial_vec])
    activate Model
    Model->>Model: MobileNetV2 GAP + Dense Landmark/Spatial + Softmax
    Model-->>Pred: probabilities [P_safe, P_violence, P_nsfw]
    deactivate Model

    Pred->>Dec: assess_decision(probabilities, threshold_config)
    activate Dec
    Dec->>Dec: Hitung Margin (Top 1 - Top 2) & Entropy
    Dec-->>Pred: DecisionResult(label, confidence, status_review)
    deactivate Dec

    opt Jika User meminta Explainability
        Pred->>CAM: explain_activation(model, global_img, target_class)
        activate CAM
        CAM->>CAM: Compute Gradients terhadap Conv_1 Layer
        CAM-->>Pred: Heatmap Overlay Matrix
        deactivate CAM
    end

    Pred-->>UI: Result JSON / Dict (Label, Confidence, Status, Heatmap)
    deactivate Pred
    
    UI-->>User: Tampilkan Hasil Moderasi & Heatmap Visual
```

---

### 2.4 Class Diagram (Struktur Objek & Relasi Kelas)

Class diagram memetakan komponen kode Python yang menyusun sistem klasifikasi.

![UML Class Diagram](assets/uml_class_diagram.png)

```mermaid
classDiagram
    class ImagePredictor {
        -str model_path
        -tf.keras.Model model
        -HumanAnalyzer analyzer
        -list class_names
        +__init__(model_path)
        +predict_image(image_input) dict
        +predict_folder(folder_path) list
        +generate_gradcam(image, class_idx) ndarray
    }

    class HumanAnalyzer {
        -mp.solutions.pose pose_detector
        -float min_detection_confidence
        -float padding_factor
        +__init__(padding_factor)
        +detect_human_bbox(image) list
        +extract_crop(image, bbox) ndarray
        +extract_12_landmarks(landmarks) ndarray
        +compute_spatial_relations(bboxes) ndarray
        +extract_features(image) dict
    }

    class MultiFeatureModel {
        +int global_dim = 1280
        +int human_dim = 1280
        +int pose_dim = 36
        +int spatial_dim = 18
        +build_model(freeze_backbone) tf.keras.Model
        +apply_modality_dropout(features, rate) Tensor
        +create_gated_fusion(branches) Tensor
    }

    class DatasetLoader {
        -str dataset_dir
        -int batch_size
        -tuple img_size
        +__init__(dataset_dir, batch_size)
        +load_split(split_name) tf.data.Dataset
        +apply_appearance_augmentation(image) Tensor
        +load_or_create_cache(cache_dir) tuple
    }

    class DecisionEngine {
        -float default_threshold
        -float min_margin
        +assess_decision(probabilities) dict
        +calculate_entropy(probabilities) float
        +is_flagged_for_review(top1, top2) bool
    }

    class GradCAMExplainer {
        -str target_layer_name
        +compute_heatmap(model, img_tensor, class_idx) ndarray
        +overlay_heatmap(img_orig, heatmap, alpha) ndarray
    }

    class AppContainer {
        -ImagePredictor predictor
        -CTkWindow root
        +build_gui() void
        +on_upload_click() void
        +render_results(dict result) void
    }

    ImagePredictor --> HumanAnalyzer : Menggunakan
    ImagePredictor --> MultiFeatureModel : Memuat Arsitektur
    ImagePredictor --> DecisionEngine : Memanggil Evaluasi Ambang
    ImagePredictor --> GradCAMExplainer : Menghasilkan Visualisasi
    DatasetLoader ..> MultiFeatureModel : Memasok Data Latih
    AppContainer --> ImagePredictor : Memanggil Inferensi
```

---

## 3. Flowchart (Diagram Alir)

### 3.1 Flowchart Alur Pelatihan (Training Pipeline)

Menjelaskan alur pelatihan dua fase (*Two-Phase Training*) beserta validasi checkpoint.

![Flowchart Pelatihan Model](assets/flowchart_pelatihan_model.png)

```mermaid
flowchart TD
    T_Start([Mulai Pelatihan]) --> T1[Muat Konfigurasi: Dimensi Batch, LR Fase 1 & 2, Epochs]
    T1 --> T2[Audit Dataset: Cek Gambar Rusak & Karantina Duplikat]
    T2 --> T3{Apakah File Fitur Cache .npz Sudah Ada?}
    
    T3 -- Belum --> T4["Jalankan precompute_cache.py:<br/>Ekstraksi MediaPipe Seluruh Citra ke .npz"]
    T4 --> T5[Simpan Cache ke features_cache/train & val.npz]
    T3 -- Sudah Ada --> T5
    
    T5 --> T6[Inisialisasi Arsitektur Multi-Feature MobileNetV2]
    T6 --> T7[Fase 1: Bekukan Backbone MobileNetV2 trainable=False]
    T7 --> T8["Latih Fusion Head & Dense Classifier<br/>LR = 1e-4, Adam Optimizer, Categorical Crossentropy"]
    T8 --> T9[Simpan Checkpoint Fase 1: best_model_phase1.keras]
    
    T9 --> T10[Fase 2: Buka 30 Layer Konvolusi Teratas MobileNetV2]
    T10 --> T11[Kunci Tetap Batch Normalization Layers]
    T11 --> T12["Fine-Tuning dengan LR Sangat Rendah: LR = 1e-5"]
    T12 --> T13[Simpan Checkpoint Fase 2: best_model_phase2.keras]
    
    T13 --> T14[Evaluasi Validasi: Bandingkan Akurasi & Loss Fase 1 vs Fase 2]
    T14 --> T15[Salin Model Terbaik Menjadi: models/final_model.keras]
    T15 --> T16[Hasilkan Grafik Training History & Evaluasi Test Set]
    T16 --> T_End([Selesai])
```

---

### 3.2 Flowchart Alur Prediksi / Inferensi Citra Multi-Fitur

![Flowchart Inferensi Prediksi](assets/flowchart_inferensi_prediksi.png)

```mermaid
flowchart TD
    I_Start([Mulai Inferensi]) --> I1["Menerima Citra Input: Filepath / Upload Stream"]
    I1 --> I2["Validasi Ekstensi & Muat Tensor Citra (224, 224, 3)"]
    
    I2 --> I3["MediaPipe Detector: Ekstraksi Bounding Box & Landmark"]
    I3 --> I4{"Apakah Subjek Manusia Ditemukan?"}
    
    I4 -- Ya --> I5["Pangkas Area Manusia dengan Padding 15% & Resize (224, 224, 3)"]
    I4 -- Tidak --> I6["Set Tensor Human Crop = Tensor Nol"]
    
    I5 --> I7{"Apakah Landmark Sendi Tubuh Terdeteksi?"}
    I7 -- Ya --> I8["Ekstraksi 12 Titik Sendi Tubuh (36 Dimensi)<br/>Hitung Relasi Geometri Spasial (18 Dimensi)"]
    I7 -- Tidak --> I9["Set Vektor Pose & Spasial = Vektor Nol"]
    I6 --> I9
    
    I8 --> I10["Gabungkan Seluruh Input ke Multi-Input Array"]
    I9 --> I10
    
    I10 --> I11["Forward Inference pada final_model.keras"]
    I11 --> I12["Ambil Output Softmax: Probabilitas Safe, Violence, NSFW"]
    
    I12 --> I13["Hitung Confidence Tertinggi & Margin terhadap Peringkat 2"]
    I13 --> I14{"Confidence >= Threshold & Margin >= 0.15?"}
    
    I14 -- Ya --> I15["Status Keputusan: 'AUTO-DECISION'<br/>Label Sesuai Argmax Probabilitas"]
    I14 -- Tidak --> I16["Status Keputusan: 'REVIEW'<br/>Ditandai Butuh Verifikasi Moderator"]
    
    I15 --> I17["Hitung Grad-CAM Heatmap pada Layer Conv_1"]
    I16 --> I17
    
    I17 --> I18["Kembalikan Payload Hasil & Render ke Antarmuka"]
    I18 --> I_End([Selesai])
```

---

## 4. System Architecture Diagram

### 4.1 Diagram Arsitektur Berlapis (Layered Architecture)

Arsitektur sistem dibangun di atas pola desain modular berlapis (*multi-tiered/layered architecture*) yang memisahkan antarmuka, API/kontroler, komputasi AI inti, analisis keputusan, serta layer data.

![System Architecture Diagram Multi Fitur](assets/arsitektur_sistem_multi_fitur.png)

```mermaid
flowchart TD
    subgraph Presentation_Layer["1. Lapisan Presentasi (User Interface)"]
        UI_Desktop["Desktop GUI<br/>(CustomTkinter / desktop_app.py)"]
        UI_Web["Web Dashboard<br/>(Streamlit / streamlit_app.py)"]
        UI_Client["REST API Client<br/>(cURL / Postman / Mobile / Web Apps)"]
    end

    subgraph Service_Layer["2. Lapisan Layanan & API (Service & Controller Layer)"]
        API_Flask["Flask REST API Engine (api/app.py)<br/>Endpoints: /health, /classes, /model_info, /predict"]
        App_Ctrl["Application Controller & Pipeline Coordinator<br/>(app_container.py & predict.py)"]
    end

    subgraph Core_AI_Layer["3. Lapisan Komputasi AI & Deep Learning (Core Model Layer)"]
        Preproc["Preprocessing & Rescaling Engine<br/>RGB Normalization [-1, 1]"]
        
        subgraph Multi_Branch_Extractors["Feature Extraction Branches"]
            Global_Branch["Branch 1: Global Context<br/>MobileNetV2 (1280-dim GAP)"]
            Human_Branch["Branch 2: Human Appearance<br/>MobileNetV2 Crop 15% (1280-dim GAP)"]
            Pose_Branch["Branch 3: MediaPipe Pose<br/>12 Key Landmarks (36-dim)"]
            Spatial_Branch["Branch 4: Spatial Relations<br/>Inter-person Geometry (18-dim)"]
        end

        Fusion_Head["Gated Fusion + Modality Dropout<br/>Classification Head (Dense 512 + 256 + 3 Softmax)"]
    end

    subgraph Explainability_Decision_Layer["4. Lapisan Keputusan & Explainability"]
        GradCAM["Grad-CAM Explainability Engine<br/>Aktivasi Gradien Layer Conv_1"]
        Decision_Mod["Decision Engine & Threshold Sweep<br/>Entropy, Decision Margin & Status REVIEW"]
    end

    subgraph Data_Persistence_Layer["5. Lapisan Data & Persistensi (Persistence Layer)"]
        Model_Store[("Storage Model (.keras)<br/>final_model.keras, phase checkpoints")]
        Cache_Store[("Storage Cache (.npz)<br/>features_cache/ MediaPipe Features")]
        Log_Store[("Storage Log & Audit<br/>logs/api.log, evaluation reports")]
        Dataset_Store[("Dataset Postingan Internet<br/>dataset_large/ (Safe, Violence, NSFW)")]
    end

    UI_Desktop --> App_Ctrl
    UI_Web --> App_Ctrl
    UI_Client --> API_Flask
    API_Flask --> App_Ctrl

    App_Ctrl --> Preproc
    Preproc --> Multi_Branch_Extractors
    Multi_Branch_Extractors --> Fusion_Head

    Fusion_Head --> Decision_Mod
    Fusion_Head --> GradCAM

    Decision_Mod --> App_Ctrl
    GradCAM --> App_Ctrl

    Core_AI_Layer <--> Model_Store
    Core_AI_Layer <--> Cache_Store
    Service_Layer --> Log_Store
    Core_AI_Layer <--> Dataset_Store
```

---

## 5. Business Process Model and Notation (BPMN)

### 5.1 BPMN 2.0 Moderasi Konten Gambar Otomatis & Terbimbing (Human-in-the-Loop)

Diagram BPMN 2.0 ini menggambarkan interaksi proses bisnis antara **Content Creator (User)**, **Sistem AI Moderasi Otomatis**, dan **Moderator Konten (Human Reviewer)** dalam siklus moderasi postingan internet.

![BPMN Moderasi Konten Human in the Loop](assets/bpmn_proses_moderasi_konten.png)

```mermaid
flowchart TD
    subgraph Pool_User["Pool 1: Pengguna / Content Creator"]
        U_Start((Mulai Post)) --> U_Act1[Unggah Gambar Postingan Media Sosial]
        U_Act1 --> U_Wait[Menunggu Hasil Verifikasi Moderasi]
        U_NotifPub[Menerima Notifikasi: Konten Berhasil Diterbitkan] --> U_EndSuccess(((Post Berhasil)))
        U_NotifRej[Menerima Notifikasi: Konten Ditolak / Melanggar] --> U_EndRejected(((Post Ditolak)))
    end

    subgraph Pool_AI["Pool 2: Sistem Moderasi AI Otomatis (MobileNetV2 + MediaPipe)"]
        AI_Rcv[Menerima File Citra]
        AI_Process[Ekstraksi Multi-Fitur & Klasifikasi Probabilitas Tiga Kelas]
        AI_EvalThreshold{Evaluasi Ambang Batas:<br/>Tingkat Keyakinan & Margin?}
        AI_AutoApprove[Tandai Status: SAFE / Terverifikasi Otomatis]
        AI_AutoReject[Tandai Status: VIOLENCE / NSFW Terverifikasi]
        AI_FlagReview[Tandai Status: REVIEW & Generate Heatmap Grad-CAM]
    end

    subgraph Pool_Moderator["Pool 3: Tim Moderator Manusia (Human Reviewer)"]
        M_Queue[Menerima Gambar Antrean Status 'REVIEW']
        M_Inspect[Menganalisis Gambar & Peta Panas Grad-CAM]
        M_Decision{Keputusan Moderator?}
        M_Approve[Setujui Manual: Gambar Aman]
        M_Reject[Tolak Manual: Gambar Melanggar]
        M_Log[Simpan Label Manual ke Log Audit untuk Retraining]
    end

    U_Act1 -->|Kirim File Citra| AI_Rcv
    AI_Rcv --> AI_Process
    AI_Process --> AI_EvalThreshold

    AI_EvalThreshold -- "P(Safe) >= Threshold" --> AI_AutoApprove
    AI_EvalThreshold -- "P(Violence/NSFW) >= Threshold" --> AI_AutoReject
    AI_EvalThreshold -- "Nilai Ragu / Margin Rendah" --> AI_FlagReview

    AI_AutoApprove -->|Kirim Hasil Sukses| U_NotifPub
    AI_AutoReject -->|Kirim Hasil Tolak| U_NotifRej

    AI_FlagReview -->|Kirim Tiket Moderasi| M_Queue
    M_Queue --> M_Inspect
    M_Inspect --> M_Decision

    M_Decision -- Gambar Sesuai Aturan --> M_Approve
    M_Decision -- Gambar Melanggar Aturan --> M_Reject

    M_Approve --> M_Log
    M_Reject --> M_Log

    M_Approve -->|Kirim Hasil Setuju| U_NotifPub
    M_Reject -->|Kirim Hasil Tolak| U_NotifRej

    M_Log --> M_EndAudit(((Selesai Audit)))
```
