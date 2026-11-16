# Dokumen Perancangan Sistem: ERD, Alur Dataflow Input-Output, Antarmuka, dan Pengelolaan Dataset

> **Judul Skripsi:** Klasifikasi Gambar Postingan Internet Menggunakan Arsitektur MobileNetV2 (Multi-Feature Fusion & Grad-CAM)  
> **Penyusun:** Nanda Riansyah (NPM: 235520110108)  
> **Program Studi:** Teknik Informatika — Universitas Almuslim  
> **Repositori Proyek:** `D:\skripsi`  

---

## 1. Entity Relationship Diagram (ERD) Rancangan Input Hingga Output

Diagram ERD di bawah ini memodelkan seluruh entitas data, tipe atribut, relasi kardinalitas (*one-to-one*, *one-to-many*), serta aliran transformasi representasi dari citra mentah hingga metrik evaluasi akhir:

![Entity Relationship Diagram Input Output](assets/erd_rancangan_input_output.png)

### A. Diagram ERD Standar (Mermaid)

```mermaid
erDiagram
    DATASET_IMAGE ||--|| INPUT_GLOBAL : "1:1 Preprocess Rescaling"
    DATASET_IMAGE ||--o{ HUMAN_DETECTION : "1:N Detect Persons"
    HUMAN_DETECTION ||--|| INPUT_HUMAN_CROP : "1:1 Crop 15% Padding"
    HUMAN_DETECTION ||--|| POSE_ESTIMATION : "1:1 12 Body Joints"
    DATASET_IMAGE ||--o{ SPATIAL_RELATIONS : "1:N Inter-person Geometry"
    
    INPUT_GLOBAL ||--|| FUSED_FEATURE_VECTOR : "Concatenate 1280-dim"
    INPUT_HUMAN_CROP ||--|| FUSED_FEATURE_VECTOR : "Concatenate 1280-dim"
    POSE_ESTIMATION ||--|| FUSED_FEATURE_VECTOR : "Concatenate 64-dim Dense"
    SPATIAL_RELATIONS ||--|| FUSED_FEATURE_VECTOR : "Concatenate 18-dim Spatial"
    
    FUSED_FEATURE_VECTOR ||--|| PREDICTION_OUTPUT : "Dense Softmax Head"
    PREDICTION_OUTPUT ||--|| GRADCAM_EXPLANATION : "Backprop Conv_1 Heatmap"
    PREDICTION_OUTPUT ||--o{ EVALUATION_METRIC : "Aggregasi Hasil Testing"

    DATASET_IMAGE {
        string id_image PK
        string file_name
        string split_type "train | validation | test"
        string ground_truth "Safe | Violence | NSFW"
        int orig_width
        int orig_height
        int channels "3 (RGB)"
        string md5_hash
    }

    INPUT_GLOBAL {
        string id_global PK
        string id_image FK
        string tensor_shape "(224, 224, 3)"
        string scale_range "[-1.0, 1.0]"
        float backbone_gap "1280 dimensi"
    }

    HUMAN_DETECTION {
        string id_person PK
        string id_image FK
        float bbox_coords "ymin, xmin, ymax, xmax"
        float confidence "ambang >= 0.40"
        float padding_pct "0.15"
        float has_human "1.0 atau 0.0"
    }

    INPUT_HUMAN_CROP {
        string id_crop PK
        string id_person FK
        string tensor_shape "(224, 224, 3)"
        boolean is_zero_padded
        float backbone_gap "1280 dimensi"
        float modality_dropout "rate=0.15"
    }

    POSE_ESTIMATION {
        string id_pose PK
        string id_person FK
        int num_joints "12 keypoints"
        float keypoints_vec "36 dimensi (x, y, vis)"
        float has_pose "1.0 atau 0.0"
        float pose_dense_64 "64 dimensi"
    }

    SPATIAL_RELATIONS {
        string id_relation PK
        string id_image FK
        int num_persons "maksimal 3 subjek"
        float pair_distance "jarak Euclidean relatif"
        float iou_overlap "rasio overlap bounding box"
        float delta_x "jarak horizontal"
        float relation_vec "18 dimensi"
    }

    FUSED_FEATURE_VECTOR {
        string id_fusion PK
        string id_image FK
        int dim_global "1280"
        int dim_human "1280"
        int dim_pose_rel "64"
        int dim_gating "2 (has_human, has_pose)"
        int total_dimension "2626 dimensi"
    }

    PREDICTION_OUTPUT {
        string id_prediction PK
        string id_fusion FK
        float prob_safe "[0.0 - 1.0]"
        float prob_violence "[0.0 - 1.0]"
        float prob_nsfw "[0.0 - 1.0]"
        string predicted_class "Safe | Violence | NSFW"
        float confidence_score
        float margin_score "Top1 - Top2"
        float entropy_score
        string moderation_status "APPROVED | FLAGGED | REVIEW"
        float latency_ms "~41.8 ms"
    }

    GRADCAM_EXPLANATION {
        string id_gradcam PK
        string id_prediction FK
        string target_layer "Conv_1 (MobileNetV2)"
        string heatmap_matrix "(7, 7) -> (224, 224)"
        int peak_focus_x
        int peak_focus_y
        string explanation_text
    }

    EVALUATION_METRIC {
        string id_eval PK
        string id_prediction FK
        string split_tested "test"
        float threshold_used "0.30 - 0.90"
        float precision_macro
        float recall_macro
        float f1_macro
        float overall_accuracy
        float roc_auc_score
    }
```

---

## 2. Diagram Alur Dataflow & Pipeline (Dari Input Hingga Output)

Diagram berikut merepresentasikan alur bertingkat (*multi-tiered dataflow*) dari saat berkas citra mentah dibaca hingga dihasilkan keputusan moderasi, penjelasan visual Grad-CAM, serta tampilan di GUI dan web:

![Diagram Alur Dataflow Input Output](assets/alur_input_output_dataflow.png)

### A. Alur Sekuensial Dataflow (Mermaid)

```mermaid
flowchart TD
    subgraph TIER1["TIER 1: INPUT DATA & PREPROCESSING"]
        RAW["Citra Masukan Mentah (JPEG/PNG/WEBP)"] --> PRE["Preprocessing & Resizing: (224, 224, 3) RGB"]
        PRE --> HASH["Hash Cleansing & Eliminasi Duplikat (MD5/dHash)"]
        HASH --> SPLIT{"Stratified Dataset Split"}
        SPLIT -->|Train 70%| AUG["Appearance Augmentation (Contrast, Brightness, Saturation)"]
        SPLIT -->|Val 15% / Test 15%| CLEAN["Standard Rescaling: [-1.0, 1.0]"]
        AUG --> MP["MediaPipe Pose & Person Detector"]
        CLEAN --> MP
        MP --> CACHE["Offline Feature Caching (features_cache/*.npz)"]
    end

    subgraph TIER2["TIER 2: EKSTRAKSI FITUR MULTI-CABANG"]
        PRE --> IN_GLOB["Cabang 1: Global Context (MobileNetV2 GAP -> 1.280-dim)"]
        MP --> IN_HUM["Cabang 2: Human Appearance (Crop 15% Pad -> 1.280-dim)"]
        MP --> IN_POSE["Cabang 3: Pose Landmarks (12 Keypoints -> Dense 64-dim)"]
        MP --> IN_SPAT["Cabang 4: Spatial Relations (3 Pasang -> 18-dim)"]
        MP --> GATES["Gating Flags: has_human (1-dim) & has_pose (1-dim)"]
        
        IN_HUM -.->|Modality Dropout rate=0.15| DROP_HUM["Gated Human Vector"]
        IN_POSE -.->|Modality Dropout rate=0.15| DROP_POSE["Gated Pose Vector"]
    end

    subgraph TIER3["TIER 3: FUSI VEKTOR & KLASIFIKASI"]
        IN_GLOB --> FUSION["GATED FEATURE FUSION (Total: 2.626 Dimensi)"]
        DROP_HUM --> FUSION
        DROP_POSE --> FUSION
        IN_SPAT --> FUSION
        GATES --> FUSION

        FUSION --> HEAD["Classification Head (Dense 512 + BN + ReLU + Dropout 0.40)"]
        HEAD --> HEAD2["Dense 256 + ReLU + Dropout 0.30"]
        HEAD2 --> SOFTMAX["Dense 3 Softmax Activation Layer"]
    end

    subgraph TIER4["TIER 4: OUTPUT KEPUTUSAN & DISPATCH"]
        SOFTMAX --> PROB["Distribusi Probabilitas: [ P(Safe), P(Violence), P(NSFW) ]"]
        PROB --> DECISION{"Decision Engine & Threshold Sweeping"}
        
        DECISION -->|P(Safe) >= Tau| APP["Status: APPROVED (Lolos Otomatis)"]
        DECISION -->|P(Vio) / P(NSFW) >= Tau| FLG["Status: FLAGGED (Konten Ditolak)"]
        DECISION -->|Margin < 0.15| REV["Status: REVIEW (Kurasi Manual Diperlukan)"]

        SOFTMAX --> GCAM["Grad-CAM Explainable AI (Backprop Layer Conv_1 Heatmap)"]
        PROB --> EVAL["Evaluasi Metrik: Confusion Matrix, Macro-F1, ROC-AUC"]
    end

    subgraph TIER5["TIER 5: MULTI-INTERFACE DEPLOYMENT"]
        APP --> UI_DT["Desktop App GUI (CustomTkinter - desktop_app.py)"]
        FLG --> UI_DT
        REV --> UI_DT
        GCAM --> UI_DT

        APP --> UI_ST["Web Dashboard (Streamlit - streamlit_app.py)"]
        FLG --> UI_ST
        REV --> UI_ST
        GCAM --> UI_ST

        APP --> API["REST API Service (Flask - api/app.py)"]
        FLG --> API
        REV --> API
    end
```

---

## 3. Rincian Teknis Spesifikasi Input-Output

### A. Spesifikasi Vektor Fusi (Total = 2.626 Dimensi)
1. **$V_{\text{global}}$ (1.280 dimensi):** Konvolusi citra penuh MobileNetV2 terakhir ($7 \times 7 \times 1280$) melalui *Global Average Pooling* (GAP).
2. **$V_{\text{human}}$ (1.280 dimensi):** Konvolusi area potongan subjek manusia (*crop* dengan *padding* 15%) melalui MobileNetV2 + GAP, dikalikan `has_human` dan dilindungi oleh *Modality Dropout* ($p=0.15$).
3. **$V_{\text{pose\_rel}}$ (64 dimensi):** 36 dimensi pose (12 titik kunci tubuh $\times [x, y, \text{visibility}]$) ditambah 18 dimensi relasi spasial antar 3 orang yang diproyeksikan melalui layer `Dense(64, activation='relu')`.
4. **$V_{\text{gating}}$ (2 dimensi):** Indikator biner $[ \text{has\_human}, \text{has\_pose} ]$.

$$\text{Total Dimensi} = 1280 + 1280 + 64 + 1 + 1 = 2.626\text{ dimensi}$$

### B. Mekanisme Kalibrasi Keputusan Output (Inference Decision)
Untuk mencegah kesalahan klasifikasi batas (*edge cases*), sistem menerapkan aturan logika keputusan:
* **Margin Keputusan ($M$):**
  $$M = P_{\text{top1}} - P_{\text{top2}}$$
* Jika $M < 0.15$ atau entropi informasi tinggi, sistem memberi status **`REVIEW`** (perlu kurasi moderator manusia).
* Jika $P(\text{Safe}) \ge \tau$ (ambang batas default $\tau = 0.60$), status **`APPROVED`**.
* Jika $P(\text{Violence}) \ge \tau$ atau $P(\text{NSFW}) \ge \tau$, status **`FLAGGED`**.

---

## 4. Perancangan Antarmuka Sistem

Dua antarmuka grafis telah dirancang sesuai implementasi kode:
1. **Aplikasi Desktop Native (CustomTkinter — `desktop_app.py`):**  
   Gambar: [assets/perancangan_antarmuka_desktop.png](assets/perancangan_antarmuka_desktop.png)  
   Fitur: Uji citra tunggal dengan deteksi landmark pose, batch testing folder, badge hasil APPROVED/FLAGGED/REVIEW, bilah probabilitas tiga kelas, dan Explainable AI Grad-CAM.
2. **Web Dashboard Interaktif (Streamlit — `streamlit_app.py`):**  
   Gambar: [assets/perancangan_antarmuka_web_streamlit.png](assets/perancangan_antarmuka_web_streamlit.png)  
   Fitur: Unggah drag-and-drop, slider pengatur threshold, visualisasi histogram probabilitas Plotly, dan log pengujian.

---

## 5. Struktur Penyimpanan & Proses Pengelolaan Dataset

Struktur penyimpanan file pada direktori utama:
```text
D:\skripsi\
├── dataset_large/                      # Dataset utama (train 70%, validation 15%, test 15%)
├── features_cache/                     # Cache fitur offline (.npz) mempercepat training 15x-20x
├── dataset_large_excluded_duplicates/  # File duplikat hasil karantina via hash audit
├── raw_data/                           # Citra mentah pra-kurasi
├── models/                             # Checkpoint final_model.keras & metrik evaluasi
├── assets/                             # File gambar ERD, alur dataflow, mockup antarmuka, model pose
├── src/                                # Source code modul CNN, dataset, dan evaluasi
├── desktop_app.py                      # GUI desktop CustomTkinter
├── streamlit_app.py                    # Dashboard web Streamlit
└── api/app.py                          # REST API Flask
```

---

## 6. Diagram Alur Pengumpulan, Pengelompokan, dan Pengolahan Dataset untuk Pelatihan

Bagian ini menyajikan alur kerja (*data pipeline*) terperinci dari hulu ke hilir untuk mempersiapkan dataset hingga siap digunakan oleh proses komputasi pelatihan model *Deep Learning*.

### 6.1 Alur Pengumpulan dan Pengelompokan Dataset (*Data Collection & Grouping*)

Diagram berikut merinci akuisisi data multi-sumber, penyeimbangan domain 50:50 (*real-world* vs ilustrasi 2D/anime), audit integritas dan deduplikasi kriptografis (SHA-256), pengelompokan 3 kelas target, serta partisi *Stratified Split* (70% : 15% : 15%):

![Alur Pengumpulan dan Pengelompokan Dataset](assets/alur_pengumpulan_dan_pengelompokan_dataset.png)

### 6.2 Alur Pengolahan Dataset untuk Pelatihan Model (*Dataset Preprocessing & Feature Engineering*)

Diagram berikut mengilustrasikan standarisasi piksel citra, *Appearance-Only Augmentation* (tanpa rotasi/flip agar koordinat pose sinkron), ekstraksi multi-cabang (Global, Crop Subjek Manusia, MediaPipe Pose 12 sendi, Spasial, dan Gating), serialisasi komputasi *Offline Feature Caching* (`.npz`), hingga *feeding generator* ke pelatihan dua fase (*Two-Phase Training*):

![Alur Pengolahan Dataset untuk Train Model](assets/alur_pengolahan_dataset_train_model.png)

### 6.3 Diagram Alur Terpadu Hulu ke Hilir (*End-to-End Pipeline*)

Rangkuman alur kerja horizontal dari citra mentah hingga model tersimpan:

![Alur Lengkap Pipeline Dataset ke Training](assets/alur_lengkap_pipeline_dataset_ke_training.png)

