# Model Summary: MultiFeatureContentModerator

Ringkasan arsitektur model klasifikasi konten (*Safe*, *Violence*, *NSFW*) berbasis Multi-Feature Fusion & MobileNetV2.

---

## 1. Spesifikasi Parameter Model

- **Model Name**: `MultiFeatureContentModerator`
- **Total Parameters**: **3,740,675** (14.27 MB)
- **Trainable Parameters**: **2,992,387** (11.42 MB)
- **Non-trainable Parameters**: **748,288** (2.85 MB)

---

## 2. Tabel Ringkasan Layer (Architecture Breakdown)

| No | Layer (Type) | Output Shape | Param # | Connected to / Input Source | Deskripsi Fungsi |
|---|:---|:---|:---|:---|:---|
| 1 | `input_global` (InputLayer) | `(None, 224, 224, 3)` | 0 | Input Citra Utama | Citra utuh berukuran 224x224 RGB |
| 2 | `input_human` (InputLayer) | `(None, 224, 224, 3)` | 0 | Crop Manusia (YOLO) | Crop bounding box manusia utama |
| 3 | `mobilenetv2_preprocess_global` (Rescaling) | `(None, 224, 224, 3)` | 0 | `input_global` | Normalisasi [0, 1] ke [-1, 1] |
| 4 | `mobilenetv2_preprocess_human` (Rescaling) | `(None, 224, 224, 3)` | 0 | `input_human` | Normalisasi [0, 1] ke [-1, 1] |
| 5 | `input_pose` (InputLayer) | `(None, 54)` | 0 | Estimasi Pose (MediaPipe) | Fitur 33 keypoints + relasi multi-person |
| 6 | `mobilenetv2_1.00_224` (Functional) | `(None, 7, 7, 1280)` | 2,257,984 | `mobilenetv2_preprocess_global`, `mobilenetv2_preprocess_human` | Backbone ekstraksi fitur visual citra & crop |
| 7 | `pose_dense_64` (Dense) | `(None, 64)` | 3,520 | `input_pose` | Proyeksi linear koordinat pose ke ruang 64 dimensi |
| 8 | `gap_human` (GlobalAveragePooling2D) | `(None, 1280)` | 0 | `mobilenetv2_1.00_224` (human) | Reduksi feature map visual manusia ke 1280 dimensi |
| 9 | `has_human` (InputLayer) | `(None, 1)` | 0 | Deteksi Flag Manusia | Gating boolean: 1 jika manusia terdeteksi, 0 jika tidak |
| 10 | `pose_dropout` (Dropout) | `(None, 64)` | 0 | `pose_dense_64` | Regularisasi dropout 20% pada fitur pose |
| 11 | `has_pose` (InputLayer) | `(None, 1)` | 0 | Deteksi Flag Pose | Gating boolean: 1 jika pose terdeteksi, 0 jika tidak |
| 12 | `gated_human` (Multiply) | `(None, 1280)` | 0 | `gap_human`, `has_human` | Mengalikan fitur manusia dengan `has_human` (zero-out jika tidak ada) |
| 13 | `gated_pose` (Multiply) | `(None, 64)` | 0 | `pose_dropout`, `has_pose` | Mengalikan fitur pose dengan `has_pose` (zero-out jika tidak ada) |
| 14 | `gap_global` (GlobalAveragePooling2D) | `(None, 1280)` | 0 | `mobilenetv2_1.00_224` (global) | Reduksi feature map visual global ke 1280 dimensi |
| 15 | `modality_dropout_human` (Dropout) | `(None, 1280)` | 0 | `gated_human` | Modality dropout 15% (menjaga robustness fallback anime/tanpa manusia) |
| 16 | `modality_dropout_pose` (Dropout) | `(None, 64)` | 0 | `gated_pose` | Modality dropout 15% pada modalitas pose |
| 17 | `feature_fusion` (Concatenate) | `(None, 2626)` | 0 | `gap_global` (1280), `modality_dropout_human` (1280), `modality_dropout_pose` (64), `has_human` (1), `has_pose` (1) | Penggabungan seluruh representasi modalitas (total 2.626 fitur) |
| 18 | `dense_512` (Dense) | `(None, 512)` | 1,345,024 | `feature_fusion` | Fully Connected Layer ke-1 (He Normal init) |
| 19 | `bn_1` (BatchNormalization) | `(None, 512)` | 2,048 | `dense_512` | Normalisasi batch untuk stabilitas pelatihan |
| 20 | `relu_1` (Activation) | `(None, 512)` | 0 | `bn_1` | Fungsi aktivasi Non-linear ReLU |
| 21 | `dropout_1` (Dropout) | `(None, 512)` | 0 | `relu_1` | Regularisasi dropout 50% |
| 22 | `dense_256` (Dense) | `(None, 256)` | 131,328 | `dropout_1` | Fully Connected Layer ke-2 (He Normal init) |
| 23 | `relu_2` (Activation) | `(None, 256)` | 0 | `dense_256` | Fungsi aktivasi Non-linear ReLU |
| 24 | `dropout_2` (Dropout) | `(None, 256)` | 0 | `relu_2` | Regularisasi dropout 30% |
| 25 | `output_softmax` (Dense) | `(None, 3)` | 771 | `dropout_2` | Output layer klasifikasi: `[Safe, Violence, NSFW]` |

---

## 3. Detail Backbone (MobileNetV2)

- **Backbone Layer Name**: `mobilenetv2_1.00_224`
- **Total Layers di Backbone**: 154 layer (Inverted Residual Blocks)
- **Total Backbone Params**: 2,257,984
  - **Trainable (Fine-Tuning Phase 2)**: 1,510,720
  - **Non-Trainable (Frozen Blocks)**: 747,264

---

## 4. Teks Asli `model.summary()` Keras

```text
Model: "MultiFeatureContentModerator"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                ┃ Output Shape            ┃        Param # ┃ Connected to                 ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ input_global (InputLayer)   │ (None, 224, 224, 3)     │              0 │ -                            │
│ input_human (InputLayer)    │ (None, 224, 224, 3)     │              0 │ -                            │
│ mobilenetv2_preprocess_glo… │ (None, 224, 224, 3)     │              0 │ input_global[0][0]           │
│ mobilenetv2_preprocess_hum… │ (None, 224, 224, 3)     │              0 │ input_human[0][0]            │
│ input_pose (InputLayer)     │ (None, 54)              │              0 │ -                            │
│ mobilenetv2_1.00_224        │ (None, 7, 7, 1280)      │      2,257,984 │ mobilenetv2_preprocess_glo…  │
│ (Functional)                │                         │                │ mobilenetv2_preprocess_hum…  │
│ pose_dense_64 (Dense)       │ (None, 64)              │          3,520 │ input_pose[0][0]             │
│ gap_human                   │ (None, 1280)            │              0 │ mobilenetv2_1.00_224[1][0]   │
│ (GlobalAveragePooling2D)    │                         │                │                              │
│ has_human (InputLayer)      │ (None, 1)               │              0 │ -                            │
│ pose_dropout (Dropout)      │ (None, 64)              │              0 │ pose_dense_64[0][0]          │
│ has_pose (InputLayer)       │ (None, 1)               │              0 │ -                            │
│ gated_human (Multiply)      │ (None, 1280)            │              0 │ gap_human[0][0],             │
│                             │                         │                │ has_human[0][0]              │
│ gated_pose (Multiply)       │ (None, 64)              │              0 │ pose_dropout[0][0],          │
│                             │                         │                │ has_pose[0][0]               │
│ gap_global                  │ (None, 1280)            │              0 │ mobilenetv2_1.00_224[0][0]   │
│ (GlobalAveragePooling2D)    │                         │                │                              │
│ modality_dropout_human      │ (None, 1280)            │              0 │ gated_human[0][0]            │
│ (Dropout)                   │                         │                │                              │
│ modality_dropout_pose       │ (None, 64)              │              0 │ gated_pose[0][0]             │
│ (Dropout)                   │                         │                │                              │
│ feature_fusion              │ (None, 2626)            │              0 │ gap_global[0][0],            │
│ (Concatenate)               │                         │                │ modality_dropout_human[0][0],│
│                             │                         │                │ modality_dropout_pose[0][0], │
│                             │                         │                │ has_human[0][0],             │
│                             │                         │                │ has_pose[0][0]               │
│ dense_512 (Dense)           │ (None, 512)             │      1,345,024 │ feature_fusion[0][0]         │
│ bn_1 (BatchNormalization)   │ (None, 512)             │          2,048 │ dense_512[0][0]              │
│ relu_1 (Activation)         │ (None, 512)             │              0 │ bn_1[0][0]                   │
│ dropout_1 (Dropout)         │ (None, 512)             │              0 │ relu_1[0][0]                 │
│ dense_256 (Dense)           │ (None, 256)             │        131,328 │ dropout_1[0][0]              │
│ relu_2 (Activation)         │ (None, 256)             │              0 │ dense_256[0][0]              │
│ dropout_2 (Dropout)         │ (None, 256)             │              0 │ relu_2[0][0]                 │
│ output_softmax (Dense)      │ (None, 3)               │            771 │ dropout_2[0][0]              │
└─────────────────────────────┴─────────────────────────┴────────────────┴──────────────────────────────┘
 Total params: 3,740,675 (14.27 MB)
 Trainable params: 2,992,387 (11.42 MB)
 Non-trainable params: 748,288 (2.85 MB)
```
