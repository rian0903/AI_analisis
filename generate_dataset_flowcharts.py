"""
generate_dataset_flowcharts.py
==============================
Menghasilkan gambar diagram alur pengumpulan, pengelompokan, dan pengolahan dataset
untuk skripsi (format PNG resolusi tinggi via Mermaid Kroki Engine).
"""

import io
import logging
import time
import urllib.request
from pathlib import Path
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("diagram_generator")

ASSETS_DIR = Path("D:/skripsi/assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

DIAGRAMS = {
    # 1. Alur Pengumpulan dan Pengelompokan Dataset
    "alur_pengumpulan_dan_pengelompokan_dataset": """flowchart TD
    subgraph SOURCING["1. SUMBER PENGUMPULAN DATASET (MULTI-SOURCE ACQUISITION)"]
        direction TB
        S1["<b>Kaggle Intel Image Classification</b><br/>Citra Pemandangan, Bangunan, Alam<br/><i>(Representasi Citra Normal / Safe)</i>"]
        S2["<b>Kaggle Violence vs Non-Violence 11K</b><br/>Citra Penyerangan, Senjata, Aksi Fisik<br/><i>(Representasi Konten Kekerasan)</i>"]
        S3["<b>Hugging Face / Civitai (deepghs/nsfw_detect)</b><br/>Citra Pornografi, Ketelanjangan, Erotis<br/><i>(Representasi Konten NSFW Dewasa)</i>"]
        S4["<b>Dataset Ilustrasi 2D & Anime</b><br/>Anime Safe, Anime Action/Violence, Anime NSFW<br/><i>(Mengatasi Masalah Domain Gap)</i>"]
    end

    subgraph BALANCING["2. STRATEGI KESEIMBANGAN DOMAIN (50:50 MIXED-DOMAIN)"]
        REAL["<b>Foto Dunia Nyata (Real-World Photos)</b><br/>50% Komposisi per Kelas"]
        ANIME["<b>Ilustrasi Digital & 2D Anime</b><br/>50% Komposisi per Kelas"]
        RAW_POOL["<b>Pool Citra Mentah Terkumpul</b><br/>Format: .jpg, .jpeg, .png, .webp"]
    end

    subgraph CLEANSING["3. VALIDASI INTEGRITAS & AUDIT DUPLIKASI"]
        V_CORRUPT{"Validasi Citra & Header<br/>(Pillow Image.verify)"}
        DISCARD["Karantina / Hapus Citra Rusak"]
        SHA["<b>Pemeriksaan Hash Kriptografis</b><br/>SHA-256 / MD5 Hash per File"]
        DUP_CHECK{"Apakah Citra<br/>Duplikat / Identik?"}
        CONFLICT_CHECK{"Apakah Terjadi<br/>Label Conflict?"}
        QUARANTINE["Pindahkan ke:<br/><code>dataset_large_excluded_duplicates/</code>"]
        CLEAN_POOL["<b>Pool Citra Terverifikasi & Unik</b><br/>Bebas Kontaminasi Duplikat"]
    end

    subgraph GROUPING["4. PENGELOMPOKAN KELAS MUTUALLY-EXCLUSIVE"]
        C_SAFE["<b>Kelas 0: SAFE</b><br/>Aman, Pemandangan, Aktivitas Wajar<br/>(Total: 1.700 Citra)"]
        C_VIO["<b>Kelas 1: VIOLENCE</b><br/>Kekerasan Fisik, Perkelahian, Senjata<br/>(Total: 1.700 Citra)"]
        C_NSFW["<b>Kelas 2: NSFW</b><br/>Pornografi, Ketelanjangan, Area Sensitif<br/>(Total: 1.700 Citra)"]
    end

    subgraph SPLITTING["5. STRATIFIED DATASET SPLIT (RASIO 70 : 15 : 15)"]
        SPLIT_ENGINE["<b>Stratified Random Splitting</b><br/>(Seed=42, Seimbang per Kelas & Domain)"]
        TRAIN_SET["<b>TRAINING SET (70%)</b><br/>• 3.570 - 3.600 Citra<br/>• 1.200 per Kelas<br/><i>(Untuk Pembelajaran Bobot Model)</i>"]
        VAL_SET["<b>VALIDATION SET (15%)</b><br/>• 750 Citra<br/>• 250 per Kelas<br/><i>(Tuning Hiperparameter & Early Stopping)</i>"]
        TEST_SET["<b>TEST SET (15%)</b><br/>• 750 Citra<br/>• 250 per Kelas<br/><i>(Evaluasi Independen Akhir / Unseen Data)</i>"]
    end

    S1 --> REAL
    S2 --> REAL
    S3 --> REAL
    S4 --> ANIME

    REAL --> RAW_POOL
    ANIME --> RAW_POOL

    RAW_POOL --> V_CORRUPT
    V_CORRUPT -- "Corrupt / Gagal Buka" --> DISCARD
    V_CORRUPT -- "Valid & Dapat Dibaca" --> SHA

    SHA --> DUP_CHECK
    DUP_CHECK -- "Ya (Duplikat Identik)" --> CONFLICT_CHECK
    CONFLICT_CHECK -- "Beda Label (Konflik)" --> QUARANTINE
    CONFLICT_CHECK -- "Label Sama (Redundan)" --> QUARANTINE
    DUP_CHECK -- "Tidak (Unik)" --> CLEAN_POOL

    CLEAN_POOL --> C_SAFE
    CLEAN_POOL --> C_VIO
    CLEAN_POOL --> C_NSFW

    C_SAFE --> SPLIT_ENGINE
    C_VIO --> SPLIT_ENGINE
    C_NSFW --> SPLIT_ENGINE

    SPLIT_ENGINE --> TRAIN_SET
    SPLIT_ENGINE --> VAL_SET
    SPLIT_ENGINE --> TEST_SET
""",

    # 2. Alur Pengolahan Dataset untuk Train Model
    "alur_pengolahan_dataset_train_model": """flowchart TD
    subgraph DATA_INPUT["1. INPUT PARTISI DATASET"]
        D_TRAIN["<b>Dataset Partisi Latih (Train Set)</b><br/>70% Data Terstruktur (3.600 Citra)"]
        D_VAL["<b>Dataset Partisi Validasi & Uji</b><br/>Val (15%) & Test (15%)"]
    end

    subgraph PREPROCESSING["2. PRA-PENGOLAHAN CITRA STANDAR (STANDARDIZATION)"]
        P_RESIZE["<b>Bilinear Resizing</b><br/>Citra diubah baku ke resolusi (224 x 224 x 3)"]
        P_COLOR["<b>Color Space Verification</b><br/>Konversi format RGBA / Grayscale ke 3-Channel RGB"]
        P_NORM["<b>Normalisasi Nilai Piksel</b><br/>Rescaling nilai piksel dari [0, 255] ke rentang [-1.0, 1.0]"]
    end

    subgraph AUGMENTATION["3. APPEARANCE-ONLY AUGMENTATION (KHUSUS DATA LATIH)"]
        AUG_EXP["<b>Anti-Shortcut Augmentation Pipeline</b><br/>(Keras Sequential Layers)"]
        A_BRIGHT["<b>Random Brightness</b> (±20% Jitter)"]
        A_CONT["<b>Random Contrast</b> (±20% Jitter)"]
        A_COLOR["<b>Random Saturation & Hue</b> (Menghilangkan bias warna merah darah)"]
        A_GRAY["<b>Random Grayscale</b> (Probabilitas 20% - Memaksa pembelajaran kontur)"]
        NO_GEOM["<b>CATATAN PENTING:</b><br/>Transformasi Geometri (Rotasi, Flip, Zoom) DITIADAKAN<br/>agar koordinat landmark pose & bounding box tetap sinkron!"]
    end

    subgraph EXTRACTION["4. EKSTRAKSI FITUR MULTI-CABANG (MULTI-FEATURE EXTRACTION)"]
        direction TB
        F_GLOB["<b>Cabang 1: Global Context Feature</b><br/>MobileNetV2 Backbone + Global Average Pooling (GAP)<br/>➔ <b>1.280 Dimensi</b>"]
        
        MP_DETECT["<b>MediaPipe Person & Pose Detector</b><br/>Deteksi Keberadaan Subjek Manusia & Sendi Tubuh"]
        
        F_HUMAN["<b>Cabang 2: Human Appearance Crop</b><br/>Bounding Box Manusia + 15% Padding Ekstra<br/>MobileNetV2 GAP + Modality Dropout (p=0.15)<br/>➔ <b>1.280 Dimensi</b> (atau Zero Vector jika nihil)"]
        
        F_POSE["<b>Cabang 3: Pose Keypoints</b><br/>12 Sendi Tubuh Utama (Bahu, Siku, Pinggul, Lutut, dll)<br/>Format: [x, y, visibility] (36 Dimensi) ➔ Dense(64, ReLU)<br/>➔ <b>64 Dimensi</b>"]
        
        F_SPAT["<b>Cabang 4: Relasi Geometri Spasial</b><br/>Interaksi Spasial Maks. 3 Orang (Jarak Euclidean, IoU, Δx)<br/>➔ <b>18 Dimensi</b>"]
        
        F_GATING["<b>Gating Flags (Kondisi Modalitas)</b><br/>[has_human, has_pose]<br/>➔ <b>2 Dimensi</b>"]
    end

    subgraph CACHING["5. AKSELERASI PELATIHAN: OFFLINE FEATURE CACHING"]
        NPZ_SAVE["<b>Serialisasi Komputasi Offline</b><br/>Simpan seluruh vektor ke berkas biner terkompresi:<br/><code>features_cache/{split}_{filename}.npz</code>"]
        ACCEL_BENEFIT["<b>Keuntungan Teknis:</b><br/>Pelatihan 15x-20x lebih cepat karena tidak perlu<br/>mengekstrak CNN & Pose berulang di setiap epoch"]
    end

    subgraph FEEDING["6. PIPELINE FEEDING & PELATIHAN MODEL"]
        TF_DATA["<b>TensorFlow Data Generator</b><br/>• Batch Size: 32 sampel<br/>• Dynamic Batch Shuffling (Buffer=1024)"]
        CLASS_W["<b>Class Weight Balancing</b><br/>Pembobotan otomatis mengatasi sedikit skewness data"]
        TRAIN_STEP["<b>Two-Phase Model Training:</b><br/>• Fase 1: Frozen Backbone (Head Tuning, lr=1e-3)<br/>• Fase 2: Fine-Tuning Layer Atas (lr=1e-5, Cosine Decay)<br/>• Label Smoothing Categorical Cross-Entropy"]
        FINAL_MODEL["<b>Bobot Model Optimal (.keras)</b><br/>Tersimpan di <code>models/final_model.keras</code>"]
    end

    D_TRAIN --> P_RESIZE
    D_VAL --> P_RESIZE
    P_RESIZE --> P_COLOR
    P_COLOR --> P_NORM

    P_NORM -- "Jalur Train" --> AUG_EXP
    AUG_EXP --> A_BRIGHT
    AUG_EXP --> A_CONT
    AUG_EXP --> A_COLOR
    AUG_EXP --> A_GRAY
    AUG_EXP -.-> NO_GEOM

    AUG_EXP --> F_GLOB
    AUG_EXP --> MP_DETECT

    P_NORM -- "Jalur Val / Test (Tanpa Augmentasi)" --> F_GLOB
    P_NORM -- "Jalur Val / Test" --> MP_DETECT

    MP_DETECT --> F_HUMAN
    MP_DETECT --> F_POSE
    MP_DETECT --> F_SPAT
    MP_DETECT --> F_GATING

    F_GLOB --> NPZ_SAVE
    F_HUMAN --> NPZ_SAVE
    F_POSE --> NPZ_SAVE
    F_SPAT --> NPZ_SAVE
    F_GATING --> NPZ_SAVE
    NPZ_SAVE --> ACCEL_BENEFIT

    NPZ_SAVE --> TF_DATA
    CLASS_W --> TF_DATA
    TF_DATA --> TRAIN_STEP
    TRAIN_STEP --> FINAL_MODEL
""",

    # 3. Diagram Terpadu End-to-End
    "alur_lengkap_pipeline_dataset_ke_training": """flowchart LR
    subgraph STAGE1["TAHAP 1: AKUISISI & SUMBER"]
        S1["Kaggle & HuggingFace<br/>(Safe, Violence, NSFW)"]
        S2["Dataset 2D Anime<br/>(50% Komposisi)"]
    end

    subgraph STAGE2["TAHAP 2: INTEGRITAS & FILTER"]
        F1["Pillow Verify<br/>(Cek Corrupt)"]
        F2["SHA-256 Deduplikasi<br/>& Karantina Konflik"]
    end

    subgraph STAGE3["TAHAP 3: PARTISI DATASET"]
        SP["Stratified Split (70:15:15)"]
        SP1["Train (3.600)"]
        SP2["Val (750)"]
        SP3["Test (750)"]
    end

    subgraph STAGE4["TAHAP 4: PREPROCESSING & AUG"]
        PR["Resize 224x224 & [-1, 1]"]
        AG["Appearance Augmentation<br/>(Contrast, Bright, Hue, Gray)"]
    end

    subgraph STAGE5["TAHAP 5: MULTI-FEATURE EXTRACTION"]
        MF1["Global Context (1.280d)"]
        MF2["Human Crop + ModDrop (1.280d)"]
        MF3["MediaPipe Pose 12 Sendi (64d)"]
        MF4["Spatial Geometry (18d) + Gates (2d)"]
    end

    subgraph STAGE6["TAHAP 6: CACHING & TRAINING"]
        CH["Cache Offline (.npz)<br/>15x-20x Lebih Cepat"]
        TR["Two-Phase Training<br/>MobileNetV2 Multi-Fusion"]
        MD["Model Terbaik (.keras)"]
    end

    S1 --> F1
    S2 --> F1
    F1 --> F2
    F2 --> SP
    SP --> SP1
    SP --> SP2
    SP --> SP3
    SP1 --> PR
    SP2 --> PR
    SP3 --> PR
    PR --> AG
    AG --> MF1
    AG --> MF2
    AG --> MF3
    AG --> MF4
    MF1 --> CH
    MF2 --> CH
    MF3 --> CH
    MF4 --> CH
    CH --> TR
    TR --> MD
"""
}

def render_diagram(name: str, mermaid_code: str, retries: int = 3):
    out_path = ASSETS_DIR / f"{name}.png"
    url = "https://kroki.io/mermaid/png"
    req = urllib.request.Request(
        url,
        data=mermaid_code.strip().encode("utf-8"),
        headers={"Content-Type": "text/plain; charset=utf-8", "User-Agent": "Mozilla/5.0"}
    )
    
    for attempt in range(1, retries + 1):
        try:
            logger.info("[%d/%d] Merender diagram: %s ...", attempt, retries, name)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
                
            im = Image.open(io.BytesIO(data))
            padding = 28
            final_im = Image.new("RGB", (im.width + padding * 2, im.height + padding * 2), (255, 255, 255))
            if im.mode == "RGBA":
                final_im.paste(im, (padding, padding), im)
            else:
                final_im.paste(im, (padding, padding))
                
            final_im.save(out_path, format="PNG", optimize=True)
            logger.info("--> Berhasil menyimpan %s | Ukuran: %dx%d (%d KB)",
                        out_path.name, final_im.width, final_im.height, out_path.stat().st_size // 1024)
            return True
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="ignore")
            logger.error("HTTP Error %d pada %s: %s", err.code, name, detail[:250])
            break
        except Exception as exc:
            logger.warning("Percobaan %d gagal untuk %s: %s", attempt, name, exc)
            time.sleep(2)
            
    return False

def main():
    logger.info("Memulai pembuatan gambar alur dataset...")
    success = 0
    for name, code in DIAGRAMS.items():
        if render_diagram(name, code):
            success += 1
    logger.info("Selesai! %d dari %d diagram berhasil disimpan di %s", success, len(DIAGRAMS), ASSETS_DIR)

if __name__ == "__main__":
    main()
