
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.predict import load_model
from src.utils import GradCAM


# ============================================================
# 1. KONFIGURASI
# ============================================================

DATASET_DIR = Path(
    r"D:/skripsi/dataset_large/test"
)

OUTPUT_DIR = Path(
    r"D:/skripsi/output/gradcam_batch"
)

IMAGE_SIZE = (224, 224)

# PILIH FILE YANG AKAN DIPROSES
# Nama file harus sesuai dengan nama di dalam folder dataset.

SELECTED_IMAGES = {

    "Safe": [
        "real_mountain_518.jpg",
        "real_sea_8201.jpg",
        "real_street_1323.jpg"
    ],

    "Violence": [
        "real_3440.jpg",
        "real_3410.jpg",
        "real_4002.jpg",
    ],

    "NSFW": [
        "real_4619.jpeg",
        "real_4797.jpeg",
        "real_5435.jpeg",
    ],

}


# ============================================================
# 2. PERSIAPAN OUTPUT
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}


# ============================================================
# 3. LOAD MODEL
# ============================================================

print("=" * 65)
print("BATCH GRAD-CAM MULTI-FOLDER")
print("=" * 65)

print("\n[*] Memuat model...")

predictor = load_model(
    "models/final_model.keras"
)

grad_cam = GradCAM(
    predictor._model
)

print("[+] Model berhasil dimuat.")


# ============================================================
# 4. FUNGSI PEMROSESAN GRAD-CAM
# ============================================================

def process_image(img_path, output_folder):

    print(f"\n[*] Memuat gambar: {img_path.name}")

    # Validasi file
    if not img_path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {img_path}"
        )

    if img_path.suffix.lower() not in EXTENSIONS:
        raise ValueError(
            "Format gambar tidak didukung."
        )

    # --------------------------------------------------------
    # MEMBACA GAMBAR
    # --------------------------------------------------------

    img_bgr = cv2.imread(
        str(img_path)
    )

    if img_bgr is None:
        raise ValueError(
            "Gambar gagal dibaca oleh OpenCV."
        )

    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    img_float = cv2.resize(
        img_rgb,
        IMAGE_SIZE
    ).astype(np.float32) / 255.0

    # --------------------------------------------------------
    # PREDIKSI MODEL
    # --------------------------------------------------------

    res = predictor.predict_image(
        img_path
    )

    prediction = res["prediction"]
    confidence = res["confidence"]

    print(
        f"[*] Prediksi: {prediction}"
    )

    print(
        f"[*] Confidence: {confidence * 100:.2f}%"
    )

    # --------------------------------------------------------
    # ANALISIS FITUR MANUSIA
    # --------------------------------------------------------

    analysis = predictor.human_analyzer.analyze(
        img_float
    )

    input_dict = {

        "input_global": np.expand_dims(
            img_float,
            axis=0
        ),

        "input_human": np.expand_dims(
            analysis["human_crop"],
            axis=0
        ),

        "input_pose": np.expand_dims(
            analysis["pose_rel_vector"],
            axis=0
        ),

        "has_human": np.array(
            [[analysis["has_human"]]],
            dtype=np.float32
        ),

        "has_pose": np.array(
            [[analysis["has_pose"]]],
            dtype=np.float32
        ),

    }

    # --------------------------------------------------------
    # MENGHITUNG GRAD-CAM
    # --------------------------------------------------------

    class_idx = predictor.class_names.index(
        prediction
    )

    print("[*] Menghitung Grad-CAM...")

    heatmap = grad_cam.compute_heatmap(
        input_dict,
        class_index=class_idx
    )

    orig_uint8 = np.uint8(
        img_float * 255
    )

    colorised, overlay = grad_cam.overlay_heatmap(
        heatmap,
        orig_uint8
    )

    # --------------------------------------------------------
    # VISUALISASI
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    fig.suptitle(
        f"Grad-CAM: {prediction} "
        f"({confidence * 100:.2f}%)\n"
        f"Image: {img_path.name}",
        fontsize=14,
        fontweight="bold"
    )

    axes[0].imshow(
        orig_uint8
    )

    axes[0].set_title(
        "Original Image (224x224)"
    )

    axes[0].axis("off")

    axes[1].imshow(
        colorised
    )

    axes[1].set_title(
        "Grad-CAM Heatmap"
    )

    axes[1].axis("off")

    axes[2].imshow(
        overlay
    )

    axes[2].set_title(
        "Overlay Heatmap"
    )

    axes[2].axis("off")

    plt.tight_layout()

    # --------------------------------------------------------
    # SIMPAN HASIL
    # --------------------------------------------------------

    output_file = output_folder / (
        f"gradcam_{prediction.lower()}_"
        f"{img_path.stem}.png"
    )

    plt.savefig(
        str(output_file),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"[+] Berhasil disimpan: {output_file.name}"
    )

    return prediction, confidence, output_file


# ============================================================
# 5. EKSEKUSI BATCH MULTI-FOLDER
# ============================================================

total = 0
success = 0
failed = 0

summary = []

for folder_name, selected_files in SELECTED_IMAGES.items():

    input_folder = DATASET_DIR / folder_name

    output_folder = OUTPUT_DIR / folder_name

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)

    print(
        f"KATEGORI DATASET: {folder_name}"
    )

    print(
        f"JUMLAH FILE DIPILIH: {len(selected_files)}"
    )

    print("=" * 65)

    for index, filename in enumerate(
        selected_files,
        start=1
    ):

        img_path = input_folder / filename

        total += 1

        print(
            f"\n[{folder_name}] "
            f"Proses {index}/{len(selected_files)}"
        )

        try:

            prediction, confidence, output_file = (
                process_image(
                    img_path,
                    output_folder
                )
            )

            success += 1

            summary.append({

                "folder": folder_name,

                "file": filename,

                "prediction": prediction,

                "confidence": confidence,

                "status": "SUCCESS"

            })

        except Exception as error:

            failed += 1

            print(
                f"[!] GAGAL: {filename}"
            )

            print(
                f"[!] Error: {error}"
            )

            summary.append({

                "folder": folder_name,

                "file": filename,

                "prediction": "-",

                "confidence": 0,

                "status": "FAILED"

            })


# ============================================================
# 6. RINGKASAN HASIL
# ============================================================

print("\n")
print("=" * 65)
print("RINGKASAN HASIL BATCH GRAD-CAM")
print("=" * 65)

print(f"Total file dipilih : {total}")
print(f"Berhasil           : {success}")
print(f"Gagal              : {failed}")

print("\nDETAIL HASIL:")

for item in summary:

    print(
        f"[{item['folder']}] "
        f"{item['file']} | "
        f"{item['prediction']} | "
        f"{item['confidence'] * 100:.2f}% | "
        f"{item['status']}"
    )

print("\nRINGKASAN PER KATEGORI:")

for folder_name in SELECTED_IMAGES:

    items = [
        item for item in summary
        if item["folder"] == folder_name
    ]

    category_success = sum(
        item["status"] == "SUCCESS"
        for item in items
    )

    print(
        f"{folder_name}: "
        f"{category_success}/{len(items)} berhasil"
    )

print("\n" + "=" * 65)
print("[+] PROSES BATCH GRAD-CAM SELESAI")
print(
    f"[+] Folder output: {OUTPUT_DIR.resolve()}"
)
print("=" * 65)
