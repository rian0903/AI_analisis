import sys
import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Pastikan path aman dengan raw string (r'...') agar \t tidak dibaca sebagai TAB
img_path = Path(r"D:/skripsi/dataset_large/test/Violence/real_3440.jpg")
if not img_path.exists():
    img_path = Path(r"D:\skripsi\dataset_large\test\Violence\real_3440.jpg")

if not img_path.exists():
    print(f"Error: File citra tidak ditemukan di: {img_path}")
    sys.exit(1)

print(f"[*] Memuat citra: {img_path.name}")
from src.predict import load_model
from src.utils import GradCAM

predictor = load_model("models/final_model.keras")
res = predictor.predict_image(img_path)

print(f"[*] Hasil Prediksi : {res['prediction']} ({res['confidence']*100:.2f}%)")

# Siapkan tensor masukan untuk Grad-CAM
img_bgr = cv2.imread(str(img_path))
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_float = cv2.resize(img_rgb, (224, 224)).astype(np.float32) / 255.0

analysis = predictor.human_analyzer.analyze(img_float)
input_dict = {
    "input_global": np.expand_dims(img_float, axis=0),
    "input_human": np.expand_dims(analysis["human_crop"], axis=0),
    "input_pose": np.expand_dims(analysis["pose_rel_vector"], axis=0),
    "has_human": np.array([[analysis["has_human"]]], dtype=np.float32),
    "has_pose": np.array([[analysis["has_pose"]]], dtype=np.float32),
}

print("[*] Menghitung atensi Grad-CAM layer Conv_1 MobileNetV2...")
grad_cam = GradCAM(predictor._model)
class_idx = predictor.class_names.index(res["prediction"])
heatmap = grad_cam.compute_heatmap(input_dict, class_index=class_idx)

orig_uint8 = np.uint8(img_float * 255)
colorised, overlay = grad_cam.overlay_heatmap(heatmap, orig_uint8)

# Buat folder output jika belum ada
out_dir = Path(r"D:/skripsi/output")
out_dir.mkdir(exist_ok=True)
out_file = out_dir / f"gradcam_{res['prediction'].lower()}_{img_path.stem}.png"

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f"Visualisasi Grad-CAM: {res['prediction']} ({res['confidence']*100:.2f}%)", fontsize=14, fontweight="bold")

axes[0].imshow(orig_uint8)
axes[0].set_title("Original Image (224x224)")
axes[0].axis("off")

axes[1].imshow(colorised)
axes[1].set_title("Grad-CAM Heatmap (Jet Colormap)")
axes[1].axis("off")

axes[2].imshow(overlay)
axes[2].set_title("Overlay Heatmap")
axes[2].axis("off")

plt.tight_layout()
plt.savefig(str(out_file), dpi=300, bbox_inches="tight")
plt.close()

print(f"[+] SUKSES! Gambar Grad-CAM berhasil dibuat dan disimpan di:")
print(f"    --> {out_file.resolve()}")
