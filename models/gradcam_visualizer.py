"""
gradcam_visualizer.py
=====================
Standalone script untuk menghasilkan visualisasi Grad-CAM pada model
Multi-Feature Content Moderation (MobileNetV2).

Menghasilkan tiga panel:
  1. Original  — gambar asli setelah preprocessing
  2. Heatmap   — peta aktivasi berwarna (JET colormap)
  3. Overlay   — gambar asli dengan heatmap ditimpa

Cara pakai
----------
  # Satu gambar, simpan ke models/gradcam_output/
  python models/gradcam_visualizer.py --image path/to/image.jpg

  # Satu gambar, simpan ke folder tertentu
  python models/gradcam_visualizer.py --image path/to/image.jpg --output_dir models/gradcam_output

  # Batch folder
  python models/gradcam_visualizer.py --folder path/to/folder --output_dir models/gradcam_output

  # Gunakan model tertentu
  python models/gradcam_visualizer.py --image img.jpg --model_path models/best_model_phase2.keras

  # Simpan 3 panel terpisah (original / heatmap / overlay)
  python models/gradcam_visualizer.py --image img.jpg --save_panels

Opsi
----
  --image           Path ke gambar tunggal.
  --folder          Path ke folder berisi gambar (batch mode).
  --model_path      Path ke file .keras (default: models/final_model.keras).
  --output_dir      Folder output (default: models/gradcam_output).
  --alpha           Transparansi overlay, 0–1 (default: 0.45).
  --colormap        Colormap OpenCV: jet | hot | cool | viridis | inferno | magma
                    (default: jet).
  --class_index     Paksa kelas tertentu (0=Safe,1=Violence,2=NSFW). Default: auto.
  --save_panels     Simpan tiga PNG terpisah selain gabungan.
  --no_title        Hilangkan judul dari gambar.
  --dpi             DPI output PNG (default: 150).
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Path setup — jalankan dari root proyek maupun langsung dari folder models/
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent          # d:\skripsi\models
_ROOT_DIR = _THIS_DIR.parent                         # d:\skripsi
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from tensorflow import keras

from src.config import CLASS_NAMES, IMAGE_SIZE, TOTAL_POSE_REL_DIM
from src.human_analyzer import HumanAnalyzer
from src.utils import GradCAM, get_class_color

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colormap mapping
# ---------------------------------------------------------------------------
COLORMAP_MAP: Dict[str, int] = {
    "jet":     cv2.COLORMAP_JET,
    "hot":     cv2.COLORMAP_HOT,
    "cool":    cv2.COLORMAP_COOL,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "inferno": cv2.COLORMAP_INFERNO,
    "magma":   cv2.COLORMAP_MAGMA,
    "bone":    cv2.COLORMAP_BONE,
    "plasma":  cv2.COLORMAP_PLASMA,
}

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


# ===========================================================================
# Core Grad-CAM visualizer
# ===========================================================================

class GradCAMVisualizer:
    """
    Wrapper tingkat tinggi untuk menghasilkan visualisasi Grad-CAM
    dari model multi-input MobileNetV2.
    """

    def __init__(
        self,
        model_path: str = "models/final_model.keras",
        image_size: Tuple[int, int] = IMAGE_SIZE,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.image_size = image_size
        self.colormap = colormap
        self.alpha = alpha

        logger.info("Memuat model dari %s ...", self.model_path)
        self.model: keras.Model = keras.models.load_model(str(self.model_path))
        logger.info("Model berhasil dimuat.")

        self.human_analyzer = HumanAnalyzer(image_size=self.image_size)
        self.grad_cam = GradCAM(self.model)
        logger.info(
            "GradCAM diinisialisasi | target_layer=%s",
            self.grad_cam.last_conv_layer_name,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_image(self, image_path: Path) -> np.ndarray:
        """Muat gambar sebagai float32 RGB dalam rentang [0, 1]."""
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Gagal membaca gambar: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.image_size[1], self.image_size[0]))
        return rgb.astype(np.float32) / 255.0

    def _build_inputs(self, img_float: np.ndarray) -> Dict[str, np.ndarray]:
        """Jalankan HumanAnalyzer dan susun dict input model."""
        analysis = self.human_analyzer.analyze(img_float)
        return {
            "input_global": np.expand_dims(img_float, 0),
            "input_human":  np.expand_dims(analysis["human_crop"], 0),
            "input_pose":   np.expand_dims(analysis["pose_rel_vector"], 0),
            "has_human":    np.array([[analysis["has_human"]]], dtype=np.float32),
            "has_pose":     np.array([[analysis["has_pose"]]], dtype=np.float32),
            "_analysis":    analysis,          # hanya untuk metadata, tidak masuk model
        }

    def _predict_and_heatmap(
        self,
        inputs: Dict[str, np.ndarray],
        class_index: Optional[int],
    ) -> Tuple[int, float, np.ndarray]:
        """Jalankan inferensi + hitung heatmap Grad-CAM."""
        model_inputs = {k: v for k, v in inputs.items() if not k.startswith("_")}

        probs = self.model.predict(model_inputs, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        target_idx = class_index if class_index is not None else pred_idx
        confidence = float(probs[pred_idx])

        heatmap = self.grad_cam.compute_heatmap(model_inputs, class_index=target_idx)
        return pred_idx, confidence, heatmap

    def _colorize_heatmap(
        self,
        heatmap: np.ndarray,
        original_uint8: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Ubah heatmap menjadi gambar berwarna dan overlay."""
        h, w = original_uint8.shape[:2]
        hm_resized = cv2.resize(heatmap, (w, h))
        hm_uint8 = np.uint8(255 * hm_resized)

        colorised = cv2.applyColorMap(hm_uint8, self.colormap)
        colorised = cv2.cvtColor(colorised, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(original_uint8, 1 - self.alpha, colorised, self.alpha, 0)
        return colorised, overlay

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def visualize(
        self,
        image_path: Path,
        output_dir: Path,
        class_index: Optional[int] = None,
        save_panels: bool = False,
        show_title: bool = True,
        dpi: int = 150,
    ) -> Path:
        """
        Hasilkan dan simpan visualisasi Grad-CAM untuk satu gambar.

        Parameters
        ----------
        image_path  : Path gambar sumber.
        output_dir  : Folder tujuan penyimpanan PNG.
        class_index : Paksa kelas target (None = gunakan prediksi model).
        save_panels : Jika True, simpan juga 3 PNG terpisah.
        show_title  : Tampilkan judul pada figure.
        dpi         : Resolusi PNG output.

        Returns
        -------
        Path ke file PNG utama (gabungan 3 panel).
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Memproses: %s", image_path.name)

        # 1. Muat dan preprocess gambar
        img_float = self._load_image(image_path)
        original_uint8 = np.uint8(img_float * 255)

        # 2. Susun input + inferensi + heatmap
        inputs = self._build_inputs(img_float)
        pred_idx, confidence, heatmap = self._predict_and_heatmap(inputs, class_index)

        analysis = inputs["_analysis"]
        pred_class = CLASS_NAMES[pred_idx]
        target_class = (
            CLASS_NAMES[class_index] if class_index is not None else pred_class
        )
        color = get_class_color(pred_class)

        logger.info(
            "  Prediksi: %s (%.1f%%) | Pipeline: %s | Person: %s | Pose: %s",
            pred_class, confidence * 100,
            analysis.get("pipeline", "?"),
            bool(analysis.get("has_human")),
            bool(analysis.get("has_pose")),
        )

        # 3. Warnai heatmap
        colorised, overlay = self._colorize_heatmap(heatmap, original_uint8)

        # 4. Buat figure utama (3 panel)
        fig = self._make_figure(
            original_uint8, colorised, overlay,
            pred_class=pred_class,
            target_class=target_class,
            confidence=confidence,
            analysis=analysis,
            color=color,
            show_title=show_title,
        )

        stem = image_path.stem
        out_path = output_dir / f"{stem}_gradcam.png"
        fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info("  Disimpan → %s", out_path)

        # 5. Panel terpisah (opsional)
        if save_panels:
            self._save_panels(
                original_uint8, colorised, overlay,
                output_dir, stem, dpi,
            )

        return out_path

    # ------------------------------------------------------------------
    # Figure builder
    # ------------------------------------------------------------------

    def _make_figure(
        self,
        original: np.ndarray,
        heatmap_colored: np.ndarray,
        overlay: np.ndarray,
        pred_class: str,
        target_class: str,
        confidence: float,
        analysis: dict,
        color: str,
        show_title: bool,
    ) -> plt.Figure:
        """Rakit figure matplotlib dengan 3 panel dan metadata."""

        fig = plt.figure(figsize=(16, 6), constrained_layout=True)
        fig.patch.set_facecolor("#0d1117")

        # ── Grid layout: 3 panel gambar + 1 kolom info ──────────────────────
        gs = fig.add_gridspec(1, 4, width_ratios=[3, 3, 3, 2.2])

        panels = [
            (original,        "Original",       "white"),
            (heatmap_colored, "Grad-CAM Heatmap", "#f0a500"),
            (overlay,         "Overlay",         "#00bfff"),
        ]

        for col, (img, title, title_color) in enumerate(panels):
            ax = fig.add_subplot(gs[0, col])
            ax.imshow(img)
            ax.set_title(title, color=title_color, fontsize=13,
                         fontweight="bold", pad=6)
            ax.axis("off")
            # Border berwarna sesuai prediksi
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(color)
                spine.set_linewidth(2.5)

        # ── Panel info kanan ────────────────────────────────────────────────
        ax_info = fig.add_subplot(gs[0, 3])
        ax_info.axis("off")
        ax_info.set_facecolor("#161b22")
        ax_info.patch.set_visible(True)

        pipeline = analysis.get("pipeline", "?")
        person_count = analysis.get("person_count", 0)
        has_human = bool(analysis.get("has_human"))
        has_pose  = bool(analysis.get("has_pose"))

        # Badge kelas berwarna
        badge_color = {
            "Safe":     "#2ecc71",
            "Violence": "#e67e22",
            "NSFW":     "#e74c3c",
        }.get(pred_class, "#95a5a6")

        lines = [
            ("", "white"),
            ("PREDIKSI", "#adbac7"),
            (f"  {pred_class}", badge_color),
            (f"  Keyakinan: {confidence * 100:.1f}%", "white"),
            ("", "white"),
            ("TARGET GRAD-CAM", "#adbac7"),
            (f"  Kelas: {target_class}", "#f0a500"),
            ("", "white"),
            ("ANALISIS", "#adbac7"),
            (f"  Pipeline: {pipeline}", "white"),
            (f"  Orang terdeteksi: {'Ya' if has_human else 'Tidak'}", "white"),
            (f"  Jumlah orang: {person_count}", "white"),
            (f"  Pose terdeteksi: {'Ya' if has_pose else 'Tidak'}", "white"),
            ("", "white"),
            ("LAYER CONV", "#adbac7"),
            (f"  {self.grad_cam.last_conv_layer_name}", "#79c0ff"),
        ]

        y = 0.97
        for text, text_color in lines:
            size = 9.5 if text.startswith("  ") else 9
            weight = "normal" if text.startswith("  ") else "bold"
            ax_info.text(
                0.05, y, text,
                transform=ax_info.transAxes,
                color=text_color,
                fontsize=size,
                fontweight=weight,
                va="top",
                fontfamily="monospace",
            )
            y -= 0.065

        # ── Super-title ──────────────────────────────────────────────────────
        if show_title:
            fig.suptitle(
                f"Grad-CAM Visualization  ·  {pred_class}  ·  {confidence * 100:.1f}%",
                color=color,
                fontsize=15,
                fontweight="bold",
            )

        return fig

    # ------------------------------------------------------------------
    # Save individual panels
    # ------------------------------------------------------------------

    def _save_panels(
        self,
        original: np.ndarray,
        heatmap_colored: np.ndarray,
        overlay: np.ndarray,
        output_dir: Path,
        stem: str,
        dpi: int,
    ) -> None:
        """Simpan tiga panel sebagai PNG terpisah."""
        panels = {
            "original": original,
            "heatmap":  heatmap_colored,
            "overlay":  overlay,
        }
        for name, img in panels.items():
            fig_p, ax_p = plt.subplots(figsize=(6, 6))
            fig_p.patch.set_facecolor("#0d1117")
            ax_p.imshow(img)
            ax_p.axis("off")
            ax_p.set_title(name.capitalize(), color="white", fontsize=12,
                           fontweight="bold")
            path_p = output_dir / f"{stem}_{name}.png"
            fig_p.savefig(str(path_p), dpi=dpi, bbox_inches="tight",
                          facecolor="#0d1117")
            plt.close(fig_p)
            logger.info("  Panel %s → %s", name, path_p)

    # ------------------------------------------------------------------
    # Batch folder
    # ------------------------------------------------------------------

    def visualize_folder(
        self,
        folder_path: Path,
        output_dir: Path,
        class_index: Optional[int] = None,
        save_panels: bool = False,
        show_title: bool = True,
        dpi: int = 150,
    ) -> None:
        """Proses semua gambar dalam folder."""
        images = sorted(
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
        )
        if not images:
            logger.warning("Tidak ada gambar ditemukan di %s", folder_path)
            return

        logger.info("Ditemukan %d gambar di %s", len(images), folder_path)
        for i, img_path in enumerate(images, 1):
            try:
                out = self.visualize(
                    img_path, output_dir,
                    class_index=class_index,
                    save_panels=save_panels,
                    show_title=show_title,
                    dpi=dpi,
                )
                logger.info("[%d/%d] Selesai → %s", i, len(images), out.name)
            except Exception as exc:
                logger.error("[%d/%d] Gagal memproses %s: %s",
                             i, len(images), img_path.name, exc)


# ===========================================================================
# Demo mode — jalankan dari file ini langsung
# ===========================================================================

def _run_demo(output_dir: Path, model_path: Path, dpi: int = 150) -> None:
    """
    Mode demo: gunakan gambar acak dari dataset_large/test/ jika tersedia,
    atau buat gambar noise sintetis untuk verifikasi pipeline.
    """
    import glob, random

    test_root = _ROOT_DIR / "dataset_large" / "test"
    image_files: list = []

    if test_root.exists():
        for cls_name in CLASS_NAMES:
            cls_dir = test_root / cls_name
            if cls_dir.exists():
                imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
                image_files.extend(imgs[:2])          # max 2 per kelas

    if not image_files:
        logger.info("Dataset tidak ditemukan. Membuat gambar demo sintetis …")
        output_dir.mkdir(parents=True, exist_ok=True)
        # Buat 3 gambar sintetis sederhana (1 per kelas)
        for i, cls_name in enumerate(CLASS_NAMES):
            demo_img = np.zeros((224, 224, 3), dtype=np.uint8)
            demo_img[:, :, i] = 180          # R=Safe, G=Violence, B=NSFW
            cv2.putText(demo_img, cls_name, (10, 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            p = output_dir / f"demo_{cls_name}.jpg"
            cv2.imwrite(str(p), demo_img)
            image_files.append(p)
        logger.info("Gambar demo sintetis dibuat di %s", output_dir)

    viz = GradCAMVisualizer(model_path=str(model_path))
    for img_path in image_files:
        try:
            viz.visualize(Path(img_path), output_dir, save_panels=True, dpi=dpi)
        except Exception as exc:
            logger.error("Demo gagal untuk %s: %s", img_path, exc)

    logger.info("Demo selesai. Output di: %s", output_dir)


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Grad-CAM Visualizer untuk Multi-Feature Content Moderation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src_grp = p.add_mutually_exclusive_group()
    src_grp.add_argument("--image",  type=str, default=None,
                         help="Path ke gambar tunggal.")
    src_grp.add_argument("--folder", type=str, default=None,
                         help="Path ke folder gambar (batch mode).")
    src_grp.add_argument("--demo",   action="store_true",
                         help="Jalankan mode demo (gambar acak dari dataset).")

    p.add_argument("--model_path",  default=str(_ROOT_DIR / "models" / "final_model.keras"),
                   help="Path ke file .keras (default: models/final_model.keras).")
    p.add_argument("--output_dir",  default=str(_ROOT_DIR / "models" / "gradcam_output"),
                   help="Folder output PNG (default: models/gradcam_output).")
    p.add_argument("--alpha",       type=float, default=0.45,
                   help="Transparansi overlay 0–1 (default: 0.45).")
    p.add_argument("--colormap",    choices=list(COLORMAP_MAP), default="jet",
                   help="Colormap heatmap (default: jet).")
    p.add_argument("--class_index", type=int, default=None,
                   choices=[0, 1, 2],
                   help="Paksa kelas target: 0=Safe, 1=Violence, 2=NSFW.")
    p.add_argument("--save_panels", action="store_true",
                   help="Simpan juga 3 PNG terpisah (original/heatmap/overlay).")
    p.add_argument("--no_title",    action="store_true",
                   help="Hilangkan judul dari figure.")
    p.add_argument("--dpi",         type=int, default=150,
                   help="DPI output PNG (default: 150).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    output_dir  = Path(args.output_dir)
    model_path  = Path(args.model_path)
    colormap_cv = COLORMAP_MAP[args.colormap]

    # ── Validasi model ──────────────────────────────────────────────────────
    if not model_path.exists():
        logger.error(
            "Model tidak ditemukan: %s\n"
            "Jalankan 'python src/train.py' terlebih dahulu, atau tentukan "
            "--model_path yang benar.",
            model_path,
        )
        sys.exit(1)

    # ── Mode demo ───────────────────────────────────────────────────────────
    if args.demo:
        _run_demo(output_dir, model_path, dpi=args.dpi)
        return

    # ── Inisialisasi visualizer ─────────────────────────────────────────────
    viz = GradCAMVisualizer(
        model_path=str(model_path),
        colormap=colormap_cv,
        alpha=args.alpha,
    )
    show_title = not args.no_title

    # ── Single image ────────────────────────────────────────────────────────
    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            logger.error("Gambar tidak ditemukan: %s", img_path)
            sys.exit(1)

        out = viz.visualize(
            img_path, output_dir,
            class_index=args.class_index,
            save_panels=args.save_panels,
            show_title=show_title,
            dpi=args.dpi,
        )
        print(f"\n✅  Visualisasi disimpan → {out}")

    # ── Folder (batch) ──────────────────────────────────────────────────────
    elif args.folder:
        folder = Path(args.folder)
        if not folder.is_dir():
            logger.error("Folder tidak ditemukan: %s", folder)
            sys.exit(1)

        viz.visualize_folder(
            folder, output_dir,
            class_index=args.class_index,
            save_panels=args.save_panels,
            show_title=show_title,
            dpi=args.dpi,
        )
        print(f"\n✅  Batch selesai. Output di → {output_dir}")

    else:
        print(
            "Tentukan --image, --folder, atau --demo.\n"
            "Gunakan --help untuk melihat semua opsi."
        )
        sys.exit(0)


if __name__ == "__main__":
    main()

