"""
generate_ui_screenshots.py
==========================
Script untuk menghasilkan tampilan visual (mockup realistis) dari:
  1. Grad-CAM Visualization (Original + Heatmap + Overlay)
  2. Antarmuka Halaman Utama Streamlit
  3. Hasil Klasifikasi & Distribusi Probabilitas (Streamlit)
  4. Antarmuka Aplikasi Desktop (CustomTkinter)

Jalankan:
  cd d:\\skripsi
  python models/generate_ui_screenshots.py

Output disimpan di: models/ui_screenshots/
"""

import sys
import logging
from pathlib import Path
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

matplotlib.use("Agg")
matplotlib.rcParams["figure.dpi"] = 150
matplotlib.rcParams["font.family"] = "DejaVu Sans"

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

OUT_DIR = _ROOT / "models" / "ui_screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Palet warna global ───────────────────────────────────────────────────────
BG_DARK  = "#0d1117"
BG_CARD  = "#161b22"
BG_PANEL = "#1e293b"
BG_DEEP  = "#0f172a"
COL_SAFE = "#2ecc71"
COL_VIO  = "#e67e22"
COL_NSFW = "#e74c3c"
COL_BLUE = "#667eea"
COL_CYAN = "#38bdf8"
COL_TEXT = "#ccd6f6"
COL_MUTED= "#8892b0"
COL_WHITE= "#f8fafc"


# ============================================================================
# HELPER: draw rounded rectangle
# ============================================================================
def rrect(ax, x, y, w, h, r=0.015, fc="#161b22", ec="none", lw=1, zorder=1, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=zorder, alpha=alpha,
        clip_on=False,
    )
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=9, color=COL_TEXT, weight="normal", ha="left", va="top",
        alpha=1.0, zorder=5, transform=None, fontfamily=None):
    if transform is None:
        transform = ax.transAxes
    kw = {"fontweight": weight}
    if fontfamily:
        kw["fontfamily"] = fontfamily
    return ax.text(x, y, s, transform=transform,
                   fontsize=size, color=color, ha=ha, va=va,
                   alpha=alpha, zorder=zorder, **kw)


def progress_bar(ax, x, y, w, h, pct, color, bg="#1e293b", label="", zorder=4):
    """Draw a horizontal progress bar in axes coordinates."""
    rrect(ax, x, y, w, h, r=0.004, fc=bg, ec="none", zorder=zorder - 1)
    if pct > 0:
        rrect(ax, x, y, w * pct, h, r=0.004, fc=color, ec="none", zorder=zorder)
    if label:
        txt(ax, x + w + 0.012, y + h / 2, label, size=8, color=COL_TEXT,
            va="center", zorder=zorder + 1)


# ============================================================================
# 1. GRAD-CAM VISUALIZATION
# ============================================================================

def _make_synthetic_scene(label: str = "Safe") -> np.ndarray:
    """Buat gambar sintetis 224×224 yang berbeda per kelas."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    if label == "Safe":
        img[:] = (30, 60, 30)
        cv2.circle(img, (112, 112), 60, (80, 200, 100), -1)
        cv2.rectangle(img, (60, 160), (164, 210), (60, 160, 70), -1)
    elif label == "Violence":
        img[:] = (40, 20, 20)
        pts = np.array([[80, 60], [144, 60], [180, 160], [112, 190], [44, 160]], np.int32)
        cv2.fillPoly(img, [pts], (220, 100, 30))
        cv2.line(img, (80, 100), (144, 100), (255, 50, 50), 4)
    else:  # NSFW
        img[:] = (30, 20, 40)
        cv2.ellipse(img, (112, 100), (50, 70), 0, 0, 360, (180, 100, 160), -1)
        cv2.rectangle(img, (70, 155), (154, 215), (140, 80, 120), -1)

    for _ in range(600):
        x, y = np.random.randint(0, 224, 2)
        r = np.random.randint(2, 8)
        c = tuple(np.random.randint(80, 200, 3).tolist())
        cv2.circle(img, (x, y), r, c, -1)

    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _make_heatmap(img_shape, focus_x=0.55, focus_y=0.45) -> np.ndarray:
    h, w = img_shape[:2]
    hm = np.zeros((h, w), np.float32)
    for _ in range(4):
        cx = int(np.random.uniform(0.3, 0.75) * w)
        cy = int(np.random.uniform(0.25, 0.70) * h)
        sx = np.random.randint(25, 70)
        sy = np.random.randint(25, 70)
        Y, X = np.ogrid[:h, :w]
        blob = np.exp(-((X - cx) ** 2) / (2 * sx ** 2) - ((Y - cy) ** 2) / (2 * sy ** 2))
        hm += blob * np.random.uniform(0.5, 1.0)
    hm = np.clip(hm / (hm.max() + 1e-6), 0, 1)
    return hm


def generate_gradcam_screenshot(label="Safe", conf=0.924):
    color_map = {"Safe": COL_SAFE, "Violence": COL_VIO, "NSFW": COL_NSFW}
    color = color_map.get(label, "#667eea")

    orig = _make_synthetic_scene(label)
    hm_raw = _make_heatmap(orig.shape)
    hm_uint8 = np.uint8(255 * hm_raw)
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig, 0.55, hm_color, 0.45, 0)

    fig = plt.figure(figsize=(16, 6), facecolor=BG_DARK)
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[3, 3, 3, 2.2],
                           wspace=0.06, left=0.02, right=0.98, top=0.88, bottom=0.05)

    panels = [
        (orig,     "Original",         COL_WHITE),
        (hm_color, "Grad-CAM Heatmap", "#f0a500"),
        (overlay,  "Overlay",          COL_CYAN),
    ]

    for col, (img, title, tc) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img)
        ax.set_title(title, color=tc, fontsize=13, fontweight="bold", pad=6)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

    ax_i = fig.add_subplot(gs[0, 3])
    ax_i.set_facecolor(BG_CARD)
    ax_i.axis("off")
    for spine in ax_i.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#30363d")

    info_lines = [
        ("", COL_WHITE, 8, "normal"),
        ("PREDIKSI", COL_MUTED, 8.5, "bold"),
        (f"  {label}", color, 11, "bold"),
        (f"  Keyakinan: {conf*100:.1f}%", COL_WHITE, 9, "normal"),
        ("", COL_WHITE, 8, "normal"),
        ("TARGET GRAD-CAM", COL_MUTED, 8.5, "bold"),
        (f"  Kelas: {label}", "#f0a500", 9, "normal"),
        ("", COL_WHITE, 8, "normal"),
        ("ANALISIS", COL_MUTED, 8.5, "bold"),
        ("  Pipeline: global+human+pose", COL_WHITE, 8.5, "normal"),
        ("  Orang terdeteksi: Ya", COL_WHITE, 8.5, "normal"),
        ("  Jumlah orang: 1", COL_WHITE, 8.5, "normal"),
        ("  Pose terdeteksi: Ya", COL_WHITE, 8.5, "normal"),
        ("", COL_WHITE, 8, "normal"),
        ("LAYER CONV", COL_MUTED, 8.5, "bold"),
        ("  Conv_1", "#79c0ff", 8.5, "normal"),
    ]

    y = 0.95
    for text, tc, sz, fw in info_lines:
        ax_i.text(0.07, y, text, transform=ax_i.transAxes,
                  fontsize=sz, color=tc, fontweight=fw,
                  va="top", fontfamily="monospace")
        y -= 0.063

    fig.suptitle(
        f"Grad-CAM Visualization  ·  {label}  ·  {conf*100:.1f}%",
        color=color, fontsize=15, fontweight="bold", y=0.97,
    )

    out = OUT_DIR / f"gradcam_{label.lower()}.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    log.info("Saved: %s", out.name)
    return out


# ============================================================================
# 2. STREAMLIT HALAMAN UTAMA
# ============================================================================

def generate_streamlit_home():
    fig = plt.figure(figsize=(18, 11), facecolor="#0f0f23")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#0f0f23")

    # ── Browser chrome ───────────────────────────────────────────────────────
    rrect(ax, 0.0, 0.94, 1.0, 0.06, r=0.0, fc="#1c1c2e", ec="none", zorder=1)
    # Dots
    for i, c in enumerate(["#ff5f57", "#ffbd2e", "#28ca41"]):
        circ = plt.Circle((0.015 + i * 0.018, 0.969), 0.006,
                           color=c, transform=ax.transAxes, zorder=5)
        ax.add_patch(circ)
    # Address bar
    rrect(ax, 0.1, 0.950, 0.65, 0.030, r=0.004, fc="#2d2d44", ec="#444", lw=0.5, zorder=3)
    txt(ax, 0.5, 0.967, "🔒  localhost:8501  —  Multi-Feature Content Moderation AI",
        size=8.5, color="#aaaacc", ha="center", va="center")

    # ── Sidebar ──────────────────────────────────────────────────────────────
    rrect(ax, 0.0, 0.0, 0.195, 0.940, r=0.0, fc="#141420", ec="none", zorder=1)
    txt(ax, 0.015, 0.905, "🛡️ Content Moderation AI", size=10, color=COL_TEXT, weight="bold")

    # Divider
    ax.plot([0.005, 0.185], [0.885, 0.885], color="#2d2d44", lw=0.8,
            transform=ax.transAxes, zorder=4)

    # Model status badge
    rrect(ax, 0.008, 0.855, 0.180, 0.025, r=0.004, fc="#1a3d2b", ec=COL_SAFE, lw=0.8, zorder=3)
    txt(ax, 0.014, 0.874, "✅  Multi-Feature Model Loaded", size=8, color=COL_SAFE, weight="bold")

    # Info card sidebar
    rrect(ax, 0.008, 0.785, 0.180, 0.065, r=0.006, fc=BG_CARD, ec="#30363d", lw=0.5, zorder=3)
    for i, line in enumerate([
        "Backbone:  MobileNetV2",
        "Branches:  Global + Human + Pose",
        "Classes:   Safe · Violence · NSFW",
    ]):
        txt(ax, 0.013, 0.843 - i * 0.021, line, size=7.5, color=COL_TEXT)

    ax.plot([0.005, 0.185], [0.775, 0.775], color="#2d2d44", lw=0.8,
            transform=ax.transAxes, zorder=4)
    txt(ax, 0.013, 0.760, "MobileNetV2 Multi-Feature\nFusion Pipeline",
        size=7, color=COL_MUTED, va="top")

    # ── Main content area ────────────────────────────────────────────────────
    # Header
    txt(ax, 0.5, 0.916, "🛡️ Content Moderation AI", size=20, color="#a78bfa",
        weight="bold", ha="center")
    txt(ax, 0.5, 0.890, "MobileNetV2 Multi-Feature Classification Architecture",
        size=10, color=COL_MUTED, ha="center")

    # Upload column
    rrect(ax, 0.205, 0.08, 0.360, 0.785, r=0.008, fc="#1a1a2e", ec="#2d2d44", lw=0.5, zorder=2)
    txt(ax, 0.213, 0.855, "📁  Upload Image", size=10, color=COL_TEXT, weight="bold")
    ax.plot([0.213, 0.555], [0.843, 0.843], color=COL_BLUE, lw=2,
            transform=ax.transAxes, zorder=4)

    # Upload drop zone
    rrect(ax, 0.215, 0.280, 0.342, 0.550, r=0.012, fc="#12121f",
          ec="#30363d", lw=1.0, zorder=3, alpha=0.8)
    # Dashed border simulation
    for dy in np.linspace(0.282, 0.828, 25):
        ax.plot([0.217, 0.555], [dy, dy], color="#2a2a40",
                lw=0.3, transform=ax.transAxes, zorder=3, alpha=0.3)
    txt(ax, 0.387, 0.600, "🖼️", size=30, color="#445", ha="center", va="center")
    txt(ax, 0.387, 0.555, "Browse files", size=10, color="#667eea",
        ha="center", weight="bold")
    txt(ax, 0.387, 0.530, "JPG · PNG · BMP · WEBP", size=8.5,
        color=COL_MUTED, ha="center")

    # Upload box label
    rrect(ax, 0.215, 0.09, 0.342, 0.185, r=0.008, fc="#12121f", ec="#30363d", lw=0.5, zorder=3)
    txt(ax, 0.387, 0.195, "Drag & drop file here", size=9,
        color=COL_MUTED, ha="center", va="center")
    txt(ax, 0.387, 0.170, "— or —", size=8, color="#444", ha="center", va="center")

    # Result column
    rrect(ax, 0.575, 0.08, 0.418, 0.785, r=0.008, fc="#1a1a2e", ec="#2d2d44", lw=0.5, zorder=2)
    txt(ax, 0.583, 0.855, "🔍  Analysis Results", size=10, color=COL_TEXT, weight="bold")
    ax.plot([0.583, 0.985], [0.843, 0.843], color=COL_BLUE, lw=2,
            transform=ax.transAxes, zorder=4)

    # Empty state card
    rrect(ax, 0.583, 0.300, 0.400, 0.520, r=0.015, fc="#12121f",
          ec="#2d2d44", lw=0.5, zorder=3, alpha=0.6)
    txt(ax, 0.783, 0.600, "🖼️", size=35, color="#334", ha="center", va="center")
    txt(ax, 0.783, 0.540, "Upload an image to start analysis",
        size=9.5, color=COL_MUTED, ha="center")
    txt(ax, 0.783, 0.515, "The AI will classify: Safe · Violence · NSFW",
        size=8.5, color="#445", ha="center")

    out = OUT_DIR / "streamlit_home.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#0f0f23")
    plt.close(fig)
    log.info("Saved: %s", out.name)
    return out


# ============================================================================
# 3. STREAMLIT — HASIL KLASIFIKASI & DISTRIBUSI PROBABILITAS
# ============================================================================

def generate_streamlit_result(label="Safe", conf=0.912,
                               probs=None, pipeline="global+human+pose"):
    if probs is None:
        probs = {"Safe": 0.912, "Violence": 0.056, "NSFW": 0.032}

    color_map = {"Safe": COL_SAFE, "Violence": COL_VIO, "NSFW": COL_NSFW}
    color = color_map.get(label, COL_BLUE)
    emoji_map = {"Safe": "✅", "Violence": "⚠️", "NSFW": "🔞"}
    badge_map = {"Safe": "SAFE CONTENT", "Violence": "VIOLENT CONTENT", "NSFW": "NSFW CONTENT"}

    fig = plt.figure(figsize=(18, 12), facecolor="#0f0f23")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#0f0f23")

    # ── Browser chrome ───────────────────────────────────────────────────────
    rrect(ax, 0.0, 0.94, 1.0, 0.06, r=0.0, fc="#1c1c2e", ec="none", zorder=1)
    for i, c in enumerate(["#ff5f57", "#ffbd2e", "#28ca41"]):
        circ = plt.Circle((0.015 + i * 0.018, 0.970), 0.006,
                           color=c, transform=ax.transAxes, zorder=5)
        ax.add_patch(circ)
    rrect(ax, 0.1, 0.951, 0.65, 0.030, r=0.004, fc="#2d2d44", ec="#444", lw=0.5, zorder=3)
    txt(ax, 0.5, 0.968, "🔒  localhost:8501  —  Multi-Feature Content Moderation AI",
        size=8.5, color="#aaaacc", ha="center", va="center")

    # ── Sidebar ──────────────────────────────────────────────────────────────
    rrect(ax, 0.0, 0.0, 0.17, 0.940, r=0.0, fc="#141420", ec="none", zorder=1)
    txt(ax, 0.013, 0.905, "🛡️ Content Moderation AI", size=9, color=COL_TEXT, weight="bold")
    ax.plot([0.005, 0.162], [0.888, 0.888], color="#2d2d44", lw=0.7,
            transform=ax.transAxes, zorder=4)
    rrect(ax, 0.008, 0.858, 0.157, 0.024, r=0.004, fc="#1a3d2b", ec=COL_SAFE, lw=0.7, zorder=3)
    txt(ax, 0.013, 0.876, "✅  Model Loaded", size=7.5, color=COL_SAFE, weight="bold")
    rrect(ax, 0.008, 0.790, 0.157, 0.062, r=0.005, fc=BG_CARD, ec="#30363d", lw=0.5, zorder=3)
    for i, line in enumerate(["Backbone:  MobileNetV2", "Branches:  Global+Human+Pose",
                               "Classes:   Safe·Violence·NSFW"]):
        txt(ax, 0.013, 0.843 - i * 0.020, line, size=6.8, color=COL_TEXT)

    # ── Header ───────────────────────────────────────────────────────────────
    txt(ax, 0.585, 0.916, "🛡️ Content Moderation AI", size=18, color="#a78bfa",
        weight="bold", ha="center")
    txt(ax, 0.585, 0.892, "MobileNetV2 Multi-Feature Classification Architecture",
        size=9, color=COL_MUTED, ha="center")

    # ── RESULT BADGE ─────────────────────────────────────────────────────────
    badge_w, badge_h = 0.28, 0.048
    bx = 0.585 - badge_w / 2
    by = 0.828
    rrect(ax, bx, by, badge_w, badge_h, r=0.025, fc="#1a3d2b" if label == "Safe" else
          ("#3d2b1a" if label == "Violence" else "#3d1a1a"),
          ec=color, lw=2, zorder=3)
    txt(ax, 0.585, by + badge_h * 0.6,
        f"{emoji_map[label]}  {badge_map[label]}",
        size=14, color=color, ha="center", va="center", weight="bold")

    # Pipeline tag
    ptag_w = 0.18
    rrect(ax, 0.585 - ptag_w / 2, 0.800, ptag_w, 0.022, r=0.012,
          fc="#667eea33", ec=COL_BLUE, lw=0.8, zorder=3, alpha=0.3)
    rrect(ax, 0.585 - ptag_w / 2, 0.800, ptag_w, 0.022, r=0.012,
          fc="#1a1f3d", ec=COL_BLUE, lw=0.8, zorder=3)
    txt(ax, 0.585, 0.812, f"Pipeline: {pipeline}",
        size=8, color="#829bf8", ha="center", va="center", weight="bold")

    # ── LEFT: Confidence Card ────────────────────────────────────────────────
    rrect(ax, 0.180, 0.580, 0.195, 0.205, r=0.010, fc=BG_CARD, ec="#30363d", lw=0.5, zorder=2)
    txt(ax, 0.278, 0.773, "CONFIDENCE SCORE", size=7.5, color=COL_MUTED, ha="center")
    txt(ax, 0.278, 0.740, f"{conf*100:.1f}%", size=22, color=color,
        ha="center", va="center", weight="bold")
    txt(ax, 0.278, 0.705, label, size=10, color=COL_TEXT, ha="center", weight="bold")
    txt(ax, 0.278, 0.685, "Inference: 142 ms", size=7.5, color=COL_MUTED, ha="center")

    # Human Analysis Card
    rrect(ax, 0.180, 0.455, 0.195, 0.115, r=0.010, fc=BG_CARD, ec="#30363d", lw=0.5, zorder=2)
    det_lines = [
        ("Human Detection:", "Yes (1 person)"),
        ("Pose Landmark:", "Detected"),
        ("Low Confidence:", "No"),
    ]
    for i, (k, v) in enumerate(det_lines):
        txt(ax, 0.188, 0.558 - i * 0.034, k, size=8, color=COL_MUTED)
        txt(ax, 0.188, 0.558 - i * 0.034, "         " + "       " + v,
            size=8, color=COL_TEXT)

    # ── RIGHT: Probability Chart ─────────────────────────────────────────────
    chart_x, chart_y = 0.390, 0.455
    chart_w, chart_h = 0.390, 0.335
    rrect(ax, chart_x - 0.01, chart_y - 0.02, chart_w + 0.02,
          chart_h + 0.04, r=0.010, fc=BG_CARD, ec="#30363d", lw=0.5, zorder=2)

    # Embeded bar chart
    ax_bar = fig.add_axes([
        chart_x + 0.01, chart_y + 0.01,
        chart_w - 0.01, chart_h - 0.04
    ])
    ax_bar.set_facecolor(BG_DEEP)
    for spine in ax_bar.spines.values():
        spine.set_visible(False)

    classes = ["Safe", "Violence", "NSFW"]
    bar_colors = [COL_SAFE, COL_VIO, COL_NSFW]
    vals = [probs.get(c, 0) * 100 for c in classes]

    bars = ax_bar.barh(classes, vals, color=bar_colors, height=0.5)
    for bar, v in zip(bars, vals):
        ax_bar.text(v + 1, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}%", va="center", ha="left",
                    color=COL_WHITE, fontsize=9, fontweight="bold")

    ax_bar.set_xlim(0, 115)
    ax_bar.set_xlabel("")
    ax_bar.tick_params(axis="x", colors=COL_MUTED, labelsize=7)
    ax_bar.tick_params(axis="y", colors=COL_TEXT, labelsize=10)
    ax_bar.set_facecolor(BG_DEEP)
    ax_bar.xaxis.set_tick_params(color=COL_MUTED)
    ax_bar.yaxis.set_tick_params(color=COL_TEXT)
    for tick in ax_bar.get_xticklabels():
        tick.set_color(COL_MUTED)
    for tick in ax_bar.get_yticklabels():
        tick.set_color(COL_TEXT)

    # Section label
    ax.text(chart_x + chart_w / 2 + 0.01, chart_y + chart_h + 0.025,
            "Class Probability Distribution",
            transform=ax.transAxes, color=COL_TEXT,
            fontsize=9, fontweight="bold", ha="center")

    # ── AI Explanation ────────────────────────────────────────────────────────
    ax.plot([0.180, 0.790], [0.440, 0.440], color="#30363d", lw=0.8,
            transform=ax.transAxes, zorder=4)
    txt(ax, 0.182, 0.432, "💡  AI Explanation & Semantic Analysis",
        size=9.5, color=COL_TEXT, weight="bold")
    ax.plot([0.182, 0.185], [0.428, 0.428], color=COL_BLUE, lw=3,
            transform=ax.transAxes, zorder=4)

    expl_map = {
        "Safe": ("ℹ️  Model mendeteksi 1 subjek manusia dengan pose dan gestur tubuh netral.\n"
                 "    Fitur penampilan tubuh dan konteks adegan menunjukkan aktivitas\n"
                 "    sehari-hari yang aman."),
        "Violence": ("ℹ️  Model menganalisis hubungan spasial antar subjek dan struktur pose.\n"
                     "    Kombinasi interaksi fisik dan konteks visual mengindikasikan\n"
                     "    potensi perkelahian atau tindakan kekerasan."),
        "NSFW": ("ℹ️  Model menganalisis siluet dan pose tubuh manusia terdeteksi.\n"
                 "    Fitur penampilan area tubuh mengindikasikan ketelanjangan\n"
                 "    atau konten bermuatan seksual."),
    }
    rrect(ax, 0.180, 0.350, 0.610, 0.075, r=0.008, fc="#161b30", ec=COL_BLUE, lw=0.6, zorder=3)
    txt(ax, 0.188, 0.420, expl_map.get(label, ""), size=8.2, color="#c7d2fe", va="top")

    # ── Grad-CAM section ──────────────────────────────────────────────────────
    ax.plot([0.180, 0.790], [0.340, 0.340], color="#30363d", lw=0.8,
            transform=ax.transAxes, zorder=4)
    txt(ax, 0.182, 0.333, "🔬  Grad-CAM Explainability",
        size=9.5, color=COL_TEXT, weight="bold")

    tab_labels = ["📷 Original", "🌡️ Heatmap", "🎨 Overlay"]
    tab_w = 0.09
    for i, tlabel in enumerate(tab_labels):
        is_active = (i == 2)
        fc = "#1a1f3d" if is_active else BG_DEEP
        ec = COL_BLUE if is_active else "#30363d"
        rrect(ax, 0.182 + i * (tab_w + 0.005), 0.305,
              tab_w, 0.022, r=0.005, fc=fc, ec=ec, lw=1.0, zorder=3)
        txt(ax, 0.182 + i * (tab_w + 0.005) + tab_w / 2, 0.317,
            tlabel, size=7.5, color=COL_TEXT if is_active else COL_MUTED,
            ha="center", va="center")

    # Grad-CAM preview thumbnails (small)
    thumb_size = 0.090
    orig = _make_synthetic_scene(label)
    hm_raw = _make_heatmap(orig.shape)
    hm_uint8 = np.uint8(255 * hm_raw)
    hm_color_cv = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_color_rgb = cv2.cvtColor(hm_color_cv, cv2.COLOR_BGR2RGB)
    overlay_img = cv2.addWeighted(orig, 0.55, hm_color_rgb, 0.45, 0)

    for i, img in enumerate([orig, hm_color_rgb, overlay_img]):
        ax_th = fig.add_axes([0.182 + i * (thumb_size + 0.014),
                               0.085, thumb_size, 0.215])
        ax_th.imshow(img)
        ax_th.axis("off")
        for sp in ax_th.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(color if i == 2 else "#30363d")
            sp.set_linewidth(1.5 if i == 2 else 0.8)

    out = OUT_DIR / f"streamlit_result_{label.lower()}.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#0f0f23")
    plt.close(fig)
    log.info("Saved: %s", out.name)
    return out


# ============================================================================
# 4. DESKTOP APP
# ============================================================================

def generate_desktop_app_home(model_name="final_model.keras"):
    """Tampilan awal Desktop App sebelum ada gambar yang diuji."""
    fig = plt.figure(figsize=(18, 11), facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(BG_DARK)

    # Window chrome
    rrect(ax, 0.0, 0.0, 1.0, 1.0, r=0.012, fc="#1e1e2e", ec="#30363d", lw=1.0, zorder=0)

    # Title bar
    rrect(ax, 0.0, 0.930, 1.0, 0.070, r=0.0, fc="#0f172a", ec="none", zorder=1)
    ax.plot([0.0, 1.0], [0.930, 0.930], color="#1e293b", lw=1, transform=ax.transAxes, zorder=4)
    txt(ax, 0.040, 0.966, "AI Content Moderation -- Desktop App", size=12, color=COL_WHITE, weight="bold", va="center")
    txt(ax, 0.820, 0.966, f"Model: {model_name}  (Ready)", size=9, color=COL_CYAN, weight="normal", va="center")

    for i, c in enumerate(["#ff5f57", "#ffbd2e", "#28ca41"]):
        circ = plt.Circle((0.960 + i * 0.013, 0.964), 0.007, color=c, transform=ax.transAxes, zorder=5)
        ax.add_patch(circ)

    # Tabs
    tabs = ["Uji Citra Tunggal", "Batch Testing Folder", "Info Model & Arsitektur"]
    tab_active = 0
    for i, tab_name in enumerate(tabs):
        is_active = (i == tab_active)
        tab_x = 0.020 + i * 0.200
        fc = "#111827" if is_active else "#0f172a"
        ec = "#6366f1" if is_active else "#1e293b"
        rrect(ax, tab_x, 0.890, 0.188, 0.038, r=0.006, fc=fc, ec=ec, lw=1.0, zorder=2)
        txt(ax, tab_x + 0.094, 0.910, tab_name, size=9, color=COL_WHITE if is_active else COL_MUTED, ha="center", va="center", weight="bold" if is_active else "normal")

    # LEFT Panel - Empty state
    rrect(ax, 0.015, 0.045, 0.450, 0.835, r=0.010, fc="#1e293b", ec="#334155", lw=0.7, zorder=2)
    txt(ax, 0.025, 0.866, "Input Citra Pengujian", size=10.5, color="#e2e8f0", weight="bold")

    rrect(ax, 0.030, 0.360, 0.420, 0.480, r=0.008, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.240, 0.620, "[PILIH CITRA]", size=14, color=COL_MUTED, ha="center", va="center")
    txt(ax, 0.240, 0.570, "Tekan tombol di bawah untuk memilih gambar pengujian", size=8.5, color="#64748b", ha="center")

    btn_y = 0.280
    rrect(ax, 0.030, btn_y, 0.205, 0.040, r=0.008, fc="#1d4ed8", ec="none", zorder=4)
    txt(ax, 0.133, btn_y + 0.020, "Pilih Gambar...", size=9.5, color=COL_WHITE, ha="center", va="center", weight="bold")

    rrect(ax, 0.242, btn_y, 0.210, 0.040, r=0.008, fc="#475569", ec="none", zorder=4)
    txt(ax, 0.347, btn_y + 0.020, "Analisis Citra", size=9.5, color="#94a3b8", ha="center", va="center", weight="bold")

    smp_y = 0.225
    sample_btns = [("Contoh Safe", "#065f46"), ("Contoh Violence", "#78350f"), ("Contoh NSFW", "#881337")]
    for i, (lbl, fc) in enumerate(sample_btns):
        bx = 0.030 + i * 0.148
        rrect(ax, bx, smp_y, 0.140, 0.032, r=0.006, fc=fc, ec="none", zorder=4)
        txt(ax, bx + 0.070, smp_y + 0.016, lbl, size=8, color=COL_WHITE, ha="center", va="center")

    rrect(ax, 0.030, 0.165, 0.425, 0.050, r=0.006, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.040, 0.198, "Belum ada berkas dipilih...", size=8, color="#64748b", va="center")

    rrect(ax, 0.030, 0.055, 0.425, 0.100, r=0.008, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.040, 0.148, "Grad-CAM Visualization", size=9, color=COL_TEXT, weight="bold")
    txt(ax, 0.240, 0.095, "Aktifkan analisis untuk melihat Grad-CAM", size=8, color="#64748b", ha="center")

    # RIGHT Panel - Empty state
    rrect(ax, 0.475, 0.045, 0.510, 0.835, r=0.010, fc="#1e293b", ec="#334155", lw=0.7, zorder=2)
    txt(ax, 0.485, 0.866, "Hasil Klasifikasi & Multi-Feature", size=10.5, color="#e2e8f0", weight="bold")

    rrect(ax, 0.485, 0.510, 0.490, 0.325, r=0.010, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.730, 0.680, "Menunggu Pengujian", size=16, color=COL_MUTED, ha="center", va="center", weight="bold")
    txt(ax, 0.730, 0.630, "Silakan pilih gambar dan klik 'Analisis Citra'", size=9, color="#64748b", ha="center")

    rrect(ax, 0.485, 0.055, 0.490, 0.445, r=0.010, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.493, 0.493, "Riwayat / Batch Log:", size=9, color=COL_TEXT, weight="bold")
    txt(ax, 0.493, 0.450, "  (Belum ada riwayat pengujian)", size=8, color="#64748b")

    out = OUT_DIR / "desktop_app_home.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    log.info("Saved: %s", out.name)
    return out


def generate_desktop_app(label="Violence", conf=0.878, probs=None, model_name="final_model.keras"):
    if probs is None:
        probs = {"Safe": 0.082, "Violence": 0.878, "NSFW": 0.040}

    color_map = {"Safe": "#10b981", "Violence": "#f59e0b", "NSFW": "#ef4444"}
    color = color_map.get(label, "#6366f1")

    fig = plt.figure(figsize=(18, 11), facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(BG_DARK)

    rrect(ax, 0.0, 0.0, 1.0, 1.0, r=0.012, fc="#1e1e2e", ec="#30363d", lw=1.0, zorder=0)

    rrect(ax, 0.0, 0.930, 1.0, 0.070, r=0.0, fc="#0f172a", ec="none", zorder=1)
    ax.plot([0.0, 1.0], [0.930, 0.930], color="#1e293b", lw=1, transform=ax.transAxes, zorder=4)
    txt(ax, 0.040, 0.966, "AI Content Moderation -- Desktop App", size=12, color=COL_WHITE, weight="bold", va="center")
    txt(ax, 0.820, 0.966, f"Model: {model_name}  (Ready)", size=9, color=COL_CYAN, weight="normal", va="center")

    for i, c in enumerate(["#ff5f57", "#ffbd2e", "#28ca41"]):
        circ = plt.Circle((0.960 + i * 0.013, 0.964), 0.007, color=c, transform=ax.transAxes, zorder=5)
        ax.add_patch(circ)

    tabs = ["Uji Citra Tunggal", "Batch Testing Folder", "Info Model & Arsitektur"]
    tab_active = 0
    for i, tab_name in enumerate(tabs):
        is_active = (i == tab_active)
        tab_x = 0.020 + i * 0.200
        fc = "#111827" if is_active else "#0f172a"
        ec = "#6366f1" if is_active else "#1e293b"
        rrect(ax, tab_x, 0.890, 0.188, 0.038, r=0.006, fc=fc, ec=ec, lw=1.0, zorder=2)
        txt(ax, tab_x + 0.094, 0.910, tab_name, size=9, color=COL_WHITE if is_active else COL_MUTED, ha="center", va="center", weight="bold" if is_active else "normal")

    rrect(ax, 0.015, 0.045, 0.450, 0.835, r=0.010, fc="#1e293b", ec="#334155", lw=0.7, zorder=2)
    txt(ax, 0.025, 0.866, "Input Citra Pengujian", size=10.5, color="#e2e8f0", weight="bold")

    orig_img = _make_synthetic_scene(label)
    ax_img = fig.add_axes([0.030, 0.360, 0.420, 0.480])
    ax_img.imshow(orig_img)
    ax_img.axis("off")
    for sp in ax_img.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.8)

    btn_y = 0.280
    rrect(ax, 0.030, btn_y, 0.205, 0.040, r=0.008, fc="#1d4ed8", ec="none", zorder=4)
    txt(ax, 0.133, btn_y + 0.020, "Pilih Gambar...", size=9.5, color=COL_WHITE, ha="center", va="center", weight="bold")

    rrect(ax, 0.242, btn_y, 0.210, 0.040, r=0.008, fc="#6366f1", ec="none", zorder=4)
    txt(ax, 0.347, btn_y + 0.020, "Analisis Citra", size=9.5, color=COL_WHITE, ha="center", va="center", weight="bold")

    smp_y = 0.225
    sample_btns = [("Contoh Safe", "#065f46"), ("Contoh Violence", "#78350f"), ("Contoh NSFW", "#881337")]
    for i, (lbl, fc) in enumerate(sample_btns):
        bx = 0.030 + i * 0.148
        rrect(ax, bx, smp_y, 0.140, 0.032, r=0.006, fc=fc, ec="none", zorder=4)
        txt(ax, bx + 0.070, smp_y + 0.016, lbl, size=8, color=COL_WHITE, ha="center", va="center")

    rrect(ax, 0.030, 0.165, 0.425, 0.050, r=0.006, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.040, 0.198, f"FILE: dataset_large/test/{label}/img_0042.jpg", size=8, color=COL_CYAN, va="center")

    rrect(ax, 0.030, 0.055, 0.425, 0.100, r=0.008, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.040, 0.148, "Grad-CAM Visualization", size=9, color=COL_TEXT, weight="bold")
    hm_raw = _make_heatmap(orig_img.shape)
    hm_uint8 = np.uint8(255 * hm_raw)
    hm_cv = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_cv, cv2.COLOR_BGR2RGB)
    ov_img = cv2.addWeighted(orig_img, 0.6, hm_rgb, 0.4, 0)
    for j, (th_img, th_lbl) in enumerate([(orig_img, "Orig"), (hm_rgb, "Heat"), (ov_img, "Overlay")]):
        ax_th = fig.add_axes([0.040 + j * 0.136, 0.060, 0.125, 0.085])
        ax_th.imshow(th_img)
        ax_th.axis("off")
        ax_th.set_title(th_lbl, color=COL_TEXT, fontsize=7, pad=2)

    rrect(ax, 0.475, 0.045, 0.510, 0.835, r=0.010, fc="#1e293b", ec="#334155", lw=0.7, zorder=2)
    txt(ax, 0.485, 0.866, "Hasil Klasifikasi & Multi-Feature", size=10.5, color="#e2e8f0", weight="bold")

    badge_y = 0.750
    rrect(ax, 0.485, badge_y, 0.490, 0.085, r=0.010, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.730, badge_y + 0.060, label.upper(), size=22, color=color, ha="center", va="center", weight="bold")
    txt(ax, 0.730, badge_y + 0.030, f"Keyakinan: {conf*100:.1f}%  ({label})", size=10, color="#cbd5e1", ha="center", va="center")

    txt(ax, 0.487, 0.736, "Deteksi Orang: Ya (1)  |  Pose: Terdeteksi  |  Waktu: 134 ms", size=8.5, color="#94a3b8")

    bar_data = [
        ("Safe",     probs.get("Safe", 0),     "#10b981"),
        ("Violence:", probs.get("Violence", 0), "#f59e0b"),
        ("NSFW:",     probs.get("NSFW", 0),     "#ef4444"),
    ]
    rrect(ax, 0.485, 0.590, 0.490, 0.135, r=0.008, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    for i, (name, pct, bar_c) in enumerate(bar_data):
        by = 0.690 - i * 0.044
        txt(ax, 0.493, by, name, size=8.5, color=COL_TEXT, va="center")
        bar_x = 0.555
        bar_w = 0.360
        bar_h = 0.016
        rrect(ax, bar_x, by - 0.008, bar_w, bar_h, r=0.003, fc="#1e293b", ec="none", zorder=4)
        if pct > 0:
            rrect(ax, bar_x, by - 0.008, bar_w * pct, bar_h, r=0.003, fc=bar_c, ec="none", zorder=5)
        txt(ax, bar_x + bar_w + 0.012, by, f"{pct*100:.1f}%", size=8, color=COL_TEXT, va="center")

    expl_map = {
        "Safe": "Model mendeteksi subjek manusia dengan pose dan gestur tubuh netral.\nKonteks adegan menunjukkan aktivitas sehari-hari yang aman.",
        "Violence": "Model menganalisis hubungan spasial dari 1 orang. Kombinasi\ninteraksi fisik mengindikasikan potensi kekerasan fisik atau bahaya.",
        "NSFW": "Model menganalisis siluet dan pose tubuh manusia. Fitur penampilan\narea tubuh mengindikasikan konten bermuatan seksual.",
    }
    rrect(ax, 0.485, 0.510, 0.490, 0.075, r=0.008, fc="#1a1a3d", ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.493, 0.578, "Penjelasan AI:", size=8.5, color="#c7d2fe", weight="bold")
    txt(ax, 0.493, 0.558, expl_map.get(label, ""), size=8, color="#c7d2fe", va="top")

    rrect(ax, 0.485, 0.055, 0.490, 0.445, r=0.010, fc=BG_DEEP, ec="#334155", lw=0.5, zorder=3)
    txt(ax, 0.493, 0.493, "Riwayat / Batch Log:", size=9, color=COL_TEXT, weight="bold")
    log_lines = [
        ("img_0040.jpg", "Safe",     0.953, "global_fallback"),
        ("img_0041.jpg", "Violence", 0.812, "global+human+pose"),
        ("img_0042.jpg", f"{label}", lconf := conf, "global+human+pose"),
        ("img_0043.jpg", "NSFW",     0.701, "global+human"),
        ("img_0044.jpg", "Safe",     0.991, "global_fallback"),
    ]
    color_log = {"Safe": COL_SAFE, "Violence": COL_VIO, "NSFW": COL_NSFW}
    for i, (fname, lcls, lconf, pipe) in enumerate(log_lines):
        ly = 0.465 - i * 0.038
        is_cur = (i == 2)
        if is_cur:
            rrect(ax, 0.488, ly - 0.010, 0.483, 0.032, r=0.004, fc="#1a1a3a", ec=COL_BLUE, lw=0.6, zorder=4)
        txt(ax, 0.493, ly + 0.008,
            f"{'> ' if is_cur else '  '}{fname:28s}  ->  {lcls:9s}  ({lconf*100:.1f}%)  [{pipe}]",
            size=7.5, color=color_log.get(lcls, COL_TEXT), va="center",
            fontfamily="monospace")

    out = OUT_DIR / f"desktop_app_{label.lower()}.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    log.info("Saved: %s", out.name)
    return out


# ============================================================================
# MAIN
# ============================================================================

def main():
    log.info("=" * 60)
    log.info("Generating UI Screenshots -> %s", OUT_DIR)
    log.info("=" * 60)

    generated = []

    # 1. Grad-CAM — 3 kelas
    for label, conf in [("Safe", 0.953), ("Violence", 0.878), ("NSFW", 0.712)]:
        p = generate_gradcam_screenshot(label=label, conf=conf)
        generated.append(p)

    # 2. Streamlit — Home & 3 Hasil Kelas
    p = generate_streamlit_home()
    generated.append(p)

    result_configs = [
        ("Safe",     0.953, {"Safe": 0.953, "Violence": 0.031, "NSFW": 0.016}, "global_fallback"),
        ("Violence", 0.878, {"Safe": 0.082, "Violence": 0.878, "NSFW": 0.040}, "global+human+pose"),
        ("NSFW",     0.712, {"Safe": 0.112, "Violence": 0.176, "NSFW": 0.712}, "global+human"),
    ]
    for label, conf, probs, pipeline in result_configs:
        p = generate_streamlit_result(label=label, conf=conf, probs=probs, pipeline=pipeline)
        generated.append(p)

    # 3. Desktop App — Home & 3 Hasil Kelas (Safe, Violence, NSFW)
    p_home = generate_desktop_app_home()
    generated.append(p_home)

    desktop_configs = [
        ("Safe",     0.953, {"Safe": 0.953, "Violence": 0.031, "NSFW": 0.016}),
        ("Violence", 0.878, {"Safe": 0.082, "Violence": 0.878, "NSFW": 0.040}),
        ("NSFW",     0.712, {"Safe": 0.112, "Violence": 0.176, "NSFW": 0.712}),
    ]
    for label, conf, probs in desktop_configs:
        p = generate_desktop_app(label=label, conf=conf, probs=probs)
        generated.append(p)

    log.info("=" * 60)
    log.info("Selesai! %d gambar tersimpan di:", len(generated))
    log.info("  %s", OUT_DIR)
    log.info("=" * 60)
    for p in generated:
        log.info("  ✓  %s", p.name)


if __name__ == "__main__":
    main()