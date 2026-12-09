"""Generate publication-quality figures for the COMP 690 CVPR report."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs/assets"
OUT = REPO / "report/figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#163c60"
TEAL = "#167a85"
TERRA = "#c4623c"
SLATE = "#5c6f82"
LIGHT = "#e8eff4"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.edgecolor": "#9fb0bf",
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_rgb(path):
    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.asarray(bg)
    return np.asarray(im.convert("RGB"))


def trim_uniform_border(arr, pad=8):
    bg = arr[0, 0]
    mask = np.any(np.abs(arr.astype(int) - bg.astype(int)) > 4, axis=-1)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return arr
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    return arr[y0:y1, x0:x1]


def _rbox(ax, x, y, w, h, fc="white", ec="#b8cde0", lw=0.9, pad=0.35, ls="-", zorder=2):
    """Draw a clean rounded box with exact outer bounds [x, x+w] x [y, y+h]."""
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        max(w - 2 * pad, 0.1),
        max(h - 2 * pad, 0.1),
        boxstyle=f"round,pad={pad},rounding_size={pad * 1.4}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, p0, p1, color="#334e68", lw=1.15, ls="-", rad=0.0, ms=9.5, zorder=4):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=ms / 9.5,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _poly_arrow(ax, pts, color="#334e68", lw=1.15, ls="-", zorder=4):
    """Draw a clean orthogonal polyline ending with a crisp arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round",
            solid_joinstyle="round", zorder=zorder)
    _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def make_fig1_method():
    """Unified publication-grade vector pipeline diagram mapping directly to Sec. 3.1-3.4."""
    fig, ax = plt.subplots(figsize=(11.4, 3.95), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34.0)
    ax.axis("off")
    plt.subplots_adjust(left=0.004, right=0.996, top=0.99, bottom=0.01)

    # Palette (cohesive muted academic colors)
    DARK = "#102a43"
    MID = "#486581"
    NAVY_BG = "#f4f8fc"
    NAVY_BD = "#b8cde0"
    TEAL_BG = "#f2f9f9"
    TEAL_BD = "#aed4d8"
    WARM_BG = "#fdf7f3"
    WARM_BD = "#e4c2b2"
    GRAY_BG = "#eef2f6"
    GRAY_BD = "#9fb3c8"

    # ---- Stage containers (identical full height, headers cleanly at the very top) ----
    _rbox(ax, 0.6, 0.7, 33.4, 32.6, fc=NAVY_BG, ec=NAVY_BD, lw=1.0, pad=0.5, zorder=1)
    _rbox(ax, 35.3, 0.7, 31.8, 32.6, fc=TEAL_BG, ec=TEAL_BD, lw=1.0, pad=0.5, zorder=1)
    _rbox(ax, 68.5, 0.7, 30.9, 32.6, fc=WARM_BG, ec=WARM_BD, lw=1.0, pad=0.5, zorder=1)

    # Stage header bars (top of containers: y=30.4..32.6 — ZERO lines ever cross headers!)
    _rbox(ax, 1.4, 30.4, 31.8, 2.25, fc=NAVY, ec=NAVY, lw=0.6, pad=0.25, zorder=2)
    ax.text(17.3, 31.52, "1. Three-Branch Encoding  (Sec. 3.1–3.2)",
            ha="center", va="center", color="white", fontsize=8.7, fontweight="bold", zorder=3)

    _rbox(ax, 36.1, 30.4, 30.2, 2.25, fc=TEAL, ec=TEAL, lw=0.6, pad=0.25, zorder=2)
    ax.text(51.2, 31.52, "2. Analytic IMQ Transport Field  (Sec. 3.3)",
            ha="center", va="center", color="white", fontsize=8.7, fontweight="bold", zorder=3)

    _rbox(ax, 69.3, 30.4, 29.3, 2.25, fc=TERRA, ec=TERRA, lw=0.6, pad=0.25, zorder=2)
    ax.text(83.95, 31.52, "3. Amortized Field Supervision  (Sec. 3.4)",
            ha="center", va="center", color="white", fontsize=8.7, fontweight="bold", zorder=3)

    # ==================== STAGE 1: THREE-BRANCH ENCODING ====================
    y_top, y_mid, y_bot = 19.6, 13.8, 8.2

    # Simplified unconditional pure-noise inputs (no c)
    ax.text(5.4, y_top + 0.78, "Base noise", ha="center", va="center",
            color=NAVY, fontsize=7.0, fontweight="bold", zorder=3)
    ax.text(5.4, y_top - 0.65, r"$z\sim\mathcal{N}(0,I)$",
            ha="center", va="center", color=DARK, fontsize=7.4, zorder=3)

    ax.text(5.4, y_mid + 0.78, "Real data", ha="center", va="center",
            color=TEAL, fontsize=7.0, fontweight="bold", zorder=3)
    ax.text(5.4, y_mid - 0.65, r"$x_{\mathrm{real}}\sim Q$",
            ha="center", va="center", color=DARK, fontsize=7.4, zorder=3)

    ax.text(5.4, y_bot + 0.78, "Indep. noise", ha="center", va="center",
            color=TERRA, fontsize=7.0, fontweight="bold", zorder=3)
    ax.text(5.4, y_bot - 0.65, r"$z'\sim\mathcal{N}(0,I)$",
            ha="center", va="center", color=DARK, fontsize=7.4, zorder=3)

    # Trainable Generator G_theta (Row 1) & Detached Independent Copy (Row 3)
    _rbox(ax, 11.5, y_top - 1.75, 8.5, 3.5, fc=NAVY, ec="#0d2842", lw=1.0, pad=0.3, zorder=3)
    ax.text(15.75, y_top + 0.45, r"Generator $G_\theta$", ha="center", va="center",
            color="white", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(15.75, y_top - 0.85, "(trainable)", ha="center", va="center",
            color="#cde0f2", fontsize=6.7, zorder=4)

    _rbox(ax, 11.5, y_bot - 1.75, 8.5, 3.5, fc="white", ec=SLATE, lw=1.0, ls="--", pad=0.3, zorder=3)
    ax.text(15.75, y_bot + 0.45, r"$G_\theta$ ($\mathrm{sg}$)", ha="center", va="center",
            color=TERRA, fontsize=7.9, fontweight="bold", zorder=4)
    ax.text(15.75, y_bot - 0.85, "indep. repulsion", ha="center", va="center",
            color=MID, fontsize=6.4, zorder=4)

    # Clean minimalist Frozen Encoder f (no Norm o f / EMA / RMS clutter)
    _rbox(ax, 22.0, 6.2, 5.7, 15.6, fc=GRAY_BG, ec=GRAY_BD, lw=1.0, pad=0.35, zorder=3)
    ax.text(24.85, 15.6, "Frozen\nEncoder", ha="center", va="center",
            color=DARK, fontsize=7.8, fontweight="bold", zorder=4)
    ax.text(24.85, 11.5, r"$f$", ha="center", va="center",
            color=NAVY, fontsize=11.5, fontweight="bold", zorder=4)

    # Feature chips (h, h_+, h_-)
    _rbox(ax, 29.3, y_top - 1.4, 3.9, 2.8, fc="#dbeafe", ec=NAVY, lw=1.0, pad=0.22, zorder=3)
    ax.text(31.25, y_top + 0.35, r"$h$", ha="center", va="center",
            color=NAVY, fontsize=9.2, fontweight="bold", zorder=4)
    ax.text(31.25, y_top - 0.72, "live grad", ha="center", va="center",
            color=NAVY, fontsize=5.8, zorder=4)

    _rbox(ax, 29.3, y_mid - 1.4, 3.9, 2.8, fc="#dff3f4", ec=TEAL, lw=0.95, ls="--", pad=0.22, zorder=3)
    ax.text(31.25, y_mid + 0.35, r"$h_+$", ha="center", va="center",
            color=TEAL, fontsize=9.2, fontweight="bold", zorder=4)
    ax.text(31.25, y_mid - 0.72, "real (sg)", ha="center", va="center",
            color=TEAL, fontsize=5.8, zorder=4)

    _rbox(ax, 29.3, y_bot - 1.4, 3.9, 2.8, fc="#fbe8e0", ec=TERRA, lw=0.95, ls="--", pad=0.22, zorder=3)
    ax.text(31.25, y_bot + 0.35, r"$h_-$", ha="center", va="center",
            color=TERRA, fontsize=9.2, fontweight="bold", zorder=4)
    ax.text(31.25, y_bot - 0.72, "ref. (sg)", ha="center", va="center",
            color=TERRA, fontsize=5.8, zorder=4)

    # Stage 1 arrows
    _arrow(ax, (9.8, y_top), (11.4, y_top), color=NAVY)
    _arrow(ax, (20.0, y_top), (21.9, y_top), color=NAVY)
    ax.text(20.95, y_top + 0.9, r"$x$", ha="center", va="center", color=NAVY, fontsize=7.5)
    _arrow(ax, (27.7, y_top), (29.2, y_top), color=NAVY)

    _arrow(ax, (9.8, y_mid), (21.9, y_mid), color=TEAL)
    _arrow(ax, (27.7, y_mid), (29.2, y_mid), color=TEAL)

    _arrow(ax, (9.8, y_bot), (11.4, y_bot), color=TERRA)
    _arrow(ax, (20.0, y_bot), (21.9, y_bot), color=TERRA)
    ax.text(20.95, y_bot + 0.9, r"$x'$", ha="center", va="center", color=TERRA, fontsize=7.5)
    _arrow(ax, (27.7, y_bot), (29.2, y_bot), color=TERRA)

    # Compact 1-NFE inference footer strip inside Stage 1 (unconditional)
    _rbox(ax, 1.4, 1.4, 31.8, 3.4, fc="#e6f4f5", ec="#7fb7be", lw=0.85, pad=0.25, zorder=2)
    ax.text(2.4, 3.1, "1-NFE Inference:", ha="left", va="center",
            color=TEAL, fontsize=7.0, fontweight="bold", zorder=3)
    ax.text(11.4, 3.1,
            r"$z\sim\mathcal{N}(0,I)\;\longrightarrow\;G_{\theta_{\mathrm{EMA}}}(z)$   (no tracker / $f$)",
            ha="left", va="center", color=DARK, fontsize=6.9, zorder=3)

    # ==================== STAGE 2: ANALYTIC IMQ TRANSPORT FIELD ====================
    # Upper geometric vector-field inset
    _rbox(ax, 36.2, 12.6, 30.0, 10.1, fc="white", ec="#c7dfe2", lw=0.9, pad=0.3, zorder=2)
    ax.text(37.2, 21.75, "Sample-Level Transport Field", ha="left", va="center",
            color=DARK, fontsize=7.8, fontweight="bold", zorder=3)
    ax.text(65.3, 21.75, "linear O(Bd) cost", ha="right", va="center",
            color=TEAL, fontsize=6.9, fontweight="bold", zorder=3)

    # Anchor h, real h_+, model h_- points
    xh, yh = 46.8, 16.55
    xr, yr = 57.3, 19.45
    xs, ys = 39.8, 18.45

    ax.plot([xh, xr], [yh, yr], color="#bfe0e3", lw=0.9, ls=":", zorder=2)
    ax.plot([xs, xh], [ys, yh], color="#ecc7b7", lw=0.9, ls=":", zorder=2)

    va_x, va_y = 6.6, 1.95
    vr_x, vr_y = 5.0, -1.30
    vn_x, vn_y = va_x + vr_x * 0.72, va_y + vr_y * 0.72

    _arrow(ax, (xh, yh), (xh + va_x, yh + va_y), color=TEAL, lw=1.7, zorder=4)
    _arrow(ax, (xh, yh), (xh + vr_x, yh + vr_y), color=TERRA, lw=1.7, zorder=4)
    _arrow(ax, (xh, yh), (xh + vn_x, yh + vn_y), color=NAVY, lw=2.0, zorder=5)

    ax.add_patch(Circle((xh, yh), 0.54, fc=NAVY, ec="white", lw=0.8, zorder=6))
    ax.add_patch(Circle((xr, yr), 0.56, fc=TEAL, ec="white", lw=0.8, zorder=6))
    ax.add_patch(Circle((xs, ys), 0.56, fc="white", ec=TERRA, lw=1.4, zorder=6))

    ax.text(xh - 1.5, yh - 1.05, r"$\mathrm{sg}[h]$", ha="center", va="center",
            color=NAVY, fontsize=7.5, fontweight="bold", zorder=6)
    ax.text(xr + 1.4, yr + 0.45, r"real $h_+$", ha="left", va="center",
            color=TEAL, fontsize=7.4, fontweight="bold", zorder=6)
    ax.text(xs + 0.2, ys + 1.25, r"model $h_-$", ha="center", va="center",
            color=TERRA, fontsize=7.4, fontweight="bold", zorder=6)

    ax.text(xh + 3.0, yh + 2.25, r"$+b_{\mathrm{IMQ}}(h,h_+)$", ha="center", va="center",
            color=TEAL, fontsize=7.0, fontweight="bold", zorder=6)
    ax.text(xh + 3.0, yh - 2.0, r"$-\lambda\,b_{\mathrm{IMQ}}(h,h_-)$", ha="center", va="center",
            color=TERRA, fontsize=7.0, fontweight="bold", zorder=6)
    ax.text(xh + vn_x + 2.0, yh + vn_y + 0.15, r"$\widehat{v}$", ha="center", va="center",
            color=NAVY, fontsize=9.5, fontweight="bold", zorder=6)

    ax.text(51.2, 13.4, r"distance-decaying restoring force (tail $\sim r^{-2}$ vs. Energy)",
            ha="center", va="center", color=MID, fontsize=6.4, style="italic", zorder=4)

    # Lower card inside Stage 2: vector "Frequency Sampling -> Analytic IMQ Mean" plot
    # (adapted from final presentation's frequency-mean diagram in matching palette)
    _rbox(ax, 36.2, 1.4, 30.0, 10.4, fc="white", ec="#c7dfe2", lw=0.9, pad=0.3, zorder=2)
    ax.text(37.2, 10.85, "Analytic Frequency Mean", ha="left", va="center",
            color=TEAL, fontsize=7.4, fontweight="bold", zorder=3)
    ax.text(65.3, 10.85, "no freq. sampling", ha="right", va="center",
            color=MID, fontsize=6.5, style="italic", zorder=3)

    # Mini plot coordinate box inside lower card
    px0, px1 = 40.3, 64.6
    py0, py1 = 3.70, 9.75
    # Axes spines (left & bottom)
    ax.plot([px0, px0, px1], [py1, py0, py0], color="#8fa5b8", lw=0.85, zorder=3)
    # Faint horizontal reference at y=0 (mapped to py0 + 0.14*(py1-py0)) and y=1 (py1 - 0.08*(py1-py0))
    def _mx(s_val):
        return px0 + (s_val / 4.4) * (px1 - px0)

    def _my(k_val):
        return py0 + ((k_val + 0.16) / 1.24) * (py1 - py0)

    s_grid = np.linspace(0.0, 4.4, 160)
    k_imq = 1.0 / np.sqrt(1.0 + s_grid ** 2)

    # 6 deterministic Monte Carlo frequency-draw kernel curves oscillating around IMQ mean
    rng = np.random.default_rng(7)
    for draw_i in range(6):
        # Sample 10 isotropic 1D-projected frequencies to mirror presentation curve spread
        omegas = rng.standard_normal(10) * 0.95
        k_draw = np.cos(np.outer(s_grid, omegas)).mean(axis=1)
        # Mild blend with IMQ to stay faithfully inside mini-plot visual bounds like presentation
        k_vis = 0.52 * k_draw + 0.48 * k_imq
        ax.plot(_mx(s_grid), _my(k_vis), color="#b4c3d1", lw=0.85, alpha=0.88, zorder=3)

    # Smooth bold analytic IMQ curve
    ax.plot(_mx(s_grid), _my(k_imq), color=TEAL, lw=2.1, solid_capstyle="round", zorder=5)

    # Clean mini ticks & axis titles
    for xv, lbl in ((0.0, "0"), (2.0, "2"), (4.0, "4")):
        ax.plot([_mx(xv), _mx(xv)], [py0, py0 - 0.28], color="#8fa5b8", lw=0.75, zorder=3)
        ax.text(_mx(xv), py0 - 0.55, lbl, ha="center", va="top", color=MID, fontsize=6.0, zorder=3)
    for yv, lbl in ((0.0, "0"), (1.0, "1")):
        ax.plot([px0 - 0.35, px0], [_my(yv), _my(yv)], color="#8fa5b8", lw=0.75, zorder=3)
        ax.text(px0 - 0.65, _my(yv), lbl, ha="right", va="center", color=MID, fontsize=6.0, zorder=3)

    ax.text(0.5 * (px0 + px1), 1.95, "Pairwise distance", ha="center", va="center",
            color=MID, fontsize=6.5, fontweight="bold", zorder=3)
    ax.text(37.65, 0.5 * (py0 + py1), "Kernel", ha="center", va="center", rotation=90,
            color=MID, fontsize=6.5, fontweight="bold", zorder=3)

    # Compact legend in upper-right of mini-plot
    lx0, lx1 = 52.2, 54.6
    ax.plot([lx0, lx1], [9.15, 9.15], color="#9fb1c2", lw=1.0, zorder=5)
    ax.text(lx1 + 0.6, 9.15, "Freq. draws", ha="left", va="center", color=MID, fontsize=6.3, zorder=5)
    ax.plot([lx0, lx1], [7.95, 7.95], color=TEAL, lw=2.0, zorder=5)
    ax.text(lx1 + 0.6, 7.95, "Analytic IMQ", ha="left", va="center", color=DARK, fontsize=6.4, fontweight="bold", zorder=5)

    # Arrows connecting Stage 1 -> Stage 2 (stop-grad dashed slate)
    _arrow(ax, (33.2, y_top), (36.1, y_top), color=SLATE, ls="--")
    _arrow(ax, (33.2, y_mid), (36.1, y_mid), color=SLATE, ls="--")
    _arrow(ax, (33.2, y_bot), (36.1, y_bot), color=SLATE, ls="--")

    # ==================== STAGE 3: SIMPLIFIED AMORTIZED FIELD SUPERVISION ====================
    # Ultra-clean 3-block layout:
    #   Top-left: Field Tracker v_psi(h)
    #   Top-right: Generator Target & Loss (using v_trk directly, no mixing/query clutter)
    #   Bottom full-width: Tracker Loss (regresses v_trk to sg[v_hat])

    # Top-left: Field Tracker v_psi(h)
    _rbox(ax, 70.0, 12.6, 12.6, 9.2, fc=TERRA, ec="#9a4626", lw=1.0, pad=0.3, zorder=3)
    ax.text(76.3, 18.6, "Field Tracker", ha="center", va="center",
            color="white", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(76.3, 16.2, r"$v_\psi(h)$", ha="center", va="center",
            color="white", fontsize=9.8, fontweight="bold", zorder=4)
    ax.text(76.3, 13.9, "amortizes ref. variance", ha="center", va="center",
            color="#fde4d9", fontsize=6.2, zorder=4)

    # Top-right: Generator Target & Loss
    _rbox(ax, 85.8, 12.6, 12.6, 9.2, fc="#eef4fb", ec=NAVY, lw=1.1, pad=0.3, zorder=3)
    ax.text(92.1, 20.1, "Generator Target", ha="center", va="center",
            color=NAVY, fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(92.1, 17.4, r"$h_{\mathrm{tgt}}=\mathrm{sg}[h+v_{\mathrm{trk}}]$",
            ha="center", va="center", color=DARK, fontsize=7.4, zorder=4)
    ax.text(92.1, 14.5, r"$\mathcal{L}_G=\mathrm{NormMSE}(h,h_{\mathrm{tgt}})$",
            ha="center", va="center", color=NAVY, fontsize=6.9, fontweight="bold", zorder=4)

    # Bottom full-width: Tracker Loss L_T
    _rbox(ax, 70.0, 1.6, 28.4, 6.2, fc="#fdf1ea", ec=TERRA, lw=1.0, pad=0.3, zorder=3)
    ax.text(84.2, 6.05, r"Tracker Loss  (updates $\psi$)", ha="center", va="center",
            color=TERRA, fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(84.2, 3.4, r"$\mathcal{L}_T = \mathrm{NormMSE}\!\left(v_{\mathrm{trk}},\,\mathrm{sg}[\widehat{v}]\right)$",
            ha="center", va="center", color=DARK, fontsize=8.2, fontweight="bold", zorder=4)

    # Clean, zero-crossing arrows into and inside Stage 3:
    # 1) Stage 2 -> Tracker Loss: detached IMQ label sg[v_hat]
    _poly_arrow(ax, [(66.2, 14.8), (67.8, 14.8), (67.8, 4.7), (69.9, 4.7)],
                color=SLATE, lw=1.15, ls="--")
    ax.text(67.8, 10.2, r"$\mathrm{sg}[\widehat{v}]$", ha="center", va="center",
            color=SLATE, fontsize=7.0, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=GRAY_BD, lw=0.6))

    # 2) Field Tracker -> Generator Target: sg[v_trk] (horizontal)
    _arrow(ax, (82.6, 17.2), (85.7, 17.2), color=SLATE, lw=1.2, ls="--")
    ax.text(84.15, 18.65, r"$\mathrm{sg}[v_{\mathrm{trk}}]$", ha="center", va="center",
            color=SLATE, fontsize=6.5, fontweight="bold", zorder=6)

    # 3) Field Tracker -> Tracker Loss: v_trk (straight down)
    _arrow(ax, (76.3, 12.6), (76.3, 7.9), color=TERRA, lw=1.25)
    ax.text(78.9, 10.25, r"$v_{\mathrm{trk}}$", ha="center", va="center",
            color=TERRA, fontsize=7.6, fontweight="bold", zorder=4)

    # ==================== UPPER ROUTING CHANNEL (BELOW HEADERS — ZERO CROSSINGS!) ====================
    # 1) Live feature h bus: top of h (31.25, 21.0) -> y=24.6 -> into Generator Target (89.8, 21.9)
    #    with clean stop-grad drop at x=76.3 into Field Tracker v_psi(h)!
    _poly_arrow(ax, [(31.25, 21.0), (31.25, 24.6), (89.8, 24.6), (89.8, 21.9)],
                color=NAVY, lw=1.25, ls="-", zorder=5)
    _arrow(ax, (76.3, 24.6), (76.3, 21.9), color=SLATE, lw=1.15, ls="--", zorder=5)
    ax.text(78.8, 23.25, r"$\mathrm{sg}[h]$", ha="center", va="center",
            color=SLATE, fontsize=6.6, fontweight="bold", zorder=6)
    ax.text(51.2, 24.6, r"Live query feature $h$  (retains gradient through frozen $f$)",
            ha="center", va="center", color=NAVY, fontsize=7.1, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NAVY_BD, lw=0.65))

    # 2) Backprop gradient bus: distinct crimson dash-dot line!
    BACKPROP = "#b42318"
    _poly_arrow(ax, [(94.4, 21.9), (94.4, 28.0), (15.75, 28.0), (15.75, 21.45)],
                color=BACKPROP, lw=1.4, ls="-.", zorder=5)
    ax.text(51.2, 28.0,
            r"Backprop $\nabla_\theta \mathcal{L}_G \propto -J_\theta^\top Df(x)^\top v_{\mathrm{trk}}$   (dash-dot = backprop,  dashed = stop-grad)",
            ha="center", va="center", color=BACKPROP, fontsize=6.95, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e4b4b0", lw=0.7))

    fig.savefig(OUT / "fig1_method.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ASSETS / "fig1_method.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig2_imq_diagnostic():
    """Single-column vector diagnostic of exact sliced kernel vs IMQ."""
    rows = list(csv.DictReader((REPO / "report/imq_diagnostic.csv").open()))
    s = np.array([float(r["s"]) for r in rows])
    k2 = np.array([float(r["k2"]) for r in rows])
    k16 = np.array([float(r["k16"]) for r in rows])
    k128 = np.array([float(r["k128"]) for r in rows])
    kimq = np.array([float(r["imq"]) for r in rows])
    e2 = np.array([float(r["e2"]) for r in rows])
    e16 = np.array([float(r["e16"]) for r in rows])
    e128 = np.array([float(r["e128"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 2.85), sharex=True, dpi=300)
    plt.subplots_adjust(hspace=0.12, left=0.17, right=0.97, top=0.96, bottom=0.13)

    ax1.plot(s, k2, color=TERRA, lw=1.4, label=r"Exact, $d=2$")
    ax1.plot(s, k16, color=TEAL, lw=1.4, label=r"Exact, $d=16$")
    ax1.plot(s, k128, color=NAVY, lw=1.4, label=r"Exact, $d=128$")
    ax1.plot(s, kimq, color="#111111", lw=1.2, ls="--", label="IMQ approx.")
    ax1.set_ylabel("Kernel value $k(s)$")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, color=LIGHT, lw=0.6)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", ncol=2,
               columnspacing=0.8, handlelength=1.5, fontsize=6.8)

    ax2.plot(s, e2, color=TERRA, lw=1.4, label=r"$d=2$ (27.6% at $s=1$)")
    ax2.plot(s, e16, color=TEAL, lw=1.4, label=r"$d=16$ (3.6% at $s=1$)")
    ax2.plot(s, e128, color=NAVY, lw=1.4, label=r"$d=128$ (0.4% at $s=1$)")
    ax2.axvline(1.0, color="#8fa0b0", lw=0.8, ls=":")
    ax2.set_xlabel(r"Normalized distance $s = r / (\sqrt{d}\,\ell)$")
    ax2.set_ylabel("Force coeff. error (%)")
    ax2.set_xlim(0.0, 4.0)
    ax2.set_ylim(-1.0, 58.0)
    ax2.grid(True, color=LIGHT, lw=0.6)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper left",
               handlelength=1.4, fontsize=6.7)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(OUT / "fig2_imq_diagnostic.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(ASSETS / "imq-diagnostic.png", dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _draw_collinear_panel(ax):
    """Draw crisp vector collinear cancellation vs. distance-decaying pull diagram using (h, h_+, h_-)."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    DARK = "#102a43"
    MID = "#486581"
    LINE = "#c5d3df"

    # Subtle light card background + center divider
    _rbox(ax, 0.5, 0.5, 99.0, 39.0, fc="#f9fbfd", ec="#dce6ef", lw=0.8, pad=0.6, zorder=1)
    ax.plot([50, 50], [8.5, 37.5], color="#d4dfe9", lw=1.0, zorder=2)

    # Panel headers
    ax.text(25.0, 35.0, "Energy distance", ha="center", va="center",
            color=NAVY, fontsize=9.2, fontweight="bold", zorder=3)
    ax.text(75.0, 35.0, "CF matching", ha="center", va="center",
            color=NAVY, fontsize=9.2, fontweight="bold", zorder=3)

    for ox, is_cf in ((0.0, False), (50.0, True)):
        x_m, x_p, x_h = ox + 10.5, ox + 22.5, ox + 37.5
        y_ray = 27.0
        # Collinear ray + vertical dashed alignment at h
        ax.plot([ox + 4.5, ox + 45.5], [y_ray, y_ray], color=LINE, lw=1.15, zorder=2)
        ax.plot([x_h, x_h], [11.0, y_ray], color="#d4dfe9", lw=0.95, ls="--", zorder=2)

        # Reference & query points
        ax.add_patch(Circle((x_m, y_ray), 1.05, fc="white", ec=TERRA, lw=1.7, zorder=5))
        ax.add_patch(Circle((x_p, y_ray), 1.05, fc=TEAL, ec="white", lw=0.8, zorder=5))
        ax.add_patch(Circle((x_h, y_ray), 1.05, fc=NAVY, ec="white", lw=0.8, zorder=5))

        # Point symbols (above ray) and role captions (below ray)
        ax.text(x_m, y_ray + 3.0, r"$h_-$", ha="center", va="center",
                color=TERRA, fontsize=9.2, fontweight="bold", zorder=5)
        ax.text(x_p, y_ray + 3.0, r"$h_+$", ha="center", va="center",
                color=TEAL, fontsize=9.2, fontweight="bold", zorder=5)
        ax.text(x_h, y_ray + 3.0, r"$h$", ha="center", va="center",
                color=NAVY, fontsize=9.2, fontweight="bold", zorder=5)

        ax.text(x_m, y_ray - 3.0, "fake ref.", ha="center", va="center",
                color=MID, fontsize=7.0, zorder=5)
        ax.text(x_p, y_ray - 3.0, "real ref.", ha="center", va="center",
                color=MID, fontsize=7.0, zorder=5)
        ax.text(x_h, y_ray - 3.0, "query", ha="center", va="center",
                color=MID, fontsize=7.0, zorder=5)

        # Attraction & repulsion force vectors from query h
        y_vec = 18.2
        ax.add_patch(Circle((x_h, y_vec), 0.72, fc=NAVY, ec="white", lw=0.5, zorder=6))
        _arrow(ax, (x_h, y_vec), (x_h - 11.5, y_vec), color=TEAL, lw=2.0, ms=10.5, zorder=5)
        if not is_cf:
            # Equal-length opposite unit vectors -> exact cancellation
            _arrow(ax, (x_h, y_vec), (x_h + 10.5, y_vec), color=TERRA, lw=2.0, ms=10.5, zorder=5)
            ax.text(x_h, 13.0, r"$v = 0$", ha="center", va="center",
                    color=DARK, fontsize=9.4, fontweight="bold", zorder=5)
            ax.add_patch(Circle((x_h, 10.3), 0.65, fc="white", ec=DARK, lw=1.4, zorder=5))
        else:
            # Decaying repulsion (farther h_- -> much weaker repulsion -> net inward pull)
            _arrow(ax, (x_h, y_vec), (x_h + 3.8, y_vec), color=TERRA, lw=2.0, ms=10.5, zorder=5)
            ax.text(x_h - 3.8, 13.4, r"$v$ (inward)", ha="center", va="center",
                    color=DARK, fontsize=8.4, fontweight="bold", zorder=5)
            _arrow(ax, (x_h, 10.3), (x_h - 8.2, 10.3), color=NAVY, lw=2.1, ms=10.5, zorder=5)

    # Bottom unified legend strip
    ax.text(19.5, 3.8, r"Attraction toward $h_+$", ha="center", va="center",
            color=TEAL, fontsize=7.5, fontweight="bold", zorder=4)
    ax.text(51.5, 3.8, r"Repulsion away from $h_-$", ha="center", va="center",
            color=TERRA, fontsize=7.5, fontweight="bold", zorder=4)
    ax.text(83.0, 3.8, r"Net field $v$", ha="center", va="center",
            color=NAVY, fontsize=7.5, fontweight="bold", zorder=4)


def make_fig3_two_moons():
    """Two-column figure: 1-vs-2-step Two Moons scatter + vector collinear mechanism + force probe."""
    raw = load_rgb(ASSETS / "two-moons-1-vs-2-step.png").copy()
    # Cleanly remove old tiny row labels & dead center whitespace so scatter panels render ~40% larger
    raw[:1090, :88, :] = 255
    raw[1090:, :114, :] = 255
    y0, y1 = 64, 1608
    left_col = raw[y0:y1, 88:775, :]
    right_col = raw[y0:y1, 1095:1716, :]
    gap = np.full((y1 - y0, 34, 3), 255, dtype=np.uint8)
    left_pad = np.full((y1 - y0, 76, 3), 255, dtype=np.uint8)
    im_scatter = np.concatenate([left_pad, left_col, gap, right_col], axis=1)

    # Also save standalone crisp collinear diagram for the webpage
    fig_ray, ax_standalone = plt.subplots(figsize=(6.4, 2.55), dpi=260)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    _draw_collinear_panel(ax_standalone)
    fig_ray.savefig(ASSETS / "two-moons-force-diagram.png", dpi=260, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_ray)

    # Exact matched 32,768-triple force projection along Energy displacement (trained_energy source)
    alphas = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25])
    proj_energy = np.array([0.552205, 0.356779, 0.201744, 0.076540, 0.025807, 0.001801, -0.008102])
    proj_sigreg = np.array([0.226194, 0.033849, -0.119707, -0.131307, -0.111808, -0.100271, -0.088188])

    fig = plt.figure(figsize=(10.4, 4.75), dpi=300)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.0], wspace=0.10,
                              left=0.01, right=0.985, top=0.94, bottom=0.09)

    ax_left = fig.add_subplot(outer[0])
    ax_left.imshow(im_scatter)
    ax_left.axis("off")
    # Crisp, unified vector row labels (replaces "Single-pair SIGReg" with "Single-pair CF")
    row_specs = [
        (346.0 - y0, "Minibatch CF", TEAL),
        (855.0 - y0, "Single-pair CF", TERRA),
        (1360.0 - y0, "Energy distance", SLATE),
    ]
    for y_pos, label, color in row_specs:
        ax_left.text(32, y_pos, label, rotation=90, ha="center", va="center",
                     fontsize=8.2, fontweight="bold", color=color)
    ax_left.set_title("(a) 1-Step vs. 2-Step Euler Sampling (Mixed-Noise EMA Models)",
                      fontsize=9.3, fontweight="bold", color=NAVY, loc="left", pad=5)

    right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1],
                                             height_ratios=[0.96, 1.04], hspace=0.30)
    ax_rt = fig.add_subplot(right[0])
    _draw_collinear_panel(ax_rt)
    ax_rt.set_title("(b) Collinear Cancellation vs. Distance-Decaying Pull",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=5)

    ax_rb = fig.add_subplot(right[1])
    ax_rb.axhline(0.0, color="#667788", lw=0.85, ls="--")
    ax_rb.plot(alphas, proj_energy, "-o", color=SLATE, lw=1.8, ms=4.2, label="Energy distance")
    ax_rb.plot(alphas, proj_sigreg, "-s", color=TEAL, lw=1.8, ms=4.2, label=r"Exact 2D CF ($\ell=0.3$)")
    ax_rb.fill_between(alphas, 0, proj_sigreg, where=(proj_sigreg < 0), color=TEAL, alpha=0.10)
    ax_rb.fill_between(alphas, 0, proj_energy, where=(proj_energy > 0), color=TERRA, alpha=0.08)

    ax_rb.annotate("+0.077 (outward)", xy=(0.5, 0.0765), xytext=(0.58, 0.25),
                   fontsize=7.8, color=NAVY, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9))
    ax_rb.annotate("−0.131 (inward)", xy=(0.5, -0.1313), xytext=(0.64, -0.22),
                   fontsize=7.8, color=TEAL, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    ax_rb.set_title(r"(c) Matched 32,768-Triple Force Probe ($\sigma=0.7$ Branch)",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=6)
    ax_rb.set_xlabel(r"Interpolation from pretrained ($\alpha=0$) to Energy output ($\alpha=1$)")
    ax_rb.set_ylabel("Mean force proj.\n(+ outward / − inward)")
    ax_rb.set_xlim(-0.04, 1.29)
    ax_rb.set_ylim(-0.26, 0.62)
    ax_rb.grid(True, color=LIGHT, lw=0.6)
    ax_rb.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", fontsize=7.7)
    ax_rb.spines["top"].set_visible(False)
    ax_rb.spines["right"].set_visible(False)

    fig.savefig(OUT / "fig3_two_moons.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ASSETS / "two-moons-force-probe.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_mnist(gray_json_path=None):
    """Two-column MNIST figure: matched 20k grids + unified FID-10K curve."""
    im_e = load_rgb(ASSETS / "mnist-energy-20000.png")
    im_a = load_rgb(ASSETS / "mnist-amortized-20000.png")
    im_d = load_rgb(ASSETS / "mnist-direct-20000.png")

    steps = np.array([5000, 10001, 20000])
    fid_e = np.array([18.57, 15.30, 14.02])
    fid_a = np.array([15.82, 12.60, 10.99])
    fid_d = np.array([56.37, 24.18, 17.33])

    if gray_json_path and Path(gray_json_path).is_file():
        data = json.loads(Path(gray_json_path).read_text())["results"]
        gmap = {(r["method"], r["step"]): r["fid10k_gray"] for r in data}
        if all((m, int(s)) in gmap for m in ("TBSM / Energy", "Amortized IMQ", "Direct IMQ") for s in steps):
            fid_e = np.array([gmap[("TBSM / Energy", int(s))] for s in steps])
            fid_a = np.array([gmap[("Amortized IMQ", int(s))] for s in steps])
            fid_d = np.array([gmap[("Direct IMQ", int(s))] for s in steps])

    fig = plt.figure(figsize=(10.4, 3.60), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.02], hspace=0.32,
                              left=0.04, right=0.98, top=0.93, bottom=0.12)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.06)
    panels = [
        (im_e, f"TBSM / Energy (FID {fid_e[-1]:.2f})"),
        (im_a, f"Amortized IMQ (FID {fid_a[-1]:.2f})"),
        (im_d, f"Direct IMQ (FID {fid_d[-1]:.2f})"),
    ]
    for idx, (img, title) in enumerate(panels):
        ax = fig.add_subplot(top_gs[idx])
        ax.imshow(img)
        ax.axis("off")
        color = TEAL if idx == 1 else NAVY
        ax.set_title(title, fontsize=9.2, fontweight="bold", color=color, pad=4)

    # Centered clean single FID-10K curve panel
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.12, 0.76, 0.12])
    ax_g = fig.add_subplot(bot_gs[1])
    ax_g.plot(steps / 1000.0, fid_e, "-o", color=SLATE, lw=1.9, ms=5.0, label="TBSM / Energy (tracker)")
    ax_g.plot(steps / 1000.0, fid_a, "-s", color=TEAL, lw=2.2, ms=5.4, label="Amortized IMQ (tracker)")
    ax_g.plot(steps / 1000.0, fid_d, "--^", color=TERRA, lw=1.9, ms=5.0, label="Direct IMQ (no tracker)")
    for x, ye, ya, yd in zip(steps / 1000.0, fid_e, fid_a, fid_d):
        ax_g.text(x, yd + 2.1, f"{yd:.1f}", ha="center", va="bottom", fontsize=7.6, color=TERRA)
        ax_g.text(x, ya - 3.3, f"{ya:.1f}", ha="center", va="top", fontsize=7.6, color=TEAL, fontweight="bold")
    ax_g.axhline(1.475, color="#8fa0b0", lw=1.0, ls=":", label="Real train vs. test (1.48)")
    ax_g.set_title("MNIST 1-NFE FID-10K vs. Training Updates", fontsize=9.2, fontweight="bold", color=NAVY, loc="left")
    ax_g.set_xlabel("Optimizer updates (thousands)")
    ax_g.set_ylabel(r"FID-10K $\downarrow$")
    ax_g.set_xticks([5, 10, 20])
    ax_g.set_xticklabels(["5k", "10k", "20k"])
    ax_g.set_xlim(4.2, 20.8)
    ax_g.set_ylim(0, max(fid_d) * 1.18)
    ax_g.grid(True, color=LIGHT, lw=0.6)
    ax_g.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", ncol=2, fontsize=7.6)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)

    fig.savefig(OUT / "fig4_mnist.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ASSETS / "mnist-fid-curves.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig5_imagenet():
    """Single-column clean side-by-side ImageNet-256 Step 0 vs Step 90k 1-NFE grids."""
    im0 = load_rgb(ASSETS / "preliminary-step0.png")
    im90 = load_rgb(ASSETS / "preliminary-step90k.png")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.45), dpi=300)
    plt.subplots_adjust(wspace=0.05, left=0.01, right=0.99, top=0.91, bottom=0.02)
    ax1.imshow(im0)
    ax1.axis("off")
    ax1.set_title("Step 0 (Pretrained SiT-L/2, 1-NFE)", fontsize=9.2, fontweight="bold", color=NAVY, pad=5)
    ax2.imshow(im90)
    ax2.axis("off")
    ax2.set_title("Step 90k (Analytic IMQ Pilot, 1-NFE)", fontsize=9.2, fontweight="bold", color=TEAL, pad=5)
    fig.savefig(OUT / "fig5_imagenet.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_method()
    make_fig2_imq_diagnostic()
    make_fig3_two_moons()
    make_fig5_imagenet()
    gray_file = REPO / "experiments/results/mnist_resnet_fid10k.json"
    if not gray_file.is_file():
        gray_file = REPO / "outputs/course_project/mnist_resnet_20000/evaluation/grayscale_fid_all.json"
    if gray_file.is_file():
        make_fig4_mnist(gray_file)
    print("Generated figures in", OUT)
