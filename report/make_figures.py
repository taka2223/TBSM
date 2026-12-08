"""Generate publication-quality figures for the COMP 690 CVPR report."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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


def make_fig1_method():
    """Two-column 3-panel method overview combining CF flow, IMQ, and tracker."""
    im_a = trim_uniform_border(load_rgb(ASSETS / "one-step-cf-flow.png"), pad=16)
    im_b = trim_uniform_border(load_rgb(ASSETS / "analytic-imq-interactions.png"), pad=16)
    im_c = trim_uniform_border(load_rgb(ASSETS / "field-amortization.png"), pad=16)

    fig = plt.figure(figsize=(10.5, 3.45), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.90, 1.05], hspace=0.22, wspace=0.06,
                           left=0.01, right=0.99, top=0.94, bottom=0.02)

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.imshow(im_a)
    ax_top.axis("off")
    ax_top.set_title("(a) Characteristic-Function Discrepancy for One-Step Generation",
                     fontsize=9.5, fontweight="bold", color=NAVY, loc="left", pad=3)

    ax_bl = fig.add_subplot(gs[1, 0])
    ax_bl.imshow(im_b)
    ax_bl.axis("off")
    ax_bl.set_title("(b) Analytic IMQ Removes Frequency Sampling",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=3)

    ax_br = fig.add_subplot(gs[1, 1])
    ax_br.imshow(im_c)
    ax_br.axis("off")
    ax_br.set_title("(c) Field Tracker Amortizes Reference Variance",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=3)

    for ax in (ax_top, ax_bl, ax_br):
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.savefig(OUT / "fig1_method.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ASSETS / "fig1_method.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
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


def make_fig3_two_moons():
    """Two-column figure: 1-vs-2-step Two Moons scatter + collinear mechanism + force probe."""
    im_scatter = load_rgb(ASSETS / "two-moons-1-vs-2-step.png")
    # Trim only the redundant outer title while keeping column headers intact
    im_scatter = im_scatter[54:, :, :]
    im_ray = load_rgb(ASSETS / "two-moons-force-diagram.png")

    # Exact matched 32,768-triple force projection along Energy displacement (trained_energy source)
    alphas = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25])
    proj_energy = np.array([0.552205, 0.356779, 0.201744, 0.076540, 0.025807, 0.001801, -0.008102])
    proj_sigreg = np.array([0.226194, 0.033849, -0.119707, -0.131307, -0.111808, -0.100271, -0.088188])

    fig = plt.figure(figsize=(10.4, 4.35), dpi=300)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.28, 1.0], wspace=0.09,
                              left=0.01, right=0.98, top=0.94, bottom=0.09)

    ax_left = fig.add_subplot(outer[0])
    ax_left.imshow(im_scatter)
    ax_left.axis("off")
    ax_left.set_title("(a) 1-Step vs. 2-Step Euler Sampling (Mixed-Noise EMA Models)",
                      fontsize=9.3, fontweight="bold", color=NAVY, loc="left", pad=4)

    right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1],
                                             height_ratios=[0.88, 1.12], hspace=0.28)
    ax_rt = fig.add_subplot(right[0])
    ax_rt.imshow(im_ray)
    ax_rt.axis("off")
    ax_rt.set_title("(b) Collinear Cancellation vs. Distance-Decaying Pull",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=4)

    ax_rb = fig.add_subplot(right[1])
    ax_rb.axhline(0.0, color="#667788", lw=0.85, ls="--")
    ax_rb.plot(alphas, proj_energy, "-o", color=SLATE, lw=1.8, ms=4.2, label="Energy distance")
    ax_rb.plot(alphas, proj_sigreg, "-s", color=TEAL, lw=1.8, ms=4.2, label=r"Exact 2D CF ($\ell=0.3$)")
    ax_rb.fill_between(alphas, 0, proj_sigreg, where=(proj_sigreg < 0), color=TEAL, alpha=0.10)
    ax_rb.fill_between(alphas, 0, proj_energy, where=(proj_energy > 0), color=TERRA, alpha=0.08)

    ax_rb.annotate("+0.077 (outward)", xy=(0.5, 0.0765), xytext=(0.58, 0.24),
                   fontsize=7.6, color=NAVY, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9))
    ax_rb.annotate("−0.131 (inward)", xy=(0.5, -0.1313), xytext=(0.64, -0.22),
                   fontsize=7.6, color=TEAL, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))

    ax_rb.set_title(r"(c) Matched 32,768-Triple Force Probe ($\sigma=0.7$ Branch)",
                    fontsize=9.2, fontweight="bold", color=NAVY, loc="left", pad=6)
    ax_rb.set_xlabel(r"Interpolation from pretrained ($\alpha=0$) to Energy output ($\alpha=1$)")
    ax_rb.set_ylabel("Mean force proj.\n(+ outward / − inward)")
    ax_rb.set_xlim(-0.04, 1.29)
    ax_rb.set_ylim(-0.26, 0.62)
    ax_rb.grid(True, color=LIGHT, lw=0.6)
    ax_rb.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", fontsize=7.6)
    ax_rb.spines["top"].set_visible(False)
    ax_rb.spines["right"].set_visible(False)

    fig.savefig(OUT / "fig3_two_moons.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ASSETS / "two-moons-force-probe.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_mnist(gray_json_path=None):
    """Two-column MNIST figure: matched 20k grids + FID-10K curves (Grayscale & RGB)."""
    im_e = load_rgb(ASSETS / "mnist-energy-20000.png")
    im_a = load_rgb(ASSETS / "mnist-amortized-20000.png")
    im_d = load_rgb(ASSETS / "mnist-direct-20000.png")

    steps = np.array([5000, 10001, 20000])
    rgb_e = np.array([27.86, 25.74, 17.73])
    rgb_a = np.array([31.89, 17.39, 15.82])
    rgb_d = np.array([82.43, 47.58, 35.10])

    has_full_gray = False
    if gray_json_path and Path(gray_json_path).is_file():
        data = json.loads(Path(gray_json_path).read_text())["results"]
        gmap = {(r["method"], r["step"]): r["fid10k_gray"] for r in data}
        if all((m, int(s)) in gmap for m in ("TBSM / Energy", "Amortized IMQ", "Direct IMQ") for s in steps):
            gray_e = np.array([gmap[("TBSM / Energy", int(s))] for s in steps])
            gray_a = np.array([gmap[("Amortized IMQ", int(s))] for s in steps])
            gray_d = np.array([gmap[("Direct IMQ", int(s))] for s in steps])
            has_full_gray = True

    fig = plt.figure(figsize=(10.4, 3.65), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.32,
                              left=0.04, right=0.98, top=0.93, bottom=0.12)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.06)
    panels = [
        (im_e, f"TBSM / Energy (rho=0.9)" if not has_full_gray else f"TBSM / Energy (Gray FID {gray_e[-1]:.2f})"),
        (im_a, f"Amortized IMQ (rho=0.9)" if not has_full_gray else f"Amortized IMQ (Gray FID {gray_a[-1]:.2f})"),
        (im_d, f"Direct IMQ (rho=0)" if not has_full_gray else f"Direct IMQ (Gray FID {gray_d[-1]:.2f})"),
    ]
    for idx, (img, title) in enumerate(panels):
        ax = fig.add_subplot(top_gs[idx])
        ax.imshow(img)
        ax.axis("off")
        color = TEAL if idx == 1 else NAVY
        ax.set_title(title, fontsize=9.0, fontweight="bold", color=color, pad=4)

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
    ax_g = fig.add_subplot(bot_gs[0])
    if has_full_gray:
        ax_g.plot(steps / 1000.0, gray_e, "-o", color=SLATE, lw=1.8, ms=4.8, label="TBSM / Energy (tracker)")
        ax_g.plot(steps / 1000.0, gray_a, "-s", color=TEAL, lw=2.0, ms=5.0, label="Amortized IMQ (tracker)")
        ax_g.plot(steps / 1000.0, gray_d, "--^", color=TERRA, lw=1.8, ms=4.8, label="Direct IMQ (no tracker)")
        for x, ye, ya, yd in zip(steps / 1000.0, gray_e, gray_a, gray_d):
            ax_g.text(x, yd + 2.2, f"{yd:.1f}", ha="center", va="bottom", fontsize=7.2, color=TERRA)
            ax_g.text(x, ya - 3.6, f"{ya:.1f}", ha="center", va="top", fontsize=7.2, color=TEAL, fontweight="bold")
        ax_g.set_ylim(0, max(gray_d) * 1.18)
    ax_g.axhline(1.475, color="#8fa0b0", lw=0.9, ls=":", label="Real train vs. test (1.47)")
    ax_g.set_title("Grayscale FID-10K vs. Training Updates", fontsize=9.0, fontweight="bold", color=NAVY, loc="left")
    ax_g.set_xlabel("Optimizer updates (thousands)")
    ax_g.set_ylabel(r"FID-10K $\downarrow$ (grayscale)")
    ax_g.set_xticks([5, 10, 20])
    ax_g.set_xticklabels(["5k", "10k", "20k"])
    ax_g.grid(True, color=LIGHT, lw=0.6)
    ax_g.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", fontsize=7.2)

    ax_r = fig.add_subplot(bot_gs[1])
    ax_r.plot(steps / 1000.0, rgb_e, "-o", color=SLATE, lw=1.8, ms=4.8, label="TBSM / Energy (tracker)")
    ax_r.plot(steps / 1000.0, rgb_a, "-s", color=TEAL, lw=2.0, ms=5.0, label="Amortized IMQ (tracker)")
    ax_r.plot(steps / 1000.0, rgb_d, "--^", color=TERRA, lw=1.8, ms=4.8, label="Direct IMQ (no tracker)")
    for x, ya, yd in zip(steps / 1000.0, rgb_a, rgb_d):
        ax_r.text(x, yd + 2.5, f"{yd:.1f}", ha="center", va="bottom", fontsize=7.2, color=TERRA)
        ax_r.text(x, ya - 4.2, f"{ya:.1f}", ha="center", va="top", fontsize=7.2, color=TEAL, fontweight="bold")
    ax_r.set_ylim(0, 95)
    ax_r.set_title("Raw RGB FID-10K (Chroma-Sensitivity Diagnostic)", fontsize=9.0, fontweight="bold", color=NAVY, loc="left")
    ax_r.set_xlabel("Optimizer updates (thousands)")
    ax_r.set_ylabel(r"FID-10K $\downarrow$ (raw RGB)")
    ax_r.set_xticks([5, 10, 20])
    ax_r.set_xticklabels(["5k", "10k", "20k"])
    ax_r.grid(True, color=LIGHT, lw=0.6)
    ax_r.legend(frameon=True, facecolor="white", edgecolor="#d0dbe4", loc="upper right", fontsize=7.2)

    for ax in (ax_g, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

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
