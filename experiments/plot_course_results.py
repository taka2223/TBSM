"""Export course figures and numeric summaries from recorded experiment files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load(path):
    return json.loads(path.read_text())


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def moons(runs, out):
    arms = [("energy_rho0_seed0", "Energy", "#65748b"),
            ("imq_rho0_seed0", "Direct IMQ", "#167580"),
            ("imq_rho0.8_seed0", "Amortized IMQ", "#a84f1c")]
    fig, axes = plt.subplots(1, 4, figsize=(11.7, 3.1), sharex=True, sharey=True, layout="constrained")
    curve, ax = plt.subplots(figsize=(8.8, 3.3), layout="constrained")
    with np.load(runs / arms[0][0] / "samples.npz") as pack:
        axes[0].scatter(*pack["final_real"].T, s=1.5, c="#193449", alpha=.33, rasterized=True)
    axes[0].set_title("Target samples")
    results = {}
    for panel, (slug, name, color) in zip(axes[1:], arms):
        run = runs / slug
        result = load(run / "result.json")
        results[name] = result
        with np.load(run / "samples.npz") as pack:
            panel.scatter(*pack["final_fake"].T, s=1.5, c=color, alpha=.36, rasterized=True)
        panel.set_title(f"{name}\nSW2 {result['metrics']['sw2']:.3f}")
        values = load(run / "history.json")
        ax.plot([v["step"] for v in values], [v["sw2"] for v in values],
                label=name, color=color, marker="o", ms=3, lw=1.8)
    for panel in axes:
        panel.set(xlim=(-2, 2), ylim=(-1.35, 1.35), aspect="equal", xlabel="x")
        panel.grid(alpha=.15)
    axes[0].set_ylabel("y")
    ax.set(xlabel="Optimizer updates", ylabel="Sliced Wasserstein-2", yscale="log")
    ax.legend(frameon=False, ncol=3)
    ax.grid(alpha=.2)
    save(fig, out, "two_moons_distributions")
    save(curve, out, "two_moons_convergence")
    return results


def cifar(runs, out):
    arms = [("direct", "Direct IMQ", "#167580"),
            ("amortized", "Amortized IMQ", "#a84f1c")]
    classes = "Plane Car Bird Cat Deer Dog Frog Horse Ship Truck".split()
    grids, panels = plt.subplots(2, 10, figsize=(12, 7.8), squeeze=False)
    grids.subplots_adjust(left=.12, right=.99, top=.93, bottom=.03, hspace=.10, wspace=.08)
    has_checkpoint_series = any(len(list((runs / slug).glob("pixel_sw2_step*.json"))) > 1
                                for slug, _, _ in arms)
    curve, axes = plt.subplots(1, 3 if has_checkpoint_series else 2,
                               figsize=(12 if has_checkpoint_series else 10, 3.4), layout="constrained")
    results = {}
    for row, (slug, name, color) in enumerate(arms):
        run = runs / slug
        values = load(run / "metrics.json")
        result = values[-1].copy()
        for metric in ("fid_10000", "pixel_sw2"):
            path = run / f"{metric}_step{result['step']:06d}.json"
            if path.exists():
                result.update(load(path))
        results[name] = result
        with Image.open(run / "samples" / f"{result['step']:06d}.png") as grid:
            for index, (ax, label) in enumerate(zip(panels[row], classes)):
                strip = Image.new("RGB", (32, 134), "white")
                for sample in range(4):
                    left, top = 2 + 34 * sample, 2 + 34 * index
                    strip.paste(grid.crop((left, top, left + 32, top + 32)), (0, 34 * sample))
                ax.imshow(strip, interpolation="nearest")
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(label, fontsize=10)
        panels[row, 0].text(-.21, .5, f"{name}\n{result['step']:,} steps", transform=panels[row,0].transAxes,
                            ha="right", va="center", fontsize=10, color=color)
        steps = [v["step"] for v in values]
        axes[0].plot(steps, [v["field_rms"] for v in values], color=color, label=name)
        if slug == "amortized":
            axes[1].plot(steps, [v["tracker_loss"] for v in values], color=color, label=name)
        if has_checkpoint_series:
            series = [load(path) for path in sorted(run.glob("pixel_sw2_step*.json"))]
            if series:
                axes[2].plot([v["step"] for v in series], [v["pixel_sw2"] for v in series],
                             color=color, marker="o", label=name)
    axes[0].set(ylabel="Sampled field RMS", xlabel="Optimizer updates")
    axes[1].set(ylabel="Tracker loss (½ MSE)", xlabel="Optimizer updates")
    if has_checkpoint_series:
        axes[2].set(ylabel="Held-out pixel SW2", xlabel="Optimizer updates")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    save(grids, out, "cifar_sample_grids")
    save(curve, out, "cifar_training")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("outputs/course_project"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--toy-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#193449",
                         "axes.labelcolor": "#193449", "axes.spines.top": False, "axes.spines.right": False})
    result = {"two_moons": moons(args.runs / "two_moons", args.output)}
    if not args.toy_only:
        result["cifar"] = cifar(args.runs / "cifar", args.output)
    (args.output / "recorded_results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
