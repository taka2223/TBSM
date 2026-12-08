"""Evaluate frozen Two Moons checkpoints at one, two, and four Euler steps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.two_moons_diffusion import load_generator
from experiments.two_moons_tbsm import directions, metrics, moons


def plot_distributions(output, methods, results, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(3, 3, figsize=(10.1, 7.1), sharex=True, sharey=True,
                              layout="constrained")
    angle = np.linspace(0, np.pi, 256)
    centerlines = ((np.cos(angle) - .5, np.sin(angle) - .25),
                   (.5 - np.cos(angle), .25 - np.sin(angle)))
    for row, (method, label, color, _) in enumerate(methods):
        for col, nfe in enumerate((1, 2, 4)):
            panel = panels[row, col]
            for line in centerlines:
                panel.plot(*line, color="#405263", alpha=.52, lw=.8)
            panel.scatter(*samples[f"{method}_{nfe}"].T, s=1.3, alpha=.33, color=color)
            item = results[method]["evaluations"][nfe]
            scores = f"SW2 {item['sw2']:.3f} · {item['off_manifold']:.1%} off"
            panel.set_title(f"{nfe} denoiser call{'s' if nfe != 1 else ''}\n{scores}" if row == 0 else scores,
                            fontsize=10)
            panel.set(xlim=(-2, 2), ylim=(-1.4, 1.4), aspect="equal")
            panel.grid(alpha=.12)
        panels[row, 0].set_ylabel(label, fontsize=10)
    fig.suptitle("Two Moons · Frozen generator checkpoints", fontsize=14, color="#233952")
    fig.supxlabel("x")
    fig.savefig(output, dpi=185, facecolor="white")
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    methods = (
        ("sigreg_cf", "Minibatch CF", "#007c78", args.cf),
        ("sigreg_frequency", "Single-pair field", "#b14b23", args.field),
        ("energy", "Energy", "#526278", args.energy),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rng = torch.Generator().manual_seed(40000 + args.seed)
    z = torch.randn(args.eval_n, 2, generator=rng)
    real = moons(args.eval_n, rng).numpy()
    independent_real = moons(args.eval_n, rng).numpy()
    axes = directions(128, rng).numpy()
    results = {}
    samples = {"real": real, "independent_real": independent_real}
    report = dict(solver="euler", seed=args.seed, eval_n=args.eval_n, projection_count=len(axes),
                  bandwidth=.3, real_vs_real=metrics(independent_real, real, axes), methods=results)
    for method, _, _, checkpoint in methods:
        with checkpoint.open("rb") as stream:
            checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        results[method] = dict(checkpoint=str(checkpoint.resolve()), sha256=checkpoint_sha,
                               evaluations={})
        for nfe in (1, 2, 4):
            model = load_generator(checkpoint, "cpu", sample_steps=nfe).eval()
            generated = model(z).numpy()
            if not np.isfinite(generated).all():
                raise FloatingPointError(f"Nonfinite samples in {method} at {nfe} steps")
            samples[f"{method}_{nfe}"] = generated
            scores = metrics(generated, real, axes)
            item = dict(nfe=nfe, sigmas=[*model.sampling_sigmas, 0.0], **scores)
            results[method]["evaluations"][nfe] = item
            print(json.dumps(dict(method=method, **item)), flush=True)
    np.savez_compressed(args.output / "samples.npz", **samples)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_distributions(args.output / "distributions.png", methods, results, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cf", type=Path, required=True, help="Minibatch CF checkpoint")
    parser.add_argument("--field", type=Path, required=True, help="Sampled-field checkpoint")
    parser.add_argument("--energy", type=Path, required=True, help="Energy checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-n", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.eval_n < 2:
        parser.error("--eval-n must be at least 2")
    evaluate(args)


if __name__ == "__main__":
    main()
