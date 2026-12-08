"""Evaluate the three MNIST ResNet runs against shared test-set Inception statistics."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torch_fidelity.metric_fid import KEY_METRIC_FID, fid_features_to_statistics, fid_statistics_to_metric

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.run_mnist_resnet_pair import LATENT_SEED, atomic_json
from minimal.methods.generator import Generator
from tbsm_runtime import select_device

STEPS = (5000, 10001)
ARMS = {"TBSM / Energy": "mnist_resnet_paired/tbsm",
        "Amortized IMQ": "mnist_resnet_paired/imq_amortized",
        "Direct IMQ": "mnist_resnet_direct_imq/imq_direct"}
RESULT_FIELDS = ("method", "step", "fid", "training_seconds")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_times(path, steps=STEPS):
    """Sum the training loop's elapsed intervals at the requested steps."""
    elapsed, previous_step, result = 0.0, 0, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        step, seconds = row["step"], row["seconds_per_step"]
        if step <= previous_step or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid training interval at step {step} in {path}")
        elapsed += (step - previous_step) * seconds
        if step in steps:
            result[step] = elapsed
        previous_step = step
    if set(result) != set(steps):
        raise ValueError(f"Missing target steps in {path}")
    return result


def real_batches(dataset, count, batch_size):
    loader = DataLoader(Subset(dataset, range(count)), batch_size=batch_size)
    for images, _ in loader:
        yield images.expand(-1, 3, -1, -1)


def generated_batches(path, step, latents, labels, device, batch_size, grayscale=False):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = state["config"]
    if state["step"] != step or config["data"]["name"] != "mnist":
        raise ValueError(f"Unexpected checkpoint metadata for {path}")
    net = Generator(num_classes=config["data"]["num_classes"], **config["network"]["params"])
    prefix = "generator."
    net.load_state_dict({key.removeprefix(prefix): value
                         for key, value in state["model"].items() if key.startswith(prefix)})
    del state
    net.eval().to(device)
    gray_weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
    for noise, label in zip(latents.split(batch_size), labels.split(batch_size)):
        noise, label = noise.to(device), label.to(device)
        times = torch.ones(len(label), device=device)
        image = net.to_image(net(noise, label, times))
        uint8_rgb = image.mul(255).add(0.5).clamp(0, 255).to(torch.uint8)
        if grayscale:
            gray = (uint8_rgb.float() * gray_weights).sum(dim=1, keepdim=True).expand(-1, 3, -1, -1)
            yield gray.add(0.5).clamp(0, 255).to(torch.uint8)
        else:
            yield uint8_rgb


def feature_statistics(extractor, batches, device, count, name):
    features = torch.empty(count, 2048, dtype=torch.float32)
    processed, next_report = 0, 1024
    started = monotonic()
    for images in batches:
        tensor = images.to(device=device, memory_format=torch.channels_last)
        batch_features = extractor(tensor)[0].cpu()
        features[processed:processed + len(batch_features)].copy_(batch_features)
        processed += len(batch_features)
        if processed >= next_report or processed == count:
            print(f"{name}: {processed}/{count} images, {monotonic() - started:.1f}s", flush=True)
            next_report += 1024
    if processed != count or not torch.isfinite(features).all().item():
        raise ValueError(f"Expected {count} finite feature vectors for {name}, found {processed}")
    return fid_features_to_statistics(features.to(torch.float64))


def read_statistics(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("mu", "sigma")}


def cached_statistics(path, how):
    if path.is_file():
        return read_statistics(path)
    result = how()
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **result)
    temporary.replace(path)
    return result


def save_results(output, results):
    results = sorted(results, key=lambda row: (list(ARMS).index(row["method"]), row["step"]))
    atomic_json(output / "results.json", results)
    temporary = output / "results.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(output / "results.csv")


@torch.inference_mode()
def run(args):
    device = select_device(args.device)
    torch.set_num_threads(4)
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.PILToTensor()])
    test = datasets.MNIST(args.data, train=False, download=False, transform=transform)
    latents = torch.randn(args.images, 3, 32, 32, generator=torch.Generator().manual_seed(LATENT_SEED))
    labels = torch.arange(args.images) % 10
    arms = {name: args.runs / path for name, path in ARMS.items()}
    checkpoints = [(name, step, path / "checkpoints" / f"step{step:06d}.pt")
                   for name, path in arms.items() for step in STEPS]
    previous_checkpoints = checkpoints
    if args.continued_runs is None:
        elapsed = {name: training_times(path / "train.jsonl") for name, path in arms.items()}
    else:
        continued_step = json.loads((args.continued_runs / "status.json").read_text())["target_step"]
        continued_arms = {name: args.continued_runs / path.name for name, path in arms.items()}
        elapsed = {name: training_times(path / "train.jsonl", (*STEPS, continued_step))
                   for name, path in continued_arms.items()}
        checkpoints = [(name, continued_step, path / "checkpoints" / f"step{continued_step:06d}.pt")
                       for name, path in continued_arms.items()]
    protocol = {
        "reference_split": "torchvision MNIST test",
        "reference_images": args.reference_images,
        "reference_preprocessing": "PIL bilinear 28x28 to 32x32, grayscale repeated as RGB",
        "reference_pixels_sha256": hashlib.sha256(test.data[:args.reference_images].numpy()).hexdigest(),
        "generated_images": args.images,
        "generated_preprocessing": (
            "raw RGB quantized to uint8, then luminance grayscale (0.299, 0.587, 0.114) repeated as RGB"
            if args.grayscale
            else "raw RGB, clipped and rounded to uint8 as in sample grids"
        ),
        "images_per_digit": args.images // 10,
        "seed": LATENT_SEED,
        "latents_sha256": hashlib.sha256(latents.numpy()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels.numpy()).hexdigest(),
        "generator_weights": "online",
        "nfe": 1,
        "extractor": "torch-fidelity Inception v3 (TensorFlow-compatible pool3, 2048 features)",
        "extractor_weights_sha256": file_sha256(args.weights),
        "fid_covariance": "float64 sample covariance (n - 1)",
        "device": str(device),
        "batch_size": args.batch_size,
        "versions": {name: version(name) for name in ("torch", "torchvision", "torch-fidelity", "numpy", "scipy")},
        "checkpoints_sha256": {f"{name} @ {step}": file_sha256(path)
                               for name, step, path in previous_checkpoints},
        "training_time": "sum of logged training intervals, excluding gaps between phases and evaluation",
    }
    results = []
    reference_cache = None
    if args.reuse is not None:
        previous_protocol = json.loads((args.reuse / "protocol.json").read_text())
        if protocol != previous_protocol:
            raise ValueError("The earlier evaluation protocol or checkpoints changed")
        results = json.loads((args.reuse / "results.json").read_text())
        expected = {(name, step) for name in arms for step in STEPS}
        if len(results) != len(expected) or {(row["method"], row["step"]) for row in results} != expected:
            raise ValueError("The earlier evaluation must contain all six rows")
        for row in results:
            if row["training_seconds"] != elapsed[row["method"]][row["step"]]:
                raise ValueError(f"Training time changed for {row['method']} at step {row['step']}")
        reference_cache = args.reuse / "reference_test_stats.npz"
        protocol["reference_statistics_sha256"] = file_sha256(reference_cache)
        protocol["checkpoints_sha256"].update({f"{name} @ {step}": file_sha256(path)
                                                for name, step, path in checkpoints})
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(f"Evaluation protocol changed in {manifest}; use a separate output folder")
    atomic_json(manifest, protocol)

    extractor = FeatureExtractorInceptionV3(
        "inception-v3-compat", ["2048"], feature_extractor_weights_path=str(args.weights),
    ).eval().to(device=device, memory_format=torch.channels_last)

    def reference_statistics():
        batches = real_batches(test, args.reference_images, args.batch_size)
        return feature_statistics(extractor, batches, device, args.reference_images, "MNIST test")

    if reference_cache is None:
        real = cached_statistics(output / "reference_test_stats.npz", reference_statistics)
    else:
        real = read_statistics(reference_cache)
        save_results(output, results)
        print(f"Reused six FIDs and the exact test-set statistics from {args.reuse}", flush=True)
    for name, step, path in checkpoints:
        description = f"{name} @ {step}"
        print(f"Evaluating {description}", flush=True)

        def sample_statistics():
            batches = generated_batches(path, step, latents, labels, device, args.batch_size, grayscale=args.grayscale)
            return feature_statistics(extractor, batches, device, args.images, description)

        stats_path = output / f"{path.parents[1].name}_{step:06d}_stats.npz"
        generated = cached_statistics(stats_path, sample_statistics)
        fid = fid_statistics_to_metric(real, generated, verbose=False)[KEY_METRIC_FID]
        if not math.isfinite(fid) or fid < 0:
            raise FloatingPointError(f"Invalid FID for {description}: {fid}")
        result = {"method": name, "step": step, "fid": fid, "training_seconds": elapsed[name][step]}
        results.append(result)
        save_results(output, results)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=REPO / "outputs/course_project")
    parser.add_argument("--data", type=Path, default=REPO / ".runtime/data")
    parser.add_argument("--weights", type=Path, default=REPO / ".runtime/course_project/weights/inception-6726825d.pth")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--images", type=int, default=10000)
    parser.add_argument("--reference-images", type=int, default=10000)
    parser.add_argument("--continued-runs", type=Path, help="Read the new checkpoints and full training logs here")
    parser.add_argument("--reuse", type=Path, help="Reuse the exact reference statistics and results of this evaluation")
    parser.add_argument("--grayscale", action="store_true", help="Convert generated RGB outputs to luminance grayscale repeated across 3 channels")
    args = parser.parse_args()
    if args.images < 20 or args.images % 10 or not 2 <= args.reference_images <= 10000 or args.batch_size < 1:
        parser.error("Use a positive batch size, 2 to 10000 real images, and at least 20 generated images (multiple of 10)")
    if (args.continued_runs is None) != (args.reuse is None):
        parser.error("--continued-runs and --reuse must be provided together")
    run(args)
