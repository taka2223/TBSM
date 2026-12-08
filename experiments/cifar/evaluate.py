"""Measure CIFAR FID with TF-compatible Inception features and shared test stats."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg
import torch
from torchvision.datasets import CIFAR10

from train import generator, move_generator, noise, select_device, save_json


def moments(features):
    features = np.asarray(features, dtype=np.float64)
    return features.mean(0), np.cov(features, rowvar=False)


def frechet(real, generated):
    mu_r, cov_r = real
    mu_g, cov_g = generated
    eig, vec = linalg.eigh(cov_r)
    root_r = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
    product = root_r @ cov_g @ root_r
    values = linalg.eigvalsh((product + product.T) * .5)
    fid = (mu_r - mu_g) @ (mu_r - mu_g) + np.trace(cov_r) + np.trace(cov_g)
    return max(0., float(fid - 2 * np.sqrt(np.maximum(values, 0)).sum()))


@torch.inference_mode()
def run(args):
    try:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    except ImportError as exc:
        raise SystemExit("Install the optional evaluator: uv pip install torch-fidelity==0.3.0") from exc
    if args.images < 20 or args.images % 10 or args.batch_size < 1:
        raise ValueError("--images must be a multiple of 10 and at least 20, with a positive batch size")
    torch.set_num_threads(4)
    device = select_device(args.device)
    extract = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"],
                                          feature_extractor_weights_path=str(args.weights) if args.weights else None)
    extract.eval().to(device)
    digest = "official"
    if args.weights:
        with args.weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stats_path = args.data / f"fid_cifar10_test_{digest[:12]}.npz"

    def features(images):
        chunks = []
        for index, batch in enumerate(images):
            chunks.append(extract(batch.to(device))[0].cpu().numpy())
            if (index + 1) % 20 == 0:
                print(f"Extracted {sum(map(len, chunks))} images", flush=True)
        values = np.concatenate(chunks)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite Inception features")
        return moments(values)

    if stats_path.exists():
        with np.load(stats_path) as cached:
            real = cached["mean"], cached["cov"]
    else:
        images = torch.from_numpy(CIFAR10(args.data, train=False, download=False).data).permute(0, 3, 1, 2)
        print("Computing reference moments from the 10,000 CIFAR-10 test images", flush=True)
        real = features(images.split(args.batch_size))
        temporary = stats_path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, mean=real[0], cov=real[1])
        temporary.replace(stats_path)

    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = move_generator(generator(state["config"]).eval(), device)
        weights_key = "ema_generator" if "ema_generator" in state else "generator"
        net.load_state_dict(state[weights_key])
        rng = torch.Generator().manual_seed(args.seed)
        labels = torch.arange(args.images) % 10
        fake = (net(noise(len(y), rng, device), y.to(device))
                .mul(127.5).add(127.5).round().clamp(0, 255).to(torch.uint8)
                for y in labels.split(args.batch_size))
        print(f"Evaluating {path} at update {state['step']}", flush=True)
        fid = frechet(real, features(fake))
        result = dict(fid=fid, generated_images=args.images, reference_images=10000,
                      reference_split="CIFAR-10 test", extractor="torch-fidelity Inception v3 2048",
                      weights=digest, generator_weights=weights_key, seed=args.seed,
                      step=state["step"], device=str(device))
        output = path.parents[1] / f"fid_{args.images}_step{state['step']:06d}.json"
        save_json(output, result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--images", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=17000)
    run(parser.parse_args())
