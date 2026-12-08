"""Convert the exact official class-conditional CIFAR-10 EDM pickle once."""
import argparse
import hashlib
from pathlib import Path
import pickle
import sys

import torch

from pretrained import edm_source, OFFICIAL_SOURCE_SHA256


def plain(obj):
    if isinstance(obj, dict):
        return {key: plain(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(value) for value in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != OFFICIAL_SOURCE_SHA256:
            raise ValueError("Checkpoint must match the official NVIDIA CIFAR-10 EDM release")
        stream.seek(0)
        sys.path.insert(0, str(edm_source()))
        # This one-time conversion accepts only the pinned official release.
        model = pickle.load(stream)["ema"].cpu().eval()
    if (model.img_resolution, model.img_channels, model.label_dim) != (32, 3, 10):
        raise ValueError("Checkpoint is not class-conditional CIFAR-10 EDM")
    architecture = dict(name=model._orig_class_name, args=plain(model.init_args),
                        kwargs=plain(model.init_kwargs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(dict(architecture=architecture, source_sha256=digest,
                        model=model.state_dict()), stream)


if __name__ == "__main__":
    main()
