"""Load NVIDIA EDM as a single denoising evaluation on Gaussian input."""
import importlib
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_EDM_SOURCE = Path(__file__).resolve().parents[2] / ".runtime/course_project/edm"
OFFICIAL_SOURCE_SHA256 = "b27385e4f2f8d4d1e2e2c03864c5a9574a0c58ba81eb11625ae6d15c401f4796"


def edm_source():
    root = Path(os.getenv("TBSM_EDM_SOURCE", DEFAULT_EDM_SOURCE)).resolve()
    if not (root / "training/networks.py").is_file():
        raise FileNotFoundError(f"NVIDIA EDM source not found at {root}. See experiments/COURSE_PROJECT.md.")
    return root


class EDMGenerator(nn.Module):
    """Conditional x0 predictor with one network forward and no sampler loop."""

    def __init__(self, architecture, sigma):
        super().__init__()
        name = architecture["name"]
        if name not in {"EDMPrecond", "VPPrecond"}:
            raise ValueError(f"Unsupported CIFAR EDM architecture: {name}")
        root = edm_source()
        sys.path.insert(0, str(root))
        try:
            networks = importlib.import_module("training.networks")
        finally:
            sys.path.remove(str(root))
        if not Path(networks.__file__).resolve().is_relative_to(root):
            raise ImportError("A different training.networks module is already imported")
        self.denoiser = getattr(networks, name)(*architecture["args"], **architecture["kwargs"]).eval()
        if (self.denoiser.img_resolution, self.denoiser.img_channels, self.denoiser.label_dim) != (32, 3, 10):
            raise ValueError("Expected a 32x32 RGB pretrained checkpoint with ten class labels")
        if not self.denoiser.sigma_min <= sigma <= self.denoiser.sigma_max or not 0 < sigma < float("inf"):
            raise ValueError("Noise sigma must be finite, positive and supported by the preconditioner")
        self.sigma = float(sigma)

    def forward(self, z, labels):
        return self.predict(z, labels, z.new_full((len(z),), self.sigma))

    def predict(self, z, labels, sigma, clean=None):
        sigma = self.denoiser.round_sigma(sigma)
        noisy = z * sigma[:, None, None, None]
        if clean is not None:
            noisy = noisy + clean
        condition = F.one_hot(labels, num_classes=10).to(torch.float32)
        return self.denoiser(noisy.contiguous(), sigma, condition, force_fp32=True)
