"""Small CPU/MPS regression checks; synthetic images, no dataset downloads."""

import argparse
import copy
import gc
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tbsm_runtime import select_device
from minimal.main import build_loader, build_model
from imgnet.methods.sigreg import IMQGaussianField, SlicedGaussianField

DEVICE = torch.device("cpu")


class LocalDeviceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_imq_field_matches_cpu(self):
        inputs = torch.randn(3, 2, 1024, 3)
        field = IMQGaussianField(bandwidth=.7, scale=2)
        expected = field(*inputs, lambda_weight=.8)
        actual = field(*(x.to(DEVICE) for x in inputs), lambda_weight=.8)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=1e-7)
        self.assertFalse(actual.requires_grad)

    def test_sliced_field_rng_and_checkpoint_replay(self):
        inputs = torch.randn(3, 2, 4, 3)
        field = SlicedGaussianField(directions=16, chunk_size=8, seed=42).to(DEVICE)
        before = copy.deepcopy(field.state_dict())
        actual = field(*(x.to(DEVICE) for x in inputs))
        field.load_state_dict(before)
        replay = field(*(x.to(DEVICE) for x in inputs))
        torch.testing.assert_close(actual, replay, rtol=0, atol=0)
        if DEVICE.type in {"cpu", "mps"}:
            expected = SlicedGaussianField(directions=16, chunk_size=8, seed=42)(*inputs)
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=1e-6)

    def test_cifar_loader_preserves_color(self):
        config = yaml.safe_load((ROOT / "minimal/configs/cifar10_imq_direct_mps.yaml").read_text())

        def fake_cifar(root, train, download, transform):
            self.assertTrue(train)
            self.assertFalse(download)
            red = transform(Image.new("RGB", (32, 32), (255, 0, 0)))
            return [(red, 0), (red, 1)]

        with patch("minimal.main.datasets.CIFAR10", side_effect=fake_cifar):
            loader = build_loader(config, DEVICE)
            images, _ = next(iter(loader))
        self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
        self.assertTrue((images[:, 0] == 1).all())
        self.assertTrue((images[:, 1:] == -1).all())
        self.assertEqual(loader.pin_memory, DEVICE.type == "cuda")

    def test_direct_and_amortized_imq_training(self):
        # Exercise real U-Net forward/backward and optimizers at CIFAR-10 shape.
        for arm in ("direct", "amortized"):
            with self.subTest(arm=arm):
                config = yaml.safe_load((ROOT / f"minimal/configs/cifar10_imq_{arm}_mps.yaml").read_text())
                model = build_model(config, DEVICE)
                original = model.generator.final_conv.weight.detach().clone()
                tracker = model.matchers[0].tracker
                original_tracker = tracker.out_proj.weight.detach().clone() if tracker else None
                for _ in range(2):
                    images = (torch.rand(2, 3, 32, 32) * 2 - 1).to(DEVICE)
                    metrics = model.step(images, torch.tensor([0, 1], device=DEVICE))
                    self.assertTrue(all(torch.isfinite(v).all() for v in metrics.values()))
                    self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                self.assertGreater((model.generator.final_conv.weight - original).abs().max().item(), 0)
                if tracker:
                    self.assertGreater((tracker.out_proj.weight - original_tracker).abs().max().item(), 0)
                samples = model.sample(torch.randn(2, 3, 32, 32, device=DEVICE), torch.tensor([0, 1], device=DEVICE))
                self.assertEqual(tuple(samples.shape), (2, 3, 32, 32))
                self.assertTrue(torch.isfinite(samples).all())
                print(f"{arm} device={DEVICE} metrics={ {k: float(v) for k, v in metrics.items()} }", flush=True)
                del model, tracker, original, original_tracker, samples, images, metrics
                gc.collect()
                if DEVICE.type == "mps":
                    torch.mps.empty_cache()

    def test_imq_tracker_gradient_separation(self):
        config = yaml.safe_load((ROOT / "minimal/configs/cifar10_imq_amortized_mps.yaml").read_text())
        model = build_model(config, DEVICE)
        matcher = model.matchers[0]
        real, source = torch.rand(2, 2, 3, 4, 4, device=DEVICE)
        projectile = torch.rand(2, 3, 4, 4, device=DEVICE, requires_grad=True)
        g_loss, t_loss, _ = matcher(real, projectile, source,
                                   torch.tensor([0, 1], device=DEVICE), torch.ones(2, device=DEVICE))
        g_loss.backward()
        self.assertGreater(projectile.grad.norm().item(), 0)
        self.assertTrue(torch.isfinite(projectile.grad).all())
        self.assertTrue(all(p.grad is None for p in matcher.tracker.parameters()))
        t_loss.backward()
        gradients = [p.grad for p in matcher.tracker.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(g.square().sum().item() for g in gradients), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    DEVICE = select_device(args.device)
    torch.set_num_threads(2)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
