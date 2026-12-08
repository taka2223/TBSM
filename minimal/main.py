"""Config-driven minimal MNIST/CIFAR-10 entry point for TBSM."""

import argparse
import random
from pathlib import Path
import sys

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tbsm_runtime import select_device
from minimal.methods.generator import Generator
from minimal.methods.representor import build_representation
from minimal.methods.tbsm import RepresentationScattering, TBSM


def build_loader(config, device=None, *, generator=None):
    data_config = config["data"]
    training_config = config["training"]
    dataset_name = data_config.get("name", "mnist").lower()
    dataset_types = {"mnist": datasets.MNIST, "cifar10": datasets.CIFAR10}
    if dataset_name not in dataset_types:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    image_transforms = [
        transforms.Resize(
            (data_config["resolution"], data_config["resolution"])
        ),
    ]
    if dataset_name == "mnist":
        image_transforms.append(transforms.Grayscale(num_output_channels=3))
    image_transform = transforms.Compose(image_transforms + [
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    training_dataset = dataset_types[dataset_name](
        data_config["data_dir"],
        train=True,
        download=data_config.get("download", True),
        transform=image_transform,
    )
    return DataLoader(
        training_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=data_config["num_workers"],
        pin_memory=(device.type == "cuda" if device is not None else torch.cuda.is_available()),
        drop_last=True,
        generator=generator,
    )


def build_model(config, device):
    generator = Generator(
        num_classes=config["data"]["num_classes"],
        **config["network"].get("params", {}),
    ).to(device)
    representation_fields = []
    for field_config in config["method"]["params"]["matchers"]:
        representation_map = build_representation(
            field_config["representor"]
        ).to(device)
        representation_field = RepresentationScattering(
            representor=representation_map,
            num_classes=config["data"]["num_classes"],
            **field_config["params"],
        ).to(device)
        representation_fields.append(representation_field)

    optimization_config = config["method"]["params"]["trainer"]
    return TBSM(
        generator=generator,
        matchers=representation_fields,
        gen_lr=optimization_config["gen_lr"],
        tracker_lr=optimization_config["tracker_lr"],
        t_sampling=optimization_config["t_sampling"],
    ).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/resnet.yaml")
    parser.add_argument("--device", help="auto, cpu, mps, cuda, or cuda:N; overrides runtime.device")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    random.seed(config["runtime"]["seed"])
    torch.manual_seed(config["runtime"]["seed"])
    torch.set_num_threads(config["runtime"].get("threads", torch.get_num_threads()))
    device = select_device(args.device or config["runtime"].get("device", "auto"))
    print(f"device={device} torch={torch.__version__}", flush=True)
    output_dir = Path(config["experiment"]["save_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    tbsm = build_model(config, device)
    training_loader = build_loader(config, device)
    if len(training_loader) == 0:
        raise ValueError("Dataset must contain at least one full training batch")
    data_iterator = iter(training_loader)

    resolution = config["data"]["resolution"]
    fixed_labels = torch.arange(10, device=device).repeat_interleave(10)
    fixed_noise = torch.randn(100, 3, resolution, resolution, device=device)
    training_config = config["training"]
    for step in range(training_config["total_steps"]):
        try:
            real_images, class_labels = next(data_iterator)
        except StopIteration:
            data_iterator = iter(training_loader)
            real_images, class_labels = next(data_iterator)
        metrics = tbsm.step(real_images.to(device), class_labels.to(device))
        if not all(torch.isfinite(value).all().item() for value in metrics.values()):
            raise FloatingPointError(f"Non-finite training metrics at step {step}")

        if step % training_config["log_every"] == 0:
            formatted_metrics = " ".join(
                f"{key}={value.item():.4f}" for key, value in metrics.items()
            )
            print(f"step={step:05d} {formatted_metrics}")
        completed_steps = step + 1
        if (
            training_config["vis_every"]
            and completed_steps % training_config["vis_every"] == 0
        ):
            save_image(
                tbsm.sample(fixed_noise, fixed_labels),
                output_dir / f"samples_{completed_steps}.png",
                nrow=10,
            )
        if (
            training_config["save_every"]
            and completed_steps % training_config["save_every"] == 0
        ):
            torch.save(
                tbsm.state_dict(), output_dir / f"tbsm_{completed_steps}.pt"
            )


if __name__ == "__main__":
    main()
