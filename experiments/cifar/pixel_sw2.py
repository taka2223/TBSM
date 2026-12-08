"""Optional CIFAR diagnostic for environments without Inception weights."""
import argparse
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10

from train import generator, move_generator, noise, save_json, select_device


def adjacent_l1(images):
    """Mean per-image RGB difference across horizontal and vertical neighbors."""
    horizontal = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs().mean((1, 2, 3))
    vertical = (images[:, :, 1:, :] - images[:, :, :-1, :]).abs().mean((1, 2, 3))
    return (horizontal + vertical) * .5


@torch.inference_mode()
def run(args):
    if args.images < 20 or args.images % 10 or args.images > 10000:
        raise ValueError("Use a multiple of 10 between 20 and 10000 images")
    torch.set_num_threads(4)
    device = select_device(args.device)
    sample_rng = torch.Generator().manual_seed(args.seed)
    directions = torch.nn.functional.normalize(torch.randn(3072, 128, generator=sample_rng), dim=0)
    test = CIFAR10(args.data, train=False, download=False)
    train = CIFAR10(args.data, train=True, download=False)

    def projections(dataset):
        labels = torch.tensor(dataset.targets)
        selected = []
        for label in range(10):
            idx = (labels == label).nonzero().flatten()
            selected.append(idx[torch.randperm(len(idx), generator=sample_rng)[:args.images//10]])
        idx = torch.stack(selected, dim=1).flatten()
        data = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
        projected, adjacent = [], []
        for batch in idx.split(128):
            images = data[batch].float().mul(2/255).sub(1)
            projected.append(images.flatten(1) @ directions)
            adjacent.append(adjacent_l1(images))
        return torch.cat(projected).sort(dim=0).values, torch.cat(adjacent).mean().item()

    reference, real_adjacent_l1 = projections(test)
    train_reference, _ = projections(train)
    baseline = (train_reference-reference).square().mean().sqrt().item()
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = move_generator(generator(state["config"]).eval(), device)
        net.load_state_dict(state.get("ema_generator", state["generator"]))
        rng = torch.Generator().manual_seed(args.seed)
        generated, adjacent = [], []
        labels = torch.arange(args.images) % 10
        for y in labels.split(64):
            images = net(noise(len(y), rng, device), y.to(device)).cpu()
            generated.append(images.flatten(1) @ directions)
            adjacent.append(adjacent_l1(images))
        sw2 = (torch.cat(generated).sort(dim=0).values-reference).square().mean().sqrt().item()
        value = dict(step=state["step"], images_per_split=args.images, seed=args.seed,
                     directions=128, pixel_sw2=sw2, train_vs_test_pixel_sw2=baseline,
                     generated_adjacent_rgb_l1=torch.cat(adjacent).mean().item(),
                     real_adjacent_rgb_l1=real_adjacent_l1)
        metric_name = "pixel_sw2" if args.images == 10000 else f"pixel_sw2_{args.images}"
        output = path.parents[1] / f"{metric_name}_step{state['step']:06d}.json"
        save_json(output, value)
        print(path, value, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--seed", type=int, default=17000)
    run(p.parse_args())
