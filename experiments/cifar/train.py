"""Train the paired CIFAR-10 TBSM and analytic IMQ experiments."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from PIL import Image, ImageDraw, ImageFont
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18
from torchvision.utils import make_grid, save_image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imgnet.methods.sigreg import SlicedGaussianField, imq_pair_force
from imgnet.methods.tbsm import RepresentationScatteringField
from minimal.methods.generator import Generator
from tbsm_runtime import select_device
from pretrained import EDMGenerator, OFFICIAL_SOURCE_SHA256


PAIRED_RECIPE = "imagenet_sit_l_siglip256"


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def generator(config):
    if "edm_architecture" in config:
        return EDMGenerator(config["edm_architecture"], config["edm_sigma"])
    return Generator(num_classes=10, channels=config["channels"],
                     cond_emb_dim=64, tanh_output=True)


def move_generator(net, device):
    # EDM's custom attention and convolution backward need contiguous NCHW on MPS.
    layout = torch.contiguous_format if isinstance(net, EDMGenerator) else torch.channels_last
    return net.to(device, memory_format=layout)


class Features(nn.Module):
    def __init__(self, weights):
        super().__init__()
        if weights is not None:
            model = resnet18()
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.encoder = nn.Sequential(model.conv1, model.bn1, model.relu,
                                         model.maxpool, model.layer1, model.layer2)
            self.encoder.requires_grad_(False).eval()
        else:
            self.encoder = None
        self.feat_dim = 3 if self.encoder is None else 128
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, image):
        if self.encoder is None:
            return image
        return self.encoder((image.mul(.5).add(.5) - self.mean) / self.std)

    def extract_featmap(self, image):
        return self(image)


def tracker(dimension, uses_time=False):
    return nn.Sequential(nn.Linear(dimension + 10 + uses_time, 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, dimension))


class TokenTracker(nn.Module):
    """Adapt the CIFAR MLP to the ImageNet field's token and conditioning interface."""

    def __init__(self, dimension):
        super().__init__()
        self.mlp = tracker(dimension, uses_time=True)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, labels, query, time):
        classes = nn.functional.one_hot(labels, 10).to(query.dtype)
        flattened = torch.cat((query.flatten(1), classes, time.reshape(-1, 1)), dim=1)
        return self.mlp(flattened).view_as(query)


class AlignedScatteringField(RepresentationScatteringField):
    moment_buffers = ("mu_ema", "x2_ema", "_ema_inited")

    def __init__(self, encoder, dimension, config):
        # Use the same field regression as ImageNet with the lightweight CIFAR tracker.
        super().__init__(encoder, lambda_weight=config["lambda_weight"], rho=0, num_classes=10,
                         ema_beta=config["feature_ema_decay"], feature_norm=config["feature_norm"],
                         field_config=config.get("field", {"type": "sigreg_imq"}))
        self.rho = config["rho"]
        self.tracker = TokenTracker(dimension) if self.rho else None

    def calibrate_features(self, *features):
        tokens = [value.flatten(2).transpose(1, 2) for value in features]
        normalized = self._normalize_features(*tokens)
        # ImageNet starts its running moments from the first training batch.
        self._ema_inited.zero_()
        return [value.flatten(1) for value in normalized]

    def _frozen_target(self, real_source, projectile, generated_source, tracked_vector):
        target, label = super()._frozen_target(real_source, projectile, generated_source, tracked_vector)
        self.field_ms = label.square().mean()
        return target, label


class TrainingData:
    def __init__(self, path, seed, batch, device):
        data = CIFAR10(path, train=True, download=False)
        self.images = torch.from_numpy(data.data).permute(0, 3, 1, 2)
        self.labels = torch.tensor(data.targets)
        self.class_indices = torch.stack([(self.labels == i).nonzero().flatten() for i in range(10)])
        self.seed, self.batch, self.device = seed, batch, device
        if batch > len(data):
            raise ValueError("Batch size exceeds the training set")
        self.epoch, self.order = -1, None

    def batch_at(self, step, rng, flip=True, batch_size=None):
        batch = self.batch if batch_size is None else batch_size
        epoch, offset = divmod(step, len(self.labels) // batch)
        if epoch != self.epoch:
            self.order = torch.randperm(len(self.labels), generator=torch.Generator().manual_seed(self.seed + epoch))
            self.epoch = epoch
        idx = self.order[offset*batch:(offset+1)*batch]
        images = self.images[idx]
        if flip:
            mask = torch.rand(batch, generator=rng) < .5
            images[mask] = images[mask].flip(-1)
        images = images.to(device=self.device, dtype=torch.float32).mul_(2/255).sub_(1)
        return images.contiguous(memory_format=torch.channels_last), self.labels[idx].to(self.device)

    def same_class_reference(self, labels, rng):
        choice = torch.randint(self.class_indices.size(1), (len(labels),), generator=rng)
        indices = self.class_indices[labels.cpu(), choice]
        return self.images[indices].to(device=self.device, dtype=torch.float32).mul_(2/255).sub_(1)


def noise(n, rng, device):
    return torch.randn(n, 3, 32, 32, generator=rng).to(device, memory_format=torch.channels_last)


def force(h, r, s, c, lambda_weight=1.0):
    return imq_pair_force(r-h, c**-2) - lambda_weight * imq_pair_force(s-h, c**-2)


def projectile(net, z, labels, data, rng, noisy_real_sigma, anchor=None, t_sampling=None):
    if noisy_real_sigma is None:
        return net(z, labels), None
    if t_sampling is None:
        use_real = (torch.rand(len(z), generator=rng) < .5).to(z.device)
        time = torch.where(use_real, .5, 1.)
    else:
        indices = torch.randint(len(t_sampling), (len(z),), generator=rng)
        time = torch.tensor(t_sampling, dtype=z.dtype)[indices].to(z.device)
        use_real = time == .5
    reference = data.same_class_reference(labels, rng) if anchor is None else anchor
    reference = reference * use_real[:, None, None, None]
    sigma = torch.where(use_real, noisy_real_sigma, net.sigma)
    return net.predict(z, labels, sigma, clean=reference), time.unsqueeze(1)


@torch.no_grad()
def calibrate(net, encode, data, seed, device, noisy_real_sigma=None, aligned_field=None):
    rng = torch.Generator().manual_seed(seed + 12000)
    triplets = []
    for index in range(8):
        images, labels = data.batch_at(index, rng, flip=False)
        noises = noise(2*len(images), rng, device)
        if noisy_real_sigma is None:
            references = net(noises, labels.repeat(2))
            triplets.append((encode(images), *encode(references).chunk(2)))
        else:
            z, zs = noises.chunk(2)
            h, _ = projectile(net, z, labels, data, rng, noisy_real_sigma,
                              anchor=images if aligned_field is not None else None)
            triplets.append((encode(images), encode(h), encode(net(zs, labels))))
    real, query, source = [torch.cat(values) for values in zip(*triplets)]
    if aligned_field is None:
        mean = real.mean((0, 2, 3), keepdim=True)
        std = real.std((0, 2, 3), keepdim=True).clamp_min(.03)
        r, h, s = [((v - mean) / std).flatten(1) for v in (real, query, source)]
        lambda_weight = 1.0
    else:
        mean = std = None
        r, h, s = aligned_field.calibrate_features(real, query, source)
        lambda_weight = aligned_field.lambda_weight
    c = (r-h).norm(dim=1).median().item()
    dr, ds = r-h, s-h
    energy = (dr / dr.norm(dim=1, keepdim=True).clamp_min(1e-6)
              - lambda_weight * ds / ds.norm(dim=1, keepdim=True).clamp_min(1e-6))
    # Match the TBSM energy field's per-feature RMS at initialization.
    scale = (energy.square().sum(1).mean().sqrt()
             / force(h, r, s, c, lambda_weight).square().mean().sqrt()).item()
    if not (math.isfinite(c) and c > 0 and math.isfinite(scale) and scale > 0):
        raise FloatingPointError("Invalid IMQ calibration")
    return mean, std, c, scale


@torch.no_grad()
def calibrate_paired_imq(net, field, data, seed, device, noisy_real_sigma, t_sampling):
    """Set one CIFAR scale by the paired ImageNet sampled-SIGReg calibration."""
    bandwidth = field.sigreg.bandwidth
    sampled = SlicedGaussianField(directions=2048, bandwidth=bandwidth, chunk_size=128, seed=30000).to(device)
    energy = RepresentationScatteringField(field.representor, lambda_weight=field.lambda_weight,
                                           rho=0, num_classes=10).to(device)
    rng = torch.Generator().manual_seed(seed + 12000)
    energy_sq, sampled_sq = 0., 0.
    net.eval()
    for index in range(4):
        real, labels = data.batch_at(index, rng, flip=False, batch_size=8)
        z, zs = noise(2 * len(real), rng, device).chunk(2)
        h, _ = projectile(net, z, labels, data, rng, noisy_real_sigma, anchor=real, t_sampling=t_sampling)
        tokens = [field._extract_tokens(image, False) for image in (real, h, net(zs, labels))]
        r, h, s = field._normalize_features(*tokens)
        _, energy_label = energy._frozen_target(r, h, s, None)
        sampled_label = sampled(h, r, s, lambda_weight=field.lambda_weight)
        energy_sq += float(energy_label.square().mean())
        sampled_sq += float(sampled_label.square().mean())
    field._ema_inited.zero_()
    if not (0 < energy_sq < math.inf and 0 < sampled_sq < math.inf):
        raise FloatingPointError("Invalid sampled-SIGReg RMS calibration")
    return None, None, bandwidth * math.sqrt(h.shape[1] * h.shape[2]), math.sqrt(energy_sq / sampled_sq)


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_weight_comparison(online, ema, step, path):
    def image_grid(samples):
        pixels = make_grid(samples.mul(.5).add(.5), nrow=4)
        array = pixels.mul(255).add(.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
        image = Image.fromarray(array)
        return image.resize((2 * image.width, 2 * image.height), Image.Resampling.NEAREST)

    grids = (image_grid(online), image_grid(ema))
    width, height = grids[0].size
    gap, top = 12, 68
    panel = Image.new("RGB", (2 * width + 3 * gap, height + top + gap), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=17)
    draw.text((gap, 9), f"CIFAR-10 · Step {step:,}", font=font, fill="#203147")
    for index, (label, grid) in enumerate(zip(("Online", "EMA"), grids, strict=True)):
        left = gap + index * (width + gap)
        draw.text((left, 38), label, font=font, fill="#203147")
        panel.paste(grid, (left, top))
    temporary = path.with_suffix(".tmp")
    panel.save(temporary, format="PNG")
    temporary.replace(path)


def run(args):
    config = yaml.safe_load(args.config.read_text())
    recipe = config.get("recipe")
    if recipe not in (None, "imagenet_512", PAIRED_RECIPE):
        raise ValueError(f"Unknown training recipe: {recipe}")
    device = select_device(args.device)
    torch.set_num_threads(2)
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    config.update(device=str(device), representation="resnet18-layer2" if args.weights else "identity",
                  torch_version=str(torch.__version__))
    if args.weights:
        with args.weights.open("rb") as stream:
            config["representation_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    warmstart = None
    if args.pretrained_generator:
        warmstart = torch.load(args.pretrained_generator, map_location="cpu", weights_only=True, mmap=True)
        if warmstart["source_sha256"] != OFFICIAL_SOURCE_SHA256:
            raise ValueError("Use the converted NVIDIA CIFAR-10 EDM checkpoint")
        config.update(edm_architecture=warmstart["architecture"], edm_sigma=args.edm_sigma,
                      generator_initialization="nvidia-edm-cifar10-cond-vp-ema",
                      generator_initialization_sha256=warmstart["source_sha256"])
    if config.get("require_pretrained", False) and warmstart is None:
        raise ValueError("This config requires --pretrained-generator")
    noisy_real_sigma = config.get("edm_noisy_real_sigma")
    if noisy_real_sigma is not None and (warmstart is None or not 0 < noisy_real_sigma < args.edm_sigma):
        raise ValueError("The noisy-real path requires EDM and a smaller positive sigma than at sampling")
    if recipe and (warmstart is None or args.weights is None or noisy_real_sigma is None):
        raise ValueError("The ImageNet-aligned recipe requires pretrained EDM, ResNet-18 and mixed noising")
    t_sampling = config.get("t_sampling")
    if recipe == PAIRED_RECIPE:
        if config["field"]["type"] not in ("energy", "sigreg_imq"):
            raise ValueError("The paired recipe uses either energy or sigreg_imq")
        if not t_sampling or any(value not in (.5, 1.) for value in t_sampling):
            raise ValueError("The EDM adapter supports the ImageNet t=0.5 and t=1 input modes")
    ema_decay = config.get("ema_decay", 0.)
    if not 0 <= ema_decay < 1:
        raise ValueError("EMA decay must be in [0, 1)")
    if args.compare_online_ema and not ema_decay:
        raise ValueError("--compare-online-ema requires generator EMA weights")
    seed, rho, batch = config["seed"], config["rho"], config["batch_size"]
    if not 0 <= rho <= 1 or min(batch, args.steps, args.log_every, args.sample_every, args.save_every) < 1:
        raise ValueError("Invalid rho, batch size, step count or interval")
    if args.benchmark_only and args.resume:
        raise ValueError("Use a fresh output directory for a training benchmark")
    out = args.output
    out.mkdir(parents=True, exist_ok=args.resume)
    (out / "samples").mkdir(exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    ckpt = out / "checkpoints/latest.pt"
    data = TrainingData(args.data, seed, batch, device)
    torch.manual_seed(seed)
    net = generator(config)
    if warmstart is not None:
        if not args.resume:
            net.denoiser.load_state_dict(warmstart["model"], strict=True)
            # Released EMA snapshots can have gradients disabled.
            net.requires_grad_(True)
        del warmstart
    net = move_generator(net, device)
    ema = copy.deepcopy(net).requires_grad_(False).eval() if ema_decay else None
    encode = Features(args.weights).to(device, memory_format=torch.channels_last).eval()
    with torch.no_grad():
        dimension = math.prod(encode(torch.zeros(1, 3, 32, 32, device=device)).shape[1:])
    aligned = AlignedScatteringField(encode, dimension, config).to(device) if recipe else None
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["generator_lr"],
                                  weight_decay=config.get("generator_weight_decay", 0.),
                                  betas=tuple(config.get("generator_betas", (.9, .999))))
    rng = torch.Generator().manual_seed(seed + 1234)
    rng_api = torch if device.type == "cpu" else torch.get_device_module(device)
    rng_device_args = (device,) if device.type == "cuda" else ()
    start_step, prior_seconds, peak, history = 0, 0., 0, []
    if args.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume requires the saved config.yaml, same batch size, representation and device")
        net.load_state_dict(state["generator"])
        if ema is not None:
            ema.load_state_dict(state["ema_generator"])
        optimizer.load_state_dict(state["optimizer"])
        mean, std, c, scale = state["calibration"]
        if aligned is None:
            mean, std = mean.to(device), std.to(device)
        else:
            for name in aligned.moment_buffers:
                getattr(aligned, name).copy_(state["feature_moments"][name])
        rng.set_state(state["rng"])
        start_step, prior_seconds, peak, history = (state[k] for k in ("step", "seconds", "peak_bytes", "metrics"))
        if args.steps <= start_step:
            raise ValueError(f"Target must exceed checkpoint step {start_step}")
    elif recipe == PAIRED_RECIPE:
        if aligned.sigreg is None:
            mean, std, c, scale = None, None, None, 1.
        else:
            mean, std, c, scale = calibrate_paired_imq(net, aligned, data, seed, device,
                                                       noisy_real_sigma, t_sampling)
    else:
        mean, std, c, scale = calibrate(net, encode, data, seed, device, noisy_real_sigma, aligned)
    if aligned is not None:
        if aligned.sigreg is not None:
            aligned.sigreg.bandwidth = c / math.sqrt(dimension)
            aligned.sigreg.scale = scale
        field_net = aligned.tracker
    else:
        field_net = tracker(dimension, uses_time=noisy_real_sigma is not None).to(device) if rho else None
    field_opt = torch.optim.AdamW(
        field_net.parameters(), lr=config["tracker_lr"], weight_decay=0,
        betas=tuple(config.get("tracker_betas", (.9, .999))),
    ) if field_net is not None else None
    if field_net is not None:
        if args.resume:
            field_net.load_state_dict(state["tracker"])
            field_opt.load_state_dict(state["tracker_optimizer"])
        elif aligned is None:
            nn.init.zeros_(field_net[-1].weight)
            nn.init.zeros_(field_net[-1].bias)
    if args.resume:
        if aligned is not None:
            rng_api.set_rng_state(state["device_rng"], *rng_device_args)
        del state
    else:
        (out / "config.yaml").write_text(yaml.safe_dump(config))
    fixed_noise = noise(40, torch.Generator().manual_seed(70000), device)
    fixed_class = torch.arange(10, device=device).repeat_interleave(4)
    if args.compare_online_ema:
        comparison_dir = out / "samples" / "online-vs-ema"
        comparison_dir.mkdir(exist_ok=True)
        noise_sha = hashlib.sha256(fixed_noise.cpu().contiguous().numpy().tobytes()).hexdigest()
        save_json(comparison_dir / "latents.json", dict(seed=70000, sha256=noise_sha,
                                                       labels=fixed_class.cpu().tolist()))
    started = time.monotonic()
    timing_start = started
    first_timed = start_step
    measured_steps = min(200, args.steps - start_step)

    def record(message):
        print(message, flush=True)
        with (out / "training.log").open("a") as stream:
            stream.write(message + "\n")

    def sample(step):
        with torch.no_grad():
            sampling_net = net if ema is None else ema
            samples = torch.cat([sampling_net(z, labels).cpu() for z, labels in
                                 zip(fixed_noise.split(batch), fixed_class.split(batch))])
            if args.compare_online_ema:
                was_training = net.training
                net.eval()
                try:
                    online = torch.cat([net(z, labels).cpu() for z, labels in
                                        zip(fixed_noise.split(batch), fixed_class.split(batch))])
                finally:
                    net.train(was_training)
        save_image(samples.mul(.5).add(.5), out / "samples" / f"{step:06d}.png", nrow=4)
        if args.compare_online_ema:
            save_weight_comparison(online, samples, step, comparison_dir / f"{step:06d}.png")

    record(json.dumps(dict(device=str(device), recipe=recipe,
                           field_type=aligned.field_type if aligned is not None else "sigreg_imq",
                           rho=rho, batch=batch, start=start_step,
                           target=args.steps, feature_dim=dimension, c=c, field_scale=scale,
                           generator_initialization=config.get("generator_initialization", "random"),
                           generator_parameters=sum(p.numel() for p in net.parameters()))))
    if (start_step == 0 or args.compare_online_ema) and not args.benchmark_only:
        sample(start_step)
    if aligned is not None:
        net.train()
    sync(device)
    started = timing_start = time.monotonic()
    records = []
    for step in range(start_step + 1, args.steps + 1):
        real, labels = data.batch_at(step - 1, rng)
        noises = noise(2*batch, rng, device)
        z, zs = noises.chunk(2)
        generated, time_condition = projectile(net, z, labels, data, rng, noisy_real_sigma,
                                               anchor=real if aligned is not None else None, t_sampling=t_sampling)
        if aligned is not None:
            with torch.no_grad():
                net.eval()
                source = net(zs, labels)
                net.train()
            loss, tracker_loss, raw = aligned.regression_losses(real, generated, source, labels, time_condition)
            records.append(torch.stack((raw["generator"], raw["tracker"], aligned.field_ms)))
        else:
            h = ((encode(generated) - mean) / std).flatten(1)
            with torch.no_grad():
                r, s = (((encode(x) - mean) / std).flatten(1) for x in (real, net(zs, labels)))
                label = scale * force(h.detach(), r, s, c)
            if field_net is None:
                mixed, tracker_loss = label, h.new_zeros(())
            else:
                condition = nn.functional.one_hot(labels, 10).to(h.dtype)
                if time_condition is not None:
                    condition = torch.cat((condition, time_condition), dim=1)
                prediction = field_net(torch.cat((h.detach(), condition), dim=1))
                tracker_loss = .5 * (prediction - label).square().mean()
                mixed = (1-rho) * label + rho * prediction.detach()
            target = h.detach() + mixed
            loss = .5 * (h - target).square().mean()
            records.append(torch.stack((loss.detach(), tracker_loss.detach(), label.square().mean())))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if field_opt is not None:
            field_opt.zero_grad(set_to_none=True)
            tracker_loss.backward()
            field_opt.step()
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                for average, parameter in zip(ema.parameters(), net.parameters()):
                    average.lerp_(parameter, 1. - ema_decay)
        if device.type == "mps" and (args.benchmark_only or step <= 2 or step % 20 == 0):
            peak = max(peak, torch.mps.driver_allocated_memory())
        if step == start_step + min(20, measured_steps//2):
            sync(device)
            timing_start = time.monotonic()
            first_timed = step
        measured = step == start_step + measured_steps
        if step % args.log_every == 0 or step == args.steps or measured:
            batch_values = torch.stack(records).cpu()
            if not torch.isfinite(batch_values).all():
                raise FloatingPointError(f"Nonfinite metrics near step {step}")
            gen_loss, tr_loss, label_ms = batch_values.mean(0).tolist()
            seconds = prior_seconds + time.monotonic() - started
            entry = dict(step=step, generator_loss=gen_loss, tracker_loss=tr_loss,
                         field_rms=label_ms**.5, seconds=seconds, peak_driver_bytes=peak)
            history.append(entry)
            records.clear()
            save_json(out / "metrics.json", history)
            record(json.dumps(entry))
            if measured:
                rate = (time.monotonic() - timing_start) / max(step - first_timed, 1)
                budget = dict(warmup=first_timed-start_step, timed_steps=step-first_timed,
                              seconds_per_step=rate, peak_sampled_driver_bytes=peak,
                              images_per_second=batch/rate,
                              estimated_hours_for_20000=rate*20000/3600)
                save_json(out / f"benchmark-from-{start_step}.json", budget)
                record(json.dumps(budget))
        if args.benchmark_only:
            continue
        if step % args.sample_every == 0 or step == args.steps:
            sample(step)
        if step % args.save_every == 0 or step == args.steps:
            state = dict(step=step, config=config, generator=net.state_dict(),
                         optimizer=optimizer.state_dict(), rng=rng.get_state(),
                         calibration=(mean, std, c, scale), metrics=history,
                         seconds=prior_seconds + time.monotonic() - started, peak_bytes=peak)
            if field_net is not None:
                state.update(tracker=field_net.state_dict(), tracker_optimizer=field_opt.state_dict())
            if ema is not None:
                state["ema_generator"] = ema.state_dict()
            if aligned is not None:
                state["feature_moments"] = {name: getattr(aligned, name) for name in aligned.moment_buffers}
                state["device_rng"] = rng_api.get_rng_state(*rng_device_args)
            atomic_save(state, ckpt)
            if step in args.keep_steps:
                atomic_save(state, ckpt.with_name(f"step{step:06d}.pt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--pretrained-generator", type=Path, help="Converted NVIDIA conditional CIFAR-10 EDM EMA checkpoint")
    parser.add_argument("--edm-sigma", type=float, default=80.)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--keep-steps", type=int, nargs="*", default=[],
                        help="Keep separate checkpoints at these regular save steps")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true",
                        help="Run full optimizer updates and record throughput without previews or checkpoints")
    parser.add_argument("--compare-online-ema", action="store_true",
                        help="Save online and EMA previews side by side on the original fixed latents")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
