"""Pretrain a tiny EDM denoiser on streaming Two Moons samples."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Denoiser(nn.Module):
    def __init__(self, width=64, sigma_data=.7, sigma_max=4., sample_steps=1):
        super().__init__()
        if sample_steps < 1:
            raise ValueError("sample_steps must be positive")
        self.sigma_data = float(sigma_data)
        self.sigma_max = float(sigma_max)
        self.sample_steps = sample_steps
        self.sampling_sigmas = tuple(
            self.sigma_max * ((sample_steps - i) / sample_steps)**2
            for i in range(sample_steps)
        )
        self.net = nn.Sequential(
            nn.Linear(3, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def coefficients(self, sigma):
        scale_sq = sigma.square() + self.sigma_data**2
        skip = self.sigma_data**2 / scale_sq
        function_scale = sigma * self.sigma_data * scale_sq.rsqrt()
        input_scale = scale_sq.rsqrt()
        return skip, function_scale, input_scale

    def residual(self, noisy, sigma, input_scale):
        return self.net(torch.cat((noisy * input_scale, sigma.log() / 4), dim=-1))

    def denoise(self, noisy, sigma):
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=noisy.dtype).reshape(-1, 1)
        sigma = sigma.expand(len(noisy), 1)
        skip, function_scale, input_scale = self.coefficients(sigma)
        return skip * noisy + function_scale * self.residual(noisy, sigma, input_scale)

    def forward(self, z):
        """Euler sampling with one denoiser evaluation per step."""
        x = self.sigma_max * z
        for sigma, next_sigma in zip(self.sampling_sigmas[:-1], self.sampling_sigmas[1:]):
            # Euler on dx/dsigma = (x - D(x, sigma)) / sigma.
            x = torch.lerp(self.denoise(x, sigma), x, next_sigma / sigma)
        # The Euler step to zero reduces to the denoiser output.
        return self.denoise(x, self.sampling_sigmas[-1])


def load_generator(path, device, sample_steps=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "two-moons-edm-ema-v1":
        raise ValueError("Expected a Two Moons diffusion EMA checkpoint")
    if sample_steps is None:
        sample_steps = payload.get("sample_steps", 1)
    model = Denoiser(**payload["architecture"], sample_steps=sample_steps)
    model.load_state_dict(payload["generator"], strict=True)
    return model.to(device)


@torch.no_grad()
def heun_sample(model, z, steps, sigma_min=.002, rho=7):
    """Probability-flow ODE with Heun steps and one final Euler step to zero."""
    fraction = torch.linspace(0, 1, steps, device=z.device, dtype=z.dtype)
    sigmas = (model.sigma_max**(1/rho) + fraction *
              (sigma_min**(1/rho) - model.sigma_max**(1/rho)))**rho
    sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
    x = z * model.sigma_max
    for index in range(steps):
        sigma, next_sigma = sigmas[index:index+2]
        velocity = (x - model.denoise(x, sigma)) / sigma
        step = next_sigma - sigma
        proposal = x + step * velocity
        if index + 1 < steps:
            next_velocity = (proposal - model.denoise(proposal, next_sigma)) / next_sigma
            x = x + step * (velocity + next_velocity) / 2
        else:
            x = proposal
    return x


def pretrain(args):
    # Import the canonical population sampler without creating a second toy dataset.
    from experiments.two_moons_tbsm import moons, directions, projected_sw2, geometry_metrics

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(75000 + args.seed)
    architecture = dict(width=args.width, sigma_data=args.sigma_data, sigma_max=args.sigma_max)
    model = Denoiser(**architecture)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .99))
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    for step in range(1, args.steps + 1):
        clean = moons(args.batch, rng)
        sigma = (-1.2 + 1.2 * torch.randn(args.batch, 1, generator=rng)).exp()
        sigma = sigma.clamp(.002, args.sigma_max)
        noisy = clean + sigma * torch.randn(clean.shape, generator=rng)
        skip, function_scale, input_scale = model.coefficients(sigma)
        # Equivalent to the EDM squared denoising error weighted by 1/c_out².
        target = (clean - skip * noisy) / function_scale
        loss = (model.residual(noisy, sigma, input_scale) - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters(), strict=True):
                average.lerp_(parameter, .002)
        if step % 1000 == 0 or step == args.steps:
            item = dict(step=step, edm_loss=float(loss.detach()))
            if not math.isfinite(item["edm_loss"]):
                raise FloatingPointError(f"Nonfinite pretraining loss at step {step}")
            history.append(item)
            print(json.dumps(item), flush=True)

    checkpoint = dict(format="two-moons-edm-ema-v1", architecture=architecture,
                      generator=ema.state_dict(), pretrain_steps=args.steps, seed=args.seed)
    torch.save(checkpoint, args.output / "diffusion_ema.pt")
    eval_rng = torch.Generator().manual_seed(40000 + args.seed)
    z = torch.randn(args.eval_n, 2, generator=eval_rng)
    real = moons(args.eval_n, eval_rng).numpy()
    real_second = moons(args.eval_n, eval_rng).numpy()
    axes = directions(128, eval_rng).numpy()
    with torch.no_grad():
        one_step = ema(z).numpy()
        teacher = heun_sample(ema, z, args.sampler_steps).numpy()
    if not all(np.isfinite(samples).all() for samples in (one_step, teacher)):
        raise FloatingPointError("Nonfinite samples from the pretrained denoiser")

    def stats(samples):
        return dict(sw2=projected_sw2(samples, real, axes), **geometry_metrics(samples))

    result = dict(
        architecture=architecture, pretrain_steps=args.steps, batch=args.batch, seed=args.seed,
        parameters=sum(p.numel() for p in ema.parameters()), teacher_nfe=2*args.sampler_steps-1,
        eval_n=args.eval_n, one_step=stats(one_step), teacher=stats(teacher),
        real_vs_real=stats(real_second), loss_history=history,
    )
    np.savez_compressed(args.output / "samples.npz", target=real, one_step=one_step, teacher=teacher)
    (args.output / "pretrain_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "loss_history"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--sigma-data", type=float, default=.7)
    p.add_argument("--sigma-max", type=float, default=4.)
    p.add_argument("--sampler-steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval-n", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.steps, args.batch, args.width, args.threads) < 1 or min(args.sampler_steps, args.eval_n) < 2:
        p.error("Invalid training or sampling count")
    if not (0 < args.sigma_data < args.sigma_max and args.sigma_max > .002 and args.lr > 0):
        p.error("Invalid diffusion scales or learning rate")
    pretrain(args)


if __name__ == "__main__":
    main()
