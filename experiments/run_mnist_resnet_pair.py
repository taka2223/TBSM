"""Train and compare Energy, amortized IMQ, and direct IMQ on MNIST."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from PIL import Image, ImageDraw
import torch
from torchvision.utils import save_image
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from imgnet.methods.sigreg import IMQGaussianField
from minimal.main import build_loader, build_model
from tbsm_runtime import select_device

ARMS = {"tbsm": "TBSM / Energy", "imq_amortized": "Amortized IMQ"}
DIRECT_ARM = "imq_direct"
LATENT_SEED = 70000


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def settings(args):
    config = yaml.safe_load((REPO / "minimal/configs/resnet.yaml").read_text())
    config.pop("experiment")
    config["runtime"].update(device=args.device, threads=2)
    config["data"].update(data_dir=".runtime/data", download=False, num_workers=0)
    config["training"].update(batch_size=args.batch_size, total_steps=args.steps,
                              save_every=args.save_every, vis_every=args.preview_every)
    matcher = config["method"]["params"]["matchers"][0]
    matcher["representor"]["ckpt_path"] = ".runtime/course_project/weights/resnet18-f37072fd.pth"
    matcher["params"]["field"] = {"type": "energy"}
    return config


@torch.no_grad()
def calibrate_imq(config, device):
    """Match the exact fields' initial RMS on identical, held-fixed triplets."""
    seed = config["runtime"]["seed"]
    torch.manual_seed(seed)
    model = build_model(config, device).eval()
    matcher = model.matchers[0]
    imq = IMQGaussianField(bandwidth=1.0)
    sample_rng = torch.Generator().manual_seed(seed + 12000)
    order_rng = torch.Generator().manual_seed(seed + 12001)
    batches = iter(build_loader(config, device, generator=order_rng))
    totals = []
    for _ in range(4):
        images, labels = next(batches)
        images, labels = images.to(device), labels.to(device)
        times = torch.ones(len(images), device=device)
        first = torch.randn(images.shape, generator=sample_rng).to(device)
        second = torch.randn(images.shape, generator=sample_rng).to(device)
        projectile = model.generator(first, labels, times)
        reference = model.generator(second, labels, times)
        real, query, generated = matcher.normalize(
            *(matcher.feature_tokens(model.generator.to_image(x))
              for x in (images, projectile, reference))
        )
        _, energy_vector = matcher.scattering_target(real, query, generated)
        imq_vector = imq(query, real, generated, lambda_weight=matcher.lam)
        totals.append(torch.stack((energy_vector.square().mean(), imq_vector.square().mean())))
    energy_ms, imq_ms = torch.stack(totals).mean(0).tolist()
    if not (0 < energy_ms < math.inf and 0 < imq_ms < math.inf):
        raise FloatingPointError("Invalid initial IMQ RMS calibration")
    return {"energy_rms": math.sqrt(energy_ms), "raw_imq_rms": math.sqrt(imq_ms),
            "scale": math.sqrt(energy_ms / imq_ms), "bandwidth": 1.0,
            "triplets": 4 * config["training"]["batch_size"]}


def save_checkpoint(path, model, step, config, device):
    state = {"step": step, "config": config, "model": model.state_dict(),
             "generator_optimizer": model.generator_optimizer.state_dict(),
             "tracker_optimizer": (model.tracker_optimizer.state_dict()
                                   if model.tracker_optimizer is not None else None),
             "cpu_rng": torch.get_rng_state()}
    if device.type == "mps":
        state["mps_rng"] = torch.mps.get_rng_state()
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, config, device):
    if not path.exists():
        return 0
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != config:
        raise ValueError(f"Checkpoint configuration changed in {path}")
    model.load_state_dict(state["model"])
    model.generator_optimizer.load_state_dict(state["generator_optimizer"])
    if model.tracker_optimizer is not None:
        model.tracker_optimizer.load_state_dict(state["tracker_optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps_rng"])
    return state["step"]


def image_batches(config, device, step):
    shuffle_rng = torch.Generator()
    loader = build_loader(config, device, generator=shuffle_rng)
    epoch, offset = divmod(step, len(loader))
    while True:
        shuffle_rng.manual_seed(config["runtime"]["seed"] + epoch)
        iterator = iter(loader)
        for _ in range(offset):
            next(iterator)
        yield from iterator
        epoch += 1
        offset = 0


def save_preview(root, arm, model, step, device, comparison_dirs):
    name = f"{step:06d}.png"
    output = root / arm / "samples" / name
    noise = torch.randn(60, 3, 32, 32, generator=torch.Generator().manual_seed(LATENT_SEED))
    labels = torch.arange(10).repeat(6)
    was_training = model.generator.training
    model.generator.eval()
    temporary = output.with_suffix(".tmp")
    save_image(model.sample(noise.to(device), labels.to(device)), temporary, nrow=10, format="PNG")
    temporary.replace(output)
    model.generator.train(was_training)
    paths = {label: folder / name for label, folder in comparison_dirs.items()}
    if not all(path.is_file() for path in paths.values()):
        return
    with ExitStack() as images:
        grids = {label: images.enter_context(Image.open(path)) for label, path in paths.items()}
        sizes = {grid.size for grid in grids.values()}
        if len(sizes) != 1:
            raise ValueError("Matched preview panels must have the same size")
        width, height = sizes.pop()
        gap = 24
        panel = Image.new("RGB", (len(grids) * (width + gap) - gap, height + gap), "white")
        draw = ImageDraw.Draw(panel)
        for index, (label, grid) in enumerate(grids.items()):
            x = index * (width + gap)
            draw.text((x + 4, 4), label, fill="#1a2638")
            panel.paste(grid, (x, gap))
        matched_output = root / "matched" / name
        temporary = matched_output.with_suffix(".tmp")
        panel.save(temporary, format="PNG")
        temporary.replace(matched_output)


def train_arm(root, arm, config, device, target, status, pause, comparison_dirs,
              *, initial_checkpoint=None, initial_step=None):
    out = root / arm
    path = out / "checkpoints" / "latest.pt"
    torch.manual_seed(config["runtime"]["seed"])
    model = build_model(config, device)
    if initial_checkpoint is not None and not path.is_file():
        original_config = deepcopy(config)
        original_config["training"]["total_steps"] = initial_step
        step = load_checkpoint(initial_checkpoint, model, original_config, device)
        if step != initial_step:
            raise ValueError(f"Expected step {initial_step} in {initial_checkpoint}, found {step}")
    else:
        step = load_checkpoint(path, model, config, device)
    status["steps"][arm] = step
    status["checkpoints"][arm] = step
    if step == target:
        archive = path.with_name(f"step{step:06d}.pt")
        if not archive.exists():
            os.link(path, archive)
        if not (out / "samples" / f"{step:06d}.png").exists():
            save_preview(root, arm, model, step, device, comparison_dirs)
    if step >= target or pause():
        return
    status.update(state="running", active_arm=arm, stage_target=target)
    atomic_json(root / "status.json", status)
    batches = image_batches(config, device, step)
    last_logged = step
    started = time.monotonic()
    training = config["training"]
    with (out / "train.jsonl").open("a", buffering=1) as log:
        for step in range(step + 1, target + 1):
            images, labels = next(batches)
            metrics = model.step(images.to(device), labels.to(device))
            values = torch.stack(tuple(metrics.values())).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise FloatingPointError(f"Non-finite {arm} metrics at step {step}")
            stopping = pause()
            if step == 1 or step % training["log_every"] == 0 or step == target or stopping:
                now = time.monotonic()
                record = {"step": step, "seconds_per_step": (now - started) / (step - last_logged),
                          **dict(zip(metrics, values))}
                log.write(json.dumps(record) + "\n")
                print(arm, json.dumps(record), flush=True)
                last_logged, started = step, now
                status["steps"][arm] = step
                atomic_json(root / "status.json", status)
            if step == target or step % training["save_every"] == 0 or stopping:
                save_checkpoint(path, model, step, config, device)
                status["checkpoints"][arm] = step
                atomic_json(root / "status.json", status)
                if step == target or step % 5000 == 0:
                    archived = path.with_name(f"step{step:06d}.pt")
                    if not archived.exists():
                        os.link(path, archived)
            if step == target or step % training["vis_every"] == 0:
                save_preview(root, arm, model, step, device, comparison_dirs)
            if stopping:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--preview-every", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--direct-from", type=Path,
                        help="Add direct IMQ using the saved amortized IMQ recipe and previews in this run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    root = args.output.resolve()
    pair = args.direct_from.resolve() if args.direct_from is not None else None
    defaults = {"device": "mps", "batch_size": 16, "steps": 10001, "pilot_steps": 500,
                "preview_every": 500, "save_every": 1000}
    if pair is None:
        for name, default in defaults.items():
            if getattr(args, name) is None:
                setattr(args, name, default)
        names = ARMS
        comparison_dirs = {label: root / arm / "samples" for arm, label in ARMS.items()}
    else:
        if pair == root or any(getattr(args, name) is not None for name in defaults):
            parser.error("Direct IMQ needs a separate output directory and inherits the paired settings")
        paired_status = json.loads((pair / "status.json").read_text())
        direct = yaml.safe_load((pair / "imq_amortized" / "config.yaml").read_text())
        params = direct["method"]["params"]["matchers"][0]["params"]
        if (paired_status["latent_seed"] != LATENT_SEED or params["field"]["type"] != "sigreg_imq"
                or params["track_weight"] <= 0):
            parser.error("The source must contain an amortized IMQ run with the shared latent seed")
        params["track_weight"] = 0.0
        training = direct["training"]
        args.device, args.batch_size, args.steps = (direct["runtime"]["device"],
                                                   training["batch_size"], training["total_steps"])
        args.pilot_steps = paired_status["pilot_steps"]
        args.preview_every, args.save_every = training["vis_every"], training["save_every"]
        names = {DIRECT_ARM: "Direct IMQ"}
        comparison_dirs = {label: pair / arm / "samples" for arm, label in ARMS.items()}
        comparison_dirs[names[DIRECT_ARM]] = root / DIRECT_ARM / "samples"
    if not (0 < args.pilot_steps < args.steps and min(args.batch_size, args.preview_every, args.save_every) > 0):
        parser.error("Use positive sizes, intervals, and 0 < pilot steps < total steps")
    root.mkdir(parents=True, exist_ok=args.resume)
    device = select_device(args.device)
    torch.set_num_threads(2)
    pause_requested = False

    def request_pause(*_):
        nonlocal pause_requested
        pause_requested = True

    signal.signal(signal.SIGTERM, request_pause)
    signal.signal(signal.SIGINT, request_pause)
    previous_status = root / "status.json"
    previous = json.loads(previous_status.read_text()) if args.resume and previous_status.exists() else {}
    status = {"state": "initializing", "pid": os.getpid(), "device": str(device),
              "batch_size": args.batch_size, "steps_per_arm": args.steps,
              "pilot_steps": args.pilot_steps, "latent_seed": LATENT_SEED,
              "steps": previous.get("steps", dict.fromkeys(names, 0)),
              "checkpoints": previous.get("checkpoints", dict.fromkeys(names, 0))}
    if pair is not None:
        status["reference_pair"] = str(pair)
    atomic_json(root / "status.json", status)
    try:
        if pair is None:
            energy = settings(args)
            calibration_path = root / "imq-calibration.json"
            calibration = (json.loads(calibration_path.read_text()) if calibration_path.exists()
                           else calibrate_imq(energy, device))
            atomic_json(calibration_path, calibration)
            imq = deepcopy(energy)
            imq["method"]["params"]["matchers"][0]["params"]["field"] = {
                "type": "sigreg_imq", "scale": calibration["scale"], "bandwidth": calibration["bandwidth"]}
            configs = dict(zip(ARMS, (energy, imq)))
        else:
            configs = {DIRECT_ARM: direct}
        for arm, config in configs.items():
            for directory in ("checkpoints", "samples"):
                (root / arm / directory).mkdir(parents=True, exist_ok=True)
            config_path = root / arm / "config.yaml"
            if config_path.exists() and yaml.safe_load(config_path.read_text()) != config:
                raise ValueError(f"Configuration changed in {config_path}")
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        (root / "matched").mkdir(exist_ok=True)
        for target in (args.pilot_steps, args.steps):
            for arm, config in configs.items():
                if pause_requested:
                    break
                train_arm(root, arm, config, device, target, status,
                          lambda: pause_requested, comparison_dirs)
                if device.type == "mps":
                    torch.mps.empty_cache()
        status.update(state="stopped" if pause_requested else "completed", active_arm=None)
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        atomic_json(root / "status.json", status)


if __name__ == "__main__":
    main()
