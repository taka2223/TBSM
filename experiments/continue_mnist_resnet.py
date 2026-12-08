"""Continue all three MNIST runs from step 10001 and extend the shared FID table."""

import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments import evaluate_mnist_fid
from experiments.run_mnist_resnet_pair import LATENT_SEED, atomic_json, train_arm
from tbsm_runtime import select_device

START = 10001


def write_comparison(evaluation, target):
    rows = json.loads((evaluation / "results.json").read_text())
    results = {(row["method"], row["step"]): row for row in rows}
    steps = (*evaluate_mnist_fid.STEPS, target)
    metrics = ("fid", "training_seconds")
    temporary = evaluation / "comparison.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", *(f"{metric}_{step}" for step in steps for metric in metrics)])
        for name in evaluate_mnist_fid.ARMS:
            writer.writerow([name, *(results[name, step][metric] for step in steps for metric in metrics)])
    comparison = evaluation / "comparison.csv"
    temporary.replace(comparison)
    return comparison


def prepare_log(source, destination, checkpoint_step):
    original = source.read_text()
    if json.loads(original.splitlines()[-1])["step"] != START:
        raise ValueError(f"Expected the original training log to end at {START}: {source}")
    recorded = destination.read_text() if destination.exists() else original
    if not recorded.startswith(original):
        raise ValueError(f"The original training history differs from {destination}")
    lines = [line for line in recorded.splitlines()
             if json.loads(line)["step"] <= checkpoint_step]
    if json.loads(lines[-1])["step"] != checkpoint_step:
        raise ValueError(f"No training interval for checkpoint {checkpoint_step} in {destination}")
    restored = "\n".join(lines) + "\n"
    if not destination.exists() or restored != recorded:
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(restored)
        temporary.replace(destination)


def continue_and_evaluate(args, root):
    sources = {name: args.runs / relative for name, relative in evaluate_mnist_fid.ARMS.items()}
    comparison_dirs = {name: root / source.name / "samples" for name, source in sources.items()}
    status_path = root / "status.json"
    device = select_device("mps")
    torch.set_num_threads(2)
    pause_requested = False

    def request_pause(*_):
        nonlocal pause_requested
        pause_requested = True

    signal.signal(signal.SIGINT, request_pause)
    signal.signal(signal.SIGTERM, request_pause)
    status = {"state": "initializing", "pid": os.getpid(), "device": str(device), "start_step": START,
              "target_step": args.target, "latent_seed": LATENT_SEED, "active_arm": None,
              "started": datetime.now().astimezone().isoformat(timespec="seconds"),
              "steps": dict.fromkeys((source.name for source in sources.values()), START),
              "checkpoints": dict.fromkeys((source.name for source in sources.values()), START)}
    if status_path.is_file():
        previous = json.loads(status_path.read_text())
        if previous["target_step"] != args.target:
            raise ValueError(f"The continuation target differs from {status_path}")
        status["started"] = previous["started"]
    atomic_json(status_path, status)

    try:
        plans = []
        for source in sources.values():
            arm = source.name
            run = root / arm
            for directory in ("samples", "checkpoints"):
                (run / directory).mkdir(parents=True, exist_ok=True)
            source_checkpoint = source / "checkpoints" / f"step{START:06d}.pt"
            latest = run / "checkpoints" / "latest.pt"
            checkpoint = torch.load(latest if latest.is_file() else source_checkpoint,
                                    map_location="cpu", weights_only=True, mmap=True)
            step = checkpoint["step"]
            if not START <= step <= args.target or (step != START and not latest.is_file()):
                raise ValueError(f"Unexpected checkpoint step {step} for {arm}")
            config = yaml.safe_load((source / "config.yaml").read_text())
            if config["training"]["total_steps"] != START or config["runtime"]["device"] != str(device):
                raise ValueError(f"Unexpected original configuration for {arm}")
            config["training"]["total_steps"] = args.target
            if latest.is_file() and checkpoint["config"] != config:
                raise ValueError(f"Continuation configuration changed for {arm}")
            del checkpoint
            (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            prepare_log(source / "train.jsonl", run / "train.jsonl", step)
            status["steps"][arm] = status["checkpoints"][arm] = step
            plans.append((arm, config, source_checkpoint))
        (root / "matched").mkdir(exist_ok=True)
        atomic_json(status_path, status)
        for arm, config, source in plans:
            if pause_requested:
                break
            train_arm(root, arm, config, device, args.target, status,
                      lambda: pause_requested, comparison_dirs,
                      initial_checkpoint=source, initial_step=START)
            torch.mps.empty_cache()
        if pause_requested:
            status.update(state="stopped", active_arm=None)
            return
        if any(step != args.target for step in status["checkpoints"].values()):
            raise RuntimeError("At least one arm did not reach the target checkpoint")

        status.update(state="evaluating", active_arm=None)
        atomic_json(status_path, status)
        previous = json.loads((args.prior_evaluation / "protocol.json").read_text())
        evaluate_mnist_fid.run(SimpleNamespace(
            device=previous["device"], batch_size=previous["batch_size"],
            images=previous["generated_images"], reference_images=previous["reference_images"],
            data=REPO / ".runtime/data", weights=REPO / ".runtime/course_project/weights/inception-6726825d.pth",
            runs=args.runs, output=root / "evaluation", continued_runs=root, reuse=args.prior_evaluation,
        ))
        status.update(state="completed", results=str(write_comparison(root / "evaluation", args.target)))
    except Exception as error:
        status.update(state="failed", error=str(error))
        raise
    finally:
        atomic_json(status_path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=REPO / "outputs/course_project")
    parser.add_argument("--prior-evaluation", type=Path, default=REPO / "outputs/course_project/mnist_fid10k")
    parser.add_argument("--target", type=int, default=20000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.target <= START:
        parser.error(f"Target must be greater than {START}")
    args.runs = args.runs.resolve()
    args.prior_evaluation = args.prior_evaluation.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    os.chdir(REPO)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        continue_and_evaluate(args, root)


if __name__ == "__main__":
    main()
