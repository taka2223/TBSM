# Minimal TBSM

## Local Apple Silicon setup

From the repository root, use a Python 3.11 virtual environment and the native
macOS dependency file. The commands below create a new environment only; they
will not replace an existing one.

```bash
test ! -e .venv/tbsm && \
  uv venv --python 3.11 --prompt tbsm .venv/tbsm && \
  uv pip install --python .venv/tbsm/bin/python -r requirements-macos.txt
source .venv/tbsm/bin/activate
python minimal/main.py --config minimal/configs/mnist_mps_smoke.yaml
python experiments/test_local_device.py --device mps
```

The MNIST smoke config downloads only MNIST, performs two updates at batch size
2, and disables visualization and checkpoints. Local data goes in the ignored
`.runtime/data` directory. Run these local configs from the repository root.
`--device mps`, `--device cpu`, and `--device cuda:0` override `runtime.device`;
`auto` prefers CUDA, then MPS, then CPU. MPS uses FP32 here. No MPS CPU fallback
environment variable is required. The original CUDA dependency file is unchanged.

For future CIFAR-10 work, `configs/cifar10_imq_direct_mps.yaml` selects the
existing analytic `sigreg_imq` field with rho=0; the matching
`configs/cifar10_imq_amortized_mps.yaml` uses rho=0.9 and a small vector tracker.
Both use the same identity representation, feature normalization, kernel
bandwidth/scale, and U-Net. The loader keeps CIFAR-10 RGB channels. These are
two-step starting configurations, not tuned experiments, and set `download:
false`. Supply CIFAR-10 in `.runtime/data` (or explicitly enable its download)
before running them. The device regression checks use synthetic RGB images and
do not download CIFAR-10 or pretrained weights.

Here "direct" means the sampled analytic three-body IMQ field without a tracker,
not an all-pairs MMD loss. "Amortized" means the existing full-vector TBSM
tracker, not a scalar potential network. The field is the repo's
high-dimensional approximation to the direction-averaged Gaussian kernel.
Bandwidth, force scale, representation/normalization, tracker size, and training
duration need experimental validation. Keep batch size 2 and workers 0 initially
on a 16 GB Mac. The tracker has quadratic spatial attention cost; the original
736-wide, four-layer default is intentionally avoided in these local configs.

The ImageNet training/evaluation launchers still require CUDA/NCCL, local model
assets, and (for FD metrics) float64 operations. They are outside this small
single-process MPS path.

## Original MNIST workflow

This directory provides a compact MNIST implementation of the standard TBSM training workflow. Before running it, replace the `/path/to/your/...` placeholders in the selected config with your local dataset and checkpoint paths.

Run all commands from this directory:

```bash
cd minimal
```

## Setup

The minimal implementation uses the same Python environment as the ImageNet code. Install the shared dependencies from this directory:

```bash
pip install -r ../imgnet/requirements.txt
```

## Standard TBSM training

Use the frozen ResNet-18 representation model and the default tracked-scattering configuration:

```bash
python main.py --config ./configs/resnet.yaml
```

Set `data.data_dir` to the directory containing MNIST and set `method.params.matchers[0].representor.ckpt_path` to a ResNet-18 checkpoint before running.

## Training without a representation model

Use the identity representation to apply the scattering objective directly in pixel space:

```bash
python main.py --config ./configs/identity.yaml
```

This configuration is useful for testing TBSM without a pretrained representation model.

## Exploring the Figure 3 design map

Edit the following parameters in `./configs/resnet.yaml` to explore the combinations shown in Figure 3 of the paper:

```yaml
params:
  intra_weight: 0.9 # lambda
  track_weight: 0.9 # rho
```

- `intra_weight` is the intra-source weight $\lambda$.
- `track_weight` is the tracked-supervision weight $\rho$.

Both parameters take values in $[0, 1]$. The four reference configurations are:

| $\rho$ | $\lambda$ | Configuration |
|---:|---:|---|
| 0 | 1 | Instant scattering |
| 1 | 1 | Tracked scattering |
| 0 | 0 | Inter-only scattering |
| 1 | 0 | Fake-to-real scattering |

Generated samples and checkpoints are written to the directory specified by `experiment.save_dir`.
