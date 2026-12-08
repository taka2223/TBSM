# Datasets, Benchmarks, and Evaluation Protocols

This document specifies all datasets, synthetic distributions, pretrained assets, preprocessing pipelines, evaluation metrics, and verification checksums used in **One-Step Generation via Characteristic-Function Distribution Matching** (COMP 690 Final Project). No raw datasets or pretrained checkpoints are committed to Git; all local data and weights live under the ignored `.runtime/` directory.

---

## 1. Summary of Benchmarks

| Benchmark | Resolution / Dim | Target Space | Training Scale | Primary Metrics | Status |
|---|---:|---|---|---|---|
| **Two Moons** | 2D continuous | Raw 2D coordinates | Fresh population draws ($B=1024$, 30k–50k steps) | SW2 (4,096 pts, 128 dirs), Off-manifold $>0.15$, Central gap, Analytic 2D SIGReg $\mathrm{MMD}^2$, Matched force probe | Completed (Scratch, Warm-start, Sampled-CF, Mixed-noise 1/2/4-step, 50k ext.) |
| **MNIST** | $32\times 32$ (resized from $28\times 28$) | Frozen ImageNet ResNet-18 pre-pooling ($512\times 7\times 7$) | 60,000 train / 10,000 test ($B=16$, 5k / 10,001 / 20k steps) | FID-10K (Grayscale & Raw RGB, 1,000/digit, TF-compat Inception-v3) | Completed (3-arm controlled ablation) |
| **CIFAR-10** | $32\times 32\times 3$ RGB | Identity pixel space (scratch) & ResNet-18 `layer2` (pretrained EDM) | 50,000 train / 10,000 test ($B=16$ / $B=2$–$32$) | Projected Pixel SW2 (10k vs. 10k, 128 dirs), FID-10K pipeline | Pilots completed; full 20k–50k pretrained EDM paused due to laptop compute |
| **ImageNet-1K 256** | $256\times 256\times 3$ ($32\times 32\times 4$ VAE latent) | Frozen SigLIP2-B/16-256 ($256\times 768 = 196{,}608$-d) | 1.28M train latents ($B=32$, 100k updates, single GPU per arm) | FID-50K (1-NFE EMA, no CFG, FP64 population cov.) | Existing paired 100k record & 90k pilot grids |

---

## 2. Two Moons (Synthetic 2D Distribution)

- **Generating Process (`experiments/two_moons_tbsm.py`)**: Equal-weight mixture of two unit-radius semicircles (upper moon centered at $(-0.5, -0.25)$ with radius $1.0$, $\theta \in [0,\pi]$; lower moon centered at $(0.5, 0.25)$ with radius $1.0$, $\theta \in [\pi, 2\pi]$) perturbed by isotropic Gaussian noise $\mathcal{N}(0, 0.05^2 I_2)$. Fresh samples are drawn from the exact population law at every training step; moon identity is never passed to the generator.
- **Warm-Start Diffusion Initialization (`experiments/two_moons_diffusion.py`)**: 8,706-parameter time-conditioned EDM denoiser (`width=64`, `sigma_data=0.7`, `sigma_max=4.0`, 20,000 steps, $B=1024$, seed 0). Reference 32-step Heun teacher (63 NFE) achieves SW2 `0.0210` and `1.1%` off-manifold vs. `0.5879` / `91.3%` for raw 1-step output before distribution-matching fine-tuning.
- **Evaluation Protocol**:
  - **Samples**: 4,096 fresh generated samples vs. 4,096 fresh real samples, shared latents across all arms, evaluated on 128 random unit projection directions.
  - **Metrics**:
    - **SW2**: Root mean squared 1D empirical Wasserstein-2 distance across 128 directions (real-vs-real baseline: `0.0240`).
    - **Off-manifold**: Fraction of points at Euclidean distance $>0.15$ ($3\sigma$) from both noiseless moon centerlines (real baseline: `0.20%`).
    - **Central gap**: Fraction of points between the overlapping crescent arcs $>0.15$ from either centerline (real baseline: `0.02%`).
    - **Analytic 2D SIGReg $\mathrm{MMD}^2$ (U-stat)**: Uses the exact 2D direction-averaged kernel $k_\ell(r) = e^{-q}I_0(q)$ ($q = r^2/(4\ell^2)$) computed via `scipy.special.i0e`, independent of training frequency draws.
    - **Euler Schedules**: 1-step (`4.0 -> 0.0`), 2-step (`4.0 -> 0.7 -> 0.0` matching mixed-noise training, plus `4.0 -> 1.0 -> 0.0`), and 4-step (`4.0 -> 2.25 -> 1.0 -> 0.25 -> 0.0`).
    - **Matched Force Probe**: Evaluates Energy and exact 2D SIGReg fields on identical 32,768 triples $(h, r, s)$ along the interpolation between pretrained and Energy-trained $\sigma=0.7$ outputs, measuring projection onto the observed outward displacement.

---

## 3. MNIST (Controlled High-Dimensional Image Benchmark)

- **Source & Preprocessing**: Official `torchvision.datasets.MNIST` (60,000 training images, 10,000 test images, 10 digit classes). Images are resized from $28\times 28$ to $32\times 32$ using PIL bilinear interpolation, repeated across 3 RGB channels, and mapped to $[-1, 1]$ for the generator.
- **Frozen Feature Representation**: ImageNet-pretrained `torchvision.models.resnet18` (`resnet18-f37072fd.pth`, `eval()` mode, frozen parameters), resized to $224\times 224$ with ImageNet channel normalization, extracting the $512\times 7\times 7$ pre-pooling feature map ($25{,}088$ dimensions). Real-feature per-channel mean and second moment are tracked via EMA ($\beta=0.999$), followed by standardization and token-wise RMS normalization.
- **Controlled Three-Arm Protocol (`experiments/run_mnist_resnet_pair.py`, `experiments/continue_mnist_resnet.py`)**:
  - Shared 5.1M-parameter conditional U-Net (`minimal/methods/generator.py`), seed 42, batch size 16, pure-noise input $t=1.0$, $\lambda=0.9$, AdamW (`gen_lr=1e-5`, `tracker_lr=1e-3`).
  - **TBSM / Energy**: $\rho=0.9$, Energy distance unit bearings.
  - **Amortized IMQ**: $\rho=0.9$, `IMQGaussianField(bandwidth=1.0, scale=76428.5019)` calibrated once on 64 initial triplets to match Energy RMS (`1.1354`).
  - **Direct IMQ**: $\rho=0.0$ (no tracker), identical IMQ bandwidth and scale (`76428.5019`).
- **FID-10K Evaluation Protocol (`experiments/evaluate_mnist_fid.py`)**:
  - **Extractor**: `torch-fidelity==0.3.0` TensorFlow-compatible Inception-v3 (`pool3`, 2,048 features), weights `weights-inception-2015-12-05-6726825d.pth` (SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`).
  - **Reference**: All 10,000 MNIST test images (PIL bilinear $32\times 32$, grayscale repeated to RGB; pixel SHA-256 `6d87418db22cc8025d05968bec9bd5c3932904b23485740db143a061a2c9d161`; cached stats SHA-256 `03546516ad6d92737264907dba49abd14ea460015e46fe80e141aa68d38bc35f`).
  - **Generated Set**: 10,000 class-balanced 1-NFE images (1,000 per digit, fixed `seed=70000`, latents SHA-256 `cd3cd504edb7943bc91bd8558dd58ddbac2c65dc0fced87c47819efc7ed33649`), FP64 sample covariance ($n-1$).
  - **Two Output Modalities**:
    1. **Raw RGB FID-10K**: Direct 3-channel U-Net output quantized to `uint8`.
    2. **Grayscale FID-10K**: Luminance projection $0.299 R + 0.587 G + 0.114 B$ repeated across RGB channels before Inception-v3, matching the grayscale MNIST reference manifold and separating digit-shape fidelity from minor RGB tint leakage.
  - **Real Baseline**: Balanced 10,000 MNIST training images vs. 10,000 test images achieves `FID-10K = 1.475`.
  - **Recorded FID-10K Results (Grayscale / Raw RGB, lower is better)**:
    - **TBSM / Energy ($\rho=0.9$)**: 5k `18.57 / 27.86` · 10k `15.30 / 25.74` · 20k `14.02 / 17.73` (3.95 h)
    - **Amortized IMQ ($\rho=0.9$)**: 5k **`15.82`** `/ 31.89` · 10k **`12.60 / 17.39`** · 20k **`10.99 / 15.82`** (3.86 h)
    - **Direct IMQ ($\rho=0.0$)**: 5k `56.37 / 82.43` · 10k `24.18 / 47.58` · 20k `17.33 / 35.10` (2.60 h)
    - Reproduce grayscale evaluation directly via `python experiments/evaluate_mnist_fid.py --grayscale ...`.

---

## 4. CIFAR-10 (Natural Image Pilots & Pretrained EDM Pipeline)

- **Source & Verification**: Official CIFAR-10 Python archive (`cifar-10-python.tar.gz`, 50,000 train / 10,000 test $32\times 32$ RGB images, 10 classes), MD5 `c58f30108f718f92721af3b95e74349a`, normalized to $[-1, 1]$.
- **Configuration A — Scratch Identity-Space Pilots (`experiments/cifar/configs/imq_{direct,amortized}.yaml`)**: 2.45M-parameter conditional residual U-Net (`channels=[32, 64, 208]`, `tanh` output), identity pixel features, batch 16, 3,000 updates on Apple MPS. Evaluated via projected Pixel SW2 (10,000 class-balanced generated vs. 10,000 test images, 128 directions; train-vs-test baseline: `0.0157`).
- **Configuration B — Pretrained EDM + ResNet-18 Pipeline (`experiments/cifar/configs/edm_*.yaml`)**:
  - **Pretrained Generator**: Official NVIDIA class-conditional EDM SongUNet (`edm-cifar10-32x32-cond-vp.pkl`, 55,735,299 params, SHA-256 `b27385e4f2f8d4d1e2e2c03864c5a9574a0c58ba81eb11625ae6d15c401f4796`, NVlabs/edm commit `008a4e5316c8e3bfe61a62f874bddba254295afb`), converted to weights-only checkpoint via `experiments/cifar/convert_pretrained_edm.py`.
  - **Feature Encoder**: Frozen ResNet-18 up to `layer2` ($128\times 4\times 4$ spatial feature map), with ImageNet-aligned running feature moments and token RMS normalization.
  - **Training Schedule**: Mixed EDM inputs ($\sigma=80$ pure noise and $\sigma=1$ noisy real with equal probability), contiguous NCHW backward pass for MPS stability, generator EMA decay `0.999`. Paused during early pilots (1k–1.8k steps) due to Apple M2 Air thermal/runtime limits (~0.53–0.54 s/step at batch 2).

---

## 5. ImageNet-1K 256×256 (Large-Scale Latent-Space Record)

- **Dataset & Latent Cache**: ImageNet-1K ($256\times 256$ Dhariwal center crops) pre-encoded into Stable Diffusion VAE (`sd-vae-ft-ema`) $32\times 32\times 4$ latent posterior moments (mean & std), scaled by `0.18215`. Paths are supplied via environment variables (`IMAGENET_MOMENTS_DIR`, `SD_VAE_DECODER_PATH`, `INCEPTION_PATH`, `IMAGENET_REF_STATS_PATH`, `IMM_ROOT`).
- **Protocol (`experiments/configs/imagenet_sit_l_siglip256/`)**:
  - **Generator**: Pretrained SiT-L/2 (`data/pretrained/sit/SiT-L-2-256.pt`, velocity-to-$x_0$ adapter), `t_sampling: [1.0, 0.5]`, BF16 autocast with FP32 weights, Adam states, feature moments, and kernel math.
  - **Representation**: Frozen `google/siglip2-base-patch16-256` ($256\times 768 = 196{,}608$-d flattened feature map), $\lambda=1.0$, $\rho=0.9$ (tracker enabled in both arms), batch 32, 100,000 optimizer updates, seed 0.
  - **IMQ Calibration**: `bandwidth=1.0`, `scale=43052.0678` calibrated once on 32 initial events to match Energy RMS (`1.17` vs. raw SIGReg `2.72e-5`).
  - **Evaluation (`experiments/results/imagenet_sit_l_siglip256_fid50k.json`)**: 50,000 1-NFE EMA samples (50/class, no CFG), StyleGAN Inception-v3, FP64 population covariance.
  - **Provenance Disclosure**: The checked-in FID-50K JSON lists `backbone: "DiT-L/2"`, whereas the paired YAML configurations and run notes specify pretrained `SiT-L/2`. Training GPU hours and matched 100k paired grids are not stored locally; visual grids in the report and webpage come from the companion 90k ImageNet pilot (step 0 vs. step 90k).

---

## 6. Reproducing the Environment and Benchmarks

```sh
# 1. Create and activate the isolated macOS Python 3.11 environment
uv venv --python 3.11 --prompt tbsm .venv/tbsm
uv pip install --python .venv/tbsm/bin/python -r requirements-macos.lock.txt
source .venv/tbsm/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# 2. Run numerical and device verification suites (no dataset downloads required)
python experiments/two_moons_tbsm.py --check
python experiments/test_sigreg_imq.py
python experiments/test_local_device.py --device cpu
python experiments/test_local_device.py --device mps

# 3. Full reproduction commands for Two Moons, MNIST, CIFAR-10, and ImageNet
# See experiments/COURSE_PROJECT.md and experiments/configs/imagenet_sit_l_siglip256/README.md
```
