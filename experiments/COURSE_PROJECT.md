# One-Step Generation with Analytic IMQ

Run commands from the TBSM repository root using Python 3.11. The local
environment tested on Apple Silicon uses PyTorch 2.8.0 and torchvision 0.23.0.

```sh
uv venv --python 3.11 --prompt tbsm .venv/tbsm    # only when creating a new environment
uv pip install --python .venv/tbsm/bin/python -r requirements-macos.lock.txt
source .venv/tbsm/bin/activate
unset PYTORCH_ENABLE_MPS_FALLBACK
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
```

## Two Moons

The two IMQ arms use the same initialization, random streams, calibration,
one reference pair per query, and cosine schedule. The Energy arm uses its
own energy bearings with direct supervision. The calibrated two-dimensional
IMQ is a separate analytic kernel from the exact spherical average used in
the old SIGReg toy arm. The final SW2 uses 4,096 generated and 4,096 real
samples and 128 random directions. The repeated-reference field diagnostic
uses 256 references for each of 256 queries per IMQ arm.

```sh
python experiments/two_moons_tbsm.py --check
python experiments/test_sigreg_imq.py
OUT=outputs/course_reproduction
for rho in 0 0.8; do
  python experiments/two_moons_tbsm.py --method imq --rho "$rho" --device cpu \
    --calibrate-imq --field-diagnostic --steps 30000 --batch 1024 --width 64 \
    --threads 2 --lr-decay cosine --eval-every 2000 --eval-n 1024 --final-n 4096 \
    --no-overwrite --output "$OUT/two_moons"
done
python experiments/two_moons_tbsm.py --method energy --rho 0 --device cpu \
  --steps 30000 --batch 1024 --width 64 --threads 2 --lr-decay cosine \
  --eval-every 2000 --eval-n 1024 --final-n 4096 --no-overwrite --output "$OUT/two_moons"
```

### Diffusion initialization

Pretrain an 8,706-parameter time-conditioned denoiser using the Gaussian
denoising loss and preconditioning from [EDM](https://arxiv.org/abs/2206.00364).
The network sees fresh samples from the same Two Moons population. The
EMA checkpoint seeds all three fine-tuning arms. Its 32-step Heun sampler
uses 63 network evaluations and serves as a diffusion quality reference.
Each fine-tuned generator instead makes one evaluation from pure Gaussian
noise at sigma 4. The one-evaluation output of the common checkpoint is
also measured before fine-tuning.

```sh
OUT=outputs/course_reproduction/two_moons_pretrained
python -m experiments.two_moons_diffusion --output "$OUT/diffusion"
CKPT="$OUT/diffusion/diffusion_ema.pt"
for spec in 'energy 0' 'imq 0' 'imq 0.8'; do
  read -r method rho <<< "$spec"
  extra=()
  if [ "$method" = imq ]; then extra=(--calibrate-imq --field-diagnostic); fi
  python experiments/two_moons_tbsm.py --pretrained "$CKPT" --method "$method" --rho "$rho" \
    --device cpu --threads 2 --steps 30000 --batch 1024 --eval-every 2000 \
    --lr-decay cosine --no-overwrite --output "$OUT/comparison" "${extra[@]}"
done
```

The two warm-start IMQ arms calibrate the bandwidth and field scale using
the same pretrained initial generator and use one independent reference
pair per query. The 4,096-sample evaluation uses 128 directions, matched
latent draws, and a shared real reference for all arms. The single seed
is a diagnostic comparison. The earlier experiments also used a different
generator architecture, so their scores do not isolate the effect of
initialization.

### Sampled-frequency SIGReg

Two Moons also supports the original frequency sampling law. At each update,
sample 128 independent frequencies `omega = t * u`, with `u` uniform on the
unit circle and `t ~ N(0, bandwidth^-2)`. Both arms resample these frequencies
at every step and train only the generator. `sigreg_cf` minimizes the squared
gap between the empirical characteristic functions of the real and generated
batches. `sigreg_frequency` uses the attraction and repulsion derivatives of
the same sampled cosine kernel, with one independent real and one independent
generated reference per query. Both use the same initial diffusion EMA.
The final SIGReg MMD² evaluates the analytically integrated 2D kernel on held-out
samples, independently of the training frequencies.

```sh
CKPT=outputs/course_reproduction/two_moons_pretrained/diffusion/diffusion_ema.pt
OUT=outputs/course_reproduction/two_moons_sampled_frequency
python experiments/two_moons_tbsm.py --check
for method in sigreg_cf sigreg_frequency; do
  python experiments/two_moons_tbsm.py --method "$method" --pretrained "$CKPT" \
    --device cpu --threads 2 --steps 30000 --batch 1024 --eval-every 2000 \
    --lr-decay cosine --frequency-samples 128 --bandwidth 0.3 --no-overwrite \
    --output "$OUT/comparison"
done
python experiments/two_moons_tbsm.py --aggregate "$OUT/comparison"
```

### Mixed noising, generator EMA, and regression normalization

Use pure noise at sigma 4 for half of each batch and `x + 0.7 * noise`
for the other half. The three-body fields reuse the noised real anchor
for attraction. The CF arm uses independent real comparison samples and
averages the original empirical CF loss over the two input groups. Generated
repulsion references use pure noise. Both online and EMA evaluation use
matching pure-noise latents and one denoiser call. The central-gap metric
counts samples between the overlapping arcs more than 0.15 from either
centerline. The normalization ablation divides the batch regression by its
detached raw loss with a floor of `1e-8`.

For subsequent mixed-noise comparisons, use the two-step Euler schedule
`4, 0.7, 0` as the primary evaluation. Start from pure Gaussian noise,
use identical evaluation latents across methods, and report SW2, the
central-gap fraction, and the fraction farther than 0.15 from either arc.
Retain the one-step result as a diagnostic for the high-noise branch.

```sh
CKPT=outputs/course_project/two_moons_pretrained/diffusion/diffusion_ema.pt
OUT=outputs/course_project/two_moons_mixed_ema
common=(--rho 0 --seed 0 --pretrained "$CKPT" --device cpu --threads 2
  --steps 30000 --batch 1024 --eval-every 2000 --lr-decay cosine
  --mixed-noise-sigma 0.7 --ema-decay 0.999 --frequency-samples 128
  --bandwidth 0.3 --no-overwrite)
for method in sigreg_cf sigreg_frequency energy; do
  python experiments/two_moons_tbsm.py "${common[@]}" --method "$method" --output "$OUT/mixed"
done
for method in sigreg_frequency energy; do
  python experiments/two_moons_tbsm.py "${common[@]}" --method "$method" \
    --normalize-regression --output "$OUT/normalized"
done
```

### Energy and SIGReg on a common ray

Let $h$ be the generated query, $r$ the real attraction reference, and $s$
the generated repulsion reference. With repulsion weight $\lambda=1$,
consider a ray along which $s$, $r$, and $h$ appear in that order. Write
$r=h-a u$ and $s=h-b u$ with $\|u\|=1$ and $0<a<b$. The Energy field is

$$
v_{\mathrm{Energy}}(h;r,s)
=\frac{r-h}{\|r-h\|}-\frac{s-h}{\|s-h\|}=-u+u=0.
$$

Each pair contributes a unit direction, so the farther generated
reference cancels the nearer real reference in this configuration.

For the exact two-dimensional SIGReg field, let $d$ be the pair distance
and $\ell$ the bandwidth. Averaging the Gaussian radial frequency and
then the uniform direction gives the radial kernel

$$
k_\ell(d)=\frac{1}{2\pi}\int_0^{2\pi}
\exp\!\left(-\frac{d^2\cos^2\theta}{2\ell^2}\right)\,d\theta
=e^{-q}I_0(q),\qquad q=\frac{d^2}{4\ell^2}.
$$

The attractive force has magnitude

$$
w_\ell(d)=-k_\ell'(d)=\frac{d}{2\ell^2}e^{-q}\bigl[I_0(q)-I_1(q)\bigr].
$$

Here $I_0$ and $I_1$ are modified Bessel functions of the first kind.
The net field on the same ray is
$v_{\mathrm{SIGReg}}(h;r,s)=[w_\ell(b)-w_\ell(a)]u$.
It points inward exactly when $w_\ell(a)>w_\ell(b)$, in particular when
both distances lie on the decreasing tail. There,
$w_\ell(d)\sim\sqrt{2/\pi}\,\ell/d^2$. Near zero the force grows as
$d/(2\ell^2)$, so the distance regime matters. This calculation describes
the expected sampled-frequency field. [Bessel derivative](https://dlmf.nist.gov/10.29.E3) · [Large-argument expansion](https://dlmf.nist.gov/10.40.E1)

In the frozen diagnostic, both fields used the same 32,768 triples. The
query was halfway between the pretrained and trained Energy outputs at
$\sigma=0.7$. The real references were the noisy-input anchors and the
generated references came from the trained Energy model at $\sigma=4$.
The mean projection along the observed Energy displacement was $+0.0765$
for Energy and $-0.1313$ for the exact SIGReg field at $\ell=0.3$.
The collinear calculation gives one mechanism for the sign difference.
[Matched force measurements](/Users/zhouzhixuan/Documents/Codex/2026-11-12/set-up-my-local-research-repository/outputs/course-project/two-moons-energy-diagnostics/matched-force-probe.json)

The saved figure compares $4\to0$ and $4\to0.7\to0$ using the same
4,096 latents and the mixed-noise EMA checkpoints. All six panels have
equal dimensions. Both panels in the Energy row share a wider coordinate
range that includes the expanded samples.
[Two-column figure](/Users/zhouzhixuan/Documents/Codex/2026-11-12/set-up-my-local-research-repository/outputs/course-project/two-moons-mixed-few-step-eval/two-moons-1-vs-2-step.png)

### Extend the one-step comparison to 50,000 updates

The original 30,000-update checkpoints store generator weights. Replay their
original cosine schedules to reconstruct the Adam and sampling state. The
trainer checks each recreated generator tensor against its old checkpoint
before extending the same trajectory for 20,000 updates at the cosine floor
of `1e-5`. The extension saves separate generator and training-state files.

```sh
ROOT=outputs/course_project
WARM="$ROOT/two_moons_pretrained"
FREQ="$ROOT/two_moons_sampled_frequency/comparison"
OUT="$ROOT/two_moons_extended_50k/comparison"
for method in sigreg_cf sigreg_frequency energy; do
  RUN="$FREQ/${method}_rho0_seed0"
  if [ "$method" = energy ]; then RUN="$WARM/comparison/energy_rho0_seed0"; fi
  python experiments/two_moons_tbsm.py --method "$method" --rho 0 --seed 0 \
    --pretrained "$WARM/diffusion/diffusion_ema.pt" --device cpu --threads 2 \
    --steps 30000 --extend-steps 20000 --replay-checkpoint "$RUN/checkpoint.pt" \
    --batch 1024 --eval-every 2000 --lr-decay cosine --frequency-samples 128 \
    --bandwidth 0.3 --no-overwrite --output "$OUT"
done
```

### Evaluate frozen checkpoints with two and four sampling steps

Evaluate each finished 30,000-update checkpoint at one, two, and four
Euler steps using its frozen denoiser. Each step evaluates the network
once. The noise levels are `4, 0`, `4, 1, 0`, and `4, 2.25, 1, 0.25, 0`.
All evaluations reuse the same 4,096 latents and real samples and the same
128 SW2 projections.

```sh
ROOT=outputs/course_project
FREQ="$ROOT/two_moons_sampled_frequency/comparison"
WARM="$ROOT/two_moons_pretrained/comparison"
python -m experiments.eval_two_moons_steps \
  --cf "$FREQ/sigreg_cf_rho0_seed0/checkpoint.pt" \
  --field "$FREQ/sigreg_frequency_rho0_seed0/checkpoint.pt" \
  --energy "$WARM/energy_rho0_seed0/checkpoint.pt" \
  --output "$ROOT/two_moons_few_step_eval"
```

## CIFAR-10

Use the official [CIFAR-10 Python dataset](https://www.cs.toronto.edu/~kriz/cifar.html).
The PyTorch loader expects its extracted `cifar-10-batches-py/` folder under
the supplied data directory. It validates file hashes. The course runs used
the matching TensorFlow Keras archive mirror, verified against the torchvision
archive MD5 `c58f30108f718f92721af3b95e74349a`.

```sh
DATA=.runtime/course_project/data
python -c 'from torchvision.datasets import CIFAR10; CIFAR10(".runtime/course_project/data", download=True)'
OUT=outputs/course_reproduction
```

If the original host is unavailable, fetch the matching archive from
`https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz`
into `$DATA/cifar-10-python.tar.gz`. Rerun torchvision's download command to
verify and extract the cached archive.

### Pretrained generator comparison

The course comparison initializes both arms from the same class-conditional
NVIDIA EDM EMA checkpoint (`edm-cifar10-32x32-cond-vp.pkl`). The official
checkpoint contains a 55.7M-parameter EDM-preconditioned SongUNet and 10
class labels. Its source is pinned to NVlabs/edm commit
`008a4e5316c8e3bfe61a62f874bddba254295afb`.

```sh
ASSETS=.runtime/course_project
mkdir -p "$ASSETS/weights"
git clone https://github.com/NVlabs/edm.git "$ASSETS/edm"  # for a new local checkout
git -C "$ASSETS/edm" checkout --detach 008a4e5316c8e3bfe61a62f874bddba254295afb
curl -fL https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-cond-vp.pkl \
  -o "$ASSETS/weights/edm-cifar10-32x32-cond-vp.pkl"
python experiments/cifar/convert_pretrained_edm.py \
  "$ASSETS/weights/edm-cifar10-32x32-cond-vp.pkl" "$ASSETS/weights/edm-cifar10-cond-ema.pt"
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o "$ASSETS/weights/resnet18-f37072fd.pth"
```

The converter checks the exact official pickle's SHA-256
`b27385e4f2f8d4d1e2e2c03864c5a9574a0c58ba81eb11625ae6d15c401f4796`
before deserialization. Subsequent runs take the converted weights-only
file. Keep both model assets and NVIDIA's source outside Git.

The pretrained configurations follow the paired ImageNet-256 SiT/SigLIP2
experiments. The TBSM baseline uses the Energy field from `energy.yaml`.
Direct and Amortized IMQ use the analytic `sigreg_imq` field from
`sigreg_imq.yaml`. Each query
uses either pure Gaussian input at EDM sigma 80 or its own real attraction
image plus Gaussian noise at EDM sigma 1, with equal probability. These are
the EDM input conventions for the two ImageNet modes $t=1$ and $t=0.5$.
Only the training query runs the online generator in training mode. The
independent same-class repulsion reference runs the online generator in
evaluation mode from pure noise. Preview and FID sampling use the generator
EMA (decay 0.999) and one pure-noise denoiser call.

All three arms reuse ImageNet's representation field. It tracks real-feature
per-channel mean and second moment (EMA decay 0.999), standardizes all
three feature maps with the resulting moments, and applies RMS normalization
across the channels of each spatial token. The shared ImageNet loss regresses
toward a frozen displacement and divides each batch MSE by its detached
value with a floor of `1e-8`. TBSM and Amortized IMQ use the same lightweight
CIFAR MLP conditioned on class and time, with `rho=0.9`. At the reference
repulsion weight `lambda=1`, the tracker query equals the projectile feature.
Direct IMQ sets `rho=0`. Generator and tracker use separate AdamW optimizers
at `1e-5` and `1e-3`. Both use betas `(0.9, 0.999)`. Weight decay is `0.01`
for the generator and `0` for the tracker.

CIFAR uses a single frozen ResNet-18 feature map and FP32 on MPS. IMQ uses
the reference dimensionless bandwidth `1.0`. The field multiplier is
calibrated once from the Energy-to-sampled-SIGReg RMS ratio on 32 CIFAR
events at initialization, using 2,048 directions in chunks of 128. The two
IMQ arms use the same multiplier and compute the analytic field in training.
TBSM uses the Energy field's native scale. Running feature moments start
from each run's first training batch.

```sh
for arm in tbsm imq_direct imq_amortized; do
  python experiments/cifar/train.py --config "experiments/cifar/configs/edm_$arm.yaml" \
    --data "$ASSETS/data" --weights "$ASSETS/weights/resnet18-f37072fd.pth" \
    --pretrained-generator "$ASSETS/weights/edm-cifar10-cond-ema.pt" \
    --output "$OUT/cifar_imagenet_paired_smoke/$arm" --device mps --batch-size 2 --steps 2 \
    --log-every 1 --sample-every 2 --save-every 2
done
```

Use a fresh output path for each recipe. Aligned checkpoints retain raw
model and EMA weights, optimizer and tracker state, IMQ calibration, running
feature moments and both RNG streams. Resume with the run's saved `config.yaml`
and the same assets, device, sigma and batch size. The paused original pilot
uses its own saved `config.yaml` for its original recipe. The 55.7M-parameter
EDM is substantially larger than the 2.45M
scratch U-Net. Measure a warmed-up paired pilot at the intended batch
size before scheduling a 20,000-step run.

### Evaluation

Install `torch-fidelity==0.3.0` into the same environment. The course
installation used the Tsinghua mirror with the official wheel SHA-256
`d01284825595feb7dc3eae3dc9a0d8ced02be764813a3483f109bc142b52a1d3`.
The official Inception asset `weights-inception-2015-12-05-6726825d.pth`
has SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`.
This checkout caches it at `$ASSETS/weights/inception-6726825d.pth`.

```sh
python experiments/cifar/evaluate.py --data "$ASSETS/data" --device mps \
  --weights "$ASSETS/weights/inception-6726825d.pth" \
  /path/to/direct/checkpoints/latest.pt /path/to/amortized/checkpoints/latest.pt
```

The evaluator uses EMA when the training checkpoint has it. It generates
10,000 class-balanced images and compares them with 10,000 held-out
CIFAR-10 test images through 2,048-dimensional Inception features.
The shared test reference moments have already been computed locally.
Pixel SW2 is a separate diagnostic over 128 projected directions.

### Historical random-initialization pilots

The original identity-feature pilots started from a random residual U-Net.
Both 3,000-update pilots are preserved under `outputs/course_project/cifar`.
The subsequent direct run was stopped when pretrained initialization was
requested. Its last checkpoint is 10,000 updates and logging reached 11,100.
These experiments serve as pipeline checks and do not supply pretrained
comparison results.

## ImageNet records

Use the checked-in `results/imagenet_sit_l_siglip256_fid50k.json` for the
recorded FID values and `configs/imagenet_sit_l_siglip256/` for the protocol.
The result file labels the backbone DiT-L/2, while the paired configuration
and run notes specify SiT-L/2 initialized from pretrained weights. Both
configured methods use a tracker (`rho=0.9`). The checkpoint identity,
training GPU hours, and matching grids were unavailable locally.
