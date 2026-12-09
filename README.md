<h1 align="center">
  One-Step Generation via Characteristic-Function Distribution Matching<br>
  <sub><sub>Analytic IMQ Kernels and Amortized Field Supervision</sub></sub>
</h1>

<p align="center">
  <strong>Zhixuan Zhou</strong><br>
  <sub>COMP 690 Final Research Project &middot; December 2026</sub>
</p>

<p align="center">
  <a href="./report/main.pdf"><strong>Final Report (PDF)</strong></a> &middot;
  <a href="https://taka2223.github.io/TBSM/"><strong>Results Webpage</strong></a> (<a href="./docs/index.html">source</a>) &middot;
  <a href="./DATASETS_AND_BENCHMARKS.md"><strong>Datasets &amp; Benchmarks</strong></a> &middot;
  <a href="./experiments/COURSE_PROJECT.md"><strong>Reproduction Guide</strong></a> &middot;
  <a href="#acknowledgments--citation"><strong>Citation</strong></a>
</p>

<p align="center">
  <em>Built on the <a href="https://arxiv.org/abs/2607.18198">TBSM</a> codebase (Sun et al., 2026). See <a href="#acknowledgments--citation">Citation</a>.</em>
</p>

<p align="center">
  <img src="./docs/assets/fig1_method.png" width="100%" alt="Overview of characteristic-function distribution matching, closed-form IMQ kernel approximation, and conditional field amortization.">
</p>

<p align="center"><sub><strong>Overview.</strong> <strong>Stage 1:</strong> Trainable generator <em>G<sub>&theta;</sub></em> produces live query features <em>h</em> while real data and an independent eval-mode pass supply detached references <em>(r, s)</em> via frozen encoder <em>f</em> and normalization <em>N</em>. <strong>Stage 2:</strong> Exact radial integration and spherical asymptotics yield the closed-form, distance-decaying IMQ pair force in <em>O(Bd)</em>. <strong>Stage 3:</strong> Conditional tracker <em>v<sub>&psi;</sub></em> amortizes reference variance into detached targets <em>h<sub>tgt</sub></em>, while inference runs <em>G<sub>&theta;</sub></em> alone in 1-NFE.</sub></p>

---

## Abstract

One-step generative models $x = G_\theta(z)$ map noise to data in a single forward pass, avoiding iterative diffusion integration and unstable adversarial min–max optimization. Expressing weighted **characteristic-function (CF)** distribution matching as a sample-level kernel transport field (real attraction minus independent model repulsion) exposes two distinct sources of training variance:

1. **Frequency-sampling variance** — eliminated in high-dimensional representation spaces via a **closed-form Inverse Multiquadric (IMQ) surrogate** derived from exact scalar-frequency integration and spherical asymptotics, running in $O(Bd)$ without random projection sampling.
2. **Reference-sampling variance** — reduced across minibatches by regressing detached single-pair forces with a **conditional vector-field tracker** $v_\psi$ and forming mixed detached supervision targets $h_{\mathrm{tgt}} = \mathrm{sg}[h + (1-\rho)\hat{v} + \rho v_\psi]$.

Across deterministic quadrature diagnostics, Two Moons, MNIST, CIFAR-10, and ImageNet-256, we isolate when the IMQ approximation is accurate, why CF kernels remain stable under multi-step refinement where Energy distance diverges, and how strongly field amortization improves high-dimensional sample quality.

---

## Key Findings

### 1. Exact Sliced CF vs. Analytic IMQ Asymptotics
Deterministic 20,001-angle spherical quadrature (verified to $\le 3.33 \times 10^{-16}$) confirms that the closed-form IMQ force error at $s = 1$ drops rapidly with ambient dimension:
- **$d = 2$**: `27.64%` force error (explains why exact 2D CF outperforms 2D IMQ on Two Moons)
- **$d = 16$**: `3.61%`
- **$d = 128$**: `0.44%` (negligible at MNIST ResNet-18 $d = 25{,}088$ and ImageNet SigLIP-2 $d = 196{,}608$)

### 2. Two Moons: 1-Step vs. 2-Step Stability & Force-Field Mechanism
Under mixed-noise ($\sigma \in \{4.0, 0.7\}$) warm-start training, adding a second Euler step ($4 \to 0.7 \to 0$) **sharpens** both CF variants onto the crescents, whereas **Energy distance (TBSM)** expands catastrophically outward due to collinear unit-force cancellation ($-u + u = 0$), verified by freeze-and-swap tests and a matched 32,768-triple force probe (`+0.077` Energy outward vs. `-0.131` Exact 2D CF inward at $\alpha = 0.5$):

| Method (Mixed-Noise EMA, 30k) | 1-Step SW2 ↓ | 1-Step Off-Arc ↓ | 2-Step SW2 ↓ | 2-Step Off-Arc ↓ | 2-Step Gap ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Minibatch CF** | **0.0225** | **10.2%** | **0.1064** | **3.8%** | **1.1%** |
| **Single-pair CF** | 0.0285 | 15.8% | 0.1167 | 5.1% | 1.5% |
| **Energy distance (TBSM)** | 0.0356 | 16.9% | 1.2224 | 94.1% | 0.6% |

<p align="center">
  <img src="./docs/assets/two-moons-1-vs-2-step.png" width="96%" alt="Two Moons matched-latent 1-step vs 2-step Euler comparison across Minibatch CF, Single-pair CF, and Energy distance.">
</p>

### 3. MNIST Controlled High-Dimensional Ablation (5.1M U-Net + Frozen ResNet-18)
Controlling initialization, seed, optimizer, and RMS-calibrated IMQ scale ($\gamma = 76{,}428.5$) on Apple Silicon MPS isolates both **field amortization** ($\rho = 0$ vs. $0.9$) and **kernel geometry** (IMQ vs. Energy). Real train-vs-test FID-10K baseline is `1.475` (exact numbers in [`experiments/results/mnist_resnet_fid10k.json`](./experiments/results/mnist_resnet_fid10k.json)):

| Method | 5k Gray / RGB FID ↓ (Wall) | 10k Gray / RGB FID ↓ (Wall) | 20k Gray / RGB FID ↓ (Wall) |
| :--- | :---: | :---: | :---: |
| **TBSM / Energy** ($\rho = 0.9$) | 18.57 / 27.86 (1.04h) | 15.30 / 25.74 (2.04h) | 14.02 / 17.73 (3.95h) |
| **Amortized IMQ** ($\rho = 0.9$) | **15.82** / 31.89 (0.98h) | **12.60 / 17.39** (1.89h) | **10.99 / 15.82** (3.86h) |
| **Direct IMQ** ($\rho = 0.0$) | 56.37 / 82.43 (0.55h) | 24.18 / 47.58 (1.13h) | 17.33 / 35.10 (2.60h) |

> **Amortized IMQ** outperforms TBSM / Energy in grayscale FID at every checkpoint, and reaches **15.82 FID at just 5,000 steps (0.98h)** — already beating **Direct IMQ at 20,000 steps (2.60h, 17.33 FID)** in 62% less wall-clock time.

<p align="center">
  <img src="./docs/assets/mnist-matched-20000.png" width="96%" alt="Matched-latent 1-NFE MNIST digits at step 20,000 across TBSM / Energy, Amortized IMQ, and Direct IMQ.">
</p>
<p align="center">
  <img src="./docs/assets/mnist-fid-curves.png" width="96%" alt="MNIST FID-10K learning curves (grayscale and raw RGB) across 5k, 10k, and 20k updates.">
</p>

### 4. ImageNet-256 (1-NFE, 100k Updates) & CIFAR-10 Pilots
- **ImageNet-256** (pretrained SiT-L/2 / DiT-L/2 latent backbone, frozen SigLIP-2, both arms $\rho = 0.9$): **Analytic IMQ (`sigreg_imq`) achieves 1-NFE FID-50K `5.339`** vs. **TBSM / Energy `5.347`** (`experiments/results/imagenet_sit_l_siglip256_fid50k.json`) at $O(Bd)$ field cost.
- **CIFAR-10 Pilots**: Scratch identity-space 3k runs yield pixel SW2 `0.1105` (Amortized IMQ) vs. `0.1129` (Direct IMQ) without semantic visual structure, confirming the role of frozen semantic encoders; a pretrained 55.7M EDM + frozen ResNet-18 pipeline was verified on Apple MPS (~0.53 s/step at batch 2) and documented for GPU scaling.

<p align="center">
  <img src="./docs/assets/preliminary-step90k.png" width="96%" alt="1-NFE ImageNet-256 samples from Analytic IMQ at step 90,000.">
</p>

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`report/`](./report/) | LaTeX source ([`main.tex`](./report/main.tex), CVPR template), bibliography ([`references.bib`](./report/references.bib)), figure script ([`make_figures.py`](./report/make_figures.py)), and compiled 8-page report ([`main.pdf`](./report/main.pdf)). |
| [`docs/`](./docs/) | Static GitHub Pages results webpage ([`index.html`](./docs/index.html), [`style.css`](./docs/style.css), curated figures, and synced [`final-report.pdf`](./docs/assets/final-report.pdf)). |
| [`DATASETS_AND_BENCHMARKS.md`](./DATASETS_AND_BENCHMARKS.md) | Complete specification of all 4 benchmarks, preprocessing, SHA-256 checksums, and evaluation protocols. |
| [`experiments/`](./experiments/) | Controlled experiment suites: Two Moons (`two_moons_tbsm.py`, `two_moons_diffusion.py`, `eval_two_moons_steps.py`), MNIST (`run_mnist_resnet_pair.py`, `continue_mnist_resnet.py`, `evaluate_mnist_fid.py`), CIFAR-10 (`experiments/cifar/`), ImageNet (`imagenet_tbsm.py`, `configs/imagenet_sit_l_siglip256/`), numerical/device tests (`test_sigreg_imq.py`, `test_local_device.py`), and structured metrics (`experiments/results/`). |
| [`minimal/`](./minimal/) | Lightweight single-device training framework (extended with `IMQGaussianField`, RMS calibration, and Apple MPS support via [`tbsm_runtime.py`](./tbsm_runtime.py)). |
| [`imgnet/`](./imgnet/) | ImageNet-1K latent/pixel training and evaluation framework, extended with [`imgnet/methods/sigreg.py`](./imgnet/methods/sigreg.py), [`imgnet/methods/fd_loss.py`](./imgnet/methods/fd_loss.py), and SiT backbone integration. |

---

## Quick Start & Reproduction

### 1. Environment Setup (macOS Apple Silicon / CPU)

```bash
uv venv --python 3.11 --prompt tbsm .venv/tbsm
uv pip install --python .venv/tbsm/bin/python -r requirements-macos.lock.txt
source .venv/tbsm/bin/activate
```

For multi-GPU Linux ImageNet-1K environments, see [`imgnet/README.md`](./imgnet/README.md) and [`experiments/configs/imagenet_sit_l_siglip256/README.md`](./experiments/configs/imagenet_sit_l_siglip256/README.md).

### 2. Numerical & Device Verification

```bash
# Double-precision CF/Bessel/LOO identities (errors <= 3.33e-16)
python experiments/two_moons_tbsm.py --check

# Analytic IMQ field & gradient unit tests (7 tests)
python experiments/test_sigreg_imq.py

# Local runtime, RNG replay, and generator/tracker gradient isolation (5 tests)
python experiments/test_local_device.py --device mps   # or --device cpu
```

### 3. Run Benchmarks

```bash
# Two Moons suite (1-step, mixed-noise 2-step, and outlier force probe)
python experiments/run_two_moons_suite.py

# MNIST controlled 3-arm ResNet-18 comparison & FID-10K evaluation (RGB + grayscale)
python experiments/run_mnist_resnet_pair.py --steps 10000 --device mps
python experiments/continue_mnist_resnet.py --target-steps 20000 --device mps
python experiments/evaluate_mnist_fid.py --help   # supports --grayscale

# Rebuild all 5 figures & recompile the report PDF
python report/make_figures.py
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Full step-by-step commands for every benchmark (including CIFAR-10 and ImageNet-256) are documented in [`experiments/COURSE_PROJECT.md`](./experiments/COURSE_PROJECT.md) and [`DATASETS_AND_BENCHMARKS.md`](./DATASETS_AND_BENCHMARKS.md).

---

## Acknowledgments & Citation

This course project builds on the official **TBSM: Three-Body Scattering for Generative Modeling** codebase and assets ([arXiv:2607.18198](https://arxiv.org/abs/2607.18198), [Hugging Face `sp12138sp/TBSM`](https://huggingface.co/sp12138sp/TBSM)). Please cite the original TBSM paper:

```bibtex
@article{sun2026three,
  title   = {Three-Body Scattering for Generative Modeling},
  author  = {Sun, Peng and Cheng, Zhenglin and Liu, Deyuan and Xie, Jun and Shang, Xinyi and Lin, Tao},
  journal = {arXiv preprint arXiv:2607.18198},
  year    = {2026}
}
```

And if you reference this course project:

```bibtex
@misc{zhou2026cfimq,
  author       = {Zhixuan Zhou},
  title        = {One-Step Generation via Characteristic-Function Distribution Matching:
                  Analytic {IMQ} Kernels and Amortized Field Supervision},
  howpublished = {COMP 690 Final Project Report},
  year         = {2026},
  url          = {https://github.com/taka2223/TBSM}
}
```

## License

Inherits the upstream [Apache License 2.0](./LICENSE) (see [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for inherited third-party components).
