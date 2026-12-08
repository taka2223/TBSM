# Course Project Execution Plan

## One-Step Generation via Characteristic-Function Distribution Matching

### 0. Project Context and Goals

This is a **course project**, not a full-scale research paper submission. Prioritize completing a functional implementation, obtaining meaningful empirical results, and preparing reproducible deliverables.

**Repository:** https://github.com/taka2223/TBSM  
**Local directory:** `~/code/TBSM`  
**Hardware:** MacBook Air M2, 16GB unified memory, PyTorch MPS  
**Primary dataset:** CIFAR-10  
**Additional experiments:** Two Moons and existing ImageNet-256 results

The project investigates one-step generation using distribution matching, specifically:

1. **Analytic IMQ Kernel:** Replace stochastic characteristic-function frequency integration with an analytic kernel approximation.
2. **Amortized Field Regression:** Train an auxiliary network to approximate the expected distribution-matching update field, reducing stochastic supervision noise.

The objective is to evaluate whether these ideas produce reasonable one-step generators and whether field amortization provides practical benefits.

**Important constraints:**

- Do not attempt SOTA performance.
- Do not reproduce every baseline from the original proposal.
- Do not run additional ImageNet experiments unless explicitly requested.
- Do not spend substantial time on theoretical extensions.
- Prioritize working experiments and interpretable results over exhaustive optimization.
- Use existing repository implementations whenever practical.
- Keep implementation modular but avoid unnecessary engineering complexity.

---

## 1. Final Experimental Scope

| Dataset | Purpose | Methods | Priority |
|---|---|---|---|
| Two Moons | Validate analytic IMQ and field amortization | Energy, Direct IMQ, Amortized IMQ | P0 |
| CIFAR-10 | Main one-step image generation experiment | Direct IMQ, Amortized IMQ | P0 |
| CIFAR-10 | Additional reference baseline | TBSM / Energy | P1 |
| ImageNet-256 | Large-scale feasibility demonstration | Existing TBSM and IMQ results | P0 — reporting only |

Do not add MNIST or further ImageNet baselines.

The main comparison is:

- **Direct IMQ:** Analytic IMQ kernel with direct stochastic field updates.
- **Amortized IMQ:** Analytic IMQ kernel with a learned field tracker.
- **TBSM / Energy:** Existing energy-distance-based method, where convenient.

The most important comparison is **Direct IMQ vs. Amortized IMQ**.

---

## 2. Existing Repository Inspection

Before implementing anything:

1. Inspect `minimal/`, `experiments/`, and `imgnet/`.
2. Identify reusable TBSM generator, tracker, scattering-field, and training components.
3. Inspect existing Two Moons implementations, especially:
   - `experiments/two_moons_tbsm.py`
   - `experiments/run_two_moons_suite.py`
4. Inspect existing ImageNet experiment code and results.
5. Check available checkpoints, result logs, and experiment configurations.
6. Preserve all existing work.

Do not overwrite previous experiment results.

Use the existing implementation conventions wherever reasonable.

### Local environment

Use an isolated Python environment with:

- Python 3.11
- PyTorch with MPS support
- torchvision
- NumPy
- SciPy
- Matplotlib
- PyYAML
- tqdm
- einops
- Optional: torchmetrics / torch-fidelity for FID

Adapt CUDA-specific code for MPS where required.

Device selection:

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
```

Prefer FP32 on MPS initially.

---

## 3. Methodology

### 3.1 One-Step Generator

The generator maps Gaussian noise to data:

\[
x=G_\theta(z),\qquad z\sim\mathcal N(0,I).
\]

For conditional CIFAR-10 generation:

\[
x=G_\theta(z,c)
\]

where \(c\) is a class label.

Sampling requires a single generator forward pass.

### 3.2 Distribution-Matching Field

Define the discrepancy between generated distribution \(P_\theta\) and real distribution \(Q\) through kernel interactions.

The target update field is:

\[
v^*(x)=
\mathbb E_{y\sim Q}[\nabla_x k(x,y)]
-
\mathbb E_{x'\sim P_\theta}[\nabla_x k(x,x')].
\]

The first term provides attraction toward real samples; the second provides repulsion from generated samples.

A stochastic estimate is:

\[
\hat v(x)=
\nabla_x k(x,y)-\nabla_x k(x,x').
\]

Use independent reference samples where appropriate.

### 3.3 Analytic IMQ Kernel

Use:

\[
k_{\mathrm{IMQ}}(x,y)=
\left(1+\frac{\|x-y\|^2}{c^2}\right)^{-1/2}.
\]

Its gradient is:

\[
\nabla_x k_{\mathrm{IMQ}}(x,y)=
-\frac{x-y}{c^2}
\left(1+\frac{\|x-y\|^2}{c^2}\right)^{-3/2}.
\]

The bandwidth \(c\) should be calibrated using initial representation distances rather than an arbitrary raw pixel-space constant.

Implement the analytic gradient explicitly.

Check the sign of attraction and repulsion in a simple synthetic test.

### 3.4 Amortized Field Regression

Train a tracker \(v_\psi(x)\) to predict the expected sampled field.

Tracker loss:

\[
\mathcal L_T=
\mathbb E\|v_\psi(\operatorname{sg}[x])
-\operatorname{sg}[\hat v(x)]\|^2.
\]

Use a mixed update field:

\[
v_{\mathrm{mix}}=
(1-\rho)\hat v+\rho v_\psi(x).
\]

Initial setting:

\[
\rho=0.8.
\]

Construct the detached target:

\[
x_{\mathrm{target}}=
\operatorname{sg}[x+\eta v_{\mathrm{mix}}].
\]

Train the generator toward this target using a squared-error objective.

When operating in a representation space \(\phi(x)\), construct targets in feature space and propagate gradients through the frozen feature encoder into the generator.

**Implementation notes:**

- Freeze sampled interaction targets during generator updates.
- Do not backpropagate generator loss through the tracker.
- Train the tracker using detached generated features and sampled fields.
- Compute tracker and generator objectives consistently with the existing TBSM training procedure.
- Keep IMQ field magnitude reasonably calibrated relative to the energy baseline.
- Use separate generator and tracker optimizers.

---

## 4. Experiment A — Two Moons

### Goal

Validate the analytic IMQ field and examine the basic behavior of amortized field regression.

Reuse the current Two Moons experiment infrastructure.

### Dataset

- Two Moons
- Gaussian observation noise: \(\sigma=0.05\)
- Generate fresh real samples during training.

### Model Configuration

| Component | Configuration |
|---|---|
| Generator | Residual MLP |
| Generator hidden layers | 3 |
| Generator hidden width | 64 |
| Tracker | MLP |
| Tracker hidden layers | 3 |
| Tracker hidden width | 64 |
| Activation | SiLU |
| Noise dimension | 2 |
| Output dimension | 2 |

### Training Configuration

| Parameter | Value |
|---|---|
| Batch size | 1024 |
| Generator LR | 2e-4 |
| Tracker LR | 1e-3 |
| Optimizer | Adam |
| Training steps | 30,000 maximum |
| LR schedule | Existing cosine schedule |
| Initial seed | 0 |
| IMQ bandwidth | Start from existing SIGReg scale; adjust to data distances |
| Mixing ratio | 0.8 |
| Reference pairs | 1 per query |

### Methods

1. Energy / existing TBSM
2. Direct IMQ
3. Amortized IMQ

Reuse existing Energy and SIGReg implementations where possible.

### Evaluation

Primary:

- Sliced Wasserstein-2
- Generated versus target distribution scatter plots

Secondary:

- Training convergence
- Field estimation error or cosine similarity

For estimating field error, use a high-reference-count Monte Carlo field as an approximate reference.

Do not spend excessive effort computing additional metrics.

### Required Figures

**Figure A1 — Distribution Matching**

Show target distribution and generated distributions for Direct IMQ and Amortized IMQ.

**Figure A2 — Convergence**

Plot sliced Wasserstein distance versus training steps.

Optionally include field estimation error when available.

### Completion Criteria

- Analytic IMQ field is numerically correct.
- Generator training runs successfully.
- Generated distributions can be visualized.
- Direct and amortized methods have comparable quantitative results.

Do not require amortized IMQ to outperform direct IMQ.

---

## 5. Experiment B — CIFAR-10

### Goal

Demonstrate one-step natural-image generation using analytic IMQ distribution matching, and evaluate the practical impact of field amortization.

This is the **main new image experiment**.

### 5.1 Dataset

Use CIFAR-10:

- 50,000 training images
- 32×32 RGB
- 10 classes
- Normalize images to [-1, 1]
- Use standard horizontal flipping if convenient

Use torchvision's CIFAR-10 dataset loader.

### 5.2 Generator

Start with a lightweight CNN / ResNet generator.

Do not use SiT-L or a large diffusion backbone.

| Parameter | Configuration |
|---|---|
| Architecture | Lightweight residual CNN generator |
| Model size | Approximately 2–5M parameters |
| Input noise | `[B, 3, 32, 32]` |
| Output | `[B, 3, 32, 32]` |
| Conditioning | Class embeddings |
| Activation | SiLU |
| Output activation | Tanh |
| Precision | FP32 |
| Device | MPS |

Prefer adapting an existing generator architecture in the repository over writing a new one.

### 5.3 Representation Encoder

Preferred approach:

Use a frozen pretrained image representation network, such as a CIFAR-compatible ResNet-18.

Requirements:

- Frozen parameters
- Deterministic evaluation mode
- Feature extraction suitable for 32×32 images
- Gradients from generated features must propagate back to the generator

Prefer an already available checkpoint. Do not train a separate representation model unless absolutely necessary.

If pretrained feature extraction becomes an engineering bottleneck, initially use identity representation to verify the full training pipeline.

Do not treat identity representation and pretrained representation results as directly comparable without labeling the distinction.

### 5.4 Training Settings

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Generator LR | 2e-4 |
| Tracker LR | 1e-3 |
| Weight decay | 0 |
| Batch size | 64 |
| Gradient accumulation | 1 |
| Precision | FP32 |
| Device | MPS |
| LR schedule | Constant initially; optional cosine decay |
| IMQ bandwidth | Calibrated from feature distances |
| Tracker mixing ratio | 0.8 |
| Reference pairs | 1 |
| Random seed | 0 |

### 5.5 Tracker

Use a lightweight feature-space MLP:

- 3 hidden layers
- Width 256
- SiLU activations
- Output dimension equal to representation feature dimension

Avoid large tracker architectures.

### 5.6 Methods

**Method 1 — Direct IMQ**

Use analytic IMQ kernel interactions directly as generator targets.

No tracker.

**Method 2 — Amortized IMQ**

Use the same generator and IMQ kernel, adding a trainable tracker.

Set \(\rho=0.8\).

**Method 3 — TBSM / Energy (Optional)**

Reuse the existing energy-distance baseline with the same generator and representation settings where practical.

Do not delay the core experiments to implement this third method.

### 5.7 Training Schedule

Use staged execution rather than launching full runs immediately.

| Stage | Steps | Purpose |
|---|---:|---|
| Smoke test | 200–500 | Verify training and gradients |
| Pilot | 3,000–5,000 | Check initial learning |
| Main run | 20,000–30,000 | Obtain comparison results |
| Optional extension | Up to 50,000–60,000 | Improve quality if still learning |

Recommended execution:

1. Direct IMQ smoke test.
2. Amortized IMQ smoke test.
3. Short pilot for both.
4. Main training for both methods.
5. Optional TBSM baseline if resources permit.

Do not automatically execute long training runs before confirming the pilot works.

### 5.8 Mac Performance Considerations

Hardware: MacBook Air M2, 16GB memory, fanless.

Implement:

- Adjustable batch size
- MPS device support
- Periodic checkpoint saving
- Training resumption
- Lightweight logging
- Optional CPU fallback

Benchmark 200 warmup/training steps and report:

- Seconds per step
- Peak memory if available
- Approximate remaining training cost

If training is unexpectedly slow, reduce model width or batch size before making the pipeline more complex.

### 5.9 Evaluation

Primary metric:

- FID-10K

Optional final metric:

- FID-50K

Use the same FID implementation and real-data statistics across methods.

Save:

- Fixed-noise sample grids
- Training loss curves
- FID curves
- Model checkpoints
- Configuration files

Suggested intervals:

| Output | Interval |
|---|---|
| Logging | Every 100 steps |
| Sample grids | Every 2,000 steps |
| Checkpoint | Every 5,000 steps |
| FID-10K | Every 10,000 steps, subject to evaluation cost |

Use fixed noise and labels for qualitative comparisons.

### Required Results

**Figure B1 — CIFAR Sample Grids**

Compare Direct IMQ and Amortized IMQ using matching noise seeds and class labels.

**Figure B2 — Training Progress**

Show training curves, and FID over time if available.

**Table B1 — CIFAR Results**

| Method | Steps | FID-10K ↓ | Training Time |
|---|---:|---:|---:|
| Direct IMQ | TBD | TBD | TBD |
| Amortized IMQ | TBD | TBD | TBD |
| TBSM (optional) | TBD | TBD | TBD |

Do not fabricate or extrapolate missing results.

If generation quality is poor, analyze the observed failure rather than endlessly tuning hyperparameters.

---

## 6. Experiment C — Existing ImageNet-256 Results

### Goal

Demonstrate that analytic IMQ distribution matching can be used in a larger pretrained image-generation pipeline.

**No new training is required.**

Inspect and consolidate existing ImageNet experiments from the repository or locally available result files.

Relevant methods:

- TBSM
- IMQ

### Required Information

Extract where available:

- Generator architecture and initialization
- Dataset and representation encoder
- Number of training steps
- Sampling NFE
- FID
- Training GPU hours
- Sample images

### Required Table

| Method | NFE | FID ↓ | Steps | GPU Hours |
|---|---:|---:|---:|---:|
| TBSM | 1 | TBD | TBD | TBD |
| IMQ | 1 | TBD | TBD | TBD |

### Required Figure

Show representative ImageNet-256 sample grids for both methods.

If the existing IMQ experiment did not use a tracker, describe it as an analytic-kernel experiment, not evidence for amortization at ImageNet scale.

Do not implement RFL, RDM, iRDM, or other large-scale baselines.

---

## 7. Evaluation Philosophy

This is a course project.

The aim is to demonstrate:

1. The proposed method can be implemented correctly.
2. The method generates meaningful samples.
3. Analytic IMQ matching is computationally practical.
4. Field amortization can be evaluated empirically.
5. The experiments provide useful observations about strengths and limitations.

A method does not need to outperform every baseline.

Do not require statistically significant improvements or exhaustive multi-seed sweeps.

Use consistent settings where practical, but prioritize a complete and interpretable evaluation.

Avoid excessive hyperparameter tuning.

If results are inconclusive, report them transparently.

---

## 8. Code Organization

Keep the existing repository intact.

Suggested additions:

```text
TBSM/
├── minimal/
├── imgnet/
├── experiments/
│   ├── two_moons_tbsm.py
│   ├── run_two_moons_suite.py
│   └── cifar/
│       ├── train.py
│       ├── models.py
│       ├── methods.py
│       ├── kernels.py
│       ├── data.py
│       ├── evaluate.py
│       └── configs/
│           ├── imq_direct.yaml
│           ├── imq_amortized.yaml
│           └── energy.yaml
├── outputs/
└── docs/
    ├── index.html
    └── assets/
```

Reuse existing utilities wherever possible.

Avoid adding unnecessary dependencies or abstractions.

Ensure generated checkpoints, logs, and large datasets are excluded from Git via `.gitignore`.

### Reproducibility

Each completed run should save:

```text
run_name/
├── config.yaml
├── metrics.json
├── samples/
├── checkpoints/
└── training.log
```

Provide simple commands to reproduce experiments.

---

## 9. Final Course Deliverables

### 9.1 Final Report — Maximum 8 Pages

Suggested structure:

1. **Introduction**
   - One-step generation
   - Distribution matching
   - Stochastic field estimation
   - Main contributions

2. **Related Work**
   - MMD and characteristic-function matching
   - Kernel gradient flows
   - TBSM
   - RFL / RDM
   - Diffusion distillation and one-step generation

3. **Approach**
   - Characteristic-function discrepancy
   - Sample-level kernel update field
   - Analytic IMQ approximation
   - Amortized field regression
   - Generator optimization

4. **Experiments & Results**
   - Two Moons
   - CIFAR-10
   - ImageNet-256
   - Quantitative and qualitative findings

5. **Limitations**
   - Tracker lag
   - IMQ bandwidth sensitivity
   - Limited compute
   - Small-scale CIFAR evaluation

6. **Conclusion**
   - Main findings
   - Future directions

7. **LLM Usage**
   - Describe actual assistance with coding, debugging, analysis, and report drafting.

8. **Team Contributions**
   - State individual contributions accurately.

### 9.2 Results Webpage

Use static GitHub Pages.

No React, backend, or inference API is needed.

Suggested sections:

- Project title and abstract
- Method overview
- Two Moons results
- CIFAR-10 results
- ImageNet results
- Limitations
- Code and report links

Use actual experimental figures and tables.

### 9.3 Source Code

Provide:

- Training code
- Configuration files
- Evaluation scripts
- Environment setup
- Reproduction instructions

### 9.4 Dataset & Benchmark

Use public CIFAR-10 and ImageNet-1K data sources.

Document preprocessing and evaluation procedures.

Do not upload large datasets into Git.

### 9.5 Presentation

Prepare approximately 9–11 slides for a 10-minute talk:

- Motivation: 1 min
- Kernel field and method: 3 min
- Two Moons results: 1.5 min
- CIFAR results: 1.5 min
- ImageNet results: 1.5 min
- Limitations and conclusions: 1.5 min

Allow 5 minutes for Q&A.

---

## 10. Execution Priorities

### P0 — Required

- [ ] Inspect repository and existing results
- [ ] Configure MPS-compatible environment
- [ ] Implement analytic IMQ gradient
- [ ] Run Two Moons Direct IMQ
- [ ] Run Two Moons Amortized IMQ
- [ ] Implement CIFAR generator and data pipeline
- [ ] Run CIFAR Direct IMQ
- [ ] Run CIFAR Amortized IMQ
- [ ] Evaluate and export figures
- [ ] Consolidate existing ImageNet results
- [ ] Prepare report, webpage, and source-code instructions

### P1 — Optional

- [ ] CIFAR TBSM baseline
- [ ] Extend promising runs
- [ ] Additional seed
- [ ] FID-50K
- [ ] Additional field-estimation diagnostic

### Explicitly Out of Scope

- New ImageNet training
- ImageNet RFL / RDM reproduction
- Extensive hyperparameter sweeps
- Large teacher distillation pipelines
- New theoretical convergence proofs
- Complex web interfaces
- SOTA benchmarking

---

## 11. Instructions for Codex

Work incrementally and prioritize implementation.

**Phase 1: Repository setup**

Inspect existing code and configure the local environment. Identify and fix MPS compatibility issues.

**Phase 2: Two Moons**

Implement analytic IMQ and amortized IMQ by extending existing toy experiments. Run lightweight validation and generate figures.

**Phase 3: CIFAR-10**

Implement the generator, feature matching, Direct IMQ, and Amortized IMQ. Run smoke tests and short pilot experiments.

**Phase 4: Main experiments**

Train the two main CIFAR methods. Add TBSM only if implementation effort remains small. Save checkpoints and quantitative results.

**Phase 5: Final artifacts**

Consolidate ImageNet results, export figures and tables, create a static results webpage, and prepare materials for the final report.

### Operational Rules

- Do not overwrite existing code or results unnecessarily.
- Do not push to GitHub automatically.
- Do not launch expensive or very long experiments without checking expected runtime.
- Use existing repository conventions where feasible.
- Prefer simple implementations over complex frameworks.
- Fix clear numerical or implementation bugs, but avoid endless optimization.
- Record completed work and remaining issues after each phase.

### Overall Success Criterion

The project is complete when:

1. Two Moons experiments demonstrate analytic IMQ distribution matching.
2. CIFAR-10 Direct and Amortized IMQ experiments run successfully and produce interpretable results.
3. Existing ImageNet results are organized and documented.
4. Evaluation scripts and qualitative figures are available.
5. All course deliverables can be produced from the resulting code and experiments.

**Do not expand the project scope beyond this plan without an explicit reason.**
