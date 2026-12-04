# Master Experiment Plan: SD3.5-Medium Flow Alignment Benchmark
## Multi-Stage Empirical Suite (Experiments 0–7), Provenance Architecture, and Gating Protocol

**Author:** Documentation & Mathematical Foundations Specialist  
**Target Architecture:** Stable Diffusion 3.5-Medium (2.5B MMDiT Backbone, 16 Latent Channels)  
**Execution Environment:** Kaggle Tesla T4 (16GB VRAM) & Remote Compute Infrastructure  
**Date:** November 2026  
**Status:** Authoritative Benchmark Master Plan  

---

## Table of Contents
1. [Executive Summary & Research Strategy](#1-executive-summary--research-strategy)
   - 1.1 Research Questions
   - 1.2 Core Method Inventory & Evaluator Roles
2. [Comparison Tracks & Audit Provenance Schema](#2-comparison-tracks--audit-provenance-schema)
   - 2.1 The Three Comparison Tracks (A, B, C)
   - 2.2 Resolution of Historical Code Audit Findings (AUD-01 to AUD-12)
   - 2.3 Cryptographic Provenance Manifest Schema
3. [Phase Gates G0 to G5: Go/No-Go Decision Protocol](#3-phase-gates-g0-to-g5-gono-go-decision-protocol)
4. [Master Evaluation Protocols & Metrics Suite](#4-master-evaluation-protocols--metrics-suite)
   - 4.1 Standardized Sampling Protocol
   - 4.2 Comprehensive Metric Taxonomy
   - 4.3 Clustered Bootstrap Statistics & Paired Hypotheses
5. [Detailed Multi-Stage Experiment Specifications (Exp 0–7)](#5-detailed-multi-stage-experiment-specifications-exp-07)
   - 5.1 Experiment 0: Implementation Validation & Preflight Checks
   - 5.2 Experiment 1: Controlled Preference Alignment on Pick-a-Pic
   - 5.3 Experiment 2: Native vs Controlled Baselines
   - 5.4 Experiment 3: Prompt Fidelity, Compositionality & Diversity
   - 5.5 Experiment 4: TDP Mechanism Dynamics & Ablation
   - 5.6 Experiment 5: SR Teacher vs Student Distillation Analysis
   - 5.7 Experiment 6: ReCT Regularization & Stability Ablation
   - 5.8 Experiment 7: Efficiency, Latency & Pareto Frontier
6. [Kaggle Tesla T4 Operational Discipline](#6-kaggle-tesla-t4-operational-discipline)
   - 6.1 Chunked Execution Protocol (< 25 Minutes)
   - 6.2 Decoupled Memory Lifecycle: Generate $\to$ Unload $\to$ Evaluate
7. [Deliverable Artifact Index & Schema](#7-deliverable-artifact-index--schema)

---

## 1. Executive Summary & Research Strategy

This document establishes the master empirical plan for evaluating and comparing continuous flow preference alignment techniques on **Stable Diffusion 3.5-Medium (SD3.5-M)**. Prior downscaled benchmarks on SD1.5 were fundamentally confounded by curved DDPM diffusion trajectories, unverified baseline adaptations, lack of validation checkpoint selection, and data leakage. 

This master plan redesigns the entire evaluation pipeline from the ground up on native continuous Rectified Flow transformers, specifying a multi-stage suite spanning **Experiments 0 through 7**.

### 1.1 Research Questions
1. **RQ1 (Preference Alignment):** Does each proposed method (TDP-Flow, SR-Flow R1/R2, ReCT-Flow) achieve statistically significant preference gains over the frozen unaligned SD3.5-Medium Base on held-out evaluation metrics?
2. **RQ2 (Baseline Comparison):** How do the proposed methods compare against verified modern flow baselines (Flow-DPO, Flow-GRPO, DGPO) under matched parameter and compute budgets?
3. **RQ3 (Generalization & Quality Retention):** Do preference improvements come at the expense of prompt compositionality (GenEval), image aesthetics, or generative diversity (LPIPS)?
4. **RQ4 (Internal Mechanism Validation):** Do internal components—such as TDP's learned velocity drift, SR-Flow's lookahead gradient guidance, and ReCT-Flow's residual IPW estimator—behave according to their mathematical derivations?
5. **RQ5 (Pareto Efficiency):** What training GPU-hours and test-time latency trade-offs are required to achieve Pareto-optimal preference alignment?

### 1.2 Core Method Inventory & Evaluator Roles

| Method | Role | Primary Mechanism | Parameter Overhead | Feedback Source |
|:---|:---|:---|:---:|:---|
| **Base SD3.5-M** | Locked Reference | Unaligned Rectified Flow backbone | 0 (Frozen) | None |
| **Flow-DPO** | External Baseline | Offline pairwise velocity tracking error | 15.9M (LoRA $r=32$) | Offline Human Pairs (Pick-a-Pic v2) |
| **Flow-GRPO** | External Baseline | Online SDE rollouts & group advantages | 15.9M (LoRA $r=32$) | Online PickScore Model |
| **DGPO** | External Baseline | Deterministic ODE group preference | 15.9M (LoRA $r=32$) | Online PickScore Model |
| **TDP-Flow** | Proposed Method | Trajectory velocity drift sidecar | 5.0M (SidecarSD3V4) | Offline Human Pairs (Pick-a-Pic v2) |
| **SR-Flow R1** | Proposed Method | Test-time optimal control lookahead VJP | 0 (Training-Free) | Online PickScore / Aesthetic |
| **SR-Flow R2** | Proposed Method | Distilled dual-latent cross-attn sidecar | 1.23M (AmortizedSidecar) | Distilled R1 Trajectories |
| **ReCT-Flow** | Proposed Method | Bernoulli IPW residual policy gradient | 15.9M (LoRA $r=32$) | Online PickScore Model |

---

## 2. Comparison Tracks & Audit Provenance Schema

### 2.1 The Three Comparison Tracks (A, B, C)

To prevent misleading claims arising from mismatched architectures, datasets, or compute budgets, all benchmark results are strictly segregated into three non-overlapping tracks:

```
                         [ Empirical Evaluation Tracks ]
                                       │
     ┌─────────────────────────────────┼─────────────────────────────────┐
     ▼                                 ▼                                 ▼
[ Track A: Official Checkpoints ]  [ Track B: Controlled Reproduction ] [ Track C: Controlled Feedback ]
• Author-published weights         • Same SD3.5-M backbone            • Isolates feedback source
• Original paper recipes           • Same training prompt split       • Offline Human Preference (DPO)
• Native samplers / 50 steps       • Standardized LoRA (r=32)         • Online Reward Queries (ReCT, GRPO)
• Distinct hardware / budget       • Matched GPU-hour budget          • AI-Feedback DPO parity
• Separate standalone table        • Primary comparative benchmark    • Explicit labeling
```

1. **Track A (Official Checkpoints / Native Recipes):** Evaluates author-published model checkpoints (e.g., official Linear-DPO SD3 checkpoints or native Flow-GRPO models) using the authors' published inference parameters (50 steps, native schedulers). Results are isolated in a standalone table; no matched-budget claims are made against Track B models.
2. **Track B (Controlled Reproduction on SD3.5-Medium):** Re-implements or adapts all methods to the identical SD3.5-Medium backbone, using a locked training manifest, identical LoRA rank ($r=32$), identical optimizer, and matched compute budget. This constitutes the primary scientific benchmark.
3. **Track C (Controlled Feedback Source):** Explicitly isolates the impact of feedback modality:
   - *Offline Human Preference:* Pick-a-Pic v2 human judgements.
   - *Online Scalar Reward:* PickScore ViT-H/14 queries.
   - *AI-Feedback DPO:* DPO trained on synthetic pairs generated by the model and ranked by PickScore.

### 2.2 Resolution of Historical Code Audit Findings (AUD-01 to AUD-12)

Prior audits of historical repositories (`Ke_hoach_ReCT_Flow_benchmark_SD35.md`) uncovered 12 severe experimental discrepancies. This plan establishes fail-closed programmatic remedies for every finding:

| Audit ID | Historical Flaw | Impact | Mandatory Benchmark Remediation |
|:---|:---|:---|:---|
| **AUD-01** | Missing checkpoint loader fell back to loading identical DPO UNet across different labels. | Invalidation of baseline distinctions. | **Fail-Closed Loader:** Every model loader verifies checkpoint SHA-256 against registered ledger. Missing weights trigger `BLOCKED`; silent fallback is strictly prohibited. |
| **AUD-02** | Master runner merged stale summary JSONs with newly executed runs. | Mixing incompatible protocols and hardware. | **Immutable Run Identity:** Results are keyed by `run_id = Hash(config, checkpoint, git_commit, timestamp)`. Merging summaries across different `run_id`s is forbidden. |
| **AUD-03** | Image cache checked only file existence, ignoring checkpoint hashes. | Reusing old model images in new evaluations. | **Provenance-Keyed Cache:** Image filenames encode prompt hash, seed, and checkpoint SHA-256: `{prompt_hash}_{seed}_{ckpt_hash[:8]}.png`. |
| **AUD-04** | Paired statistics matched prompt IDs without verifying identical generation seeds. | False paired t-test claims. | **Strict Triplet Pairing:** Statistical harness requires exact match of `(prompt_id, prompt_text_hash, generation_seed)`. Any discrepancy throws `ValueError`. |
| **AUD-05** | Fidelity pipeline created partial `PipelineConfig` without scheduler parameters. | Schedulers silently drifted between runs. | **Atomic Configuration:** Scheduler parameters are immutably bound to `BenchmarkConfig` and verified via preflight assertions before generation starts. |
| **AUD-06** | Efficiency pipeline hardcoded 4-channel latents and custom inference loops. | Latency did not represent SD3.5 (16 channels). | **Unified Inference Harness:** Latency and peak VRAM are measured exclusively through the unified 16-channel SD3.5 pipeline matching evaluation. |
| **AUD-07** | Local Faster R-CNN detector with custom logic labeled as "GenEval". | Misleading comparison to published GenEval. | **Explicit Designation:** Labeled strictly as **`GenEval-style`** with full documentation of custom detector classes and heuristics. |
| **AUD-08** | PNAPO was implemented as a custom sidecar rather than author code. | Misrepresentation of baseline literature. | **Literature Pinning:** PNAPO is classified as `BLOCKED` until official code and checkpoints are pinned and verified. |
| **AUD-09** | Flow-GRPO branch in SD3.5 runner was mapped to Base SD3.5. | Corrupted baseline reporting. | **Unblocked Native Implementation:** Flow-GRPO is implemented with exact SDE sampling and Gaussian log-probabilities per NeurIPS 2025 specification. |
| **AUD-10** | ReCT saved only final weights without optimizer or RNG state, lacking validation selection. | Inability to resume or select optimal epoch. | **Full State Resumption & Early Stopping:** Checkpoints bundle model, optimizer, scaler, RNG states, and validation metric history. Best model selected on validation set. |
| **AUD-11** | Training used tensor resize for PickScore; evaluation used PIL image processor. | Preprocessing mismatch between train and eval. | **Unified Reward Wrapper:** A single, frozen preprocessing module (`reward_wrappers.py`) is shared between training rewards and evaluation harnesses. |
| **AUD-12** | Local LoRA weights labeled as official author checkpoints. | False claim of official baseline performance. | **Strict Provenance Tagging:** Checkpoints without verifiable author release hashes are categorized as Track B reproductions. |

### 2.3 Cryptographic Provenance Manifest Schema

Every experimental run outputs an immutable `provenance_manifest.json` structured as follows:

```json
{
  "run_id": "sd35m_rect_lora_run01_20261124_t4",
  "timestamp_utc": "2026-11-24T05:26:15Z",
  "git_commit": "3a8c1f9e2b4d5e7a",
  "hardware": {
    "device_name": "Tesla T4",
    "total_vram_mb": 16160,
    "cuda_version": "12.2",
    "torch_version": "2.4.0+cu121"
  },
  "backbone": {
    "model_name": "stabilityai/stable-diffusion-3.5-medium",
    "revision": "main",
    "vae_channels": 16,
    "vae_scale": 1.5305,
    "vae_shift": 0.0609,
    "dtype": "bfloat16"
  },
  "method": {
    "name": "ReCT-Flow",
    "track": "Track B (Controlled Reproduction)",
    "checkpoint_path": "checkpoints/rect_flow/best.pt",
    "checkpoint_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "trainable_parameters": 15892480,
    "lora_rank": 32,
    "lora_alpha": 64
  },
  "dataset": {
    "manifest_path": "data/pickapic_sd35_split.json",
    "manifest_sha256": "a1b2c3d4e5f67890...",
    "train_prompts_count": 2000,
    "val_prompts_count": 200,
    "test_prompts_count": 100
  },
  "sampling_protocol": {
    "resolution": [512, 512],
    "steps": 20,
    "cfg_scale": 5.0,
    "shift": 3.0,
    "scheduler": "FlowMatchEulerDiscreteScheduler"
  }
}
```

---

## 3. Phase Gates G0 to G5: Go/No-Go Decision Protocol

The master benchmark enforces six sequential quality gates. Failure at any gate halts pipeline execution with `BLOCKED` or `FAILED`:

```
 [ Gate G0: Audit & Interface Validation ]
                    │  (PASS)
                    ▼
 [ Gate G1: Smoke Test & Numerical Parity ]
                    │  (PASS)
                    ▼
 [ Gate G2: Estimator Pilot & Budget Calibration ]
                    │  (PASS)
                    ▼
 [ Gate G3: Controlled Main Benchmark ]
                    │  (PASS)
                    ▼
 [ Gate G4: Official Checkpoint Evaluation ]
                    │  (PASS)
                    ▼
 [ Gate G5: Multi-Objective Pareto Frontier ]
```

### Detailed Gate Verification Criteria:
- **Gate G0 (Audit & Interface Compliance):**
  - All 12 audit findings (AUD-01 to AUD-12) resolved.
  - Checkpoint registry verifies SHA-256 for all available weights. Missing weights marked `BLOCKED`.
  - Static linting and import checks pass with 0 syntax or dependency errors.
- **Gate G1 (Smoke Test & Numerical Parity):**
  - Single-prompt test execution produces valid images (no NaNs, no infinities, dynamic range $[-1, 1]$).
  - LoRA zero-init check: $\text{MSE}(x_{\text{LoRA}}, x_{\text{Base}}) = 0.0$.
  - TDP/SR sidecar zero-scale check: $\text{MSE}(x_{\alpha=0}, x_{\text{Base}}) = 0.0$.
  - Exact VJP toy test: backpropagating through Euler step $x_{k+1} = x_k + \Delta \sigma_k v_\theta$ produces strictly negative parameter gradients.
- **Gate G2 (Estimator Pilot & Budget Calibration):**
  - Run ReCT-Flow, Flow-DPO, and DGPO on 50 validation prompts for 100 steps.
  - Confirm finite loss values, non-zero gradient norms, and gradient clipping rates $< 15\%$.
  - Measure exact per-iteration GPU-hours and Peak VRAM on Tesla T4 to finalize Experiment 1 training budget.
- **Gate G3 (Controlled Main Benchmark):**
  - All 8 models evaluated on $N=100$ held-out Pick-a-Pic test prompts across 3 training seeds.
  - Paired record verification: 100% match on `(prompt_id, seed, prompt_hash)`.
  - Primary metric HPSv2.1 and bootstrap 95% CIs computed.
- **Gate G4 (Official Checkpoint Evaluation):**
  - Official author weights evaluated under native inference protocols.
  - Formally segregated into Track A comparison tables.
- **Gate G5 (Multi-Objective Pareto Frontier):**
  - Latency, Peak VRAM, GenEval, and LPIPS computed.
  - Pareto dominance frontiers plotted across Preference vs. Latency and Preference vs. Memory.

---

## 4. Master Evaluation Protocols & Metrics Suite

### 4.1 Standardized Sampling Protocol
To isolate algorithmic performance from inference hyperparameters, all Track B evaluations share a locked sampling contract:
- **Image Resolution:** $512 \times 512$ (standard Kaggle T4 benchmark) and $1024 \times 1024$ (full-scale verification subset).
- **Inference Solver:** `FlowMatchEulerDiscreteScheduler` with shifted sigmas ($s=3.0$).
- **Inference Steps:** 20 Euler integration steps ($\Delta \sigma_k < 0$).
- **Classifier-Free Guidance (CFG):** $s_{\text{cfg}} = 5.0$.
- **Precision:** `torch.bfloat16` with SDPA attention (`scaled_dot_product_attention`).
- **Generation Seeds:** Fixed deterministic seed set per prompt: $\text{seed}_i = 42 + i$ for $i \in \{0, \dots, N-1\}$.

### 4.2 Comprehensive Metric Taxonomy

| Category | Metric | Model / Evaluator | Range | Goal | Justification |
|:---|:---|:---|:---:|:---:|:---|
| **Primary Preference** | **HPSv2.1** | `hpsv2` (CLIP ViT-H/14) | $[0, 1]$ | $\uparrow$ | Standard human preference benchmark; completely independent of PickScore training reward. |
| **Secondary Preference** | **ImageReward** | `ImageReward-v1.0` (BLIP-based) | $[-\infty, +\infty]$ | $\uparrow$ | Independent reward model incorporating image-text alignment and visual defects. |
| **Training Parity** | **PickScore v1** | `pickscore-v1` (CLIP ViT-H/14) | $[0, 30]$ | $\uparrow$ | Verifies online reward optimization efficiency (tracks potential reward hacking). |
| **Visual Quality** | **Aesthetic v2** | `laion-aesthetic-v2` (CLIP ViT-L/14) | $[1, 10]$ | $\uparrow$ | Quantifies visual beauty, artistic balance, and color grading. |
| **Semantic Alignment**| **CLIPScore** | `openai/clip-vit-large-patch14` | $[0, 1]$ | $\uparrow$ | Measures prompt-image cosine similarity in CLIP feature space. |
| **Compositionality** | **GenEval-style** | Object detection & heuristic suite | $[0, 1]$ | $\uparrow$ | Evaluates spatial relations, object counting, color binding, and multi-object presence. |
| **Sample Diversity** | **LPIPS Diversity** | `lpips-alexnet` | $[0, 1]$ | $\uparrow$ | Pairwise perceptual distance across 4 random seeds per prompt (detects mode collapse). |
| **Cost & Latency** | **Median / P90 Latency** | Hardware Profiler | Seconds | $\downarrow$ | Wall-clock generation time per image over 60 test runs. |
| **Memory Footprint** | **Peak VRAM** | `torch.cuda.max_memory_allocated` | MB | $\downarrow$ | Maximum GPU memory consumed across sampling and VAE decode. |

### 4.3 Clustered Bootstrap Statistics & Paired Hypotheses

Evaluating model $A$ versus reference model $B$ relies on **clustered bootstrap confidence intervals**:
1. For prompt $c_i$ with prompt-specific seeds, compute paired score difference:
   $$D_i = m\left(G_A(z_i, c_i)\right) - m\left(G_B(z_i, c_i)\right)$$
2. Draw $B = 5,000$ bootstrap resamples with replacement at the **prompt cluster level** (preserving within-prompt seed correlations).
3. Compute 95% empirical bootstrap confidence interval: $[\hat{q}_{0.025}, \hat{q}_{0.975}]$.
4. Statistical significance threshold: A method achieves statistically significant improvement over Base if and only if:
   $$\hat{q}_{0.025}(D) > 0.0 \quad \text{and} \quad p_{\text{sign}} < 0.05$$
5. Report Win / Tie / Loss counts:
   $$\text{Win: } D_i > +0.001, \quad \text{Tie: } |D_i| \le 0.001, \quad \text{Loss: } D_i < -0.001$$

---

## 5. Detailed Multi-Stage Experiment Specifications (Exp 0–7)

### 5.1 Experiment 0: Implementation Validation & Preflight Checks
- **Objective:** Verify mathematical correctness, numerical stability, interface compatibility, and absence of data leakage prior to running compute-heavy benchmarks.
- **Protocol:**
  1. *Sampling Parity Check:* Confirm deterministic generation repeatability under fixed seeds ($\text{MSE} = 0.0$).
  2. *Zero-Init LoRA Invariance:* Verify that unoptimized LoRA adapters with $B=0$ yield exact bitwise parity with Base SD3.5-M.
  3. *Euler Solver Directional Parity:* Confirm that $\Delta \sigma_k < 0$ in the training transition matches the evaluation scheduler.
  4. *Exact VJP Sign Check:* Validate that solver transition backpropagation $\mathcal{L}_{\text{policy}} = -\frac{1}{K}\langle a_k, G \rangle$ produces negative gradients for positive reward ascent.
  5. *Sidecar Scale Zero Check:* Verify TDP and SR-R2 models with scale $\alpha=0.0$ yield exact Base SD3.5 outputs.
  6. *Reward Preprocessing Parity:* Validate that training reward wrappers and evaluation processors produce identical scores on test images.
  7. *Fail-Closed Statistic Checks:* Inject corrupted records (mismatched seeds, modified prompt hashes) and verify that the evaluation harness halts with hard exceptions.
- **Output:** Validation status manifest JSON and preflight check table:
  `| Component | Check Name | Status (READY/PASSED/BLOCKED/FAILED) | Tolerance / Metric |`

### 5.2 Experiment 1: Controlled Preference Alignment on Pick-a-Pic
- **Objective:** Head-to-head comparison of all 8 models on held-out human preference prompts under strictly matched conditions.
- **Models Evaluated:** Base SD3.5-M, Flow-DPO, Flow-GRPO, DGPO, TDP-Flow, SR-Flow R1, SR-Flow R2, ReCT-Flow.
- **Evaluation Dataset:** $N = 100$ disjoint test prompts from Pick-a-Pic v2 across 4 genres:
  - 25 Anime & Illustration prompts
  - 25 Concept Art & Fantasy prompts
  - 25 Oil Paintings & Digital Art prompts
  - 25 Photorealistic & Portrait prompts
- **Seeds:** 3 independent training seeds ($[101, 202, 303]$) and 1 fixed evaluation seed per prompt ($42 + i$).
- **Primary Metrics:** HPSv2.1, ImageReward, PickScore, Aesthetic v2, CLIPScore.
- **Output:** Master benchmark comparison table displaying mean scores, paired $\Delta_{\text{Base}}$, bootstrap 95% CIs, and sign-test p-values.

### 5.3 Experiment 2: Native vs Controlled Baselines
- **Objective:** Separate native author-published checkpoints (Track A) from controlled reproductions on SD3.5-Medium (Track B) to prevent misleading claims regarding compute efficiency.
- **Protocol:**
  - **Track A:** Evaluate official author weights (e.g. Linear-DPO official SD3 checkpoints) under the paper's original inference settings (50 Euler steps, 1024px).
  - **Track B:** Evaluate controlled reproductions on SD3.5-Medium trained on identical Pick-a-Pic manifests.
  - **Track C:** Evaluate AI-Feedback Flow-DPO vs. Human-Feedback Flow-DPO.
- **Output:** Side-by-side comparison tables documenting checkpoint origin, training data volume, trainable parameter count, GPU-hours, and evaluation protocol.

### 5.4 Experiment 3: Prompt Fidelity, Compositionality & Diversity
- **Objective:** Test whether preference optimization induces mode collapse, loss of generative diversity, or catastrophic forgetting of prompt compositional semantics.
- **Compositionality Benchmark (GenEval-style):**
  - 100 GenEval prompts: 25 spatial relations ("a cup on top of a book"), 25 color binding ("a red apple inside a blue bowl"), 25 counting ("three cats on a bench"), 25 complex multi-attribute.
  - Metrics: Per-category accuracy and Macro Average score.
- **Diversity Benchmark (LPIPS):**
  - 50 diverse prompts evaluated with $K=4$ random seeds ($[42, 142, 242, 342]$), producing $\binom{4}{2} = 6$ pairwise comparisons per prompt:
    $$\operatorname{Div}(c) = \frac{1}{6} \sum_{i < j} \operatorname{LPIPS}\left(x_i^{(c)}, x_j^{(c)}\right)$$
- **Pareto Trade-off Analysis:**
  - Scatter plots: HPSv2.1 vs. GenEval Macro Average; HPSv2.1 vs. LPIPS Diversity.
  - Automated alert triggered if high preference correlates with severe degradation in compositionality ($< 0.10$) or diversity ($< 0.65$).

### 5.5 Experiment 4: TDP Mechanism Dynamics & Ablation
- **Objective:** Diagnose Trajectory Drift Prediction (TDP) internal vector field dynamics and identify the causes of historical negative alpha selection ($\alpha^* = -0.25$).
- **Ablation Axes:**
  1. *Steering Scale Sweep:* Evaluate validation HPSv2 and PickScore across $\alpha \in [-1.0, -0.5, -0.25, 0.0, +0.25, +0.5, +1.0, +2.0]$.
  2. *Drift Magnitude Ratio across Timesteps:*
     $$r(\sigma) = \frac{\|g_\phi(x_\sigma, \sigma, c)\|_{\text{RMS}}}{\|v_{\text{base}}(x_\sigma, \sigma, c)\|_{\text{RMS}} + 10^{-4}}$$
  3. *Directional Cosine Alignment:*
     $$\cos(g_\phi, v_{\text{base}}) = \frac{\langle g_\phi, v_{\text{base}} \rangle}{\|g_\phi\|_2 \|v_{\text{base}}\|_2 + 10^{-8}}$$
  4. *Temporal Schedule Envelopes:* Compare `late` ($\sqrt{1-\sigma}$), `middle` ($4\sigma(1-\sigma)$), and `flat` ($1.0$).
  5. *Radial Bounding Function:* Analyze raw unconstrained steering vs. hyperbolic bounded steering ($\kappa = 1.5$).
- **Output:** Timestep ratio curves $r(\sigma)$ and angular alignment plots $\cos(\sigma)$ explaining whether the learned drift reinforces or opposes base model flow.

### 5.6 Experiment 5: SR Teacher vs Student Distillation Analysis
- **Objective:** Decouple SR-Flow performance into teacher guidance capability (SR-R1) and student distillation fidelity (SR-R2).
- **SR-R1 Teacher Guidance Evaluation:**
  - Guidance scale sweep: $\alpha \in [0.25, 0.5, 1.0, 2.0]$.
  - Timestep guidance window: Early stopping window $[u_{\text{low}}, u_{\text{high}}] \in [0.25, 0.90]$ vs. late window $[0.10, 0.60]$.
  - Mode A (Exact VJP) vs. Mode B (Tangent Lookahead): Measure directional cosine alignment and latency gap.
  - Lookahead quality: Compare one-step clean lookahead $\widehat{x}_{\text{data}}$ against terminal integration state $x_0$.
- **SR-R2 Student Distillation Evaluation:**
  - Distillation objective ablation: Compare unregularized MSE vs. guarded cosine + normalized RMS-MSE.
  - Teacher-student alignment on held-out trajectories: Compute cosine similarity $\text{CosSim}(s_\phi, g_{\text{teacher}})$ and norm ratio $\frac{\|s_\phi\|}{\|g_{\text{teacher}}\|}$ across timesteps $\sigma \in [1.0, 0.0]$.
  - Conditioning ablation: Compare pooled text projection vs. full sequence cross-attention (`SRSpatialCrossAttn`).
- **Output:** Teacher-student cosine alignment curves across trajectory timesteps.

### 5.7 Experiment 6: ReCT Regularization & Stability Ablation
- **Objective:** Validate the theoretical unbiasedness, variance properties, and computational efficiency of the Residual-Corrected Terminal-Reward estimator.
- **Model Variants at Matched Compute Budget:**
  1. *Short-only Estimator ($G_L$):* Evaluates action gradients only on one-step clean lookahead $\widehat{x}_{\text{data}}$.
  2. *Full-only Estimator ($G_H$):* Evaluates action gradients via full Monte Carlo rollouts across remaining Euler steps.
  3. *Residual-Corrected ReCT ($G_{\text{ReCT}}$):*
     $$G_{\text{ReCT}} = G_L + \frac{B}{p}(G_H - G_L), \quad B \sim \operatorname{Bernoulli}(p)$$
- **Hyperparameter Sensitivity Sweeps:**
  - Perturbation step size: $\delta \in [0.01, 0.05, 0.10, 0.20]$.
  - Correction probability: $p_{\text{full}} \in [0.10, 0.25, 0.50, 1.00]$.
  - Number of perturbation directions: $M \in \{1, 2, 4\}$.
- **Diagnostics:**
  - Empirical gradient variance: $\operatorname{Var}(G_{\text{ReCT}})$ vs. $\operatorname{Var}(G_H)$ and $\operatorname{Var}(G_L)$.
  - Gradient norm clipping percentage: Monitor percentage of updates clipped at $M_{\text{clip}} = 1.0$.
  - Matched Budget Comparison: Compare all variants at identical total GPU-hours and reward queries ($N_{\text{reward}}$), rather than raw optimization steps.

### 5.8 Experiment 7: Efficiency, Latency & Pareto Frontier
- **Objective:** Quantify training compute and test-time latency trade-offs to identify the multi-objective Pareto frontier.
- **Training Cost Profiling:**
  - Total GPU-hours per 1,000 optimization steps on Tesla T4.
  - Peak training VRAM allocation (MB).
  - Trainable parameters: LoRA (15.9M) vs. Sidecar (1.23M–5.0M) vs. Full Backbone (2.5B).
  - Total reward model forward passes during training ($N_{\text{reward}}$).
  - Neural function evaluations (NFE) per parameter update.
- **Inference Cost Profiling:**
  - Per-image generation latency: Median and 90th percentile (seconds) over 60 runs (20 test prompts $\times 3$ repeats with 5 warmup prompts).
  - Peak inference VRAM (MB) across sampling and VAE decode.
  - Parameter overhead percentage relative to Base SD3.5-M.
- **Multi-Objective Pareto Analysis:**
  - **Pareto Curve 1:** Primary Preference (HPSv2.1, $\uparrow$) vs. Inference Latency (Seconds, $\downarrow$).
  - **Pareto Curve 2:** Primary Preference (HPSv2.1, $\uparrow$) vs. Peak Inference VRAM (MB, $\downarrow$).
  - **Pareto Curve 3:** Primary Preference (HPSv2.1, $\uparrow$) vs. Training GPU-Hours ($\downarrow$).

---

## 6. Kaggle Tesla T4 Operational Discipline

### 6.1 Chunked Execution Protocol (< 25 Minutes)

Platform watchdog rules on Kaggle terminate unattended kernels after 30 minutes of continuous high memory load or during network drops. All benchmark execution is divided into **autonomous chunks bounded to $< 25$ minutes**:

```python
# Kaggle Session Watchdog Pattern
import time, sys
SESSION_START_TIME = time.time()
MAX_CHUNK_DURATION_SEC = 22 * 60 # 22 Minutes (Safe margin)

def check_session_budget(step_idx: int):
    elapsed = time.time() - SESSION_START_TIME
    if elapsed > MAX_CHUNK_DURATION_SEC:
        print(f"[WATCHDOG] Session chunk threshold reached ({elapsed/60:.1f} min). Committing checkpoint and exiting safely.")
        save_persistent_checkpoint(step_idx)
        sys.exit(0) # Triggers safe container state commit
```

- Intermediate image batches, model weights, and JSON metrics are immediately flushed to `/kaggle/working/checkpoints/` after every batch.
- Resumption logic detects existing partial manifests, automatically resuming execution from step $N_{\text{saved}} + 1$.

### 6.2 Decoupled Memory Lifecycle: Generate $\to$ Unload $\to$ Evaluate

To ensure peak memory never exceeds the 16,160 MB Tesla T4 physical limit:
1. **Phase 1: Generation:**
   - Load MMDiT + LoRA/Sidecar in `torch.bfloat16` with SDPA attention.
   - Text encoders are NOT loaded; text embeddings are streamed from pre-cached files.
   - Generate all candidate latents and decode via VAE.
   - Save decoded PNG images to disk.
   - **Full VRAM Unload:** Delete generative models and clear CUDA cache:
     ```python
     del model, scheduler, vae
     gc.collect()
     torch.cuda.empty_cache()
     ```
2. **Phase 2: Metric Evaluation:**
   - Load reward evaluators sequentially:
     - Load PickScore $\to$ Score all images $\to$ Unload PickScore.
     - Load HPSv2 $\to$ Score all images $\to$ Unload HPSv2.
     - Load ImageReward $\to$ Score all images $\to$ Unload ImageReward.
     - Load Aesthetic Predictor $\to$ Score all images $\to$ Unload Aesthetic.
     - Load CLIP ViT-L/14 $\to$ Score all images $\to$ Unload CLIP.
3. **Phase 3: Statistical Synthesis:**
   - Execute bootstrap confidence interval scripts and plot Pareto curves on CPU in pure FP64.

---

## 7. Deliverable Artifact Index & Schema

All outputs generated across Experiments 0 through 7 conform to a standardized filesystem hierarchy:

```
results/sd35m_benchmark/
├── manifests/
│   ├── provenance_manifest.json          # Complete environmental and code hashes
│   ├── preflight_status_table.json       # Experiment 0 pass/fail results
│   └── split_manifest.json               # Train/Val/Test prompt text and seeds
├── metrics/
│   ├── exp1_controlled_alignment.json    # Exp 1 raw scores per sample
│   ├── exp2_native_vs_controlled.json    # Exp 2 Track A/B/C comparisons
│   ├── exp3_geneval_diversity.json       # Exp 3 GenEval and LPIPS scores
│   ├── exp4_tdp_dynamics.json            # Exp 4 velocity ratio and cosine logs
│   ├── exp5_sr_distillation.json         # Exp 5 teacher-student alignment logs
│   ├── exp6_rect_ablations.json          # Exp 6 variance and clipping logs
│   └── exp7_efficiency_profiling.json    # Exp 7 latency and VRAM logs
├── tables/
│   ├── master_summary_table.md           # Master Markdown comparison table
│   └── paired_bootstrap_statistics.md    # Mean differences and 95% CIs
└── figures/
    ├── pareto_hpsv2_vs_latency.png       # Exp 7 2D Pareto scatter curve
    ├── pareto_hpsv2_vs_vram.png          # Exp 7 Peak VRAM trade-off
    ├── tdp_velocity_ratio_curve.png      # Exp 4 timestep drift ratio
    └── rect_gradient_variance.png        # Exp 6 variance comparison
```

---

## 8. Summary of Experimental Protocol Checklist
- [x] Experiment 0 preflight checks must achieve 100% `PASSED` before training starts.
- [x] Every result row must record Method, Track, Backbone, Checkpoint SHA-256, and Evaluator version.
- [x] No merging summaries across different execution runs without cryptographic provenance verification.
- [x] Paired bootstrap statistics must verify exact triplet matches: `(prompt_id, seed, prompt_hash)`.
- [x] All heavy workloads must be structured for Kaggle T4 execution with session chunking $< 25$ minutes.
- [x] Local environment operations are strictly restricted to static analysis, unit testing, and file operations.
