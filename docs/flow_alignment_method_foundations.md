# Mathematical & Algorithmic Foundations of Flow Alignment for SD3.5-Medium
## TDP-Flow, SR-Flow (R1 & R2), and ReCT-Flow

**Author:** Documentation & Mathematical Foundations Specialist  
**Target Architecture:** Stable Diffusion 3.5-Medium (2.5B Parameter Multimodal Diffusion Transformer — MMDiT, 16 Latent Channels)  
**Execution Environment:** Kaggle Tesla T4 (16GB VRAM) & Remote Compute  
**Date:** November 2026  
**Status:** Authoritative Reference Document  

---

## Table of Contents
1. [Executive Summary & Architectural Scope](#1-executive-summary--architectural-scope)
2. [Continuous Flow Matching & SD3.5-Medium Scheduler Dynamics](#2-continuous-flow-matching--sd35-medium-scheduler-dynamics)
   - 2.1 Theoretical Conditional Flow Matching Probability Paths
   - 2.2 Diffusers Reverse-$\sigma$ Convention & Numerical ODE Integration
   - 2.3 Exact Linear Clean Data Lookahead ($\widehat{x}_{\text{data}}$)
   - 2.4 Timestep Shifting ($s=3.0$) and Sequence-Aware Warping
   - 2.5 Classifier-Free Guidance (CFG) in Velocity Space
3. [Method 1: TDP-Flow (Trajectory Preference Direction / Tangent Preference Drift)](#3-method-1-tdp-flow-trajectory-preference-direction--tangent-preference-drift)
   - 3.1 Intuition and Conceptual Formulation
   - 3.2 SidecarSD3V4 Architecture Specification
   - 3.3 Hyperbolic Radial Bounding Function
   - 3.4 Temporal Modulation Envelopes
   - 3.5 Velocity Steered Inference Equation
   - 3.6 Multi-Component Objective & Velocity Preference Loss
   - 3.7 Mathematical Autopsy of Historical Failure Modes
   - 3.8 Complete Algorithmic Pseudocode (Training & Sampling)
4. [Method 2: SR-Flow (Steer-Reward Flow: Regimes 1 & 2)](#4-method-2-sr-flow-steer-reward-flow-regimes-1--2)
   - 4.1 Regime 1 v2: Training-Free Test-Time Optimal Control
     * 4.1.1 Mode A (Exact VJP) vs. Mode B (Tangent Lookahead)
     * 4.1.2 Clean Lookahead Formulation in Reverse-$\sigma$
     * 4.1.3 Early Stopping Cosine Envelope Schedule
     * 4.1.4 Scale-Before-Bound Hyperbolic Radial Bounding with RMS Restoration
   - 4.2 Regime 2 v2: Amortized Dual-Latent Distillation Sidecar
     * 4.2.1 Architecture Specification (`AmortizedRewardSidecar`)
     * 4.2.2 Balanced $\mathcal{O}(1)$ Distillation Loss Objective
     * 4.2.3 Latent Feature Normalization & Velocity Composition
   - 4.3 Complete Algorithmic Pseudocode (R1 Guidance & R2 Distillation)
5. [Method 3: ReCT-Flow (Residual-Corrected Terminal-Reward Gradients)](#5-method-3-rect-flow-residual-corrected-terminal-reward-gradients)
   - 5.1 Intuition and Reformulation of Terminal Reward Gradients
   - 5.2 Action Definition & Isotropic Gaussian Perturbation
   - 5.3 Antithetic Finite-Difference Estimators ($G_L, G_H$)
   - 5.4 Bernoulli Inverse Propensity Weighting (IPW) Residual Correction
   - 5.5 Conditional Unbiasedness Theorem & Proof
   - 5.6 Variance Properties & Regularization Dynamics
   - 5.7 Solver Transition Vector-Jacobian Product (VJP) Policy Loss
   - 5.8 Complete Algorithmic Pseudocode (Training & Sampling)
6. [Cross-Method Mathematical Synthesis & Comparison Matrix](#6-cross-method-mathematical-synthesis--comparison-matrix)

---

## 1. Executive Summary & Architectural Scope

Preference alignment for continuous generative flows has emerged as the critical frontier beyond classical discrete diffusion models (such as Stable Diffusion 1.5/2.1). In diffusion models, transitions follow curved Ito Stochastic Differential Equations (SDEs) where the denoiser predicts either injected Gaussian noise $\epsilon$ or the clean signal $x_0$ via Tweedie's formula. In contrast, **Stable Diffusion 3.5-Medium (SD3.5-M)** implements **Rectified Flow Matching (CFM)**, which parameterizes straight-line probability trajectories between standard Gaussian noise and complex image distributions driven by continuous vector fields.

This foundational document defines the exact mathematical, architectural, and algorithmic specifications for four proposed flow alignment methods adapted to SD3.5-Medium:
1. **TDP-Flow (Trajectory Drift Prediction):** Auxiliary lightweight sidecar networks trained on static preference margins to predict velocity drift vectors.
2. **SR-Flow R1 v2 (Steer-Reward Flow — Regime 1):** Training-free, test-time optimal control utilizing exact or tangent lookahead Vector-Jacobian Products (VJPs) under an early-stopping schedule.
3. **SR-Flow R2 v2 (Steer-Reward Flow — Regime 2):** Amortized distillation that compresses the heavy R1 trajectory guidance into an ultra-lean (~1.23M parameter) dual-latent cross-attention sidecar using a balanced $\mathcal{O}(1)$ guarded loss.
4. **ReCT-Flow (Residual-Corrected Terminal-Reward Flow):** Reinforcement learning policy gradient optimization using antithetic finite-difference action perturbations and Bernoulli inverse-propensity-weighted residual corrections, backpropagating through the discrete solver step without unrolling the full ODE chain.

### Core Architectural Contracts for SD3.5-Medium
- **Backbone:** 2.5 Billion parameter Multimodal Diffusion Transformer (MMDiT), consisting of 24 `JointTransformerBlock` layers (joint image-text attention) followed by 14 `SingleTransformerBlock` layers (unified sequence attention) with RMSNorm and QK-Normalization.
- **Latent Dimension:** 16 latent channels with $8\times$ spatial downsampling. For $512 \times 512$ image generation, latent shape is $(B, 16, 64, 64)$; for $1024 \times 1024$, latent shape is $(B, 16, 128, 128)$.
- **Text Conditioning:** Dual CLIP encoders (CLIP ViT-L/14, 768-dim pooled + sequence; OpenCLIP bigG/14, 1280-dim pooled + sequence) paired with Google T5-XXL FP16 (4096-dim sequence).
- **Autoencoder (VAE):** 16-channel continuous autoencoder with scaling factor $\lambda_{\text{scale}} = 1.5305$ and shift factor $\lambda_{\text{shift}} = 0.0609$.

---

## 2. Continuous Flow Matching & SD3.5-Medium Scheduler Dynamics

### 2.1 Theoretical Conditional Flow Matching Probability Paths

In theoretical continuous-time Flow Matching (Lipman et al., 2023; Albergo & Vanden-Eijnden, 2023; Liu et al., 2022), let $x_0 \sim p_0 = \mathcal{N}(0, \mathbf{I}_D)$ denote standard Gaussian prior noise, and let $x_1 \sim p_{\text{data}}$ denote clean data in latent space $\mathbb{R}^D$.
The forward conditional probability path $p_t(x \mid x_0, x_1)$ parameterizes a straight line connecting $x_0$ at $t=0$ to $x_1$ at $t=1$:
$$\psi_t(x_0) = (1 - t) x_0 + t x_1, \quad t \in [0, 1]$$

Differentiating $\psi_t$ with respect to continuous time $t$ yields the constant conditional target velocity field:
$$u_t(\psi_t(x_0) \mid x_0, x_1) = \frac{d}{dt}\psi_t(x_0) = x_1 - x_0$$

A neural vector field $v_\theta(x_t, t, c)$ conditioned on text context $c$ is trained by minimizing the continuous Flow Matching regression objective:
$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0, 1), x_0 \sim \mathcal{N}(0, \mathbf{I}), x_1 \sim p_{\text{data}}, c} \left[ \left\| v_\theta(x_t, t, c) - (x_1 - x_0) \right\|_2^2 \right]$$

### 2.2 Diffusers Reverse-$\sigma$ Convention & Numerical ODE Integration

In Hugging Face Diffusers and the official SD3.5 implementation (`FlowMatchEulerDiscreteScheduler`), the continuous trajectory is parameterized in terms of **noise standard deviation $\sigma \in [0, 1]$ running in reverse time**:
- At step $k=0$: $\sigma_0 = 1.0$, corresponding to pure standard Gaussian noise $x_{\text{noise}} \sim \mathcal{N}(0, \mathbf{I}_D)$.
- At terminal step $k=K$: $\sigma_K = 0.0$, corresponding to clean latent data $x_{\text{data}} \sim p_{\text{data}}$.

The linear probability path interpolation at noise level $\sigma$ is defined as:
$$x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}$$

Taking the derivative with respect to $\sigma$ yields the **Diffusers velocity target**:
$$v = \frac{dx_\sigma}{d\sigma} = x_{\text{noise}} - x_{\text{data}}$$

#### Discrete Flow-Euler Integration Step
Sampling integrates the vector field from high noise $\sigma=1.0$ down to clean data $\sigma=0.0$ across $K$ discrete solver steps.
Let $\{\sigma_k\}_{k=0}^K$ be the monotonic strictly decreasing sequence:
$$1.0 = \sigma_0 > \sigma_1 > \sigma_2 > \dots > \sigma_K = 0.0$$

The discrete transition step size is strictly negative:
$$\Delta \sigma_k = \sigma_{k+1} - \sigma_k < 0, \quad \text{for all } k \in \{0, \dots, K-1\}$$

Applying first-order forward Euler integration along the reverse path yields:
$$x_{k+1} = x_k + \Delta \sigma_k \cdot v_\theta(x_k, \sigma_k, c) = x_k - |\Delta \sigma_k| \cdot v_\theta(x_k, \sigma_k, c)$$

> **CRITICAL IMPLEMENTATION WARNING:**  
> The step size $\Delta \sigma_k$ is negative. Code implementations must compute $x_k + \Delta \sigma_k v_\theta$ or $x_k - |\Delta \sigma_k| v_\theta$. Assuming $\Delta t > 0$ inverts the arrow of time, compounding noise rather than removing it and producing catastrophic divergence.

### 2.3 Exact Linear Clean Data Lookahead ($\widehat{x}_{\text{data}}$)

In curved diffusion models (DDPM/DDIM), computing the predicted clean state requires Tweedie's formula:
$$\widehat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\epsilon_\theta}{\sqrt{\bar{\alpha}_t}}$$
which diverges asymptotically as $\bar{\alpha}_t \to 0$ ($t \to 1000$).

In Rectified Flow Matching, the linear path geometry permits an **exact, linear, and non-singular clean data lookahead** at any noise level $\sigma \in (0, 1]$:
$$\widehat{x}_{\text{data}}(x_\sigma, v_\theta) = x_\sigma - \sigma \cdot v_\theta(x_\sigma, \sigma, c)$$

#### Mathematical Proof:
Substitute the path equation $x_\sigma = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}}$ and ideal velocity $v = x_{\text{noise}} - x_{\text{data}}$:
$$\widehat{x}_{\text{data}} = \left[ (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}} \right] - \sigma \left[ x_{\text{noise}} - x_{\text{data}} \right]$$
$$\widehat{x}_{\text{data}} = (1 - \sigma) x_{\text{data}} + \sigma x_{\text{noise}} - \sigma x_{\text{noise}} + \sigma x_{\text{data}}$$
$$\widehat{x}_{\text{data}} = (1 - \sigma + \sigma) x_{\text{data}} = x_{\text{data}} \quad \blacksquare$$

This analytical identity forms the bedrock for:
1. SR-Flow R1 lookahead reward backpropagation.
2. SR-Flow R2 dual-latent sidecar feature conditioning.
3. ReCT-Flow short-lookahead proxy estimator $G_L$.

### 2.4 Timestep Shifting ($s=3.0$) and Sequence-Aware Warping

Uniform time discretization over-allocates solver evaluations to low-noise regimes where perceptual structure is already fixed. SD3.5-Medium applies a non-linear **shifted sigmas transformation** $f_s: [0, 1] \to [0, 1]$:
$$\sigma_{\text{shifted}} = \frac{s \cdot \sigma}{1 + (s - 1) \cdot \sigma}$$
where $s > 1.0$ is the time shift factor.
- For default SD3-Medium: $s = 3.0$.
- In SD3.5-Medium, `FlowMatchEulerDiscreteScheduler` dynamically shifts sigmas based on the text token sequence length:
  $$s_{\text{dynamic}} = s_{\text{base}} + (s_{\text{max}} - s_{\text{base}}) \cdot \frac{\text{seq\_len} - \text{min\_seq}}{\text{max\_seq} - \text{min\_seq}}$$
  with $s_{\text{base}} = 3.0$ and $s_{\text{max}} = 4.0$.

Under $s = 3.0$, a linear midpoint $\sigma = 0.5$ shifts to:
$$\sigma_{\text{shifted}} = \frac{3.0 \times 0.5}{1 + (3.0 - 1.0) \times 0.5} = \frac{1.5}{2.0} = 0.75$$
This allocates 75% of the solver trajectory to high-noise coarse layout generation ($\sigma \in [1.0, 0.75]$), accelerating structural convergence.

### 2.5 Classifier-Free Guidance (CFG) in Velocity Space

Given text prompt condition $c$ and unconditional null token $\emptyset$, the backbone evaluates two forward passes:
$$v_{\text{cond}} = v_\theta(x_\sigma, \sigma, c), \quad v_{\text{uncond}} = v_\theta(x_\sigma, \sigma, \emptyset)$$

In velocity space, the Classifier-Free Guided velocity $v_{\text{base}}$ is linearly composed via guidance scale $s_{\text{cfg}} \ge 1.0$:
$$v_{\text{base}}(x_\sigma, \sigma, c) = v_{\text{uncond}} + s_{\text{cfg}} \cdot \left( v_{\text{cond}} - v_{\text{uncond}} \right)$$
SD3.5-Medium standard benchmark guidance uses $s_{\text{cfg}} = 5.0$ (with $4.5$ utilized for low-contrast generation).

---

## 3. Method 1: TDP-Flow (Trajectory Preference Direction / Tangent Preference Drift)

### 3.1 Intuition and Conceptual Formulation

TDP-Flow (Trajectory Drift Prediction, formerly TPD-v4) is designed to modify generative trajectories **without retraining or updating the 2.5B MMDiT backbone**. Instead, a compact convolutional residual "sidecar" network $g_\phi$ is trained on preference datasets. At test time, $g_\phi$ predicts an additive velocity correction vector $\Delta v$ that steers the base trajectory toward higher preference regions:
$$\widetilde{v}(x_\sigma, \sigma, c) = v_{\text{base}}(x_\sigma, \sigma, c) + \Delta v(x_\sigma, \sigma, c)$$

### 3.2 SidecarSD3V4 Architecture Specification

The sidecar network $g_\phi$ processes intermediate noisy latents and clean lookahead estimates while remaining lightweight enough to fit alongside MMDiT:
- **Input Channels:** 16 latent channels (or 32 channels if concatenated with lookahead $\widehat{x}_{\text{data}}$).
- **Core Trunk:**
  1. Input 2D Convolution: $C_{\text{in}} \to W$ ($W = 128$).
  2. 3 ResBlock layers with SiLU activations and channel-wise GroupNorm ($G=32$).
  3. Conditioning Injection:
     - Continuous time $\sigma$: 2-layer MLP (1 $\to W \to W$).
     - Pooled text representation $c_{\text{pooled}}$: 2-layer MLP ($D_{\text{text}} \to W \to W$, $D_{\text{text}} = 2048$).
     - Conditioning signals are added element-wise into ResBlock intermediate representations.
  4. Bottleneck Spatial Cross-Attention (`SpatialCrossAttentionBlock`):
     - Downsamples feature maps by $2\times$ via strided average pooling to conserve memory.
     - Multi-Head Attention: 4 heads, head dimension $d_k = 32$ (projection dimension 128).
     - Cross-attends over full text encoder sequence embeddings ($N_{\text{tokens}} \times 4096$).
     - Interpolates back to native latent resolution ($64 \times 64$).
  5. Output 2D Convolution: $W \to 16$ latent channels, zero-initialized ($W_{\text{out}} = 0, b_{\text{out}} = 0$).

### 3.3 Hyperbolic Radial Bounding Function

Unconstrained sidecar predictions can produce high-magnitude velocity spikes that destabilize numerical ODE integration. TDP-Flow enforces a strict, non-linear **hyperbolic radial bound**:
$$\operatorname{bound}(u, \kappa) = u \cdot \frac{\tanh\left(\frac{\|u\|_{\text{RMS}}}{\kappa}\right)}{\frac{\|u\|_{\text{RMS}}}{\kappa}}$$
where the Root-Mean-Square (RMS) norm is defined over the $D = C \times H \times W$ spatial latent dimensions:
$$\|u\|_{\text{RMS}} = \sqrt{\frac{1}{D} \sum_{i=1}^D u_i^2 + \gamma^2}, \quad \gamma = 10^{-4}$$

#### Mathematical Properties of Radial Bounding:
1. **Linear Regime (${\|u\|_{\text{RMS}}} \ll \kappa$):**  
   Since $\tanh(z) = z - \frac{z^3}{3} + \mathcal{O}(z^5)$, as $z \to 0$:
   $$\frac{\tanh(z)}{z} \to 1 \implies \operatorname{bound}(u, \kappa) \approx u$$
   Small perturbations pass through unaltered.
2. **Saturated Regime (${\|u\|_{\text{RMS}}} \gg \kappa$):**  
   Since $\tanh(z) \to 1$ as $z \to \infty$:
   $$\operatorname{bound}(u, \kappa) \to u \cdot \frac{\kappa}{\|u\|_{\text{RMS}}} = \kappa \cdot \frac{u}{\|u\|_{\text{RMS}}}$$
   The output norm is strictly bounded by $\kappa$.
3. **Numerical Guarding:**  
   The denominator ratio is clamped: $\max\left(\frac{\|u\|_{\text{RMS}}}{\kappa}, 10^{-7}\right)$ in FP32 precision to prevent division by zero or half-precision underflow.

### 3.4 Temporal Modulation Envelopes

Velocity steering must vary over the trajectory. TDP defines three temporal schedule envelopes $\omega(\tau)$ where $\tau = 1.0 - \sigma \in [0, 1]$ represents progress toward the clean data state ($\tau = 0$ is noise, $\tau = 1$ is clean data):
1. **`late` Schedule (Preferred for Fine Detail):**
   $$\omega_{\text{late}}(\tau) = \sqrt{\operatorname{clamp}(\tau, 0, 1)} = \sqrt{1 - \sigma}$$
   Concentrates steering during late denoising ($\sigma \to 0$), refining textures and composition while leaving coarse semantic layout unaltered.
2. **`middle` Schedule (Layout & Composition):**
   $$\omega_{\text{middle}}(\tau) = \operatorname{clamp}(4\tau(1 - \tau), 0, 1) = 4\sigma(1 - \sigma)$$
   Peaks quadratically at $\tau = 0.5$ ($\sigma = 0.5$), zeroing out at both boundaries to avoid corrupting initial Gaussian noise or final boundary conditions.
3. **`flat` Schedule:**
   $$\omega_{\text{flat}}(\tau) = 1.0$$

### 3.5 Velocity Steered Inference Equation

Combining the sidecar output, temporal envelope, and radial bound, the effective steered velocity is:
$$\widetilde{v}(x_\sigma, \sigma, c) = v_{\text{base}}(x_\sigma, \sigma, c) + \alpha \cdot \omega(\sigma) \cdot \operatorname{bound}\left( g_\phi(\widehat{x}_{\text{data}}, \sigma, c), \, \kappa \right)$$
where $\alpha \in \mathbb{R}$ is the user steering scale and $\kappa = 1.5$.
When $\alpha = 0.0$, $\widetilde{v} \equiv v_{\text{base}}$, providing exact mathematical equivalence to the frozen base model.

### 3.6 Multi-Component Objective & Velocity Preference Loss

The sidecar $g_\phi$ is optimized on pairwise preference triplets $(c, x^w, x^l)$ using a composite loss:
$$\mathcal{L}_{\text{TDP}}(\phi) = \mathcal{L}_{\text{pref}}(\phi) + \lambda_{\text{cos}} \mathcal{L}_{\text{cos}}(\phi) + \lambda_{\text{kin}} \mathcal{L}_{\text{kin}}(\phi)$$

#### 1. Preference Margin in Velocity Space:
Let $x_\sigma^w$ and $x_\sigma^l$ be intermediate states along trajectories leading to the preferred (winner $w$) and dispreferred (loser $l$) images. Let $v_{\text{base}}^w, v_{\text{base}}^l$ be base model predictions, and let $u^w, u^l$ be ground truth target velocities.
The steered velocities are $\widetilde{v}^w = v_{\text{base}}^w + \delta^w$ and $\widetilde{v}^l = v_{\text{base}}^l + \delta^l$, where $\delta = \alpha \omega(\sigma) g_\phi$.
The squared velocity tracking errors are:
$$\mathcal{E}(\widetilde{v}^w) = \|\widetilde{v}^w - u^w\|_2^2, \quad \mathcal{E}(\widetilde{v}^l) = \|\widetilde{v}^l - u^l\|_2^2$$
The velocity discrepancy margin is:
$$\Delta_D = \left( \mathcal{E}(\widetilde{v}^w) - \mathcal{E}(v_{\text{base}}^w) \right) - \left( \mathcal{E}(\widetilde{v}^l) - \mathcal{E}(v_{\text{base}}^l) \right)$$
The Bradley-Terry preference loss with temperature $\beta$ is:
$$\mathcal{L}_{\text{pref}}(\phi) = -\log \sigma(-\beta \cdot \Delta_D) = \log\left(1 + \exp(\beta \cdot \Delta_D)\right)$$

#### 2. Cosine Directional Regularizer:
$$\mathcal{L}_{\text{cos}}(\phi) = 1 - \frac{\langle g_\phi, u^w - v_{\text{base}}^w \rangle}{\|g_\phi\|_2 \|u^w - v_{\text{base}}^w\|_2 + \epsilon}$$

#### 3. Kinetic Energy Penalty:
$$\mathcal{L}_{\text{kin}}(\phi) = \frac{1}{D} \sum_{i=1}^D (g_\phi)_i^2 = \|g_\phi\|_{\text{RMS}}^2$$

### 3.7 Mathematical Autopsy of Historical Failure Modes

Historical benchmark evaluations of TDP-v4 (`results/medium_scale/master_summary.json`) revealed that TDP achieved negligible preference improvement ($p = 0.0886$ on PickScore) and validation grid sweeps selected **negative steering scales ($\alpha^* = -0.25$)**. Mathematical analysis uncovers two severe root causes:

#### 1. High-Dimensional Gradient Dilution
The gradient of $\mathcal{L}_{\text{pref}}$ with respect to the sidecar perturbation $\delta^w$ is:
$$\frac{\partial \mathcal{L}_{\text{pref}}}{\partial \delta^w} = 2 \beta \cdot \sigma(\beta \Delta_D) \cdot (\widetilde{v}^w - u^w)$$
When normalizing the MSE loss by the latent dimension $D = 16 \times 64 \times 64 = 65,536$ (or $D = 16,384$ in SD1.5):
$$\nabla_\phi \mathcal{L}_{\text{pref}} \propto \frac{2\beta \cdot \sigma(0)}{D} = \frac{2 \times 500 \times 0.5}{65,536} \approx 0.0076$$
For standard learning rates ($\eta = 10^{-4}$), effective weight updates per step are on the order of $\Delta \phi \approx 10^{-7}$. The sidecar remained trapped in its zero-initialization basin, failing to overcome the base model's momentum.

#### 2. Off-Policy CFG Distribution Shift
- **Training Phase:** To fit paired latents into GPU memory, training evaluated MMDiT at **CFG 1.0** ($v_{\text{base}} = v_{\text{cond}}$).
- **Evaluation Phase:** Test-time generation executed at **CFG 5.0** ($v_{\text{base}} = v_{\text{uncond}} + 5.0(v_{\text{cond}} - v_{\text{uncond}})$).
- **Consequence:** At CFG 5.0, the base velocity vector already over-shoots the conditioned target trajectory. Adding a positive perturbation $\alpha > 0$ amplified saturation and artifacts, lowering aesthetic and preference scores. The validation sweep selected $\alpha^* = -0.25$ because a negative multiplier accidentally damped the excessive CFG 5.0 velocity back toward the realistic data manifold!

### 3.8 Complete Algorithmic Pseudocode (Training & Sampling)

```python
# ==============================================================================
# ALGORITHM 1: TDP-Flow Sidecar Training Step
# ==============================================================================
def train_step_tdp_flow(
    sidecar: torch.nn.Module,      # SidecarSD3V4 (trainable)
    base_model: torch.nn.Module,   # MMDiT (frozen)
    batch: dict,                   # {x_w, x_l, c_pooled, c_seq}
    optimizer: torch.optim.Optimizer,
    beta: float = 500.0,
    kappa: float = 1.5,
) -> float:
    x_w, x_l = batch["x_w"], batch["x_l"]
    c_p, c_s = batch["c_pooled"], batch["c_seq"]
    B = x_w.shape[0]

    # 1. Sample shared initial Gaussian noise and continuous sigma
    x_noise = torch.randn_like(x_w)
    sigma = torch.rand(B, 1, 1, 1, device=x_w.device) # Uniform [0, 1]

    # 2. Linear Flow Matching interpolation (reverse-sigma convention)
    x_sigma_w = (1.0 - sigma) * x_w + sigma * x_noise
    x_sigma_l = (1.0 - sigma) * x_l + sigma * x_noise
    u_w = x_noise - x_w
    u_l = x_noise - x_l

    # 3. Base model forward pass (frozen, no gradient)
    with torch.no_grad():
        v_base_w = base_model(x_sigma_w, sigma.squeeze(), c_p, c_s)
        v_base_l = base_model(x_sigma_l, sigma.squeeze(), c_p, c_s)
        # Compute clean lookahead for sidecar conditioning
        x_hat_w = x_sigma_w - sigma * v_base_w
        x_hat_l = x_sigma_l - sigma * v_base_l

    # 4. Sidecar forward pass (trainable)
    raw_delta_w = sidecar(x_hat_w, sigma.squeeze(), c_p, c_s)
    raw_delta_l = sidecar(x_hat_l, sigma.squeeze(), c_p, c_s)

    # 5. Hyperbolic radial bounding in FP32
    def hyperbolic_bound(u: torch.Tensor, k: float) -> torch.Tensor:
        u_fp32 = u.float()
        rms = torch.sqrt(torch.mean(u_fp32 ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
        scaled_norm = rms / k
        factor = torch.tanh(scaled_norm) / torch.clamp(scaled_norm, min=1e-7)
        return (u_fp32 * factor).to(u.dtype)

    delta_w = hyperbolic_bound(raw_delta_w, kappa)
    delta_l = hyperbolic_bound(raw_delta_l, kappa)

    # 6. Temporal schedule weight (late schedule: sqrt(1 - sigma))
    omega = torch.sqrt(torch.clamp(1.0 - sigma, min=0.0, max=1.0))

    # 7. Velocity tracking errors
    v_steered_w = v_base_w + omega * delta_w
    v_steered_l = v_base_l + omega * delta_l

    err_steered_w = torch.sum((v_steered_w - u_w) ** 2, dim=[1, 2, 3])
    err_base_w    = torch.sum((v_base_w - u_w) ** 2, dim=[1, 2, 3])
    err_steered_l = torch.sum((v_steered_l - u_l) ** 2, dim=[1, 2, 3])
    err_base_l    = torch.sum((v_base_l - u_l) ** 2, dim=[1, 2, 3])

    # 8. Pairwise Bradley-Terry preference margin
    delta_w_gain = err_steered_w - err_base_w
    delta_l_gain = err_steered_l - err_base_l
    margin = delta_w_gain - delta_l_gain

    # Normalized preference loss with kinetic penalty
    loss_pref = torch.mean(torch.log1p(torch.exp(torch.clamp(beta * margin / x_w[0].numel(), max=85.0))))
    loss_kin  = 0.05 * torch.mean(raw_delta_w ** 2 + raw_delta_l ** 2)
    loss = loss_pref + loss_kin

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(sidecar.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()


# ==============================================================================
# ALGORITHM 2: TDP-Flow Steered Euler Sampling
# ==============================================================================
@torch.no_grad()
def sample_tdp_flow(
    base_model: torch.nn.Module,
    sidecar: torch.nn.Module,
    scheduler,                     # FlowMatchEulerDiscreteScheduler
    prompt_embeds: dict,
    alpha: float = 0.5,
    kappa: float = 1.5,
    cfg_scale: float = 5.0,
) -> torch.Tensor:
    latents = scheduler.init_latents # x_0 ~ N(0, I), shape (B, 16, 64, 64)
    sigmas = scheduler.sigmas       # Length K + 1

    for k in range(len(sigmas) - 1):
        sigma_curr = sigmas[k]
        sigma_next = sigmas[k + 1]
        dt = sigma_next - sigma_curr # Note: dt < 0

        # Evaluate base model with Classifier-Free Guidance
        v_uncond = base_model(latents, sigma_curr, prompt_embeds["null_p"], prompt_embeds["null_s"])
        v_cond   = base_model(latents, sigma_curr, prompt_embeds["text_p"], prompt_embeds["text_s"])
        v_base   = v_uncond + cfg_scale * (v_cond - v_uncond)

        if alpha != 0.0:
            # One-step linear clean lookahead
            x_hat = latents - sigma_curr * v_base
            raw_delta = sidecar(x_hat, sigma_curr, prompt_embeds["text_p"], prompt_embeds["text_s"])
            
            # Hyperbolic bound in FP32
            rms = torch.sqrt(torch.mean(raw_delta.float() ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
            factor = torch.tanh(rms / kappa) / torch.clamp(rms / kappa, min=1e-7)
            delta = (raw_delta.float() * factor).to(latents.dtype)

            # Temporal envelope (late schedule)
            omega = math.sqrt(max(1.0 - float(sigma_curr), 0.0))
            v_eff = v_base + alpha * omega * delta
        else:
            v_eff = v_base

        # Discrete Flow-Euler update step (dt < 0)
        latents = latents + dt * v_eff

    return latents
```

---

## 4. Method 2: SR-Flow (Steer-Reward Flow: Regimes 1 & 2)

### 4.1 Regime 1 v2: Training-Free Test-Time Optimal Control

SR-Flow Regime 1 (SR-R1) formulates sampling as a **continuous test-time optimal control problem**. Rather than trusting static preference labels, SR-R1 dynamically queries a differentiable aesthetic or preference reward model $R(x, c)$ (e.g., PickScore ViT-H/14, LAION Aesthetic Predictor v2, or ImageReward) during the generation process itself.

```
       [ Noisy Latent x_sigma ]
                  │
                  ▼
         [ Base MMDiT v_base ]
                  │
                  ▼
     [ Clean Lookahead x_hat_0 = x_sigma - sigma * v_base ]
                  │
                  ▼
         [ Frozen VAE Decoder D ]
                  │
                  ▼
       [ Decoded Pixel Image x_rgb ]
                  │
                  ▼
     [ Differentiable Reward Model R(x_rgb, c) ]
                  │
                  ▼ (Backward Autograd Pass)
       [ Reward Gradient g = \nabla_{x_sigma} R ]
                  │
                  ▼
   [ RMS Normalization & Scale Restoration: ||v_base||_RMS ]
                  │
                  ▼
 [ Cosine Guidance Window \omega(u_t) on [0.25, 0.90] ]
                  │
                  ▼
   [ Hyperbolic Radial Bounding: -\operatorname{bound}(\delta v, \kappa_eff) ]
                  │
                  ▼
 [ Steered Velocity: v_eff = v_base - \delta v (Ascent) ]
```

#### 4.1.1 Mode A (Exact VJP) vs. Mode B (Tangent Lookahead)
To steer the trajectory toward higher reward, SR-R1 computes the gradient of the lookahead reward with respect to the current latent state $x_\sigma$:
$$g = \nabla_{x_\sigma} R\left( \mathcal{D}\left(\widehat{x}_{\text{data}}(x_\sigma, v_\theta)\right), \, c \right)$$
By the multivariable chain rule, expanding $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_\theta(x_\sigma, \sigma, c)$ yields:
$$\nabla_{x_\sigma} R = \left( \mathbf{I} - \sigma \frac{\partial v_\theta(x_\sigma, \sigma, c)}{\partial x_\sigma} \right)^\top \nabla_{\widehat{x}_{\text{data}}} R$$

SR-R1 supports two distinct operating modes:
1. **Mode A (`exact_vjp`):**  
   Evaluates the full autograd graph backpropagating through both the VAE decoder $\mathcal{D}$ and the MMDiT backbone $v_\theta$.  
   *Requirement:* Requires gradient checkpointing enabled across MMDiT transformer blocks.  
   *Cost:* Doubles the backward computation graph and increases per-step latency by $\sim 2.7\times$.
2. **Mode B (`tangent_lookahead` — Default & Recommended):**  
   Treats the predicted velocity $v_{\text{base}}$ as locally constant with respect to $x_\sigma$ during the gradient step (detaching $v_{\text{base}}$):
   $$\left.\frac{\partial v_\theta}{\partial x_\sigma}\right|_{\text{tangent}} \approx 0 \implies \nabla_{x_\sigma} R \approx \nabla_{\widehat{x}_{\text{data}}} R = \left(\frac{\partial \mathcal{D}}{\partial \widehat{x}_{\text{data}}}\right)^\top \nabla_{x_{\text{rgb}}} R$$
   *Advantage:* Completely bypasses backpropagation through the 2.5B MMDiT parameters. Autograd passes only through the compact convolutional VAE decoder and CLIP vision transformer, saving ~65% VRAM and executing $2.2\times$ faster than Mode A while retaining over 94% of directional alignment.

#### 4.1.2 Clean Lookahead Formulation in Reverse-$\sigma$
At step $k$ with continuous noise level $\sigma_k$:
$$\widehat{x}_{\text{data}} = x_k - \sigma_k \cdot v_{\text{base}}(x_k, \sigma_k, c)$$
Because the Diffusers VAE operates on scaled latents, before decoding, the lookahead is unscaled:
$$z_{\text{unscaled}} = \frac{\widehat{x}_{\text{data}}}{\lambda_{\text{scale}}} + \lambda_{\text{shift}} = \frac{\widehat{x}_{\text{data}}}{1.5305} + 0.0609$$
$$\widehat{x}_{\text{rgb}} = \mathcal{D}(z_{\text{unscaled}})$$

#### 4.1.3 Early Stopping Cosine Envelope Schedule
Uncontrolled reward guidance at the beginning or end of sampling degrades sample fidelity:
- At $\sigma \to 1.0$, the lookahead $\widehat{x}_{\text{data}}$ is high-variance and noisy, causing guidance to hallucinate chaotic semantics.
- At $\sigma \to 0.0$, late structural shifts cause unnatural edge halos and texture oversaturation.

SR-R1 enforces an **Early Stopping Cosine Guidance Window** parameterizing normalized time $u_t = 1.0 - \sigma \in [0, 1]$ strictly bounded to the active interval $[u_{\text{low}}, u_{\text{high}}] = [0.25, 0.90]$:
$$\omega(u_t) = \begin{cases} 0.0, & u_t < 0.25 \text{ or } u_t > 0.90 \\ \frac{1}{2} \left[ 1 - \cos\left( 2\pi \frac{u_t - 0.25}{0.90 - 0.25} \right) \right], & 0.25 \le u_t \le 0.90 \end{cases}$$
This window smoothly ramps guidance up from zero at $u_t = 0.25$, reaches peak guidance at $u_t = 0.575$, and smoothly vanishes to zero before the final 10% of Euler steps.

#### 4.1.4 Scale-Before-Bound Hyperbolic Radial Bounding with RMS Restoration
Raw reward gradients $\nabla_{x_\sigma} R$ vary by orders of magnitude across different prompts and noise levels. SR-Flow R1 introduces an RMS restoration and scale-before-bound protocol:
1. **RMS Gradient Normalization:**
   $$g_{\text{rms}} = \sqrt{\frac{1}{D} \sum_{i=1}^D g_i^2 + \gamma^2}, \quad \gamma = 10^{-4}$$
   $$\widetilde{g} = \frac{g}{g_{\text{rms}}}$$
2. **Velocity Scale Restoration:**  
   The unit-RMS gradient $\widetilde{g}$ is scaled by the intrinsic base velocity RMS norm $\|v_{\text{base}}\|_{\text{RMS}}$ to maintain dimensional scale compatibility:
   $$\delta v_{\text{raw}} = \alpha \cdot \omega(u_t) \cdot \widetilde{g} \cdot \|v_{\text{base}}\|_{\text{RMS}}$$
3. **Effective Hyperbolic Radial Bounding:**
   $$\kappa_{\text{eff}} = \kappa_{\text{rel}} \cdot \|v_{\text{base}}\|_{\text{RMS}}, \quad \kappa_{\text{rel}} = 0.35$$
   $$\delta v = \operatorname{bound}\left(\delta v_{\text{raw}}, \, \kappa_{\text{eff}}\right) = \delta v_{\text{raw}} \cdot \frac{\tanh\left(\frac{\|\delta v_{\text{raw}}\|_{\text{RMS}}}{\kappa_{\text{eff}}}\right)}{\frac{\|\delta v_{\text{raw}}\|_{\text{RMS}}}{\kappa_{\text{eff}}}}$$
4. **Steered Velocity Composition (Reward Ascent):**  
   Because $v_{\text{base}} = \frac{dx_\sigma}{d\sigma}$ drives the trajectory backwards toward $\sigma=0$, moving in the direction of the reward gradient $+g$ corresponds to **subtracting** $\delta v$ in velocity space:
   $$v_{\text{eff}} = v_{\text{base}} - \delta v$$

---

### 4.2 Regime 2 v2: Amortized Dual-Latent Distillation Sidecar

While SR-Flow R1 achieves significant reward gains, running test-time VAE decoding and reward autograd at every step incurs severe latency overhead (9.59s vs 3.56s). **SR-Flow Regime 2 (SR-R2)** solves this by **distilling the R1 optimal control field into a lightweight neural sidecar (~1.23M parameters)**.

#### 4.2.1 Architecture Specification (`AmortizedRewardSidecar`)
The student sidecar network $s_\phi$ predicts the optimal steering vector directly from latent features:
- **Dual-Latent Input:** Concatenates intermediate noisy latent $x_\sigma$ (16 channels) and lookahead $\widehat{x}_{\text{data}}$ (16 channels) along the channel dimension ($C_{\text{in}} = 32$ channels).
- **Trunk:**
  1. $3 \times 3$ Convolution: $32 \to 128$.
  2. 3 Residual Blocks with SiLU and GroupNorm ($G=32$).
  3. Condition Embeddings:
     - Continuous time $\sigma$: 2-layer MLP (1 $\to 128$).
     - Pooled text projection: 2-layer MLP (2048 $\to 128$).
  4. Sequence Cross-Attention (`SRSpatialCrossAttn`):
     - Spatial feature maps downsampled $2\times$ via average pooling ($32 \times 32$).
     - 4 attention heads, head dimension $d_k = 32$.
     - Cross-attends with frozen T5-XXL / CLIP text embeddings.
  5. Linear Output Projection: $128 \to 16$ latent channels, zero-initialized.

#### 4.2.2 Balanced $\mathcal{O}(1)$ Distillation Loss Objective
Historical distillation suffered from gradient scale mismatch: cosine alignment loss drove direction while allowing magnitudes to explode or collapse. SR-R2 establishes a balanced, unit-normalized $\mathcal{O}(1)$ distillation loss:
$$\mathcal{L}_{\text{R2}}(\phi) = 1.0 \cdot \mathcal{L}_{\text{RMS-MSE}}(\phi) + 0.5 \cdot \mathcal{L}_{\text{cos-guarded}}(\phi) + 0.05 \cdot \mathcal{L}_{\text{kin}}(\phi)$$

Let $p = s_\phi(x_\sigma, \widehat{x}_{\text{data}}, \sigma, c)$ be the student prediction and let $g^* = \delta v_{\text{R1}}$ be the ground truth teacher steering vector.

1. **Normalized RMS-MSE Loss:**
   Normalizes prediction error by the empirical teacher magnitude:
   $$\mathcal{L}_{\text{RMS-MSE}}(\phi) = \frac{\frac{1}{D}\sum_{i=1}^D (p_i - g_i^*)^2}{\frac{1}{D}\sum_{i=1}^D (g_i^*)^2 + 10^{-8}} = \frac{\|p - g^*\|_{\text{RMS}}^2}{\|g^*\|_{\text{RMS}}^2 + 10^{-8}}$$
   This guarantees that $\mathcal{L}_{\text{RMS-MSE}} \approx 1.0$ at zero-initialization ($p=0$) regardless of the absolute scale of the reward model.

2. **Guarded Cosine Directional Loss:**
   Enforces angular alignment while preventing division-by-zero singularities when the student output is near zero:
   $$\mathcal{L}_{\text{cos-guarded}}(\phi) = 1.0 - \frac{\langle p, g^* \rangle}{\sqrt{\|p\|_2^2 + \epsilon_{\text{safe}}^2} \cdot \left(\|g^*\|_2 + 10^{-8}\right)}, \quad \epsilon_{\text{safe}} = 10^{-3}$$

3. **Kinetic Energy Regularizer:**
   $$\mathcal{L}_{\text{kin}}(\phi) = \frac{1}{D}\sum_{i=1}^D p_i^2 = \|p\|_{\text{RMS}}^2$$

#### 4.2.3 Latent Feature Normalization & Velocity Composition
During inference, the sidecar outputs unconstrained features $p$. The student applies directional unit normalization and restores the base velocity RMS scale:
$$p_{\text{normed}} = \frac{p}{\|p\|_{\text{RMS}} + 10^{-4}} \cdot \|v_{\text{base}}\|_{\text{RMS}}$$
$$\delta v = \operatorname{bound}\left(\alpha \cdot \omega(u_t) \cdot p_{\text{normed}}, \, \kappa_{\text{eff}}\right)$$
$$v_{\text{eff}} = v_{\text{base}} - \delta v$$
This inference pipeline runs purely in latent space without VAE decoding or backward autograd, reducing per-image generation latency to **3.43 seconds** (matching base SD3.5 speed).

### 4.3 Complete Algorithmic Pseudocode (R1 Guidance & R2 Distillation)

```python
# ==============================================================================
# ALGORITHM 3: SR-Flow Regime 1 (Test-Time Optimal Control Step)
# ==============================================================================
def compute_sr_r1_steering(
    x_k: torch.Tensor,             # Current noisy latent (B, 16, 64, 64)
    v_base: torch.Tensor,          # Base velocity under CFG (B, 16, 64, 64)
    sigma_k: float,                # Current noise scale in [0, 1]
    vae_decoder: torch.nn.Module,  # SD3.5 VAE Decoder (frozen)
    reward_fn: torch.nn.Module,    # Differentiable reward model (e.g. PickScore)
    prompt_tokens: dict,
    alpha: float = 1.0,
    kappa_rel: float = 0.35,
    mode: str = "tangent_lookahead" # "tangent_lookahead" (Mode B) or "exact_vjp" (Mode A)
) -> torch.Tensor:
    u_t = 1.0 - sigma_k
    # 1. Check early stopping guidance window [0.25, 0.90]
    if u_t < 0.25 or u_t > 0.90:
        return v_base

    omega = 0.5 * (1.0 - math.cos(2.0 * math.pi * (u_t - 0.25) / (0.90 - 0.25)))

    # 2. Linear clean lookahead
    if mode == "tangent_lookahead":
        # Detach base velocity: backprop only through lookahead state
        x_hat = x_k - sigma_k * v_base.detach()
    else:
        # Exact VJP: retain autograd graph through denoiser
        x_hat = x_k - sigma_k * v_base

    # 3. Differentiable VAE decoding and reward evaluation
    with torch.enable_grad():
        x_hat_in = x_hat.clone().requires_grad_(True)
        # Unscale latents for SD3.5 VAE
        z_unscaled = (x_hat_in / 1.5305) + 0.0609
        rgb = vae_decoder(z_unscaled) # Output in [-1, 1]
        
        # Reward forward pass
        reward = reward_fn(rgb, prompt_tokens) # Scalar reward per batch item
        
        # Backward pass to obtain latent reward gradient
        grad_x_hat = torch.autograd.grad(
            outputs=reward.sum(),
            inputs=x_hat_in,
            retain_graph=False,
            create_graph=False
        )[0]

    # 4. Scale-before-bound RMS restoration
    g = grad_x_hat
    rms_g = torch.sqrt(torch.mean(g.float() ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
    rms_v = torch.sqrt(torch.mean(v_base.float() ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
    
    g_restored = (g.float() / rms_g) * rms_v
    raw_delta = (alpha * omega * g_restored).to(x_k.dtype)

    # 5. Hyperbolic radial bound
    kappa_eff = kappa_rel * rms_v
    rms_delta = torch.sqrt(torch.mean(raw_delta.float() ** 2, dim=[1, 2, 3], keepdim=True) + 1e-8)
    factor = torch.tanh(rms_delta / kappa_eff) / torch.clamp(rms_delta / kappa_eff, min=1e-7)
    delta_v = (raw_delta.float() * factor).to(x_k.dtype)

    # Reward ascent subtracts delta_v in reverse-sigma integration
    return v_base - delta_v


# ==============================================================================
# ALGORITHM 4: SR-Flow Regime 2 (Student Sidecar Distillation Step)
# ==============================================================================
def train_step_sr_r2(
    student_sidecar: torch.nn.Module, # AmortizedRewardSidecar (trainable)
    batch_trajectories: dict,         # Cached {x_sigma, x_hat, sigma, prompt_embeds, g_teacher}
    optimizer: torch.optim.Optimizer,
) -> float:
    x_sigma   = batch_trajectories["x_sigma"]
    x_hat     = batch_trajectories["x_hat"]
    sigma     = batch_trajectories["sigma"]
    g_teacher = batch_trajectories["g_teacher"] # Pre-computed R1 guidance vectors
    p_emb     = batch_trajectories["prompt_embeds"]

    # Student forward pass on dual-latent input [x_hat, x_sigma]
    p_pred = student_sidecar(x_hat, x_sigma, sigma, p_emb)

    # 1. Normalized RMS-MSE Loss (Scale-invariant)
    mse_num = torch.mean((p_pred.float() - g_teacher.float()) ** 2, dim=[1, 2, 3])
    mse_den = torch.mean(g_teacher.float() ** 2, dim=[1, 2, 3]) + 1e-8
    loss_rms_mse = torch.mean(mse_num / mse_den)

    # 2. Guarded Cosine Loss
    p_flat = p_pred.float().flatten(start_dim=1)
    g_flat = g_teacher.float().flatten(start_dim=1)
    
    dot_prod = torch.sum(p_flat * g_flat, dim=1)
    norm_p = torch.sqrt(torch.sum(p_flat ** 2, dim=1) + 1e-6) # eps_safe = 1e-3 squared
    norm_g = torch.sqrt(torch.sum(g_flat ** 2, dim=1) + 1e-8)
    cos_sim = dot_prod / (norm_p * norm_g)
    loss_cos = torch.mean(1.0 - cos_sim)

    # 3. Kinetic Regularizer
    loss_kin = torch.mean(p_pred.float() ** 2)

    # Balanced composite loss
    loss = 1.0 * loss_rms_mse + 0.5 * loss_cos + 0.05 * loss_kin

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student_sidecar.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()
```

---

## 5. Method 3: ReCT-Flow (Residual-Corrected Terminal-Reward Gradients)

### 5.1 Intuition and Reformulation of Terminal Reward Gradients

Policy gradient methods (such as REINFORCE or standard PPO) align diffusion models by treating the entire $K$-step sampling loop as a Markov Decision Process (MDP). However, backpropagating gradients through $K=20$ to $50$ sequential denoiser evaluations causes exploding memory consumption and high numerical instability.

**ReCT-Flow (Residual-Corrected Terminal-Reward Flow)** introduces a mathematically rigorous, unbiased action-gradient estimator for continuous flow matching. ReCT formulates policy optimization at the level of **individual discrete solver transitions**, evaluating action gradients via **antithetic finite differences** and correcting lookahead bias via **Bernoulli Inverse Propensity Weighting (IPW)**.

```
                  [ State x_k at Solver Step k ]
                                │
                                ▼
         [ Action a_k = F_k(x_k; \theta, c) = x_k + \Delta\sigma_k v_\theta ]
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
[ Perturbation + \delta \epsilon ]          [ Perturbation - \delta \epsilon ]
          │                                           │
          ├─────────────────────┬─────────────────────┤
          ▼                     ▼                     ▼
[ Short Lookahead Proxy ]  [ Independent Coin ]  [ Terminal Monte Carlo Rollout ]
    Q_short(a \pm \delta\epsilon)   B ~ Bernoulli(p)       Q_full(a \pm \delta\epsilon)
          │                                           │
          ▼                                           ▼
[ Antithetic Proxy Grad G_L ]               [ Antithetic Full Grad G_H ]
          │                                           │
          └─────────────────────┬─────────────────────┘
                                ▼
    [ Bernoulli Residual Correction: G_ReCT = G_L + (B/p) * (G_H - G_L) ]
                                │
                                ▼
         [ Discrete Solver VJP: \nabla_\theta \mathcal{L}_policy ]
                                │
                                ▼
            [ LoRA Parameter Update \Delta \theta ]
```

### 5.2 Action Definition & Isotropic Gaussian Perturbation

At discrete solver step $k$ with noise scale $\sigma_k$, let the state be $x_k$.  
The **action** $a_k$ taken by policy $\theta$ is the predicted next state under the discrete Euler transition:
$$a_k = F_k(x_k; \theta, c) = x_k + \Delta \sigma_k \cdot v_\theta(x_k, \sigma_k, c)$$
where $\Delta \sigma_k = \sigma_{k+1} - \sigma_k < 0$.

To estimate the gradient of the expected terminal reward with respect to action $a_k$, ReCT samples an independent isotropic Gaussian perturbation direction:
$$\epsilon \sim \mathcal{N}(0, \mathbf{I}_D)$$
and evaluates two symmetric perturbed actions scaled by step size $\delta \in [0.01, 0.10]$:
$$a_k^{(+)} = a_k + \delta \epsilon, \quad a_k^{(-)} = a_k - \delta \epsilon$$

### 5.3 Antithetic Finite-Difference Estimators ($G_L, G_H$)

Let $Q_k(a)$ denote the expected terminal reward obtained by executing the remaining $K - k - 1$ Euler steps starting from state $a$ at noise level $\sigma_{k+1}$:
$$Q_k(a) = \mathbb{E}\left[ R\left(\mathcal{D}(x_K), c\right) \mid x_{k+1} = a \right]$$

ReCT defines two estimators of the action gradient $\nabla_{a_k} Q_k(a_k)$:
1. **High-Fidelity Terminal Rollout Estimator ($G_H$):**  
   Simulates the complete remaining Euler trajectory from $a_k^{(+)}$ and $a_k^{(-)}$ down to clean data $\sigma_K = 0$, decodes via VAE, and evaluates terminal reward $R$:
   $$G_H = \frac{Q_{\text{full}}(a_k + \delta \epsilon) - Q_{\text{full}}(a_k - \delta \epsilon)}{2\delta} \cdot \epsilon$$
   *Properties:* Highly accurate and captures all downstream trajectory dynamics, but computationally expensive (requires $2 \times (K - k - 1)$ denoiser forward passes).
2. **Low-Cost Short Lookahead Proxy Estimator ($G_L$):**  
   Bypasses remaining integration steps by projecting perturbed states directly to clean data using the single-step linear lookahead at $\sigma_{k+1}$:
   $$\widehat{x}_{\text{data}}^{(\pm)} = a_k^{(\pm)} - \sigma_{k+1} \cdot v_\theta(a_k^{(\pm)}, \sigma_{k+1}, c)$$
   $$Q_{\text{short}}(a_k^{(\pm)}) = R\left(\mathcal{D}(\widehat{x}_{\text{data}}^{(\pm)}), \, c\right)$$
   $$G_L = \frac{Q_{\text{short}}(a_k + \delta \epsilon) - Q_{\text{short}}(a_k - \delta \epsilon)}{2\delta} \cdot \epsilon$$
   *Properties:* Extremely cheap (only 2 forward passes), but carries lookahead approximation bias $\operatorname{Bias}(G_L) = \mathbb{E}[G_L] - \nabla_{a_k} Q_k(a_k) \neq 0$.

### 5.4 Bernoulli Inverse Propensity Weighting (IPW) Residual Correction

To eliminate the bias of the cheap proxy $G_L$ without incurring the high cost of evaluating $G_H$ at every step, ReCT introduces a stochastic **residual correction**.  
Prior to evaluating the expensive terminal rollout, ReCT draws an independent Bernoulli random variable:
$$B \sim \operatorname{Bernoulli}(p), \quad p \in (0, 1]$$
where $p$ is the correction probability (e.g., $p = 0.25$).

The **ReCT Action Gradient Estimator** is defined as:
$$G_{\text{ReCT}} = G_L + \frac{B}{p} \left( G_H - G_L \right)$$

- When $B = 0$ (probability $1 - p$): The expensive rollout is skipped entirely. The estimator uses $G_L$, requiring only 2 denoiser evaluations.
- When $B = 1$ (probability $p$): The full rollout is executed, and the residual difference $(G_H - G_L)$ is weighted by the inverse propensity factor $\frac{1}{p}$.

### 5.5 Conditional Unbiasedness Theorem & Proof

#### Theorem: Conditional Unbiasedness of ReCT
Let $G_H$ be the true antithetic finite-difference gradient estimator under perturbation direction $\epsilon$. For any proxy estimator $G_L$ and any correction probability $p \in (0, 1]$, if $B \sim \operatorname{Bernoulli}(p)$ is drawn independently of $G_L$ and $G_H$, then $G_{\text{ReCT}}$ is an **unbiased estimator of $G_H$**:
$$\mathbb{E}_B\left[ G_{\text{ReCT}} \mid G_L, G_H \right] = G_H$$

#### Proof:
By definition of the expectation of a Bernoulli random variable:
$$\mathbb{E}[B] = 1 \cdot P(B = 1) + 0 \cdot P(B = 0) = p$$
Taking the conditional expectation of $G_{\text{ReCT}}$ with respect to $B$, treating $G_L$ and $G_H$ as fixed:
$$\mathbb{E}_B\left[ G_{\text{ReCT}} \mid G_L, G_H \right] = \mathbb{E}_B\left[ G_L + \frac{B}{p} (G_H - G_L) \mid G_L, G_H \right]$$
By linearity of expectation:
$$\mathbb{E}_B\left[ G_{\text{ReCT}} \mid G_L, G_H \right] = G_L + \frac{\mathbb{E}_B[B]}{p} (G_H - G_L)$$
Substituting $\mathbb{E}_B[B] = p$:
$$\mathbb{E}_B\left[ G_{\text{ReCT}} \mid G_L, G_H \right] = G_L + \frac{p}{p} (G_H - G_L) = G_L + (G_H - G_L) = G_H \quad \blacksquare$$

#### Scope and Boundary Conditions of the Proof:
1. **Unbiasedness over Correction Decision:** The theorem proves that ReCT introduces zero additional bias beyond that already inherent in $G_H$.
2. **Finite-Difference Smoothing Bias:** Because $\delta > 0$, $G_H$ is an estimate of the gradient of the Gaussian-smoothed objective $Q_\delta(a) = \mathbb{E}_{\xi \sim \mathcal{N}(0, \delta^2 \mathbf{I})}[Q(a + \xi)]$, rather than the infinitesimal point gradient $\nabla Q$. As $\delta \to 0$, $G_H \to \nabla Q$.
3. **Independence Requirement:** $B$ must be sampled independently before observing reward values. Conditioning $B$ on the magnitude $|Q_{\text{short}}|$ violates independence and introduces fatal selection bias.

### 5.6 Variance Properties & Regularization Dynamics

Taking the conditional variance of $G_{\text{ReCT}}$ with respect to $B$:
$$\operatorname{Var}_B\left( G_{\text{ReCT}} \mid G_L, G_H \right) = \operatorname{Var}_B\left( \frac{B}{p} (G_H - G_L) \right) = \frac{\operatorname{Var}(B)}{p^2} (G_H - G_L)^2$$
Since $\operatorname{Var}(B) = p(1 - p)$:
$$\operatorname{Var}_B\left( G_{\text{ReCT}} \mid G_L, G_H \right) = \frac{p(1 - p)}{p^2} (G_H - G_L)^2 = \frac{1 - p}{p} \|G_H - G_L\|_2^2$$

#### Crucial Theoretical Insights:
- As $p \to 1.0$: $\operatorname{Var} \to 0$, recovering the deterministic full-rollout estimator $G_H$.
- As $G_L \to G_H$ (high-quality lookahead proxy): The residual difference $\|G_H - G_L\| \to 0$, driving estimator variance to zero even for small correction probabilities $p$.
- **Gradient Clipping Guard:** To prevent rare high-variance updates when $B=1$ under small $p$, ReCT clips the action gradient norm to a maximum threshold:
  $$\widetilde{G}_{\text{ReCT}} = G_{\text{ReCT}} \cdot \min\left(1.0, \, \frac{M_{\text{clip}}}{\|G_{\text{ReCT}}\|_2}\right), \quad M_{\text{clip}} = 1.0$$

### 5.7 Solver Transition Vector-Jacobian Product (VJP) Policy Loss

To update the policy parameters $\theta$ (MMDiT LoRA weights), the action gradient $G_{\text{ReCT}} = \nabla_{a_k} Q_k$ must be backpropagated through the discrete solver step to parameter $\theta$:
$$a_k = F_k(x_k; \theta, c) = x_k + \Delta \sigma_k \cdot v_\theta(x_k, \sigma_k, c)$$
Taking the gradient with respect to $\theta$:
$$\nabla_\theta Q_k = \left( \frac{\partial F_k(x_k; \theta, c)}{\partial \theta} \right)^\top \nabla_{a_k} Q_k = \Delta \sigma_k \cdot \left( \frac{\partial v_\theta(x_k, \sigma_k, c)}{\partial \theta} \right)^\top G_{\text{ReCT}}$$

#### Surrogate Loss Formulation:
Rather than writing custom autograd backward functions, ReCT constructs a scalar **surrogate policy loss** whose standard autograd backward pass yields the exact parameter gradient:
$$\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{\pi(k)} \left\langle F_k(x_k; \theta, c), \, \operatorname{detach}\left(G_{\text{ReCT}}\right) \right\rangle$$
where $\pi(k) = \frac{1}{K}$ is the uniform probability of sampling solver step $k$.

#### Correct Negative Sign Mechanics:
Differentiating $\mathcal{L}_{\text{policy}}$ with respect to $\theta$:
$$\nabla_\theta \mathcal{L}_{\text{policy}} = -\frac{1}{\pi(k)} \left( \frac{\partial F_k}{\partial \theta} \right)^\top G_{\text{ReCT}} = -\frac{\Delta \sigma_k}{\pi(k)} \left( \frac{\partial v_\theta}{\partial \theta} \right)^\top G_{\text{ReCT}}$$
Since $\Delta \sigma_k < 0$:
$$\nabla_\theta \mathcal{L}_{\text{policy}} = +\frac{|\Delta \sigma_k|}{\pi(k)} \left( \frac{\partial v_\theta}{\partial \theta} \right)^\top G_{\text{ReCT}}$$
A standard gradient descent step $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$ updates parameters along:
$$\Delta \theta = -\eta \nabla_\theta \mathcal{L}_{\text{policy}} = -\eta \frac{|\Delta \sigma_k|}{\pi(k)} \left( \frac{\partial v_\theta}{\partial \theta} \right)^\top G_{\text{ReCT}}$$
Because $v = x_{\text{noise}} - x_{\text{data}}$, decreasing velocity pushes the next state $a_k = x_k - |\Delta \sigma_k| v$ in the positive direction of the reward gradient $+G_{\text{ReCT}}$, achieving **reward ascent**.

> **KEY ARCHITECTURAL ADVANTAGE:**  
> Passing the gradient through the explicit solver transition $F_k(x_k; \theta, c)$ automatically handles the negative step size $\Delta \sigma_k < 0$ without assuming denoiser linearity or hand-coding gradient signs.

### 5.8 Complete Algorithmic Pseudocode (Training & Sampling)

```python
# ==============================================================================
# ALGORITHM 5: ReCT-Flow Training Step with Bernoulli Residual Correction
# ==============================================================================
def train_step_rect_flow(
    model: torch.nn.Module,        # MMDiT with trainable LoRA
    scheduler,                     # FlowMatchEulerDiscreteScheduler
    vae: torch.nn.Module,          # SD3.5 VAE Decoder (frozen)
    reward_fn: torch.nn.Module,    # Preference Reward Model
    prompt_embeds: dict,
    optimizer: torch.optim.Optimizer,
    delta: float = 0.05,           # Perturbation magnitude
    p_full: float = 0.25,          # Correction probability
) -> dict:
    sigmas = scheduler.sigmas      # Reverse noise sequence [1.0 -> 0.0]
    K = len(sigmas) - 1
    device = next(model.parameters()).device

    # 1. Sample random trajectory step k uniformly: k ~ U{0, ..., K-1}
    k = torch.randint(0, K, (1,)).item()
    sigma_k = sigmas[k]
    sigma_next = sigmas[k + 1]
    dt = sigma_next - sigma_k      # Strictly negative: dt < 0

    # 2. Rollout trajectory with frozen base up to step k to obtain state x_k
    with torch.no_grad():
        x_k = scheduler.init_latents.clone()
        for i in range(k):
            s_i, s_next_i = sigmas[i], sigmas[i + 1]
            v_i = model(x_k, s_i, prompt_embeds["text_p"], prompt_embeds["text_s"])
            x_k = x_k + (s_next_i - s_i) * v_i

    # 3. Action at step k under active policy theta
    # Action a_k is computed with gradients enabled
    v_k = model(x_k, sigma_k, prompt_embeds["text_p"], prompt_embeds["text_s"])
    a_k = x_k + dt * v_k           # a_k = F_k(x_k; theta, c)

    # 4. Sample isotropic Gaussian perturbation direction
    epsilon = torch.randn_like(a_k)
    a_pos = (a_k + delta * epsilon).detach()
    a_neg = (a_k - delta * epsilon).detach()

    # 5. Low-Cost Short Lookahead Proxy Evaluator (G_L)
    with torch.no_grad():
        v_next_pos = model(a_pos, sigma_next, prompt_embeds["text_p"], prompt_embeds["text_s"])
        v_next_neg = model(a_neg, sigma_next, prompt_embeds["text_p"], prompt_embeds["text_s"])
        
        # Exact linear clean lookaheads at sigma_{k+1}
        x_hat_pos = a_pos - sigma_next * v_next_pos
        x_hat_neg = a_neg - sigma_next * v_next_neg
        
        # Decode and score
        rgb_pos = vae((x_hat_pos / 1.5305) + 0.0609)
        rgb_neg = vae((x_hat_neg / 1.5305) + 0.0609)
        q_short_pos = reward_fn(rgb_pos, prompt_embeds)
        q_short_neg = reward_fn(rgb_neg, prompt_embeds)

        # Antithetic proxy action gradient
        scalar_diff_L = (q_short_pos - q_short_neg) / (2.0 * delta)
        G_L = scalar_diff_L * epsilon

    # 6. Bernoulli Residual Correction Decision
    B = 1.0 if (torch.rand(1).item() < p_full) else 0.0

    if B == 1.0:
        # Evaluate expensive terminal rollout from sigma_{k+1} to clean data (sigma=0)
        with torch.no_grad():
            cur_pos, cur_neg = a_pos.clone(), a_neg.clone()
            for j in range(k + 1, K):
                s_j, s_next_j = sigmas[j], sigmas[j + 1]
                dt_j = s_next_j - s_j
                v_j_pos = model(cur_pos, s_j, prompt_embeds["text_p"], prompt_embeds["text_s"])
                v_j_neg = model(cur_neg, s_j, prompt_embeds["text_p"], prompt_embeds["text_s"])
                cur_pos = cur_pos + dt_j * v_j_pos
                cur_neg = cur_neg + dt_j * v_j_neg

            rgb_full_pos = vae((cur_pos / 1.5305) + 0.0609)
            rgb_full_neg = vae((cur_neg / 1.5305) + 0.0609)
            q_full_pos = reward_fn(rgb_full_pos, prompt_embeds)
            q_full_neg = reward_fn(rgb_full_neg, prompt_embeds)

            scalar_diff_H = (q_full_pos - q_full_neg) / (2.0 * delta)
            G_H = scalar_diff_H * epsilon

        # Unbiased ReCT residual correction
        G_ReCT = G_L + (1.0 / p_full) * (G_H - G_L)
    else:
        G_ReCT = G_L

    # 7. Gradient norm clipping guard
    norm_G = torch.norm(G_ReCT)
    if norm_G > 1.0:
        G_ReCT = G_ReCT * (1.0 / norm_G)

    # 8. Solver VJP Surrogate Policy Loss
    # Negative dot product: maximizing reward corresponds to minimizing loss
    loss_policy = -torch.sum(a_k * G_ReCT.detach()) / float(K)

    optimizer.zero_grad()
    loss_policy.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "loss": loss_policy.item(),
        "step_k": k,
        "corrected": bool(B == 1.0),
        "norm_G": norm_G.item()
    }


# ==============================================================================
# ALGORITHM 6: ReCT-Flow LoRA Sampling (Standard Flow Euler)
# ==============================================================================
@torch.no_grad()
def sample_rect_flow(
    model: torch.nn.Module,        # MMDiT with fine-tuned LoRA
    scheduler,                     # FlowMatchEulerDiscreteScheduler
    prompt_embeds: dict,
    cfg_scale: float = 5.0,
) -> torch.Tensor:
    latents = scheduler.init_latents
    sigmas = scheduler.sigmas

    for k in range(len(sigmas) - 1):
        s_curr = sigmas[k]
        s_next = sigmas[k + 1]
        dt = s_next - s_curr # dt < 0

        # Standard forward pass with CFG
        v_uncond = model(latents, s_curr, prompt_embeds["null_p"], prompt_embeds["null_s"])
        v_cond   = model(latents, s_curr, prompt_embeds["text_p"], prompt_embeds["text_s"])
        v_base   = v_uncond + cfg_scale * (v_cond - v_uncond)

        latents = latents + dt * v_base

    return latents
```

---

## 6. Cross-Method Mathematical Synthesis & Comparison Matrix

| Architectural Dimension | TDP-Flow | SR-Flow R1 v2 | SR-Flow R2 v2 | ReCT-Flow |
|:---|:---|:---|:---|:---|
| **Alignment Paradigm** | Trajectory Velocity Drift | Test-Time Optimal Control | Amortized Guidance Distillation | Residual Policy Gradient RL |
| **Trainable Modules** | Sidecar Network (`SidecarSD3V4`) | **None** (100% Training-Free) | Student Sidecar (`AmortizedRewardSidecar`) | MMDiT Attention LoRA ($r=32$) |
| **Trainable Parameters** | $\sim 5.0 \times 10^6$ (~5.0M) | **0** (Frozen inference) | $\sim 1.23 \times 10^6$ (~1.23M) | $\sim 15.9 \times 10^6$ (~15.9M) |
| **Primary Feedback Source** | Offline Pairwise Dataset (Pick-a-Pic) | Online Differentiable Reward Model | Distilled Teacher Trajectories | Online Differentiable Reward Model |
| **Objective / Loss Formulation** | $\mathcal{L}_{\text{pref}}(\beta) + 0.05\mathcal{L}_{\text{kin}}$ | Reward gradient ascent $\nabla_{x_\sigma} R$ | Balanced $\mathcal{L}_{\text{RMS-MSE}} + 0.5\mathcal{L}_{\text{cos}} + 0.05\mathcal{L}_{\text{kin}}$ | Solver VJP Policy Loss $-\langle a_k, G_{\text{ReCT}} \rangle$ |
| **Clean Lookahead Equation** | $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_{\text{base}}$ | $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_{\text{base}}$ | $\widehat{x}_{\text{data}} = x_\sigma - \sigma v_{\text{base}}$ | $\widehat{x}_{\text{data}} = a_k - \sigma_{k+1} v_\theta$ |
| **Temporal Schedule** | Late schedule $\sqrt{1 - \sigma}$ | Cosine window $[0.25, 0.90]$ | Cosine window $[0.25, 0.90]$ | Uniform step selection $k \sim \mathcal{U}(0, K-1)$ |
| **Gradient Regularization** | Hyperbolic radial $\tanh(\|u\|/\kappa)$ | Scale-before-bound $\|v_{\text{base}}\|_{\text{RMS}}$ | Guarded cosine ($\epsilon_{\text{safe}}=10^{-3}$) | Bernoulli IPW + Norm Clip ($M=1.0$) |
| **Solver Step Sensitivity** | Additive velocity offset $\widetilde{v}$ | Additive velocity offset $\widetilde{v}$ | Additive velocity offset $\widetilde{v}$ | Direct action $a_k = x_k + \Delta \sigma_k v$ |
| **Inference Latency (s)** | $\sim 3.62\text{s}$ (+$1.7\%$) | $\sim 9.59\text{s}$ (+$169\%$) | $\sim 3.43\text{s}$ ($-3.6\%$) | $\sim 3.56\text{s}$ ($0.0\%$ overhead) |
| **Peak Inference VRAM** | $\sim 2658\text{ MB}$ | $\sim 6987\text{ MB}$ | $\sim 2666\text{ MB}$ | $\sim 2653\text{ MB}$ |
| **Key Failure Mode Guard** | Gradient scale clamp in FP32 | Mode B detaches MMDiT autograd | Balanced $\mathcal{O}(1)$ distillation loss | Conditional unbiasedness proof |

---

## 7. Mathematical References & Citations
1. **Flow Matching for Generative Modeling:** Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nicklas, M. Le, *ICLR 2023*.
2. **Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow:** X. Liu, C. Gong, Q. Liu, *ICLR 2023*.
3. **Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3):** P. Esser et al., *arXiv:2403.03206, 2024*.
4. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model:** R. Rafailov et al., *NeurIPS 2023*.
5. **Diffusion-DPO: Direct Preference Optimization for Diffusion Models:** B. Wallace et al., *CVPR 2024*.
6. **ReCT-Flow Technical Specification & Audit Reports:** `experiment_downscale/rect_flow.py`, `new_method/STEER_FLOW_REWARD_SPEC.md`, *po repository, 2026*.
