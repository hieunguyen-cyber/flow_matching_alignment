"""Baseline: AlignFlow (Semi-Discrete Optimal Transport for Flow-Based Generative Models).

Reference:
    Lingkai Kong, Molei Tao, Yang Liu, Bryan Wang, Jinmiao Fu, Chien-Chih Wang, Huidong Liu.
    "AlignFlow: Improving Flow-Based Generative Models with Semi-Discrete Optimal Transport."
    ICLR 2026 (`papers/2510.15038v2.pdf`).

Formulation:
    1. Stage 1 (Algorithm 2): Solve the Semi-Discrete Optimal Transport (SDOT) dual vector
       g = [g_i]_{i in I} maximizing E(g) = sum_i int_{L_i(g)} (c(x, x_1^i) - g_i) dp_0(x) + <g, b>
       with squared Euclidean cost c(x_0, x_1^i) = ||x_0 - x_1^i||^2 / D, Laguerre-cell / entropic
       softmax assignment h_j, EMA-smoothed gradient nabla E(g) = (1/B) sum_j h_j - b, and Adam.
    2. Stage 2 (Algorithm 3): Pair each i.i.d. noise sample x_noise ~ N(0, I) to its optimal
       SDOT Laguerre-cell data sample m = phi(x_noise; g) = argmin_i (c(x_noise, x_1^i) - g_i),
       and train the Flow Matching velocity field on the OT-coupled preferred distribution {x_w^i}:
           L_AlignFlow(theta) = E[ ||v_theta((1-sigma)*x_w^m + sigma*x_noise, sigma, c^m)
                                     - (x_noise - x_w^m)||^2 ].
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    load_sd35_transformer,
    resolve_offline_pair_tensors,
)
from experiment.core.lora import (
    SD35_LORA_TARGET_MODULES,
    SD35DenoiserWrapper,
    compute_lora_b_norm,
    enable_grad_checkpointing_for_lora,
    inject_sd35_lora_adapters,
    save_unified_lora_checkpoint,
)
from experiment.core.path import diffusers_target_velocity, interpolate_path
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)

METHOD_NAME = "alignflow"
REQUIRES_TRAINING = True


def compute_pairwise_sq_cost(noise_flat: Tensor, data_flat: Tensor) -> Tensor:
    """Computes dimension-normalized squared Euclidean cost matrix c(x_0^j, x_1^i) = ||x_0^j - x_1^i||^2 / D."""
    dim = float(noise_flat.shape[-1])
    x2 = noise_flat.pow(2).sum(dim=1, keepdim=True)
    y2 = data_flat.pow(2).sum(dim=1, keepdim=True).T
    cross = noise_flat @ data_flat.T
    return (x2 + y2 - 2.0 * cross).clamp(min=0.0) / dim


def sdot_assign_noise_to_data(
    noise_batch: Tensor,
    data_points: Tensor,
    dual_weights: Tensor,
) -> Tensor:
    """Exact AlignFlow Eq. (5) Laguerre cell map: phi(x_0; g) = argmin_i (c(x_0, x_1^i) - g_i)."""
    noise_flat = noise_batch.float().reshape(noise_batch.shape[0], -1)
    data_flat = data_points.float().reshape(data_points.shape[0], -1).to(noise_flat.device)
    g = dual_weights.float().to(noise_flat.device)
    cost = compute_pairwise_sq_cost(noise_flat, data_flat)
    return torch.argmin(cost - g.unsqueeze(0), dim=1)


def solve_sdot_dual_weights(
    data_points: Tensor,
    *,
    num_iters: int = 200,
    batch_size: int = 64,
    lr: float = 1e-2,
    entropic_eps: float = 0.05,
    ema_beta: float = 0.99,
    seed: int = 42,
) -> Tuple[Tensor, Dict[str, float]]:
    """Exact AlignFlow Algorithm 2: Semi-Discrete Optimal Transport dual weight optimization."""
    device = data_points.device
    n_data = int(data_points.shape[0])
    data_flat = data_points.float().reshape(n_data, -1)
    dim = int(data_flat.shape[1])
    target_mass = torch.full((n_data,), 1.0 / float(n_data), device=device, dtype=torch.float32)

    g = torch.zeros(n_data, device=device, dtype=torch.float32, requires_grad=True)
    g_ema = torch.zeros(n_data, device=device, dtype=torch.float32)
    grad_ema = torch.zeros(n_data, device=device, dtype=torch.float32)
    opt = torch.optim.Adam([g], lr=float(lr))
    gen = torch.Generator(device=device).manual_seed(int(seed))

    last_l1 = 0.0
    for _ in range(max(1, int(num_iters))):
        noise = torch.randn((int(batch_size), dim), generator=gen, device=device, dtype=torch.float32)
        with torch.no_grad():
            cost = compute_pairwise_sq_cost(noise, data_flat)
            shifted = cost - g.detach().unsqueeze(0)
            if entropic_eps > 0.0:
                h = F.softmax(-shifted / float(entropic_eps), dim=1)
            else:
                idx = torch.argmin(shifted, dim=1)
                h = F.one_hot(idx, num_classes=n_data).float()
            # Maximize E(g) with nabla E(g) = b - mean(h) => minimize -E(g) with grad = mean(h) - b
            neg_grad = h.mean(dim=0) - target_mass
            grad_ema = float(ema_beta) * grad_ema + (1.0 - float(ema_beta)) * neg_grad
            last_l1 = float(grad_ema.abs().sum().item())

        opt.zero_grad(set_to_none=True)
        g.grad = grad_ema.clone()
        opt.step()
        with torch.no_grad():
            # Keep dual weights zero-mean (shift invariant)
            g.sub_(g.mean())
            g_ema = float(ema_beta) * g_ema + (1.0 - float(ema_beta)) * g.detach()

    return g_ema.detach(), {"sdot_l1_mass_error": last_l1, "num_data": float(n_data)}


def train_sd35_alignflow(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    transformer: Optional[nn.Module] = None,
    pipe: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 512,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 1e-5,
    sdot_iters: int = 200,
    sdot_batch_size: int = 64,
    sdot_lr: float = 1e-2,
    sdot_eps: float = 0.05,
    rank: int = 8,
    alpha: float = 8.0,
    max_grad_norm: float = 1.0,
    drop_t5: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains SD3.5-Medium LoRA via AlignFlow (Algorithm 2 SDOT + Algorithm 3 OT-coupled FM on winners)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    enable_sdpa()

    if transformer is None:
        if pipe is not None and getattr(pipe, "transformer", None) is not None:
            transformer = pipe.transformer
        else:
            transformer = load_sd35_transformer(model_id, dev, run_dtype, hf_token=hf_token)
    transformer = transformer.to(dev)
    transformer.requires_grad_(False)
    enable_grad_checkpointing_for_lora(transformer)
    lora_params = inject_sd35_lora_adapters(transformer, rank=rank, alpha=alpha)
    wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0001)

    w_all, _l_all, pooled_all, ehs_all = resolve_offline_pair_tensors(cache_data, batch, dev)
    # Stage 1: Compute SDOT dual weights g on CPU/device over the preferred winner distribution
    w_sdot = w_all.to(device=dev, dtype=torch.float32) if w_all.numel() * 4 < 512 * 1024 * 1024 else w_all.float().cpu()
    dual_weights, sdot_metrics = solve_sdot_dual_weights(
        w_sdot,
        num_iters=int(sdot_iters),
        batch_size=int(sdot_batch_size),
        lr=float(sdot_lr),
        entropic_eps=float(sdot_eps),
        seed=seed,
    )

    n_samples = w_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))
    accum = max(1, int(grad_accum))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    # Stage 2 (Algorithm 3): Sample i.i.d. noise, pair via SDOT Laguerre map, train Flow Matching
    for step in range(1, int(steps) + 1):
        x_noise = torch.randn((bs, *w_all.shape[1:]), device=w_sdot.device, dtype=torch.float32)
        matched_idx = sdot_assign_noise_to_data(x_noise, w_sdot, dual_weights).to(w_all.device)
        x_0 = w_all[matched_idx].to(device=dev, dtype=torch.float32)
        x_noise_dev = x_noise.to(device=dev, dtype=torch.float32)
        ctx = {
            "encoder_hidden_states": ehs_all[matched_idx].to(device=dev),
            "pooled_projections": pooled_all[matched_idx].to(device=dev),
        }
        sigma = torch.rand(bs, 1, 1, 1, device=dev, dtype=torch.float32) * 0.998 + 0.001
        x_sigma = interpolate_path(x_0, x_noise_dev, sigma)
        u_target = diffusers_target_velocity(x_0, x_noise_dev)
        v_pred = wrapper(x_sigma, sigma.reshape(bs), ctx)
        loss = F.mse_loss(v_pred.float(), u_target.float())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite AlignFlow loss at step {step}")

        window_start = (step - 1) // accum * accum
        window_size = min(accum, int(steps) - window_start)
        (loss / float(window_size)).backward()
        if step % accum == 0 or step == int(steps):
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar(METHOD_NAME, denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method=METHOD_NAME,
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
    )
    manifest = build_train_manifest(
        method=METHOD_NAME,
        model_id=model_id,
        ckpt_path=ckpt_path,
        t0=t0,
        steps_completed=int(steps),
        trainable_params=sum(p.numel() for p in lora_params),
        nonzero_weight_norm=compute_lora_b_norm(transformer),
        drop_t5=drop_t5,
        dtype=run_dtype,
        seed=seed,
        final_loss=final_loss,
        configuration={
            "steps": steps,
            "batch_size": bs,
            "grad_accum": accum,
            "lr": lr,
            "sdot_iters": sdot_iters,
            "sdot_eps": sdot_eps,
            "rank": rank,
            "alpha": alpha,
            **sdot_metrics,
        },
    )
    del optimizer, wrapper, transformer, lora_params, w_sdot, dual_weights
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "compute_pairwise_sq_cost",
    "sdot_assign_noise_to_data",
    "solve_sdot_dual_weights",
    "train_sd35_alignflow",
]
