"""Baseline: PC-Diffusion (Preference Classifier Guidance for Diffusion / Flow Matching).

Reference:
    Shaomeng Wang, He Wang, Xiaolu Wei, Longquan Dai, Jinhui Tang.
    "PC-Diffusion: Aligning Diffusion Models with Human Preferences via Preference Classifier."
    arXiv:2025 (`papers/pc_diffusion_arxiv2025.pdf`).

Formulation (adapted to SD3.5 reverse-sigma Rectified Flow, sigma: 1 -> 0):
    1. Lightweight Preference Classifier S_theta(x_sigma, sigma, c) in (0, 1), trained
       reference-free on preference pairs (x^w, x^l) via Eq. (7):
           L_PC(theta) = -E[ log sigmoid( beta_T * (
               (log S_theta(x_{sigma_next}^w) - log S_theta(x_sigma^w))
               - (log S_theta(x_{sigma_next}^l) - log S_theta(x_sigma^l))
           )) ]
       where sigma_next = max(sigma - delta_sigma, 0) corresponds to x_{t-1} (less noisy).
    2. Preference-guided sampling via Eq. (11) and Algorithm 1 (with optional Z-Sampling
       monotonicity enforcement S_theta(x_{next}) >= S_theta(x_curr)):
           x_{next} = x_{base_next} + gamma * sigma^2 * grad_{x_sigma} log S_theta(x_sigma, sigma, c).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    resolve_offline_pair_tensors,
)
from experiment.core.path import interpolate_path
from experiment.core.utils import cleanup_vram, enable_sdpa, resolve_device_and_dtype, seed_all
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "pc_diffusion"
REQUIRES_TRAINING = True


class PreferenceClassifier(nn.Module):
    """Lightweight time- and prompt-conditioned latent Preference Classifier S_theta(x, sigma, c) in (0, 1)."""

    def __init__(
        self,
        in_channels: int = 16,
        cond_dim: int = 2048,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)

        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logit(
        self,
        x_sigma: Tensor,
        sigma: Tensor,
        pooled_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Returns raw preference logit z_theta(x_sigma, sigma, c) of shape (B,)."""
        h = self.conv_in(x_sigma.float()).mean(dim=(2, 3))
        t_in = sigma.float().reshape(-1, 1)
        if t_in.shape[0] == 1 and h.shape[0] > 1:
            t_in = t_in.expand(h.shape[0], 1)
        h = h + self.time_mlp(t_in)
        if pooled_cond is not None:
            c_in = pooled_cond.float()
            if c_in.ndim > 2:
                c_in = c_in.mean(dim=1)
            if c_in.shape[-1] == self.cond_dim:
                if c_in.shape[0] == 1 and h.shape[0] > 1:
                    c_in = c_in.expand(h.shape[0], -1)
                h = h + self.cond_proj(c_in)
        return self.head(h).squeeze(-1)

    def forward(
        self,
        x_sigma: Tensor,
        sigma: Tensor,
        pooled_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Returns probability S_theta(x_sigma, sigma, c) = sigmoid(logit) in (0, 1)."""
        return torch.sigmoid(self.forward_logit(x_sigma, sigma, pooled_cond))

    def log_score(
        self,
        x_sigma: Tensor,
        sigma: Tensor,
        pooled_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Numerically stable log S_theta(x_sigma, sigma, c) = log sigmoid(logit)."""
        return F.logsigmoid(self.forward_logit(x_sigma, sigma, pooled_cond))


def compute_pc_diffusion_loss(
    log_s_w_prev: Tensor,
    log_s_w_curr: Tensor,
    log_s_l_prev: Tensor,
    log_s_l_curr: Tensor,
    beta_t: float = 10.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes exact PC-Diffusion Eq. (7) reference-free preference classifier loss.

    Args:
        log_s_w_prev: log S_theta(x_{t-1}^w) (cleaner winner state).
        log_s_w_curr: log S_theta(x_t^w) (noisier winner state).
        log_s_l_prev: log S_theta(x_{t-1}^l) (cleaner loser state).
        log_s_l_curr: log S_theta(x_t^l) (noisier loser state).
        beta_t: Effective scaling factor (beta * T in Eq. 7).
    """
    if not math.isfinite(beta_t) or beta_t <= 0.0:
        raise ValueError("beta_t must be finite and positive")
    delta_w = log_s_w_prev.float() - log_s_w_curr.float()
    delta_l = log_s_l_prev.float() - log_s_l_curr.float()
    margin = delta_w - delta_l
    loss = -F.logsigmoid(float(beta_t) * margin).mean()
    return loss, {
        "loss_pc_diffusion": float(loss.detach()),
        "margin": float(margin.mean().detach()),
        "delta_w": float(delta_w.mean().detach()),
        "delta_l": float(delta_l.mean().detach()),
    }


def pc_diffusion_guided_step(
    x_sigma: Tensor,
    v_base: Tensor,
    sigma: float,
    dt: float,
    classifier: PreferenceClassifier,
    pooled_cond: Optional[Tensor] = None,
    gamma: float = 1.0,
    max_z_retries: int = 0,
    max_grad_norm: float = 10.0,
) -> Tensor:
    """Performs one PC-Diffusion guided step (Eq. 11) with optional Algorithm 1 Z-Sampling rejection.

    In reverse-sigma Rectified Flow (dt = sigma_next - sigma < 0):
        x_next = (x_sigma + dt * v_base) + gamma * sigma^2 * grad_{x_sigma} log S_theta(x_sigma, sigma, c).
    """
    sigma_t = torch.full((x_sigma.shape[0],), float(sigma), device=x_sigma.device, dtype=torch.float32)
    sigma_next = max(0.0, float(sigma + dt))
    sigma_next_t = torch.full((x_sigma.shape[0],), sigma_next, device=x_sigma.device, dtype=torch.float32)

    cur_x = x_sigma.detach()
    x_cand = cur_x + float(dt) * v_base
    for attempt in range(max(0, int(max_z_retries)) + 1):
        with torch.enable_grad():
            x_req = cur_x.float().detach().requires_grad_(True)
            log_s_curr = classifier.log_score(x_req, sigma_t, pooled_cond)
            grad = torch.autograd.grad(log_s_curr.sum(), x_req)[0]
        if max_grad_norm > 0:
            grad_norm = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            scale = torch.clamp(max_grad_norm / grad_norm, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
            grad = grad * scale
        correction = float(gamma) * (float(sigma) ** 2) * grad.to(cur_x.dtype)
        x_cand = cur_x + float(dt) * v_base + correction
        if max_z_retries <= 0 or attempt >= max_z_retries:
            break
        with torch.no_grad():
            s_curr = float(log_s_curr.mean().item())
            s_next = float(classifier.log_score(x_cand, sigma_next_t, pooled_cond).mean().item())
            if s_next >= s_curr:
                break
            # Z-Sampling inversion step Phi(x_cand, t) = x_cand - dt * v_base (reverse Euler back to sigma)
            cur_x = x_cand - float(dt) * v_base
    return x_cand


class PCDiffusionSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Inference-time preference classifier steering wrapper for SD3.5 generation."""

    def __init__(
        self,
        classifier: Optional[PreferenceClassifier] = None,
        gamma: float = 1.0,
        max_grad_norm: float = 10.0,
    ) -> None:
        super().__init__()
        self.classifier = classifier
        self.gamma = float(gamma)
        self.max_grad_norm = float(max_grad_norm)

    def load_classifier_checkpoint(self, checkpoint_path: Union[str, Path], device: Union[str, torch.device]) -> None:
        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        cfg = payload.get("classifier_config", {})
        clf = PreferenceClassifier(
            in_channels=int(cfg.get("in_channels", 16)),
            cond_dim=int(cfg.get("cond_dim", 2048)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
        )
        clf.load_state_dict(payload["classifier_state_dict"])
        clf.to(device).eval().requires_grad_(False)
        self.classifier = clf

    def compute_steering_drift(
        self,
        z_t: Tensor,
        t: Tensor,
        prompt_embeds: Tensor,
        v_base: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        """Converts Eq. (11) state correction +gamma*sigma^2*grad log S_theta into equivalent velocity drift."""
        if self.classifier is None:
            return torch.zeros_like(v_base)
        sigma_t = kwargs.get("sigma_t")
        sigma_val = float(sigma_t.mean().item()) if sigma_t is not None else float(t.float().mean().item() / 1000.0)
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        total_steps = max(1, int(kwargs.get("total_steps", 20)))
        abs_dt = 1.0 / float(total_steps)
        eff_gamma = self.gamma * steering_scale
        if abs(eff_gamma) <= 1e-12 or sigma_val <= 1e-6:
            return torch.zeros_like(v_base)

        sigma_tensor = torch.full((z_t.shape[0],), sigma_val, device=z_t.device, dtype=torch.float32)
        with torch.enable_grad():
            x_req = z_t.float().detach().requires_grad_(True)
            log_s = self.classifier.log_score(x_req, sigma_tensor, prompt_embeds)
            grad = torch.autograd.grad(log_s.sum(), x_req)[0]
        if self.max_grad_norm > 0:
            gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            clip = torch.clamp(self.max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
            grad = grad * clip
        # Euler update is z_{next} = z_t + dt * (v_base + delta_v) with dt = -abs_dt < 0,
        # so adding +gamma*sigma^2*grad to z_{next} corresponds to delta_v = -(gamma*sigma^2/abs_dt)*grad.
        return (-eff_gamma * (sigma_val**2) / abs_dt) * grad.to(v_base.dtype)


def train_sd35_pc_diffusion(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 512,
    batch_size: int = 2,
    lr: float = 1e-5,
    beta_t: float = 10.0,
    num_diffusion_steps: int = 20,
    hidden_dim: int = 128,
    max_grad_norm: float = 1.0,
    drop_t5: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    step_logger: Optional[StepLogCallback] = None,
    **unused_kwargs: Any,
) -> Dict[str, Any]:
    """Trains the lightweight PC-Diffusion PreferenceClassifier S_theta (frozen backbone, reference-free)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    enable_sdpa()

    w_all, l_all, pooled_all, _ = resolve_offline_pair_tensors(cache_data, batch, dev)
    n_samples = w_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))
    in_channels = int(w_all.shape[1])
    cond_dim = int(pooled_all.shape[-1])

    classifier = PreferenceClassifier(
        in_channels=in_channels,
        cond_dim=cond_dim,
        hidden_dim=int(hidden_dim),
    ).to(dev)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=float(lr), weight_decay=1e-4)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    gen = torch.Generator().manual_seed(seed)
    delta_sigma = 1.0 / float(max(2, int(num_diffusion_steps)))

    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (bs,), generator=gen).to(w_all.device)
        x_w = w_all[idx].to(device=dev, dtype=torch.float32)
        x_l = l_all[idx].to(device=dev, dtype=torch.float32)
        pooled = pooled_all[idx].to(device=dev, dtype=torch.float32)

        eps = torch.randn_like(x_w)
        # Sample sigma_curr in [delta_sigma, 1.0] and cleaner state sigma_prev = sigma_curr - delta_sigma
        sigma_curr = delta_sigma + (1.0 - delta_sigma) * torch.rand(bs, 1, 1, 1, device=dev, dtype=torch.float32)
        sigma_prev = (sigma_curr - delta_sigma).clamp(min=0.0)

        x_w_curr = interpolate_path(x_w, eps, sigma_curr)
        x_w_prev = interpolate_path(x_w, eps, sigma_prev)
        x_l_curr = interpolate_path(x_l, eps, sigma_curr)
        x_l_prev = interpolate_path(x_l, eps, sigma_prev)

        log_s_w_curr = classifier.log_score(x_w_curr, sigma_curr.reshape(bs), pooled)
        log_s_w_prev = classifier.log_score(x_w_prev, sigma_prev.reshape(bs), pooled)
        log_s_l_curr = classifier.log_score(x_l_curr, sigma_curr.reshape(bs), pooled)
        log_s_l_prev = classifier.log_score(x_l_prev, sigma_prev.reshape(bs), pooled)

        loss, _ = compute_pc_diffusion_loss(
            log_s_w_prev=log_s_w_prev,
            log_s_w_curr=log_s_w_curr,
            log_s_l_prev=log_s_l_prev,
            log_s_l_curr=log_s_l_curr,
            beta_t=float(beta_t),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite PC-Diffusion loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    ckpt_path = out_path / "best.pt"
    param_norm = float(math.sqrt(sum(float(p.detach().float().pow(2).sum()) for p in classifier.parameters())))
    payload = {
        "schema": "pc_diffusion_classifier_v1",
        "method": METHOD_NAME,
        "model_id": model_id,
        "classifier_config": {
            "in_channels": in_channels,
            "cond_dim": cond_dim,
            "hidden_dim": int(hidden_dim),
        },
        "classifier_state_dict": {k: v.detach().cpu() for k, v in classifier.state_dict().items()},
    }
    torch.save(payload, ckpt_path)

    manifest = build_train_manifest(
        method=METHOD_NAME,
        model_id=model_id,
        ckpt_path=ckpt_path,
        t0=t0,
        steps_completed=int(steps),
        trainable_params=sum(p.numel() for p in classifier.parameters()),
        nonzero_weight_norm=param_norm,
        drop_t5=drop_t5,
        dtype=run_dtype,
        seed=seed,
        final_loss=final_loss,
        configuration={
            "steps": steps,
            "batch_size": bs,
            "lr": lr,
            "beta_t": beta_t,
            "num_diffusion_steps": num_diffusion_steps,
            "hidden_dim": hidden_dim,
        },
    )
    del optimizer, classifier
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "PCDiffusionSteeringModel",
    "PreferenceClassifier",
    "REQUIRES_TRAINING",
    "compute_pc_diffusion_loss",
    "pc_diffusion_guided_step",
    "train_sd35_pc_diffusion",
]
