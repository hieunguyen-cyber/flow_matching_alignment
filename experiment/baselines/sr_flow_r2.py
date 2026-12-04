"""Baseline 07: SR-Flow R2 (Amortized Reward Sidecar distilled from SR-Flow R1 teacher)."""

from __future__ import annotations

import inspect
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    prepare_online_prompts_and_pipe,
    rollout_sigmas,
)
from experiment.baselines.sr_flow_r1 import (
    SRFlowRegime1Model,
    compute_clean_lookahead,
    compute_normalized_tau,
    hyperbolic_radial_bound,
    sr_temporal_schedule,
)
from experiment.core.lora import SD35DenoiserWrapper
from experiment.core.rewards import create_reward_function
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "sr_flow_r2"
REQUIRES_TRAINING = True


class SRResBlock(nn.Module):
    """Time-and-text conditioned residual block for AmortizedRewardSidecar."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.n1 = nn.GroupNorm(8, width)
        self.n2 = nn.GroupNorm(8, width)
        self.c1 = nn.Conv2d(width, width, 3, padding=1)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.cond = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x))) + self.cond(cond_emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return x + h


class SRSpatialCrossAttn(nn.Module):
    """2x-downsampled Spatial Self-Attention + Token-level Text Cross-Attention (P-R2.3)."""

    def __init__(
        self,
        width: int,
        text_dim: int = 768,
        attn_dim: int = 64,
        num_heads: int = 4,
        seq_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        effective_seq_dim = int(text_dim if seq_dim is None else seq_dim)
        self.text_dim = int(text_dim)
        self.seq_dim = effective_seq_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.norm_self = nn.GroupNorm(8, width)
        self.self_qkv = nn.Linear(width, attn_dim * 3)
        self.self_proj = nn.Linear(attn_dim, width)
        self.norm_cross = nn.GroupNorm(8, width)
        self.cross_q = nn.Linear(width, attn_dim)
        self.cross_kv = nn.Linear(effective_seq_dim, attn_dim * 2)
        self.cross_proj = nn.Linear(attn_dim, width)
        nn.init.zeros_(self.self_proj.weight)
        nn.init.zeros_(self.self_proj.bias)
        nn.init.zeros_(self.cross_proj.weight)
        nn.init.zeros_(self.cross_proj.bias)

    def forward(self, x: torch.Tensor, text_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, c, h, w = x.shape
        down = h >= 8 and w >= 8
        xw = F.avg_pool2d(x, 2, 2) if down else x
        _, _, hs, ws = xw.shape
        n = hs * ws
        s = self.norm_self(xw).flatten(2).transpose(1, 2)
        qkv = self.self_qkv(s).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out_self = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        out_self = self.self_proj(out_self.transpose(1, 2).reshape(b, n, -1)).transpose(1, 2).view(b, c, hs, ws)
        if down:
            out_self = F.interpolate(out_self, size=(h, w), mode="bilinear", align_corners=False)
        x = x + out_self
        if text_hidden is not None:
            th = text_hidden.float()
            if th.shape[-1] != self.cross_kv.in_features:
                raise ValueError(
                    f"SRSpatialCrossAttn expected text_hidden last dim {self.cross_kv.in_features}, "
                    f"got {th.shape[-1]} (shape={tuple(th.shape)})"
                )
            cw = F.avg_pool2d(x, 2, 2) if down else x
            q_in = self.norm_cross(cw).flatten(2).transpose(1, 2)
            q = self.cross_q(q_in).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.cross_kv(th).view(b, th.shape[1], 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            out_cross = F.scaled_dot_product_attention(q, kv[0], kv[1])
            out_cross = (
                self.cross_proj(out_cross.transpose(1, 2).reshape(b, n, -1)).transpose(1, 2).view(b, c, hs, ws)
            )
            if down:
                out_cross = F.interpolate(out_cross, size=(h, w), mode="bilinear", align_corners=False)
            x = x + out_cross
        return x


def _sinusoidal_time_emb(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(half, 1)
    )
    args = tau.float().view(-1, 1) * freqs.view(1, -1) * 100.0
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AmortizedRewardSidecar(nn.Module):
    """Improved sidecar (~1.2M params) with dual-latent [z0_hat, z_t] + Cross-Attn."""

    def __init__(
        self,
        channels: int = 4,
        text_dim: int = 768,
        width: int = 128,
        kappa: float = 1.5,
        seq_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        effective_seq_dim = int(text_dim if seq_dim is None else seq_dim)
        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.seq_dim = effective_seq_dim
        self.width = int(width)
        self.kappa = float(kappa)
        self.config = {
            "channels": self.channels,
            "text_dim": self.text_dim,
            "seq_dim": self.seq_dim,
            "width": self.width,
            "kappa": self.kappa,
        }
        self.proj_in = nn.Conv2d(channels * 2, width, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.text_proj = nn.Linear(text_dim, width)
        self.block1 = SRResBlock(width)
        self.block2 = SRResBlock(width)
        self.attn = SRSpatialCrossAttn(
            width, text_dim=text_dim, attn_dim=64, num_heads=4, seq_dim=effective_seq_dim
        )
        self.block3 = SRResBlock(width)
        self.norm_out = nn.GroupNorm(8, width)
        self.proj_out = nn.Conv2d(width, channels, 3, padding=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        z_in: torch.Tensor,
        tau: torch.Tensor,
        prompt_embeds: torch.Tensor,
        z_t: Optional[torch.Tensor] = None,
        text_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(_sinusoidal_time_emb(tau, self.width))
        txt = prompt_embeds.float()
        if txt.shape[-1] != self.text_dim:
            raise ValueError(
                f"AmortizedRewardSidecar expected prompt_embeds last dim {self.text_dim}, "
                f"got {txt.shape[-1]} (shape={tuple(txt.shape)})"
            )
        cond = t_emb + self.text_proj(txt)
        z_noisy = z_t.float() if z_t is not None else z_in.float()
        x_cat = torch.cat([z_in.float(), z_noisy], dim=1)
        h = self.proj_in(x_cat)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        h = self.attn(h, text_hidden=text_hidden)
        h = self.block3(h, cond)
        raw = self.proj_out(F.silu(self.norm_out(h)))
        return raw.to(z_in.dtype)


def compute_guarded_cosine_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lam_cos: float = 0.5,
    lam_kin: float = 0.05,
    eps_safe: float = 0.001,
) -> torch.Tensor:
    """Balanced O(1) distillation loss: L_RMS-MSE + lam_cos * L_cos_guarded + lam_kin * L_kin."""
    p = pred.float().flatten(1)
    g = target.float().flatten(1)
    g_norm = g.norm(dim=-1)
    valid = (g_norm > 1e-6).float()
    p_norm_safe = (p.square().sum(dim=-1) + eps_safe**2).sqrt()
    cos_sim = (p * g).sum(dim=-1) / (p_norm_safe * (g_norm + 1e-8))
    l_cos = ((1.0 - cos_sim) * valid).sum() / valid.sum().clamp(min=1.0)
    g_ms = g.square().mean(dim=-1) + 1e-8
    l_rms_mse = ((p - g).square().mean(dim=-1) / g_ms * valid).sum() / valid.sum().clamp(min=1.0)
    l_kin = p.square().mean()
    return l_rms_mse + float(lam_cos) * l_cos + float(lam_kin) * l_kin


class SRFlowRegime2Model(UnifiedFlowMatchingSteeringInterface):
    """Regime 2: Improved Amortized Sidecar Distillation (SR-Flow R2 v2)."""

    requires_grad_in_sampling: bool = False

    def __init__(
        self,
        channels: int = 4,
        text_dim: int = 768,
        width: int = 128,
        kappa_rel: float = 0.35,
        tau_low: float = 0.25,
        tau_high: float = 0.9,
        seq_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.kappa_rel = float(kappa_rel)
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        self.sidecar = AmortizedRewardSidecar(
            channels=channels, text_dim=text_dim, width=width, seq_dim=seq_dim
        )

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"SR-Flow R2 checkpoint not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                sd = ckpt["state_dict"]
            elif "sidecar_state_dict" in ckpt:
                sd = ckpt["sidecar_state_dict"]
            else:
                sd = ckpt
        else:
            sd = ckpt
        if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
            valid_params = set(inspect.signature(AmortizedRewardSidecar.__init__).parameters) - {"self"}
            cfg = {k: v for k, v in ckpt["config"].items() if k in valid_params}
            if cfg.get("seq_dim") is None:
                if "attn.cross_kv.weight" in sd:
                    cfg["seq_dim"] = int(sd["attn.cross_kv.weight"].shape[1])
                else:
                    cfg["seq_dim"] = int(cfg.get("text_dim", self.sidecar.text_dim))
            self.sidecar = AmortizedRewardSidecar(**cfg)
        else:
            channels = (
                int(sd["proj_in.weight"].shape[1] // 2)
                if "proj_in.weight" in sd
                else int(self.sidecar.channels)
            )
            width = (
                int(sd["proj_in.weight"].shape[0]) if "proj_in.weight" in sd else int(self.sidecar.width)
            )
            text_dim = (
                int(sd["text_proj.weight"].shape[1])
                if "text_proj.weight" in sd
                else int(self.sidecar.text_dim)
            )
            seq_dim = int(sd["attn.cross_kv.weight"].shape[1]) if "attn.cross_kv.weight" in sd else text_dim
            self.sidecar = AmortizedRewardSidecar(
                channels=channels,
                text_dim=text_dim,
                width=width,
                kappa=self.sidecar.kappa,
                seq_dim=seq_dim,
            )
        self.sidecar.load_state_dict(sd, strict=True)
        self.sidecar.eval()
        self.to(self._device)

    def prepare_pipeline(
        self,
        pipe: Any,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().prepare_pipeline(pipe, device=device)
        denoiser = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
        if denoiser is not None:
            is_sd35 = getattr(pipe, "transformer", None) is not None and getattr(pipe, "unet", None) is None
            denoiser_cfg = getattr(denoiser, "config", None)
            if denoiser_cfg is not None:
                channels = int(getattr(denoiser_cfg, "in_channels", 16 if is_sd35 else 4))
            else:
                channels = int(self.sidecar.channels)
            text_dim = 2048 if is_sd35 else 768
            seq_dim = 4096 if is_sd35 else 768
            if (
                self.sidecar.channels != channels
                or self.sidecar.text_dim != text_dim
                or self.sidecar.seq_dim != seq_dim
            ):
                self.sidecar = AmortizedRewardSidecar(
                    channels=channels,
                    text_dim=text_dim,
                    width=self.sidecar.width,
                    kappa=self.sidecar.kappa,
                    seq_dim=seq_dim,
                ).to(self._device)

    def compute_steering_drift(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        v_base: torch.Tensor,
        sigma_t: Optional[Union[float, torch.Tensor]] = None,
        steering_scale: float = 0.5,
        schedule_name: str = "early_cosine",
        alpha_bar: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if abs(float(steering_scale)) <= 1e-8:
            return torch.zeros_like(v_base)
        u_t = compute_normalized_tau(sigma_t=sigma_t, t=t, alpha_bar=alpha_bar)
        omega = sr_temporal_schedule(
            u_t, schedule_name=schedule_name, tau_low=self.tau_low, tau_high=self.tau_high
        )
        if omega <= 1e-8:
            return torch.zeros_like(v_base)
        z0_hat = compute_clean_lookahead(z_t, v_base, sigma_t=sigma_t, alpha_bar=alpha_bar)
        tau_tensor = torch.full((z0_hat.shape[0],), u_t, device=z0_hat.device, dtype=torch.float32)
        if prompt_embeds.shape[0] == 2 * z0_hat.shape[0]:
            prompt_embeds = prompt_embeds.chunk(2, dim=0)[1]
        try:
            param_dev = next(self.sidecar.parameters()).device
            if param_dev != z_t.device:
                self.sidecar.to(z_t.device)
        except StopIteration:
            pass
        text_hidden = kwargs.get("text_hidden")
        if text_hidden is None and context is not None:
            text_hidden = context.chunk(2, dim=0)[1] if context.shape[0] == 2 * z0_hat.shape[0] else context
        s_phi = self.sidecar(z0_hat, tau_tensor, prompt_embeds, z_t=z_t, text_hidden=text_hidden).float()
        s_rms = (s_phi.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8).sqrt()
        v_rms = (v_base.float().square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8).sqrt()
        delta_v_raw = float(steering_scale) * omega * (s_phi / s_rms) * v_rms
        kappa_eff = float(max(self.kappa_rel * float(v_rms.mean().item()), 1e-6))
        delta_v = -hyperbolic_radial_bound(delta_v_raw, kappa=kappa_eff, mode="global")
        return delta_v.to(device=v_base.device, dtype=v_base.dtype)


def train_sd35_sr_flow_r2(
    output_dir: Union[str, Path],
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    batch: Optional[Dict[str, Any]] = None,
    teacher_cache: Optional[Dict[str, Any]] = None,
    sidecar: Optional[AmortizedRewardSidecar] = None,
    pipe: Optional[Any] = None,
    transformer: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    reward_fn: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    sr_mode: str = "exact_vjp",
    reward_type: str = "pickscore",
    collect_steps: int = 25,
    steps: int = 80,
    batch_size: int = 8,
    lr: float = 1e-4,
    width: int = 128,
    kappa: float = 1.5,
    rollout_steps: int = 8,
    resolution: int = 512,
    cfg_scale: float = 5.0,
    max_grad_norm: float = 1.0,
    drop_t5: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    aux_device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    pipe_loader: Optional[Callable[..., Any]] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains SR-Flow R2 (`AmortizedRewardSidecar`) via real SD3.5 SR-Flow R1 teacher distillation."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    enable_sdpa()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    if teacher_cache is None:
        if pipe is not None or prompts is not None:
            pipe, transformer, vae, encoded_prompts = prepare_online_prompts_and_pipe(
                prompts=prompts,
                batch=batch,
                pipe=pipe,
                transformer=transformer,
                vae=vae,
                model_id=model_id,
                drop_t5=drop_t5,
                dev=dev,
                run_dtype=run_dtype,
                hf_token=hf_token,
                data_dir=data_dir,
                aux_device=aux_device,
                pipe_loader=pipe_loader,
            )
            if reward_fn is None:
                reward_fn = create_reward_function(reward_type, device=dev, dtype=run_dtype)
            teacher = SRFlowRegime1Model(
                sr_mode=sr_mode, reward_type=reward_type, reward_fn=reward_fn, tau_low=0.25, tau_high=0.9
            )
            teacher.prepare_pipeline(pipe, device=dev)
            if hasattr(transformer, "enable_input_require_grads") and sr_mode == "exact_vjp":
                try:
                    transformer.enable_input_require_grads()
                except Exception:
                    pass
            wrapper = SD35DenoiserWrapper(transformer, cfg_scale=cfg_scale)
            vae_scale_factor = int(getattr(pipe, "vae_scale_factor", 8)) if pipe is not None else 8
            latent_hw = (
                int(batch["latents"].shape[-1])
                if batch is not None and "latents" in batch
                else max(1, int(resolution) // vae_scale_factor)
            )
            in_channels = int(getattr(getattr(transformer, "config", None), "in_channels", 16))
            n_rollout = max(2, int(rollout_steps))
            sigmas = rollout_sigmas(pipe, n_rollout, dev)
            active_indices = [j for j in range(n_rollout) if 0.25 <= float(sigmas[j]) <= 0.9] or [0]
            n_collect = (
                max(1, min(int(collect_steps), len(encoded_prompts)))
                if int(steps) <= 1
                else max(1, int(collect_steps))
            )
            rng = random.Random(seed)
            partial_path = out_path / "teacher_targets.partial.pt"
            z0_list, zt_list, tau_list, pool_list, th_list, g_list = [], [], [], [], [], []
            for idx in tqdm(range(n_collect), desc="SR teacher targets", unit="target"):
                p_entry = encoded_prompts[idx % len(encoded_prompts)]
                ehs_c = p_entry["encoder_hidden_states"].to(dev)
                ehs_u = p_entry["uncond_encoder_hidden_states"].to(dev)
                pool_c = p_entry["pooled_projections"].to(dev)
                pool_u = p_entry["uncond_pooled_projections"].to(dev)
                ctx_wrap = {
                    "encoder_hidden_states": ehs_c,
                    "pooled_projections": pool_c,
                    "uncond_encoder_hidden_states": ehs_u,
                    "uncond_pooled_projections": pool_u,
                }
                ctx_2b = torch.cat([ehs_u, ehs_c], dim=0)
                pool_2b = torch.cat([pool_u, pool_c], dim=0)
                z = torch.randn((1, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)
                target_step = active_indices[rng.randrange(len(active_indices))]
                with torch.no_grad():
                    for j in range(target_step):
                        dt = float(sigmas[j + 1] - sigmas[j])
                        z = z + dt * wrapper(z, float(sigmas[j]), ctx_wrap).float()
                    s_t = sigmas[target_step : target_step + 1]
                    v_base = wrapper(z, float(s_t.item()), ctx_wrap).float()
                t_mm = (s_t * 1000.0).to(dev)
                g_star = teacher.compute_reward_gradient(
                    z_t=z,
                    t=t_mm,
                    v_base=v_base,
                    sigma_t=s_t,
                    context=ctx_2b,
                    pooled=pool_2b,
                    prompt_text=p_entry["prompt"],
                    cfg_scale=cfg_scale,
                )
                z0_hat = compute_clean_lookahead(z, v_base, sigma_t=s_t)
                u_t = s_t.clamp(0.0, 1.0)
                z0_list.append(z0_hat.detach().cpu().float())
                zt_list.append(z.detach().cpu().float())
                tau_list.append(u_t.detach().cpu().float())
                pool_list.append(pool_c.detach().cpu().float())
                th_list.append(ehs_c.detach().cpu().float())
                g_list.append(g_star.detach().cpu().float())
                if (idx + 1) % 5 == 0 or idx + 1 == n_collect:
                    torch.save(
                        {
                            "z0_hat": torch.cat(z0_list, dim=0),
                            "z_t": torch.cat(zt_list, dim=0),
                            "tau": torch.cat(tau_list, dim=0),
                            "pooled": torch.cat(pool_list, dim=0),
                            "text_hidden": torch.cat(th_list, dim=0),
                            "g_teacher": torch.cat(g_list, dim=0),
                        },
                        partial_path,
                    )
            teacher_cache = {
                "z0_hat": torch.cat(z0_list, dim=0),
                "z_t": torch.cat(zt_list, dim=0),
                "tau": torch.cat(tau_list, dim=0),
                "pooled": torch.cat(pool_list, dim=0),
                "text_hidden": torch.cat(th_list, dim=0),
                "g_teacher": torch.cat(g_list, dim=0),
            }
            del teacher, wrapper, transformer, vae, pipe, reward_fn
            cleanup_vram()
        elif batch is not None:
            teacher_cache = {
                "z0_hat": batch["latents"].detach().cpu().float(),
                "z_t": batch["z_t"].detach().cpu().float(),
                "tau": batch["tau"].detach().cpu().float().reshape(-1),
                "pooled": batch.get("pooled_projections", batch["pooled"]).detach().cpu().float(),
                "text_hidden": batch.get("encoder_hidden_states", batch["text_hidden"]).detach().cpu().float(),
                "g_teacher": batch["g_teacher"].detach().cpu().float(),
            }
        else:
            raise ValueError("train_sd35_sr_flow_r2 requires `teacher_cache`, `pipe`/`prompts`, or `batch`")

    if sidecar is None:
        sidecar = AmortizedRewardSidecar(channels=16, text_dim=2048, seq_dim=4096, width=width, kappa=kappa)
    sidecar = sidecar.to(device=dev, dtype=torch.float32)
    sidecar.train()
    optimizer = torch.optim.AdamW(sidecar.parameters(), lr=lr, weight_decay=0.0001)
    n_items = teacher_cache["z0_hat"].shape[0]
    bs = max(1, min(int(batch_size), n_items))
    gen = torch.Generator().manual_seed(seed + 7)
    final_loss = 0.0

    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, n_items, (bs,), generator=gen)
        z0_b = teacher_cache["z0_hat"][idx].to(dev)
        zt_b = teacher_cache["z_t"][idx].to(dev)
        tau_b = teacher_cache["tau"][idx].to(dev)
        pool_b = teacher_cache["pooled"][idx].to(dev)
        th_b = teacher_cache["text_hidden"][idx].to(dev)
        g_b = teacher_cache["g_teacher"][idx].to(dev)
        pred = sidecar(z0_b, tau_b, pool_b, z_t=zt_b, text_hidden=th_b)
        loss = compute_guarded_cosine_loss(pred, g_b, lam_cos=0.5, lam_kin=0.05, eps_safe=0.001)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite SR-Flow R2 distillation loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                sidecar.parameters(), max_norm=max_grad_norm, error_if_nonfinite=True
            )
        optimizer.step()
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    sidecar.eval()
    with torch.no_grad():
        pred_all = sidecar(
            teacher_cache["z0_hat"].to(dev),
            teacher_cache["tau"].to(dev),
            teacher_cache["pooled"].to(dev),
            z_t=teacher_cache["z_t"].to(dev),
            text_hidden=teacher_cache["text_hidden"].to(dev),
        ).float()
        g_all = teacher_cache["g_teacher"].to(dev).float()
        ts_cos = float(F.cosine_similarity(pred_all.flatten(1), g_all.flatten(1), dim=1, eps=1e-8).mean().item())
        ts_rms = float((pred_all.square().mean().sqrt() / (g_all.square().mean().sqrt() + 1e-8)).item())

    ckpt_path = out_path / "best.pt"
    ckpt_payload = {
        "sidecar_state_dict": {k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()},
        "config": {**sidecar.config, "family": "sd35", "method": "sr_flow_r2"},
        "method": "sr_flow_r2",
        "family": "sd35",
        "model_id": model_id,
    }
    torch.save(ckpt_payload, ckpt_path)
    reloaded = SRFlowRegime2Model()
    reloaded.load_checkpoint(ckpt_path)
    assert_nonzero_adapter_or_sidecar("sr_flow_r2", steering_model=reloaded)
    out_norm = float(sidecar.proj_out.weight.detach().float().norm().item())
    n_params = sum(p.numel() for p in sidecar.parameters() if p.requires_grad)
    manifest = build_train_manifest(
        method="sr_flow_r2",
        model_id=model_id,
        ckpt_path=ckpt_path,
        t0=t0,
        steps_completed=int(steps),
        trainable_params=n_params,
        nonzero_weight_norm=out_norm,
        drop_t5=drop_t5,
        dtype=run_dtype,
        seed=seed,
        final_loss=final_loss,
        configuration={
            "sr_mode": sr_mode,
            "collect_steps": n_items,
            "steps": steps,
            "lr": lr,
            "width": sidecar.width,
        },
        extra={
            "teacher_sr_mode": sr_mode,
            "teacher_samples": int(n_items),
            "teacher_student_cosine": ts_cos,
            "teacher_student_rms_ratio": ts_rms,
        },
    )
    del optimizer, sidecar, reloaded
    cleanup_vram()
    return manifest
