"""Baseline 05: TDP / TPD-V4 (Trajectory Preference Direction sidecar steering)."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    load_sd35_transformer,
    resolve_offline_pair_tensors,
)
from experiment.core.lora import SD35DenoiserWrapper
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "tdp"
REQUIRES_TRAINING = True


class ResBlock(nn.Module):
    """Residual convolutional block with conditioning injection for TPD-V4."""

    def __init__(self, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n1 = nn.GroupNorm(8, width)
        self.n2 = nn.GroupNorm(8, width)
        self.c1 = nn.Conv2d(width, width, 3, padding=1)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.cond = nn.Linear(width, width)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        cond_proj = self.cond(c)[:, :, None, None]
        h = self.c1(F.silu(self.n1(x))) + cond_proj
        h = F.silu(self.n2(h))
        if self.dropout > 0.0 and self.training:
            h = F.dropout2d(h, p=self.dropout, training=True)
        return x + self.c2(h)


def bound(raw: torch.Tensor, kappa: float = 1.5, mode: str = "global") -> torch.Tensor:
    """Hyperbolic radial bounding operator: bound(u, kappa) = u * tanh(||u||/kappa) / (||u||/kappa)."""
    if kappa <= 0:
        raise ValueError(f"kappa must be strictly positive, got {kappa}")
    raw_dtype = raw.dtype
    raw_fp = raw.float()
    if mode == "global":
        norm = (raw_fp.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8).sqrt()
    elif mode == "local":
        norm = (raw_fp.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
    else:
        raise ValueError(f"unknown norm mode: {mode}")
    ratio = (norm / kappa).clamp(min=1e-7)
    scale = torch.tanh(ratio) / ratio
    return (raw_fp * scale).to(raw_dtype)


class SpatialCrossAttentionBlock(nn.Module):
    """Lightweight bottleneck Spatial Self-Attention + Token-Level Text Cross-Attention."""

    def __init__(
        self,
        width: int,
        text_dim: int,
        attn_dim: int = 64,
        num_heads: int = 4,
        seq_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads})")
        effective_seq_dim = int(text_dim if seq_dim is None else seq_dim)
        self.text_dim = int(text_dim)
        self.seq_dim = effective_seq_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.attn_dim = attn_dim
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
        downsample = h >= 8 and w >= 8
        x_work = F.avg_pool2d(x, kernel_size=2, stride=2) if downsample else x
        _, _, hs, ws = x_work.shape
        n_tokens = hs * ws
        s_in = self.norm_self(x_work).flatten(2).transpose(1, 2)
        qkv = self.self_qkv(s_in).view(b, n_tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        s_attn = F.scaled_dot_product_attention(q, k, v)
        s_attn = s_attn.transpose(1, 2).contiguous().view(b, n_tokens, self.attn_dim)
        s_delta = self.self_proj(s_attn).transpose(1, 2).view(b, c, hs, ws)
        x_work = x_work + s_delta
        total_delta = s_delta
        if text_hidden is not None:
            c_in = self.norm_cross(x_work).flatten(2).transpose(1, 2)
            cq = self.cross_q(c_in).view(b, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
            t_in = text_hidden.to(c_in.dtype)
            if t_in.shape[-1] != self.cross_kv.in_features:
                raise ValueError(
                    f"SpatialCrossAttentionBlock expected text_hidden last dim {self.cross_kv.in_features}, "
                    f"got {t_in.shape[-1]} (shape={tuple(t_in.shape)})"
                )
            t_len = t_in.shape[1]
            ckv = self.cross_kv(t_in).view(b, t_len, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            ck, cv = ckv[0], ckv[1]
            c_attn = F.scaled_dot_product_attention(cq, ck, cv)
            c_attn = c_attn.transpose(1, 2).contiguous().view(b, n_tokens, self.attn_dim)
            c_delta = self.cross_proj(c_attn).transpose(1, 2).view(b, c, hs, ws)
            total_delta = total_delta + c_delta
        if downsample:
            total_delta = F.interpolate(total_delta, size=(h, w), mode="bilinear", align_corners=False)
        return x + total_delta


class Sidecar(nn.Module):
    """TPD-V4.1 Noise-Conditioned & Token-Attentive Sidecar (~1.0M - 1.44M parameters)."""

    def __init__(
        self,
        channels: int = 4,
        text_dim: int = 768,
        width: int = 128,
        kappa: float = 1.5,
        norm_mode: str = "global",
        num_blocks: int = 3,
        dropout: float = 0.0,
        use_attention: bool = True,
        prediction_space: str = "epsilon",
        seq_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        effective_seq_dim = int(text_dim if seq_dim is None else seq_dim)
        self.config = {
            "channels": channels,
            "text_dim": text_dim,
            "seq_dim": effective_seq_dim,
            "width": width,
            "kappa": kappa,
            "norm_mode": norm_mode,
            "num_blocks": num_blocks,
            "dropout": float(dropout),
            "use_attention": bool(use_attention),
            "prediction_space": str(prediction_space),
        }
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Sequential(nn.Linear(text_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Conv2d(channels, width, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(width, dropout=dropout) for _ in range(num_blocks)])
        self.attn: Optional[SpatialCrossAttentionBlock] = (
            SpatialCrossAttentionBlock(
                width, text_dim, attn_dim=max(32, width // 2), num_heads=4, seq_dim=effective_seq_dim
            )
            if use_attention
            else None
        )
        self.out_norm = nn.GroupNorm(8, width)
        self.output = nn.Conv2d(width, channels, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        pooled: torch.Tensor,
        text_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        param_dtype = self.input.weight.dtype
        t_in = t.reshape(-1, 1).to(param_dtype)
        p_in = pooled.to(param_dtype)
        if p_in.shape[-1] != self.text[0].in_features:
            raise ValueError(
                f"Sidecar expected pooled last dim {self.text[0].in_features}, "
                f"got {p_in.shape[-1]} (shape={tuple(p_in.shape)})"
            )
        z_in = z.to(param_dtype)
        c = self.time(t_in) + self.text(p_in)
        h = self.input(z_in)
        for idx, block in enumerate(self.blocks):
            h = block(h, c)
            if idx == 0 and self.attn is not None:
                tokens = text_hidden.to(param_dtype) if text_hidden is not None else None
                h = self.attn(h, tokens)
        raw_out = self.output(F.silu(self.out_norm(h)))
        return bound(raw_out, self.config["kappa"], self.config["norm_mode"])


def schedule(tau: torch.Tensor, name: str = "late") -> torch.Tensor:
    """Temporal steering schedule envelope omega(tau) over noise scale tau in [0, 1]."""
    if name == "late":
        return (1.0 - tau).clamp(0.0, 1.0).sqrt()
    if name == "middle":
        return (4.0 * tau * (1.0 - tau)).clamp(0.0, 1.0)
    if name == "flat":
        return torch.ones_like(tau)
    raise ValueError(f"unknown schedule name: {name}")


def loss_for(
    pred: torch.Tensor,
    target: torch.Tensor,
    mode: str = "global",
    cosine_weight: float = 0.2,
    kinetic_weight: float = 0.005,
    mse_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Composite loss: MSE + directional cosine alignment + kinetic energy regularization."""
    mse = F.mse_loss(pred, target)
    local_cos = 1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-6).mean()
    glob_cos = 1.0 - F.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1, eps=1e-6).mean()
    if mode == "local":
        cos = local_cos
    elif mode == "global":
        cos = glob_cos
    elif mode == "both":
        cos = 0.5 * (local_cos + glob_cos)
    else:
        raise ValueError(f"unknown cosine mode: {mode}")
    kin = pred.square().mean()
    total_loss = mse_weight * mse + cosine_weight * cos + kinetic_weight * kin
    parts = {
        "mse": float(mse.item()),
        "local_cos": float(local_cos.item()),
        "global_cos": float(glob_cos.item()),
        "kin": float(kin.item()),
        "total": float(total_loss.item()),
    }
    return total_loss, parts


def compute_tpd_preference_loss(
    delta_w: torch.Tensor,
    delta_l: torch.Tensor,
    eps_ref_w: torch.Tensor,
    eps_ref_l: torch.Tensor,
    eps_target_w: torch.Tensor,
    eps_target_l: torch.Tensor,
    beta: float = 500.0,
    kinetic_weight: float = 0.001,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Noise-conditioned preference margin objective in epsilon/velocity space."""
    eps_psi_w = eps_ref_w.float() + delta_w.float()
    eps_psi_l = eps_ref_l.float() + delta_l.float()
    mse_w_psi = (eps_psi_w - eps_target_w.float()).pow(2).mean(dim=(1, 2, 3))
    mse_l_psi = (eps_psi_l - eps_target_l.float()).pow(2).mean(dim=(1, 2, 3))
    mse_w_ref = (eps_ref_w.float() - eps_target_w.float()).pow(2).mean(dim=(1, 2, 3))
    mse_l_ref = (eps_ref_l.float() - eps_target_l.float()).pow(2).mean(dim=(1, 2, 3))
    delta_d = mse_w_psi - mse_w_ref - (mse_l_psi - mse_l_ref)
    pref_loss = -F.logsigmoid(-beta * delta_d).mean()
    kin = 0.5 * (delta_w.float().square().mean() + delta_l.float().square().mean())
    total_loss = pref_loss + kinetic_weight * kin
    with torch.no_grad():
        accuracy = (-beta * delta_d > 0.0).float().mean()
    parts = {
        "pref_loss": float(pref_loss.item()),
        "kin": float(kin.item()),
        "delta_d": float(delta_d.mean().item()),
        "accuracy": float(accuracy.item()),
        "total": float(total_loss.item()),
    }
    return total_loss, parts


class TPDV4Model(UnifiedFlowMatchingSteeringInterface):
    """TPD-V4: Trajectory Preference Direction Steering Model on SD3 / SD3.5."""

    def __init__(
        self,
        sidecar: Optional[Sidecar] = None,
        default_schedule: str = "late",
        kappa: float = 1.5,
        channels: int = 4,
        text_dim: int = 768,
        seq_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.sidecar = sidecar or Sidecar(
            channels=channels, text_dim=text_dim, kappa=kappa, seq_dim=seq_dim, **kwargs
        )
        self.default_schedule = default_schedule
        self.kappa = kappa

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
                channels = int(self.sidecar.config.get("channels", 16 if is_sd35 else 4))
            text_dim = 2048 if is_sd35 else 768
            seq_dim = 4096 if is_sd35 else 768
            cur_seq_dim = self.sidecar.config.get("seq_dim", self.sidecar.config.get("text_dim"))
            if (
                self.sidecar.config.get("channels") != channels
                or self.sidecar.config.get("text_dim") != text_dim
                or cur_seq_dim != seq_dim
            ):
                cfg = dict(self.sidecar.config)
                cfg["channels"] = channels
                cfg["text_dim"] = text_dim
                cfg["seq_dim"] = seq_dim
                self.sidecar = Sidecar(**cfg).to(self._device)

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Loads sidecar checkpoint, auto-configuring legacy vs attention/epsilon/SD3.5 variants."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            elif "sidecar_state_dict" in ckpt:
                state_dict = ckpt["sidecar_state_dict"]
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt
        has_attn = any(k.startswith("attn.") for k in state_dict)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
            valid_params = set(inspect.signature(Sidecar.__init__).parameters) - {"self"}
            cfg = {k: v for k, v in ckpt["config"].items() if k in valid_params}
            cfg.setdefault("use_attention", has_attn)
            cfg.setdefault("prediction_space", "clean")
            if cfg.get("seq_dim") is None:
                if "attn.cross_kv.weight" in state_dict:
                    cfg["seq_dim"] = int(state_dict["attn.cross_kv.weight"].shape[1])
                else:
                    cfg["seq_dim"] = int(cfg.get("text_dim", self.sidecar.config["text_dim"]))
            self.sidecar = Sidecar(**cfg)
        else:
            channels = (
                int(state_dict["input.weight"].shape[1])
                if "input.weight" in state_dict
                else int(self.sidecar.config["channels"])
            )
            text_dim = (
                int(state_dict["text.0.weight"].shape[1])
                if "text.0.weight" in state_dict
                else int(self.sidecar.config["text_dim"])
            )
            seq_dim = (
                int(state_dict["attn.cross_kv.weight"].shape[1])
                if "attn.cross_kv.weight" in state_dict
                else text_dim
            )
            self.sidecar = Sidecar(
                channels=channels,
                text_dim=text_dim,
                width=self.sidecar.config["width"],
                kappa=self.sidecar.config["kappa"],
                norm_mode=self.sidecar.config["norm_mode"],
                num_blocks=self.sidecar.config["num_blocks"],
                dropout=self.sidecar.config.get("dropout", 0.0),
                use_attention=has_attn,
                prediction_space="clean",
                seq_dim=seq_dim,
            )
        self.sidecar.load_state_dict(state_dict, strict=True)
        self.sidecar.eval()
        self.to(self._device)

    @staticmethod
    def estimate_clean_state(
        z_t: torch.Tensor,
        tau: Union[float, torch.Tensor],
        v_base: torch.Tensor,
        alpha_bar: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Computes analytical clean latent estimate."""
        if alpha_bar is not None:
            if isinstance(alpha_bar, torch.Tensor):
                ab = alpha_bar.reshape(-1, *[1] * (z_t.ndim - 1)).to(dtype=torch.float32, device=z_t.device)
            else:
                ab = torch.tensor(float(alpha_bar), dtype=torch.float32, device=z_t.device)
            ab = ab.clamp(0.0001, 1.0 - 0.0001)
            sqrt_ab = ab.sqrt()
            sqrt_one_minus_ab = (1.0 - ab).sqrt()
            z0 = (z_t.float() - sqrt_one_minus_ab * v_base.float()) / sqrt_ab.clamp(min=0.01)
            return z0.to(dtype=z_t.dtype)
        if isinstance(tau, torch.Tensor):
            tau_view: Union[float, torch.Tensor] = tau.reshape(-1, *[1] * (z_t.ndim - 1)).to(
                dtype=z_t.dtype, device=z_t.device
            )
        else:
            tau_view = float(tau)
        return z_t - tau_view * v_base

    def compute_steering_drift(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        v_base: torch.Tensor,
        sigma_t: Optional[torch.Tensor] = None,
        steering_scale: float = 0.0,
        schedule_name: Optional[str] = None,
        alpha_bar: Optional[Union[float, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if abs(steering_scale) < 1e-8:
            return torch.zeros_like(v_base)
        tau = sigma_t if sigma_t is not None else t
        if not isinstance(tau, torch.Tensor):
            tau = torch.tensor([float(tau)], device=z_t.device, dtype=torch.float32)
        if prompt_embeds.shape[0] == 2 * z_t.shape[0]:
            prompt_embeds = prompt_embeds.chunk(2, dim=0)[1]
        try:
            param_dev = next(self.sidecar.parameters()).device
            if param_dev != z_t.device:
                self.sidecar.to(z_t.device)
        except StopIteration:
            pass
        text_hidden: Optional[torch.Tensor] = kwargs.get("text_hidden")
        if text_hidden is None and kwargs.get("context") is not None:
            ctx = kwargs["context"]
            if isinstance(ctx, torch.Tensor):
                text_hidden = ctx.chunk(2, dim=0)[1] if ctx.shape[0] == 2 * z_t.shape[0] else ctx
        tau_t = tau.float().to(z_t.device)
        prompt_t = prompt_embeds.float().to(z_t.device)
        th_t = text_hidden.float().to(z_t.device) if text_hidden is not None else None
        sched = schedule_name or self.default_schedule
        omega = schedule(tau.float(), sched).reshape(-1, 1, 1, 1).to(device=z_t.device)
        pred_space = self.sidecar.config.get("prediction_space", "clean")
        if pred_space == "epsilon":
            direction = self.sidecar(z_t.float(), tau_t, prompt_t, text_hidden=th_t)
            return (steering_scale * omega * direction).to(v_base.dtype)
        clean_est = self.estimate_clean_state(z_t, tau, v_base, alpha_bar=alpha_bar).float()
        direction = self.sidecar(clean_est, tau_t, prompt_t, text_hidden=th_t)
        correction = steering_scale * omega * direction
        if alpha_bar is not None:
            if isinstance(alpha_bar, torch.Tensor):
                ab = alpha_bar.reshape(-1, 1, 1, 1).to(dtype=torch.float32, device=direction.device)
            else:
                ab = torch.tensor(float(alpha_bar), dtype=torch.float32, device=direction.device)
            ab = ab.clamp(0.0001, 1.0 - 0.0001)
            snr_sqrt = (ab.sqrt() / (1.0 - ab).sqrt()).clamp(max=3.0)
            correction = -snr_sqrt * correction
        return correction.to(v_base.dtype)

    def compute_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mode: str = "global",
        cosine_weight: float = 0.2,
        kinetic_weight: float = 0.005,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return loss_for(
            pred=pred,
            target=target,
            mode=mode,
            cosine_weight=cosine_weight,
            kinetic_weight=kinetic_weight,
        )


def train_sd35_tdp(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    sidecar: Optional[Sidecar] = None,
    transformer: Optional[nn.Module] = None,
    pipe: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 400,
    batch_size: int = 2,
    grad_accum: int = 2,
    lr: float = 5e-5,
    beta: float = 500.0,
    kinetic_weight: float = 0.001,
    width: int = 128,
    kappa: float = 1.5,
    max_grad_norm: float = 1.0,
    drop_t5: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains TPD-V4 `Sidecar(channels=16, text_dim=2048, seq_dim=4096)` on frozen SD3.5 MMDiT."""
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
    transformer.eval()
    ref_wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)

    if sidecar is None:
        sidecar = Sidecar(
            channels=16,
            text_dim=2048,
            seq_dim=4096,
            width=width,
            kappa=kappa,
            norm_mode="global",
            num_blocks=3,
            dropout=0.15,
            use_attention=True,
            prediction_space="epsilon",
        )
    sidecar = sidecar.to(device=dev, dtype=torch.float32)
    sidecar.train()
    optimizer = torch.optim.AdamW(sidecar.parameters(), lr=lr, weight_decay=0.05)

    w_all, l_all, pooled_all, ehs_all = resolve_offline_pair_tensors(cache_data, batch, dev)
    n_samples = w_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))
    accum = max(1, int(grad_accum))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    gen = torch.Generator().manual_seed(seed)

    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (bs,), generator=gen).to(w_all.device)
        w = w_all[idx].to(device=dev, dtype=torch.float32)
        l = l_all[idx].to(device=dev, dtype=torch.float32)
        pooled = pooled_all[idx].to(device=dev, dtype=torch.float32)
        ehs = ehs_all[idx].to(device=dev, dtype=torch.float32)
        noise = torch.randn_like(w)
        sigma = torch.rand(w.shape[0], 1, 1, 1, device=dev, dtype=torch.float32) * 0.98 + 0.01
        tau = sigma.reshape(-1)
        z_t_w = (1.0 - sigma) * w + sigma * noise
        z_t_l = (1.0 - sigma) * l + sigma * noise
        target_w = noise - w
        target_l = noise - l
        ctx = {"encoder_hidden_states": ehs, "pooled_projections": pooled}
        with torch.no_grad():
            v_ref_w = ref_wrapper(z_t_w, tau, ctx).float()
            v_ref_l = ref_wrapper(z_t_l, tau, ctx).float()
        omega = schedule(tau, "late").view(-1, 1, 1, 1)
        delta_w = omega * sidecar(z_t_w, tau, pooled, text_hidden=ehs)
        delta_l = omega * sidecar(z_t_l, tau, pooled, text_hidden=ehs)
        loss, _ = compute_tpd_preference_loss(
            delta_w=delta_w,
            delta_l=delta_l,
            eps_ref_w=v_ref_w,
            eps_ref_l=v_ref_l,
            eps_target_w=target_w,
            eps_target_l=target_l,
            beta=beta,
            kinetic_weight=kinetic_weight,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite TDP-Flow loss at step {step}")
        window_start = (step - 1) // accum * accum
        window_size = min(accum, int(steps) - window_start)
        (loss / float(window_size)).backward()
        if step % accum == 0 or step == int(steps):
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    sidecar.parameters(), max_norm=max_grad_norm, error_if_nonfinite=True
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    sidecar.eval()
    ckpt_path = out_path / "best.pt"
    ckpt_payload = {
        "state_dict": {k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()},
        "config": {**sidecar.config, "family": "sd35", "method": "tdp"},
        "method": "tdp",
        "family": "sd35",
        "model_id": model_id,
    }
    torch.save(ckpt_payload, ckpt_path)
    reloaded = TPDV4Model()
    reloaded.load_checkpoint(ckpt_path)
    assert_nonzero_adapter_or_sidecar("tdp", steering_model=reloaded)
    out_norm = float(sidecar.output.weight.detach().float().norm().item())
    n_params = sum(p.numel() for p in sidecar.parameters() if p.requires_grad)
    manifest = build_train_manifest(
        method="tdp",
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
            "steps": steps,
            "batch_size": bs,
            "grad_accum": accum,
            "lr": lr,
            "beta": beta,
            "width": sidecar.config["width"],
        },
    )
    del optimizer, sidecar, ref_wrapper, transformer, reloaded, w_all, l_all, pooled_all, ehs_all
    cleanup_vram()
    return manifest
