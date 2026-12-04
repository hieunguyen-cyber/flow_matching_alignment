"""Image generation loop, receipt verification, sharding, and manifest finalization."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from experiment.core.utils import artifact_hash, clear_vram, save_json, sha256_file
from experiment.setup import SessionState, require_hardware


@dataclass
class PipelineConfig:
    """Configuration contract governing dual-mode sampling and resource allocations."""

    mode: str = "downscale"
    model_id: str = "runwayml/stable-diffusion-v1-5"
    resolution: int = 512
    steps: int = 20
    cfg_scale: float = 5.0
    device: str = "cuda"
    seed: int = 42
    dry_run: bool = False
    drop_t5: bool = True
    model_dtype: Any = None
    sampler: str = "legacy"

    def __post_init__(self) -> None:
        if self.model_dtype is None:
            import torch

            self.model_dtype = torch.float16
            if self.device == "cuda" and not torch.cuda.is_available():
                self.device = "cpu"

    @classmethod
    def from_mode(cls, mode: str, dry_run: bool = False, **kwargs: Any) -> "PipelineConfig":
        """Instantiates PipelineConfig based on operational mode ('downscale' or 'full')."""
        normalized_mode = mode.strip().lower()
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_fields}
        if normalized_mode == "full":
            defaults = {"resolution": 1024, "steps": 50, "cfg_scale": 5.0, "drop_t5": False, "dry_run": dry_run}
        elif normalized_mode == "downscale":
            defaults = {"resolution": 512, "steps": 20, "cfg_scale": 5.0, "drop_t5": True, "dry_run": dry_run}
        else:
            raise ValueError(f"Unknown mode '{mode}'. Supported modes: 'downscale', 'full'")
        merged = {**defaults, **filtered_kwargs, "mode": normalized_mode}
        return cls(**merged)


def sample_batch(
    pipe: Any,
    steering_model: Any,
    records: List[Dict[str, Any]],
    config: PipelineConfig,
    scales: Sequence[float] = (0.0,),
    schedule_name: str = "late",
    output_dir: Union[str, Path] = "runs/output",
    selection_config: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Flow Matching sampling loop with steering vector injection."""
    import numpy as np
    import torch
    from PIL import Image

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_meta: List[Dict[str, Any]] = []
    variant_name = getattr(steering_model, "__class__", type(steering_model)).__name__.lower()
    if config.dry_run:
        raise RuntimeError("Synthetic generation/evaluation is disabled")
    print(f"[Phase 1] Executing Flow Matching sampling for {len(records)} prompts across scales: {list(scales)}...")
    device = config.device
    model_dtype = config.model_dtype
    with torch.no_grad():
        for i, r in enumerate(records):
            prompt_str = r["prompt"]
            if getattr(pipe, "transformer", None) is not None and getattr(pipe, "unet", None) is None:
                try:
                    pe, ne, pp, npool = pipe.encode_prompt(
                        prompt=[prompt_str],
                        prompt_2=[prompt_str],
                        prompt_3=[prompt_str],
                        device=device,
                        do_classifier_free_guidance=True,
                    )
                except TypeError:
                    pe, ne, pp, npool = pipe.encode_prompt(
                        prompt=[prompt_str], device=device, do_classifier_free_guidance=True
                    )
                context = torch.cat([ne, pe])
                pooled = torch.cat([npool, pp])
                pp_cond = pp
            else:
                tokens = pipe.tokenizer(
                    [prompt_str],
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                uncond_tokens = pipe.tokenizer(
                    [""],
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                cond_out = pipe.text_encoder(tokens)
                uncond_out = pipe.text_encoder(uncond_tokens)
                context = torch.cat([uncond_out.last_hidden_state, cond_out.last_hidden_state])
                pooled = torch.cat([uncond_out.pooler_output, cond_out.pooler_output])
                pp_cond = cond_out.pooler_output

            for scale in scales:
                seed = config.seed + i
                filename = f"{variant_name}_{i:04d}_scale_{scale:+.4f}.png"
                filepath = out_path / filename
                if filepath.is_file() and filepath.stat().st_size > 0:
                    generated_meta.append(
                        {
                            "id": str(r["id"]),
                            "prompt": prompt_str,
                            "category": r.get("category", "general"),
                            "seed": seed,
                            "scale": float(scale),
                            "filename": filename,
                            "filepath": str(filepath),
                            "image_sha256": sha256_file(filepath),
                            "steering_ratios": [],
                            "task_spec": r.get("task_spec"),
                        }
                    )
                    continue
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                pipe.scheduler.set_timesteps(config.steps, device=device)
                latent_dim = config.resolution // int(getattr(pipe, "vae_scale_factor", 8))
                denoiser = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
                channels = int(getattr(denoiser.config, "in_channels", 4))
                state_dtype = (
                    torch.float32
                    if config.sampler == "ddim" or getattr(pipe, "transformer", None) is not None
                    else model_dtype
                )
                z = torch.randn((1, channels, latent_dim, latent_dim), device=device, dtype=state_dtype)
                z = z * float(getattr(pipe.scheduler, "init_noise_sigma", 1.0))
                ratios: List[float] = []
                if hasattr(steering_model, "sample_particles_sd35") and getattr(pipe, "transformer", None) is not None:
                    z = steering_model.sample_particles_sd35(
                        pipe,
                        z_init=z,
                        context=context,
                        pooled=pooled,
                        prompt_text=prompt_str,
                        cfg_scale=config.cfg_scale,
                        steps=config.steps,
                    ).to(state_dtype)
                else:
                    for j, t in enumerate(pipe.scheduler.timesteps):
                        latent_input = torch.cat([z, z]).to(model_dtype)
                        if hasattr(pipe.scheduler, "scale_model_input"):
                            latent_input = pipe.scheduler.scale_model_input(latent_input, t)
                        denoiser = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
                        if hasattr(denoiser, "config") and getattr(denoiser, "__class__", None).__name__ == "UNet2DConditionModel":
                            pred = denoiser(
                                latent_input, t, encoder_hidden_states=context.to(model_dtype), return_dict=False
                            )[0]
                        else:
                            pred = denoiser(
                                hidden_states=latent_input,
                                timestep=t.expand(latent_input.shape[0]),
                                encoder_hidden_states=context.to(model_dtype),
                                pooled_projections=pooled.to(model_dtype),
                                return_dict=False,
                            )[0]
                        uncond, cond = pred.chunk(2)
                        base_v = uncond + config.cfg_scale * (cond - uncond)
                        if hasattr(pipe.scheduler, "sigmas") and len(pipe.scheduler.sigmas) > j:
                            tau = pipe.scheduler.sigmas[j].to(device=device, dtype=torch.float32).reshape(1)
                        else:
                            tau = (t.float() / 1000.0).reshape(1)
                        alpha_bar = None
                        if hasattr(pipe, "scheduler") and hasattr(pipe.scheduler, "alphas_cumprod"):
                            t_idx = int(t.item()) if isinstance(t, torch.Tensor) else int(t)
                            t_idx = max(0, min(t_idx, len(pipe.scheduler.alphas_cumprod) - 1))
                            alpha_bar = pipe.scheduler.alphas_cumprod[t_idx].to(device=device, dtype=torch.float32).reshape(1)
                        if abs(scale) > 1e-8:
                            delta_v = steering_model.compute_steering_drift(
                                z_t=z,
                                t=t,
                                prompt_embeds=pp_cond.float(),
                                v_base=base_v,
                                sigma_t=tau,
                                steering_scale=scale,
                                schedule_name=schedule_name,
                                context=context,
                                pooled=pooled,
                                alpha_bar=alpha_bar,
                                prompt_text=prompt_str,
                                cfg_scale=config.cfg_scale,
                                step_idx=j,
                                total_steps=config.steps,
                            ).to(base_v.dtype)
                        else:
                            delta_v = torch.zeros_like(base_v)
                        corr_norm = float(delta_v.float().norm().item())
                        base_norm = float(base_v.float().norm().item()) + 1e-8
                        ratios.append(corr_norm / base_norm)
                        steered_v = base_v + delta_v
                        scheduler_input = (
                            z.to(model_dtype)
                            if config.sampler == "ddim" and getattr(pipe, "unet", None) is not None
                            else z
                        )
                        z = pipe.scheduler.step(steered_v, t, scheduler_input, return_dict=False)[0].to(state_dtype)
                if hasattr(steering_model, "refine_clean_latent"):
                    z = steering_model.refine_clean_latent(z, prompt_embeds=pp_cond.float()).to(state_dtype)
                vae_scale = getattr(pipe.vae.config, "scaling_factor", 0.18215) or 0.18215
                shift = getattr(pipe.vae.config, "shift_factor", 0.0) or 0.0
                decoded = pipe.vae.decode((z / vae_scale + shift).to(pipe.vae.dtype), return_dict=False)[0]
                pix = (
                    (decoded.float() / 2.0 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255
                ).astype(np.uint8)
                img = Image.fromarray(pix)
                img.save(filepath)
                generated_meta.append(
                    {
                        "id": str(r["id"]),
                        "prompt": prompt_str,
                        "category": r.get("category", "general"),
                        "seed": seed,
                        "scale": float(scale),
                        "filename": filename,
                        "filepath": str(filepath),
                        "image_sha256": sha256_file(filepath),
                        "steering_ratios": ratios,
                        "task_spec": r.get("task_spec"),
                    }
                )
            if (i + 1) % 10 == 0 or i + 1 == len(records):
                print(f"[Phase 1] Processed {i + 1}/{len(records)} prompts ({(i + 1) / len(records) * 100:.1f}%)")
    return generated_meta


def sample_is_selected(state: SessionState, record: Dict[str, Any], image_seed: int) -> bool:
    """Checks whether (prompt, image_seed) falls within the session's prompt_slice and image_seed_filter."""
    cfg = state.config
    prompt_ids = {r["id"] for r in state.test_rows[slice(*cfg.prompt_slice)]}
    return record["id"] in prompt_ids and (
        cfg.image_seed_filter is None or image_seed in cfg.image_seed_filter
    )


def recover_incomplete_sample(state: SessionState, target: Path) -> None:
    """Moves any partial image directory without receipt.json into incomplete_samples/."""
    if target.exists() and any(target.iterdir()) and not (target / "receipt.json").exists():
        destination = (
            state.config.run_root
            / "incomplete_samples"
            / f"{state.config.method}_{target.name}_{time.time_ns()}"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        target.rename(destination)
        print("Preserved interrupted sample:", destination.name, flush=True)


def collect_generation_receipts(state: SessionState, method: str, seed: int) -> List[Dict[str, Any]]:
    """Collects and verifies all per-image receipts for (method, training seed)."""
    root = state.config.run_root / f"seed_{seed}" / "images" / method
    rows: List[Dict[str, Any]] = []
    for rec in state.test_rows:
        for image_seed in state.config.protocol["image_seeds"]:
            path = root / f"{rec['id']}_{image_seed}" / "receipt.json"
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            expected = (method, rec["id"], rec["prompt"], image_seed, state.protocol_hash)
            actual = tuple(row.get(k) for k in ("method", "id", "prompt", "seed", "native_protocol"))
            if actual != expected or artifact_hash(row["filepath"]) != row["image_sha256"]:
                raise ValueError(f"Changed image identity/hash: {path}")
            rows.append(row)
    return rows


def finalize_generation_manifest(
    state: SessionState,
    method: str,
    seed: int,
    checkpoint: Optional[str],
    started: float,
) -> List[Dict[str, Any]]:
    """Writes generation_progress.json and emits generation_manifest.json once all 800 receipts exist."""
    root = state.config.run_root / f"seed_{seed}" / "images" / method
    rows = collect_generation_receipts(state, method, seed)
    expected = len(state.test_rows) * len(state.config.protocol["image_seeds"])
    save_json(
        root / "generation_progress.json",
        {
            "method": method,
            "native_protocol": state.protocol_hash,
            "completed_images": len(rows),
            "expected_images": expected,
            "complete": len(rows) == expected,
        },
    )
    if len(rows) == expected:
        path = root / "generation_manifest.json"
        payload = {
            "method": method,
            "native_protocol": state.protocol_hash,
            "rows": rows,
            "checkpoint_sha256": artifact_hash(checkpoint) if checkpoint else None,
            "elapsed_seconds_this_invocation": time.perf_counter() - started,
        }
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["rows"] != rows or saved.get("checkpoint_sha256") != payload["checkpoint_sha256"]:
                raise ValueError("Completed generation manifest changed")
        else:
            save_json(path, payload)
    print(f"{method}/seed_{seed}: {len(rows)}/{expected} verified images", flush=True)
    return rows


def method_is_complete(state: SessionState, method: str, seed: int) -> bool:
    """Returns True when all 200 x 4 = 800 verified image receipts exist."""
    return len(collect_generation_receipts(state, method, seed)) == (
        len(state.test_rows) * len(state.config.protocol["image_seeds"])
    )


def execute_generate(state: SessionState, method: str, seed: int) -> List[Dict[str, Any]]:
    """Generates missing test images for (method, seed) with receipt verification and soft budget."""
    import torch
    from tqdm.auto import tqdm

    from experiment.config import INFERENCE_ONLY_METHODS, STEERING_ACTIVE_METHODS
    from experiment.models.base_sd3 import load_native_generation

    cfg = state.config
    proto = cfg.protocol
    require_hardware(cfg)
    root = cfg.run_root / f"seed_{seed}" / "images" / method
    root.mkdir(parents=True, exist_ok=True)
    checkpoint: Optional[str] = None
    if method not in INFERENCE_ONLY_METHODS:
        ckpt_manifest = json.loads(
            (cfg.run_root / f"seed_{seed}" / "checkpoints" / method / "train_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        checkpoint = ckpt_manifest["checkpoint_path"]
        if (
            ckpt_manifest["native_protocol"] != state.protocol_hash
            or artifact_hash(checkpoint) != ckpt_manifest["checkpoint_sha256"]
        ):
            raise ValueError("Checkpoint identity mismatch")

    pipe_cfg = PipelineConfig.from_mode(
        "downscale",
        model_id=proto["model_id"],
        steps=proto["sampling_steps"],
        resolution=proto["resolution"],
        cfg_scale=proto["cfg"],
        drop_t5=False,
        sampler="ddim",
        device=str(cfg.train_device),
        dry_run=False,
    )
    pipe = None
    steerer = None
    hook = None
    nfe = {"calls": 0, "batch_elements": 0}
    try:
        pipe, steerer = load_native_generation(
            pipe_cfg,
            embedding_loader=state.text_embeddings,
            train_device=cfg.train_device,
            aux_device=cfg.aux_device,
            variant=method,
            checkpoint=checkpoint,
            hf_token=os.environ.get("HF_TOKEN") or None,
            model_revision=state.model_revision,
        )

        def count_forward(module: Any, args: Any, kwargs: Any) -> None:
            x = kwargs.get("hidden_states", args[0] if args else None)
            nfe["calls"] += 1
            nfe["batch_elements"] += int(x.shape[0]) if x is not None else 1

        hook = pipe.transformer.register_forward_pre_hook(count_forward, with_kwargs=True)
        scale = 1.0 if method in STEERING_ACTIVE_METHODS else 0.0
        started = time.perf_counter()
        last_sample_seconds = 60.0
        new_images = 0

        for rec, image_seed in tqdm(
            [(r, s) for r in state.test_rows for s in proto["image_seeds"]],
            desc=f"Generate {method}/{seed}",
            unit="image",
        ):
            target = root / f"{rec['id']}_{image_seed}"
            receipt = target / "receipt.json"
            if receipt.exists():
                row = json.loads(receipt.read_text(encoding="utf-8"))
                if (
                    row["native_protocol"] != state.protocol_hash
                    or row["prompt"] != rec["prompt"]
                    or artifact_hash(row["filepath"]) != row["image_sha256"]
                ):
                    raise ValueError("Changed generated image/receipt")
            else:
                if not sample_is_selected(state, rec, image_seed):
                    continue
                if cfg.max_new_images is not None and new_images >= cfg.max_new_images:
                    break
                if not state.check_session_budget("next image", reserve=max(300.0, 1.5 * last_sample_seconds)):
                    break
                recover_incomplete_sample(state, target)
                pipe_cfg.seed = image_seed
                nfe.update(calls=0, batch_elements=0)
                for index in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(index)
                sample_start = time.perf_counter()
                result = sample_batch(pipe, steerer, records=[rec], config=pipe_cfg, scales=[scale], output_dir=target)
                for index in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(index)
                elapsed = time.perf_counter() - sample_start
                last_sample_seconds = elapsed
                new_images += 1
                if len(result) != 1:
                    raise ValueError("Expected one real generated image")
                row = dict(result[0])
                row.update(
                    id=rec["id"],
                    prompt=rec["prompt"],
                    seed=image_seed,
                    sample_index=0,
                    method=method,
                    category=rec["category"],
                    native_protocol=state.protocol_hash,
                    elapsed_seconds=elapsed,
                    denoiser_forward_calls=nfe["calls"],
                    denoiser_forward_batch_elements=nfe["batch_elements"],
                )
                row["image_sha256"] = artifact_hash(row["filepath"])
                save_json(receipt, row)
        rows = finalize_generation_manifest(state, method, seed, checkpoint, started)
    except BaseException as error:
        import traceback

        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        if hook is not None:
            hook.remove()
        if steerer is not None:
            steerer._pipe = None
            steerer._transformer = None
            steerer._denoiser = None
        del pipe, steerer
        clear_vram(f"After generation {method}")
    return rows
