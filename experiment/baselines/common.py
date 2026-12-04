"""Shared training infrastructure, preference cache builder, and online rollout helpers."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from experiment.config import DEFAULT_DATA_DIR, DEFAULT_PROTOCOL_CONFIG
from experiment.core.latents import scale_sd35_latents
from experiment.core.utils import (
    cleanup_vram,
    normalized_prompt,
    resolve_device_and_dtype,
    seed_all,
    sha256_file,
)

DEFAULT_SD35_MODEL_ID: str = DEFAULT_PROTOCOL_CONFIG["model_id"]

# Optional callable hook: (output_dir: Path, step: int, loss: float, started: float) -> None
StepLogCallback = Callable[[Path, int, float, float], None]


def resolve_hf_token(secret_name: str = "HF_TOKEN") -> str:
    """Resolve a Hugging Face token from Kaggle Secrets or environment variables."""
    token: Optional[str] = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        candidate = UserSecretsClient().get_secret(secret_name)
        if isinstance(candidate, str) and candidate.strip():
            token = candidate.strip()
    except Exception:
        pass
    if not token:
        for env_key in (secret_name, "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            val = os.environ.get(env_key)
            if isinstance(val, str) and val.strip():
                token = val.strip()
                break
    if not token:
        raise RuntimeError(
            f"Hugging Face token not found. Configure Kaggle Secret '{secret_name}' "
            "or set HF_TOKEN / HUGGING_FACE_HUB_TOKEN in the environment."
        )
    os.environ["HF_TOKEN"] = token
    return token


def validate_cache(data: Dict[str, Any], mode: str) -> None:
    """Strict fail-closed cache validation checking completeness, dtypes, and group disjointness."""
    required = {"pooled", "split"} | ({"winner", "loser"} if mode == "pair" else {"z_hat", "t", "target"})
    missing = required - set(data)
    if missing:
        raise ValueError(f"missing cache keys: {sorted(missing)}")
    if mode == "trajectory" and data.get("target_semantics") != "clean_displacement":
        raise ValueError("trajectory target_semantics must be clean_displacement")
    count = len(data["pooled"])
    if count == 0:
        raise ValueError("cache is empty")
    if any(len(data[k]) != count for k in required):
        raise ValueError("cache tensor/list lengths differ")
    splits = set(data["split"])
    if splits - {"train", "validation"}:
        raise ValueError("split contains invalid tags; only train and validation permitted")
    if not {"train", "validation"}.issubset(splits):
        raise ValueError("both train and validation splits are required in cache")
    if "group_id" not in data or len(data["group_id"]) != count:
        raise ValueError("group_id list required to verify split disjointness")
    provenance = data.get("provenance")
    if (
        not isinstance(provenance, dict)
        or not provenance.get("manifest_sha256")
        or not provenance.get("source_cache_sha256")
    ):
        raise ValueError(
            "Cache lacks source provenance manifest; rebuild using a verified source manifest before training"
        )
    for field in ("prompt_hash", "winner_id", "loser_id"):
        if field not in data or len(data[field]) != count or any(not str(x).strip() for x in data[field]):
            raise ValueError(f"Cache missing complete provenance field: {field}")
    for field in ("prompt_hash", "winner_id", "loser_id"):
        seen: Dict[str, str] = {}
        for value, split in zip(data[field], data["split"]):
            key = str(value)
            if key in seen and seen[key] != split:
                raise ValueError(f"split leakage detected in {field}: {key}")
            seen[key] = split
    image_splits: Dict[str, str] = {}
    for w, l, split in zip(data["winner_id"], data["loser_id"], data["split"]):
        for image_id in (w, l):
            if image_id in image_splits and image_splits[image_id] != split:
                raise ValueError(f"image appears in both splits: {image_id}")
            image_splits[image_id] = split
    group_map: Dict[str, str] = {}
    for gid, sp in zip(data["group_id"], data["split"]):
        gid_str = str(gid)
        if gid_str in group_map and group_map[gid_str] != sp:
            raise ValueError(f"split data leakage detected on group_id: {gid_str}")
        group_map[gid_str] = sp
    for k in required - {"split"}:
        if not torch.is_tensor(data[k]):
            raise ValueError(f"{k} must be a torch.Tensor")
        if not torch.isfinite(data[k]).all():
            raise ValueError(f"{k} contains NaN or Inf values")


def collect_benchmark_prompt_texts(data_dir: Optional[Union[str, Path]] = None) -> Set[str]:
    """Collects normalized benchmark prompt texts across all `prompts_e*.json` manifests."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    texts: Set[str] = set()
    if not root.is_dir():
        return texts
    for path in sorted(root.glob("prompts_e*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records: List[Any] = []
        for split_rows in payload.get("splits", {}).values():
            if isinstance(split_rows, list):
                records.extend(split_rows)
        for key in ("geneval_prompts", "diversity_prompts", "warmup_prompts", "benchmark_prompts", "prompts"):
            val = payload.get(key, [])
            if isinstance(val, list):
                records.extend(val)
        for rec in records:
            if isinstance(rec, dict) and rec.get("prompt"):
                texts.add(normalized_prompt(str(rec["prompt"])))
            elif isinstance(rec, str) and rec.strip():
                texts.add(normalized_prompt(rec))
    return texts


def prompt_hash_sha256(text: str) -> str:
    return hashlib.sha256(normalized_prompt(text).encode("utf-8")).hexdigest()


def assert_disjoint_prompts(
    prompts: Sequence[Union[str, Dict[str, Any]]],
    data_dir: Optional[Union[str, Path]] = None,
) -> None:
    """Fails closed if training prompts contain duplicates or overlap any E1–E4 benchmark prompt."""
    forbidden = collect_benchmark_prompt_texts(data_dir)
    seen: Set[str] = set()
    for item in prompts:
        raw = item["prompt"] if isinstance(item, dict) else str(item)
        norm = normalized_prompt(str(raw))
        if not norm:
            raise ValueError("Training prompt cannot be empty")
        if norm in seen:
            raise ValueError(f"Duplicate normalized training prompt detected: {raw!r}")
        if norm in forbidden:
            raise ValueError(
                f"Training prompt overlaps benchmark manifest in {data_dir or DEFAULT_DATA_DIR}: {raw!r}"
            )
        seen.add(norm)


def encode_single_or_batch_sd35(
    pipe: Any,
    captions: List[str],
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Calls `pipe.encode_prompt` handling both batch-capable Diffusers pipes and 1-prompt mocks."""
    with torch.no_grad():
        try:
            pe, ne, pp, npool = pipe.encode_prompt(
                prompt=captions,
                prompt_2=captions,
                prompt_3=captions,
                device=device,
                do_classifier_free_guidance=True,
            )
        except TypeError:
            pe, ne, pp, npool = pipe.encode_prompt(
                prompt=captions, device=device, do_classifier_free_guidance=True
            )
        if pe.shape[0] == len(captions):
            return pe.cpu(), ne.cpu(), pp.cpu(), npool.cpu()
        pe_list, ne_list, pp_list, np_list = [], [], [], []
        for cap in captions:
            try:
                pe1, ne1, pp1, np1 = pipe.encode_prompt(
                    prompt=[cap],
                    prompt_2=[cap],
                    prompt_3=[cap],
                    device=device,
                    do_classifier_free_guidance=True,
                )
            except TypeError:
                pe1, ne1, pp1, np1 = pipe.encode_prompt(
                    prompt=[cap], device=device, do_classifier_free_guidance=True
                )
            pe_list.append(pe1.cpu())
            ne_list.append(ne1.cpu())
            pp_list.append(pp1.cpu())
            np_list.append(np1.cpu())
        return (
            torch.cat(pe_list, dim=0),
            torch.cat(ne_list, dim=0),
            torch.cat(pp_list, dim=0),
            torch.cat(np_list, dim=0),
        )


def build_sd35_preference_cache(
    cache_path: Union[str, Path],
    *,
    data_dir: Optional[Union[str, Path]] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    dataset_id: str = "xzuyn/pickapic_v2_only_some",
    num_train: int = 400,
    num_val: int = 100,
    resolution: int = 512,
    seed: int = 42,
    hf_token: Optional[str] = None,
    rows_iter: Optional[Iterable[Dict[str, Any]]] = None,
    vae: Optional[nn.Module] = None,
    pipe: Optional[Any] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Streams preference dataset, enforces 0% E1–E4 overlap, and encodes SD3.5 latents/prompts."""
    cache_file = Path(cache_path)
    total_needed = int(num_train) + int(num_val)
    if num_train < 1 or num_val < 1:
        raise ValueError("num_train and num_val must both be >= 1 for disjoint split validation")
    forbidden_prompts = collect_benchmark_prompt_texts(data_dir)
    cache_configuration = {
        "dataset_id": dataset_id,
        "model_id": model_id,
        "model_revision": os.environ.get("SD35_MODEL_REVISION"),
        "resolution": resolution,
        "num_train": num_train,
        "num_val": num_val,
        "seed": seed,
        "excluded_prompts_sha256": hashlib.sha256(
            json.dumps(sorted(forbidden_prompts)).encode()
        ).hexdigest(),
    }
    if cache_file.exists() and rows_iter is None:
        existing = torch.load(cache_file, map_location="cpu", weights_only=True)
        if not isinstance(existing, dict) or existing.get("cache_configuration") != cache_configuration:
            raise ValueError("Preference cache configuration/provenance mismatch")
        if len(existing.get("winner", [])) != total_needed:
            raise ValueError("Preference cache split coverage mismatch")
        validate_cache(existing, mode="pair")
        return existing

    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    forbidden_prompts = collect_benchmark_prompt_texts(data_dir)
    if rows_iter is None:
        from datasets import load_dataset

        ds: Iterable[Dict[str, Any]] = load_dataset(dataset_id, split="train", streaming=True)
    else:
        ds = rows_iter

    owns_vae = False
    owns_pipe = False
    if vae is None:
        if pipe is not None and getattr(pipe, "vae", None) is not None:
            vae = pipe.vae
        else:
            from diffusers import AutoencoderKL

            tok = hf_token or resolve_hf_token()
            vae = AutoencoderKL.from_pretrained(
                model_id,
                subfolder="vae",
                torch_dtype=run_dtype,
                token=tok,
                revision=os.environ.get("SD35_MODEL_REVISION"),
            ).to(dev)
            vae.requires_grad_(False).eval()
            owns_vae = True
    if pipe is None:
        from diffusers import StableDiffusion3Pipeline

        tok = hf_token or resolve_hf_token()
        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            vae=None,
            transformer=None,
            revision=os.environ.get("SD35_MODEL_REVISION"),
            text_encoder_3=None,
            tokenizer_3=None,
            torch_dtype=run_dtype,
            token=tok,
        ).to(dev)
        owns_pipe = True

    try:
        vae_dtype = next(vae.parameters()).dtype
    except StopIteration:
        vae_dtype = run_dtype

    from PIL import Image
    from torchvision import transforms

    img_tf = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    def _to_tensor(val: Any) -> Tensor:
        if isinstance(val, Tensor):
            return val
        if isinstance(val, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(val)).convert("RGB")
        elif isinstance(val, dict) and "bytes" in val:
            pil = Image.open(io.BytesIO(val["bytes"])).convert("RGB")
        else:
            pil = val.convert("RGB")
        return img_tf(pil)

    winners: List[Tensor] = []
    losers: List[Tensor] = []
    pooled_list: List[Tensor] = []
    hidden_list: List[Tensor] = []
    uncond_pooled_ref: Optional[Tensor] = None
    uncond_hidden_ref: Optional[Tensor] = None
    meta_records: List[Dict[str, str]] = []
    seen_prompts: Set[str] = set()
    seen_uids: Set[str] = set()
    batch_buf: List[Dict[str, Any]] = []
    batch_size = 1

    def _encode_vae_latents(img_tensor: Tensor) -> Tensor:
        if hasattr(vae, "encode"):
            enc = vae.encode(img_tensor)
            raw = enc.latent_dist.mean if hasattr(enc, "latent_dist") else enc[0] if isinstance(enc, tuple) else enc
        else:
            raw = vae(img_tensor)
        return scale_sd35_latents(raw.float()).to(dtype=run_dtype).cpu()

    def _flush_batch(buf: List[Dict[str, Any]]) -> None:
        nonlocal uncond_pooled_ref, uncond_hidden_ref
        if not buf:
            return
        with torch.no_grad():
            w_t = torch.stack([_to_tensor(item["winner_img"]) for item in buf]).to(dev, dtype=vae_dtype)
            l_t = torch.stack([_to_tensor(item["loser_img"]) for item in buf]).to(dev, dtype=vae_dtype)
            winners.append(_encode_vae_latents(w_t))
            losers.append(_encode_vae_latents(l_t))
            captions = [item["caption"] for item in buf]
            pe, ne, pp, npool = encode_single_or_batch_sd35(pipe, captions, dev)
            hidden_list.append(pe.to(dtype=run_dtype).cpu())
            pooled_list.append(pp.to(dtype=run_dtype).cpu())
            if uncond_pooled_ref is None:
                uncond_pooled_ref = npool[:1].to(dtype=run_dtype).cpu()
                uncond_hidden_ref = ne[:1].to(dtype=run_dtype).cpu()
        for item in buf:
            meta_records.append(
                {
                    "prompt_hash": item["prompt_hash"],
                    "winner_id": item["winner_id"],
                    "loser_id": item["loser_id"],
                    "group_id": item["group_id"],
                }
            )
        buf.clear()

    for row in ds:
        if not row.get("are_different", False) or not row.get("has_label", False):
            continue
        l0 = row.get("label_0", 0.5)
        l1 = row.get("label_1", 0.5)
        if l0 == l1:
            continue
        caption = str(row.get("caption", "")).strip()
        if not caption:
            continue
        norm_cap = normalized_prompt(caption)
        if norm_cap in forbidden_prompts or norm_cap in seen_prompts:
            continue
        uid0 = str(row.get("image_0_uid", "")).strip()
        uid1 = str(row.get("image_1_uid", "")).strip()
        if not uid0 or not uid1 or uid0 == uid1 or uid0 in seen_uids or uid1 in seen_uids:
            continue
        img0 = row.get("jpg_0")
        img1 = row.get("jpg_1")
        if img0 is None or img1 is None:
            continue
        if l0 > l1:
            w_img, l_img, w_uid, l_uid = img0, img1, uid0, uid1
        else:
            w_img, l_img, w_uid, l_uid = img1, img0, uid1, uid0
        p_hash = prompt_hash_sha256(caption)
        seen_prompts.add(norm_cap)
        seen_uids.add(w_uid)
        seen_uids.add(l_uid)
        batch_buf.append(
            {
                "caption": caption,
                "prompt_hash": p_hash,
                "winner_img": w_img,
                "loser_img": l_img,
                "winner_id": w_uid,
                "loser_id": l_uid,
                "group_id": str(row.get("ranking_id") or p_hash[:12]),
            }
        )
        if len(batch_buf) >= batch_size:
            _flush_batch(batch_buf)
        if len(meta_records) + len(batch_buf) >= total_needed:
            break
    _flush_batch(batch_buf)

    if len(meta_records) < total_needed:
        raise RuntimeError(
            f"Only collected {len(meta_records)}/{total_needed} disjoint preference pairs from '{dataset_id}'"
        )
    if owns_vae:
        cleanup_vram(vae)
    if owns_pipe:
        cleanup_vram(pipe)

    splits = ["train"] * int(num_train) + ["validation"] * int(num_val)
    manifest_sha = hashlib.sha256(
        json.dumps(sorted(forbidden_prompts), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    source_sha = hashlib.sha256(
        json.dumps(meta_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    data: Dict[str, Any] = {
        "cache_configuration": cache_configuration,
        "winner": torch.cat(winners, dim=0)[:total_needed],
        "loser": torch.cat(losers, dim=0)[:total_needed],
        "pooled": torch.cat(pooled_list, dim=0)[:total_needed],
        "text_hidden": torch.cat(hidden_list, dim=0)[:total_needed],
        "uncond_pooled": uncond_pooled_ref,
        "uncond_text_hidden": uncond_hidden_ref,
        "split": splits,
        "group_id": [item["group_id"] for item in meta_records[:total_needed]],
        "prompt_hash": [item["prompt_hash"] for item in meta_records[:total_needed]],
        "winner_id": [item["winner_id"] for item in meta_records[:total_needed]],
        "loser_id": [item["loser_id"] for item in meta_records[:total_needed]],
        "provenance": {
            "dataset_id": dataset_id,
            "model_id": model_id,
            "drop_t5": False,
            "manifest_sha256": manifest_sha,
            "source_cache_sha256": source_sha,
        },
    }
    validate_cache(data, mode="pair")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_file)
    return data


def pre_encode_prompts_and_drop_text_encoders(
    pipe: Any,
    prompts: Sequence[Union[str, Dict[str, Any]]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Encodes all prompts once onto CPU and deletes text encoders from `pipe` to save VRAM."""
    captions = [p["prompt"] if isinstance(p, dict) else str(p) for p in prompts]
    chunks = []
    for i in range(0, len(captions), 4):
        chunks.append(
            tuple(t.detach().cpu() for t in encode_single_or_batch_sd35(pipe, captions[i : i + 4], device))
        )
    pe, ne, pp, npool = [torch.cat([chunk[j].detach().cpu() for chunk in chunks]) for j in range(4)]
    del chunks
    encoded: List[Dict[str, Any]] = []
    for idx, cap in enumerate(captions):
        encoded.append(
            {
                "prompt": cap,
                "encoder_hidden_states": pe[idx : idx + 1].cpu(),
                "uncond_encoder_hidden_states": ne[idx : idx + 1].cpu(),
                "pooled_projections": pp[idx : idx + 1].cpu(),
                "uncond_pooled_projections": npool[idx : idx + 1].cpu(),
            }
        )
    for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        if hasattr(pipe, attr) and getattr(pipe, attr) is not None:
            setattr(pipe, attr, None)
    cleanup_vram()
    return encoded


def eval_reward_fn(
    reward_fn: Any,
    images_01: Tensor,
    prompt_text: str,
    context: Dict[str, Any],
) -> Tensor:
    """Bridges both `(images_01, prompt_text=...)` and `(images_01, context)` reward interfaces."""
    try:
        out = reward_fn(images_01, prompt_text=prompt_text)
    except TypeError:
        try:
            out = reward_fn(images_01, context)
        except TypeError:
            out = reward_fn(images_01, prompt_text)
    return out.reshape(-1).float()


def make_single_image_vae_decoder(vae: nn.Module) -> Callable[[Tensor], Tensor]:
    """Creates a memory-safe micro-batch=1 decoder accepting ALREADY-unscaled SD3.5 latents."""
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()

    def _decode(z_unscaled: Tensor) -> Tensor:
        try:
            vae_param = next(vae.parameters())
            vae_dev = vae_param.device
            vae_dtype = vae_param.dtype
        except StopIteration:
            vae_dev = z_unscaled.device
            vae_dtype = getattr(vae, "dtype", z_unscaled.dtype)
        imgs: List[Tensor] = []
        for idx in range(z_unscaled.shape[0]):
            z_item = z_unscaled[idx : idx + 1].to(device=vae_dev, dtype=vae_dtype)
            dec = vae.decode(z_item, return_dict=False)[0]
            imgs.append((dec.float() / 2.0 + 0.5).clamp(0.0, 1.0))
        return torch.cat(imgs, dim=0)

    return _decode


def prepare_online_prompts_and_pipe(
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]],
    batch: Optional[Dict[str, Any]],
    pipe: Optional[Any],
    transformer: Optional[nn.Module],
    vae: Optional[nn.Module],
    model_id: str,
    drop_t5: bool,
    dev: torch.device,
    run_dtype: torch.dtype,
    hf_token: Optional[str],
    data_dir: Optional[Union[str, Path]],
    aux_device: Optional[Union[str, torch.device]] = None,
    pipe_loader: Optional[Callable[..., Any]] = None,
) -> Tuple[Any, nn.Module, nn.Module, List[Dict[str, Any]]]:
    """Prepares transformer, auxiliary-GPU VAE, and pre-encoded prompts for online RL/distillation."""
    aux_dev = (
        torch.device(aux_device)
        if aux_device is not None
        else torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
    )
    if pipe is None and (transformer is None or vae is None):
        if pipe_loader is not None:
            pipe = pipe_loader(model_id, dev, run_dtype, drop_t5=drop_t5, hf_token=hf_token)
        else:
            from diffusers import StableDiffusion3Pipeline

            tok = hf_token or resolve_hf_token()
            pipe = StableDiffusion3Pipeline.from_pretrained(
                model_id,
                torch_dtype=run_dtype,
                token=tok,
                revision=os.environ.get("SD35_MODEL_REVISION"),
            )
    if transformer is None:
        transformer = pipe.transformer
    if vae is None:
        if pipe is not None and getattr(pipe, "vae", None) is not None:
            vae = pipe.vae
        else:
            from diffusers import AutoencoderKL

            tok = hf_token or resolve_hf_token()
            vae = AutoencoderKL.from_pretrained(
                model_id,
                subfolder="vae",
                torch_dtype=run_dtype,
                token=tok,
                revision=os.environ.get("SD35_MODEL_REVISION"),
            )
    transformer = transformer.to(dev)
    vae = vae.to(aux_dev)
    vae.requires_grad_(False).eval()

    if prompts is not None:
        assert_disjoint_prompts(prompts, data_dir)
        if pipe is not None and hasattr(pipe, "encode_prompt"):
            encoded = pre_encode_prompts_and_drop_text_encoders(pipe, prompts, dev)
        elif batch is not None:
            encoded = [
                {
                    "prompt": p["prompt"] if isinstance(p, dict) else str(p),
                    "encoder_hidden_states": batch["encoder_hidden_states"][:1].cpu(),
                    "uncond_encoder_hidden_states": batch.get(
                        "uncond_encoder_hidden_states", batch["encoder_hidden_states"]
                    )[:1].cpu(),
                    "pooled_projections": batch["pooled_projections"][:1].cpu(),
                    "uncond_pooled_projections": batch.get(
                        "uncond_pooled_projections", batch["pooled_projections"]
                    )[:1].cpu(),
                }
                for p in prompts
            ]
        else:
            raise ValueError("Online trainer requires `pipe.encode_prompt` or pre-encoded `batch`")
    elif batch is not None:
        encoded = [
            {
                "prompt": str(batch.get("prompt", "synthetic training prompt")),
                "encoder_hidden_states": batch["encoder_hidden_states"][:1].cpu(),
                "uncond_encoder_hidden_states": batch.get(
                    "uncond_encoder_hidden_states", batch["encoder_hidden_states"]
                )[:1].cpu(),
                "pooled_projections": batch["pooled_projections"][:1].cpu(),
                "uncond_pooled_projections": batch.get(
                    "uncond_pooled_projections", batch["pooled_projections"]
                )[:1].cpu(),
            }
        ]
    else:
        raise ValueError("Online trainer requires `prompts` or `batch`")
    return pipe, transformer, vae, encoded


def rollout_sigmas(pipe: Any, steps: int, device: Union[str, torch.device]) -> Tensor:
    """Returns Flow Matching rollout sigma schedule from the pipeline scheduler."""
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is not None:
        scheduler.set_timesteps(steps, device=device)
        return scheduler.sigmas.to(device=device, dtype=torch.float32).clone()
    if torch.device(device).type != "cpu":
        raise RuntimeError("A real online trainer requires its actual pipeline scheduler")
    return torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)


def load_sd35_transformer(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    hf_token: Optional[str] = None,
) -> nn.Module:
    from diffusers import SD3Transformer2DModel

    tok = hf_token or resolve_hf_token()
    transformer = SD3Transformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        torch_dtype=dtype,
        revision=os.environ.get("SD35_MODEL_REVISION"),
        token=tok,
    ).to(device)
    transformer.requires_grad_(False)
    transformer.eval()
    return transformer


def resolve_offline_pair_tensors(
    cache_data: Optional[Dict[str, Any]],
    batch: Optional[Dict[str, Any]],
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extracts training split (winner, loser, pooled, text_hidden) tensors for offline trainers."""
    if cache_data is not None:
        if "split" in cache_data:
            train_idx = [i for i, s in enumerate(cache_data["split"]) if s == "train"]
            if not train_idx:
                raise ValueError("Preference cache has no training split")
            idx = torch.tensor(train_idx, dtype=torch.long)
            return (
                cache_data["winner"][idx],
                cache_data["loser"][idx],
                cache_data["pooled"][idx],
                cache_data["text_hidden"][idx],
            )
        return (
            cache_data["winner"],
            cache_data["loser"],
            cache_data["pooled"],
            cache_data["text_hidden"],
        )
    if batch is not None:
        w = batch["winner_latents"]
        l = batch["loser_latents"]
        pooled = batch.get("pooled_projections")
        if pooled is None:
            pooled = batch["pooled"]
        ehs = batch.get("encoder_hidden_states")
        if ehs is None:
            ehs = batch["text_hidden"]
        return w.to(device), l.to(device), pooled.to(device), ehs.to(device)
    raise ValueError("Offline trainer requires either `cache_data` or `batch`")


def default_log_training_step(
    output_dir: Path,
    step: int,
    loss: float,
    started: float,
    method: str = "",
) -> None:
    """Default JSONL training step logger (used when no tqdm callback is supplied)."""
    if not math.isfinite(float(loss)):
        raise FloatingPointError("Nonfinite objective")
    row = {
        "method": method,
        "iteration": int(step),
        "loss": float(loss),
        "elapsed_seconds": time.perf_counter() - started,
    }
    with (Path(output_dir) / "history.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")


def build_train_manifest(
    *,
    method: str,
    model_id: str,
    ckpt_path: Path,
    t0: float,
    steps_completed: int,
    trainable_params: int,
    nonzero_weight_norm: float,
    drop_t5: bool,
    dtype: torch.dtype,
    seed: int,
    final_loss: float,
    configuration: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Writes train_manifest.json and checkpoint .manifest.json with hardware/provenance stats."""
    elapsed = max(float(time.perf_counter() - t0), 1e-6)
    peak_bytes = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    peak_mb = float(peak_bytes / (1024.0 * 1024.0))
    manifest: Dict[str, Any] = {
        "method": method,
        "family": "sd35",
        "model_id": model_id,
        "model_revision": os.environ.get("SD35_MODEL_REVISION"),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "elapsed_seconds": elapsed,
        "train_gpu_hours": elapsed / 3600.0 if torch.cuda.is_available() else 0.0,
        "peak_vram_mb": peak_mb,
        "train_peak_vram_mb": peak_mb,
        "peak_cuda_allocated_bytes_during_training": peak_bytes,
        "steps_completed": int(steps_completed),
        "trainable_params": int(trainable_params),
        "nonzero_weight_norm": float(nonzero_weight_norm),
        "drop_t5": bool(drop_t5),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": int(seed),
        "final_loss": float(final_loss),
        "configuration": configuration,
    }
    if extra:
        manifest.update(extra)
    out_dir = ckpt_path.parent
    (out_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ckpt_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
