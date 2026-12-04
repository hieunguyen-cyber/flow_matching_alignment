"""Environment setup, protocol initialization, input run restoration, and shared cache preparation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from experiment.config import (
    DEFAULT_KAGGLE_RUN_ROOT,
    ORIGINAL_NOTEBOOK_SHA256,
    SOURCE_SHA256,
    SPLIT_SOURCE_SHA256,
    ExperimentConfig,
    load_eval_manifest,
    load_exclusion_manifests,
)
from experiment.core.utils import (
    artifact_hash,
    clear_vram,
    normalized_prompt,
    save_json,
    text_key,
)


@dataclass
class SessionState:
    """Mutable runtime state for a single experiment session."""

    config: ExperimentConfig
    eval_manifest: Dict[str, Any]
    exclusion_manifests: Dict[str, Any]
    val_rows: List[Dict[str, Any]]
    test_rows: List[Dict[str, Any]]
    session_started: float = field(default_factory=time.perf_counter)
    model_revision: Optional[str] = None
    dataset_revision: Optional[str] = None
    protocol_hash: Optional[str] = None

    def session_remaining(self) -> float:
        return self.config.session_budget_seconds - (time.perf_counter() - self.session_started)

    def check_session_budget(self, label: str, reserve: float = 600.0) -> bool:
        if self.session_remaining() < reserve:
            print(
                f"SESSION STOP before {label}; retain this output and attach it next session.",
                flush=True,
            )
            return False
        return True

    def text_embeddings(self, prompt: str) -> Tuple[Any, ...]:
        """Loads and verifies cached CLIP-L/G + T5 embeddings for `prompt`."""
        import torch

        path = self.config.run_root / "text_embeddings" / f"{text_key(prompt)}.pt"
        receipt = path.with_suffix(".sha256")
        if not receipt.exists() or receipt.read_text(encoding="utf-8") != artifact_hash(path):
            raise ValueError(f"Missing/changed full-encoder embedding for {prompt[:70]!r}")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["prompt"] != prompt or obj["protocol"] != self.protocol_hash:
            raise ValueError("Embedding identity mismatch")
        return obj["embeddings"]


def require_hardware(config: ExperimentConfig) -> None:
    """Fails closed unless two CUDA GPUs are available and real execution is enabled."""
    import torch

    if torch.cuda.device_count() < 2:
        raise RuntimeError("This protocol requires two CUDA GPUs; no CPU/single-GPU fallback")
    if not config.run_experiment:
        raise RuntimeError("Set run_experiment=True intentionally to run real models")


def selected_artifact(relative: Path, config: ExperimentConfig) -> bool:
    """Determines whether a relative file path inside an input run root should be merged."""
    parts = relative.parts
    if not parts:
        return False
    if parts[-1] == "generation_progress.json":
        return False
    if config.role == "report":
        return parts[0] in ("protocol.json", "sessions") or (
            parts[0].startswith("seed_") and len(parts) > 1 and parts[1] in ("images", "scores")
        )
    if not parts[0].startswith("seed_"):
        if config.stage == "score" and config.role == "method":
            return parts[0] in ("protocol.json", "versions.json", "manifests", "sessions")
        return parts[0] in (
            "protocol.json",
            "versions.json",
            "manifests",
            "sessions",
            "online_prompts.json",
            "text_embeddings",
            "token_audit.json",
            "preference_cache.pt",
            "preference_cache.sha256",
        )
    if config.role == "prepare" or len(parts) < 3:
        return False
    return (parts[1] in ("images", "checkpoints") and parts[2] == config.method) or (
        parts[1] == "scores"
        and parts[2]
        in (f"{config.method}.json", f"{config.method}_lpips.json", f"{config.method}_summary.json")
    )


def validate_protocol_payload(
    payload: Dict[str, Any],
    protocol_config: Dict[str, Any],
    eval_manifest: Dict[str, Any],
) -> None:
    """Rejects imported run roots whose protocol configuration, test split, or source hash differ."""
    expected = {
        "configuration": protocol_config,
        "test": eval_manifest,
        "source_sha256": SOURCE_SHA256,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Imported protocol differs at {key}; do not mix experiments")
    if not payload.get("model_revision") or not payload.get("dataset_revision"):
        raise ValueError("Imported protocol lacks pinned model/dataset revisions")


def restore_input_runs(
    config: ExperimentConfig,
    eval_manifest: Dict[str, Any],
) -> None:
    """Merges only requested artifacts from explicitly supplied, protocol-matching run roots."""
    from tqdm.auto import tqdm

    for root in config.input_run_roots:
        if root.resolve() == config.run_root.resolve():
            raise ValueError("Input run root must differ from the writable output root")
        payload = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        validate_protocol_payload(payload, config.protocol, eval_manifest)
        current = config.run_root / "protocol.json"
        if current.exists() and json.loads(current.read_text(encoding="utf-8")) != payload:
            raise ValueError("Conflicting protocols in input runs")
        files = [p for p in root.rglob("*") if p.is_file() and selected_artifact(p.relative_to(root), config)]
        for source in tqdm(files, desc=f"Restore {root.name}", unit="file"):
            relative = source.relative_to(root)
            target = config.run_root / relative
            if target.exists():
                if artifact_hash(source) != artifact_hash(target):
                    if relative.as_posix() == "versions.json":
                        continue
                    raise ValueError(f"Conflicting artifacts: {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        print("Restored matching run:", root, flush=True)


def initialize_protocol(config: ExperimentConfig) -> SessionState:
    """Initializes workspace, validates manifests, restores compatible inputs, and locks protocol hash."""
    if config.hf_token.strip():
        os.environ["HF_TOKEN"] = config.hf_token.strip()

    eval_manifest = load_eval_manifest(config.data_dir)
    exclusion_manifests = {} if config.role == "report" else load_exclusion_manifests(config.data_dir)
    val_rows, test_rows = config.validate_manifests(eval_manifest)
    state = SessionState(
        config=config,
        eval_manifest=eval_manifest,
        exclusion_manifests=exclusion_manifests,
        val_rows=val_rows,
        test_rows=test_rows,
    )

    if not config.run_experiment:
        print("CPU validation only; no real models, training or benchmark scores.", flush=True)
        return state

    if config.role != "report":
        require_hardware(config)
    if config.enforce_kaggle_run_root and config.run_root != DEFAULT_KAGGLE_RUN_ROOT:
        raise ValueError(f"Keep run_root={DEFAULT_KAGGLE_RUN_ROOT} for portable original artifact paths")

    config.run_root.mkdir(parents=True, exist_ok=True)
    restore_input_runs(config, eval_manifest)

    protocol_path = config.run_root / "protocol.json"
    if protocol_path.exists():
        payload = json.loads(protocol_path.read_text(encoding="utf-8"))
        validate_protocol_payload(payload, config.protocol, eval_manifest)
    else:
        if config.role == "report":
            raise FileNotFoundError("Attach method outputs and set input_run_roots before reporting")
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        payload = {
            "configuration": config.protocol,
            "model_revision": api.model_info(config.protocol["model_id"]).sha,
            "dataset_revision": api.dataset_info(config.protocol["pair_dataset"]).sha,
            "test": eval_manifest,
            "source_sha256": SOURCE_SHA256,
        }
        save_json(protocol_path, payload)

    state.model_revision = payload["model_revision"]
    state.dataset_revision = payload["dataset_revision"]
    state.protocol_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    os.environ["SD35_MODEL_REVISION"] = state.model_revision

    config.manifests_dir.mkdir(parents=True, exist_ok=True)
    if config.role != "report":
        for name, manifest in exclusion_manifests.items():
            save_json(config.manifests_dir / name, manifest)
        save_json(config.manifests_dir / "prompts_e1_quality.json", eval_manifest)

    versions: Dict[str, str] = {}
    for pkg in (
        "torch",
        "torchvision",
        "diffusers",
        "transformers",
        "peft",
        "accelerate",
        "huggingface_hub",
        "datasets",
        "hpsv2",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not installed"

    save_json(
        config.run_root / "sessions" / f"{config.role}_{config.method}_{time.time_ns()}.json",
        {
            "role": config.role,
            "method": config.method,
            "stage": config.stage,
            "native_protocol": state.protocol_hash,
            "split_source_sha256": SPLIT_SOURCE_SHA256,
            "training_seeds": config.active_train_seeds,
            "versions": versions,
            "source_notebook_sha256": ORIGINAL_NOTEBOOK_SHA256,
        },
    )
    print(f"Protocol: {state.protocol_hash} | role: {config.role} | method: {config.method}", flush=True)
    return state


def verify_text_cache(state: SessionState) -> bool:
    """Verifies completeness, hashes, and protocol identity of cached text embeddings."""
    import torch
    from tqdm.auto import tqdm

    audit_path = state.config.run_root / "token_audit.json"
    if not audit_path.exists():
        return False
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expected = {text_key(r["prompt"]) for r in state.test_rows + state.val_rows} | {text_key("")}
    if not expected <= {r["prompt_sha256"] for r in audit}:
        return False
    for row in tqdm(audit, desc="Verify text cache", unit="embedding"):
        path = state.config.run_root / "text_embeddings" / f"{row['prompt_sha256']}.pt"
        receipt = path.with_suffix(".sha256")
        if not path.exists() or not receipt.exists() or receipt.read_text(encoding="utf-8") != artifact_hash(path):
            return False
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj.get("protocol") != state.protocol_hash or text_key(obj["prompt"]) != row["prompt_sha256"]:
            raise ValueError("Text embedding protocol/identity mismatch")
    return True


def prepare_pairs_and_text(state: SessionState) -> None:
    """Streams preference pairs, encodes CLIP-L/G + T5 embeddings, and builds VAE latent cache."""
    import torch
    from datasets import load_dataset
    from diffusers import AutoencoderKL, StableDiffusion3Pipeline
    from tqdm.auto import tqdm

    from experiment.baselines.common import (
        build_sd35_preference_cache,
        collect_benchmark_prompt_texts,
    )
    from experiment.models.base_sd3 import make_cached_conditioning_sd3_class

    cfg = state.config
    proto = cfg.protocol
    forbidden = collect_benchmark_prompt_texts(cfg.manifests_dir)
    seen = set()
    uids = set()
    rows = []
    dataset = load_dataset(
        proto["pair_dataset"],
        split="train",
        revision=state.dataset_revision,
        streaming=True,
    ).shuffle(seed=proto["data_seed"], buffer_size=4096)
    needed = proto["pair_train"] + proto["pair_validation"]

    with tqdm(total=needed, desc="Collect preference pairs", unit="pair") as bar:
        for scanned, row in enumerate(dataset, 1):
            if scanned > proto["max_scanned_rows"]:
                raise RuntimeError("Pair scan budget exhausted; change protocol explicitly")
            cap = str(row.get("caption", "")).strip()
            norm = normalized_prompt(cap)
            a, b = str(row.get("image_0_uid", "")), str(row.get("image_1_uid", ""))
            if (
                not cap
                or norm in forbidden
                or norm in seen
                or not row.get("are_different")
                or not row.get("has_label")
            ):
                continue
            if (
                row.get("label_0", 0.5) == row.get("label_1", 0.5)
                or not a
                or not b
                or a == b
                or a in uids
                or b in uids
            ):
                continue
            if row.get("jpg_0") is None or row.get("jpg_1") is None:
                continue
            rows.append(row)
            seen.add(norm)
            uids.update((a, b))
            bar.update()
            if len(rows) == needed:
                break
    if len(rows) != needed:
        raise RuntimeError("Insufficient preference pairs")

    online = [{"id": f"train_{i:05d}", "prompt": r["caption"]} for i, r in enumerate(rows[: proto["pair_train"]])]
    save_json(cfg.run_root / "online_prompts.json", online)

    all_prompts = list(
        dict.fromkeys([r["caption"] for r in rows] + [r["prompt"] for r in state.test_rows + state.val_rows] + [""])
    )
    text_dir = cfg.run_root / "text_embeddings"
    text_dir.mkdir(exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None
    encoder = StableDiffusion3Pipeline.from_pretrained(
        proto["model_id"],
        transformer=None,
        vae=None,
        torch_dtype=torch.float16,
        token=hf_token,
        revision=state.model_revision,
    ).to(cfg.aux_device)
    audit = []
    try:
        for prompt in tqdm(all_prompts, desc="Full CLIP-L + CLIP-G + T5", unit="prompt"):
            if not state.check_session_budget("next text embedding", reserve=600.0):
                raise RuntimeError(
                    "Soft session budget reached; retain completed embeddings and resume preparation next session"
                )
            lengths = {}
            for name in ("tokenizer", "tokenizer_2", "tokenizer_3"):
                tok = getattr(encoder, name)
                length = len(tok(prompt, truncation=False)["input_ids"])
                limit = proto["t5_max_length"] if name == "tokenizer_3" else tok.model_max_length
                lengths[name] = {"tokens": length, "limit": limit, "truncated": length > limit}
            if lengths["tokenizer_3"]["truncated"] and proto["fail_on_t5_truncation"]:
                raise ValueError("Prompt exceeds predeclared T5 length; no silent dataset filtering")
            audit.append({"prompt_sha256": text_key(prompt), "lengths": lengths})
            path = text_dir / f"{text_key(prompt)}.pt"
            if path.exists():
                state.text_embeddings(prompt)
                continue
            with torch.no_grad():
                embeddings = encoder.encode_prompt(
                    prompt=[prompt],
                    prompt_2=[prompt],
                    prompt_3=[prompt],
                    device=cfg.aux_device,
                    max_sequence_length=proto["t5_max_length"],
                    do_classifier_free_guidance=True,
                )
            temp = path.with_suffix(".tmp")
            torch.save(
                {
                    "prompt": prompt,
                    "protocol": state.protocol_hash,
                    "embeddings": tuple(t.cpu() for t in embeddings),
                },
                temp,
            )
            temp.replace(path)
            path.with_suffix(".sha256").write_text(artifact_hash(path), encoding="utf-8")
        save_json(cfg.run_root / "token_audit.json", audit)
        print(
            "Token audit:",
            {name: sum(r["lengths"][name]["truncated"] for r in audit) for name in ("tokenizer", "tokenizer_2", "tokenizer_3")},
        )
    finally:
        del encoder
        clear_vram("After full text encoding")

    vae = AutoencoderKL.from_pretrained(
        proto["model_id"],
        subfolder="vae",
        revision=state.model_revision,
        token=hf_token,
        torch_dtype=torch.float32,
    ).to(cfg.aux_device)
    cached_cls = make_cached_conditioning_sd3_class(state.text_embeddings, cfg.train_device)

    class _PairTextEncoder:
        encode_prompt = cached_cls.encode_prompt

    try:
        cache = build_sd35_preference_cache(
            cfg.run_root / "preference_cache.pt",
            model_id=proto["model_id"],
            dataset_id=proto["pair_dataset"],
            num_train=proto["pair_train"],
            num_val=proto["pair_validation"],
            resolution=proto["resolution"],
            seed=proto["data_seed"],
            data_dir=cfg.manifests_dir,
            rows_iter=tqdm(rows, desc="VAE preference cache", unit="pair"),
            pipe=_PairTextEncoder(),
            vae=vae,
            device=cfg.aux_device,
            dtype=torch.float16,
        )
        cache["drop_t5"] = False
        cache["provenance"]["drop_t5"] = False
        cache["conditioning_protocol"] = state.protocol_hash
        torch.save(cache, cfg.run_root / "preference_cache.pt")
        (cfg.run_root / "preference_cache.sha256").write_text(
            artifact_hash(cfg.run_root / "preference_cache.pt"), encoding="utf-8"
        )
    finally:
        del vae, rows
        clear_vram("After preference cache")


def prepare_shared_assets(state: SessionState) -> bool:
    """Verifies existing shared cache or builds it if auto_prepare=True (or role='prepare')."""
    import torch

    from experiment.config import OFFLINE_CACHE_METHODS, TRAINABLE_METHODS

    cfg = state.config
    need_pairs = cfg.role == "prepare" or cfg.method in OFFLINE_CACHE_METHODS
    need_online = cfg.role == "prepare" or (
        cfg.method in TRAINABLE_METHODS and cfg.method not in OFFLINE_CACHE_METHODS
    )

    pair_path = cfg.run_root / "preference_cache.pt"
    pair_ok = pair_path.exists() and pair_path.with_suffix(".sha256").exists()
    if pair_ok:
        if pair_path.with_suffix(".sha256").read_text(encoding="utf-8") != artifact_hash(pair_path):
            raise ValueError("Preference cache hash mismatch")
        cache = torch.load(pair_path, map_location="cpu", weights_only=True)
        if cache.get("conditioning_protocol") != state.protocol_hash:
            raise ValueError("Preference cache protocol mismatch")
        del cache

    online_ok = (cfg.run_root / "online_prompts.json").exists()
    if verify_text_cache(state) and (not need_pairs or pair_ok) and (not need_online or online_ok):
        print("Verified existing preparation; skip dataset collection, text encoding and VAE cache.", flush=True)
        return True
    if not cfg.auto_prepare and cfg.role != "prepare":
        raise FileNotFoundError(
            "Required cache missing: attach output from prepare stage, or pass auto_prepare=True"
        )
    if not state.check_session_budget("preparation", reserve=cfg.prepare_reserve_seconds):
        return False
    prepare_pairs_and_text(state)
    return True


def show_session_outputs(state: SessionState) -> None:
    """Prints output retention summary at end of session."""
    if state.config.run_experiment:
        print("Retain the complete output directory:", state.config.run_root, flush=True)
        print("Next session: attach this output and pass its path via --input-run-roots.", flush=True)
        print("Remaining soft session budget (seconds):", max(0, round(state.session_remaining())), flush=True)
