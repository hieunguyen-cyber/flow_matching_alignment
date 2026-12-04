"""Unified CLI and programmatic runner for the SD3.5 Flow Alignment benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from experiment.baselines import METHOD_SPECS, list_methods, train_sd35_method
from experiment.config import (
    INFERENCE_ONLY_METHODS,
    METHODS,
    OFFLINE_CACHE_METHODS,
    VALID_STAGES,
    ExperimentConfig,
)
from experiment.core.utils import artifact_hash, clear_vram, save_json
from experiment.pipeline.evaluate import execute_score
from experiment.pipeline.generate import (
    execute_generate,
    finalize_generation_manifest,
    method_is_complete,
)
from experiment.pipeline.report import execute_report
from experiment.setup import (
    SessionState,
    initialize_protocol,
    prepare_shared_assets,
    require_hardware,
    show_session_outputs,
)


def execute_train(state: SessionState, method: str, seed: int) -> Dict[str, Any]:
    """Trains a single baseline method for `seed` or verifies an existing completed checkpoint."""
    import torch
    from tqdm.auto import tqdm

    from experiment.core.rewards import create_aux_reward
    from experiment.models.base_sd3 import load_cached_sd3

    cfg = state.config
    proto = cfg.protocol
    require_hardware(cfg)

    dest = cfg.run_root / f"seed_{seed}" / "checkpoints" / method
    manifest_path = dest / "train_manifest.json"
    if manifest_path.exists():
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            obj.get("native_protocol") != state.protocol_hash
            or artifact_hash(obj["checkpoint_path"]) != obj["checkpoint_sha256"]
        ):
            raise ValueError("Existing checkpoint identity mismatch")
        print("Verified complete:", method, seed, flush=True)
        return obj
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Partial training retained at {dest}; no fake optimizer resume")
    dest.mkdir(parents=True)

    opts: Dict[str, Any] = dict(
        proto["train"][method],
        model_id=proto["model_id"],
        drop_t5=False,
        seed=seed,
        device=cfg.train_device,
        dtype=torch.float16,
    )
    if method in OFFLINE_CACHE_METHODS:
        cache_path = cfg.run_root / "preference_cache.pt"
        if cache_path.with_suffix(".sha256").read_text(encoding="utf-8") != artifact_hash(cache_path):
            raise ValueError("Cache hash mismatch")
        opts["cache_data"] = torch.load(cache_path, map_location="cpu", weights_only=True)
        if opts["cache_data"].get("conditioning_protocol") != state.protocol_hash:
            raise ValueError("Cache protocol mismatch")
    else:
        opts.update(
            prompts=json.loads((cfg.run_root / "online_prompts.json").read_text(encoding="utf-8")),
            resolution=proto["resolution"],
            rollout_steps=proto["rollout_steps"],
            data_dir=cfg.manifests_dir,
            aux_device=cfg.aux_device,
            reward_fn=create_aux_reward(
                "pickscore",
                aux_device=cfg.aux_device,
                train_device=cfg.train_device,
                dtype=torch.float16,
            ),
            pipe_loader=lambda model_id, device, dtype, drop_t5=False, hf_token=None: load_cached_sd3(
                model_id,
                embedding_loader=state.text_embeddings,
                train_device=cfg.train_device,
                aux_device=cfg.aux_device,
                dtype=dtype,
                drop_t5=drop_t5,
                hf_token=hf_token or os.environ.get("HF_TOKEN") or None,
                model_revision=state.model_revision,
            ),
        )
        opts["rollout_cfg_scale" if method == "dgpo" else "cfg_scale"] = proto["cfg"]

    active_label = f"{method}/seed_{seed}"
    bar = tqdm(total=opts["steps"], desc=active_label, unit="iteration")

    def _log_step(output_dir: Path, step: int, loss: float, started_at: float) -> None:
        if not math.isfinite(float(loss)):
            raise FloatingPointError("Nonfinite objective")
        bar.update(max(0, int(step) - bar.n))
        bar.set_postfix(loss=f"{float(loss):.6g}", refresh=True)
        row = {
            "method": active_label,
            "iteration": int(step),
            "loss": float(loss),
            "elapsed_seconds": time.perf_counter() - started_at,
        }
        with (Path(output_dir) / "history.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")

    opts["step_logger"] = _log_step

    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    started = time.perf_counter()
    try:
        obj = train_sd35_method(method, dest, **opts)
        obj.update(
            conditioning="CLIP-L + CLIP-G + T5 cached real embeddings",
            native_protocol=state.protocol_hash,
            checkpoint_selection="final iteration, predeclared; not validation-selected",
            hardware=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            wall_seconds=time.perf_counter() - started,
            peaks={str(i): torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())},
        )
        save_json(manifest_path, obj)
        return obj
    except BaseException as error:
        import traceback

        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        bar.close()
        opts.clear()
        clear_vram(f"After {active_label}")


def run_training(state: SessionState) -> None:
    """Runs the training stage for the configured method and active seeds."""
    cfg = state.config
    if not cfg.run_experiment or cfg.stage not in ("all", "train"):
        return
    if cfg.method in INFERENCE_ONLY_METHODS:
        print(f"{cfg.method} has no training stage.", flush=True)
        return
    if not state.check_session_budget("training", reserve=cfg.train_reserve_seconds):
        return
    for seed in cfg.active_train_seeds:
        execute_train(state, cfg.method, seed)


def run_generation(state: SessionState) -> None:
    """Runs the image generation stage for the configured method and active seeds."""
    cfg = state.config
    if not cfg.run_experiment or cfg.stage not in ("all", "generate"):
        return
    for seed in cfg.active_train_seeds:
        if cfg.method not in INFERENCE_ONLY_METHODS:
            ckpt_manifest = cfg.run_root / f"seed_{seed}" / "checkpoints" / cfg.method / "train_manifest.json"
            if not ckpt_manifest.exists():
                print(
                    "Generation deferred: no completed training checkpoint. Run the train stage first.",
                    flush=True,
                )
                continue
        if method_is_complete(state, cfg.method, seed):
            print("All images already verified; skip sampling:", cfg.method, seed, flush=True)
            checkpoint: Optional[str] = None
            if cfg.method not in INFERENCE_ONLY_METHODS:
                manifest_obj = json.loads(
                    (cfg.run_root / f"seed_{seed}" / "checkpoints" / cfg.method / "train_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                checkpoint = manifest_obj["checkpoint_path"]
            finalize_generation_manifest(state, cfg.method, seed, checkpoint, time.perf_counter())
            continue
        if state.check_session_budget("generation"):
            execute_generate(state, cfg.method, seed)


def run_scoring(state: SessionState) -> None:
    """Runs decoupled evaluation for completed 800-image generation outputs."""
    cfg = state.config
    if not cfg.run_experiment or cfg.stage not in ("all", "score"):
        return
    for seed in cfg.active_train_seeds:
        if not method_is_complete(state, cfg.method, seed):
            print("Scoring deferred: retain output and complete remaining images next session.", flush=True)
            continue
        root = cfg.run_root / f"seed_{seed}"
        generation_path = root / "images" / cfg.method / "generation_manifest.json"
        if not generation_path.exists():
            raise FileNotFoundError("Run the generate stage to finalize receipts before scoring")
        score_path = root / "scores" / f"{cfg.method}.json"
        lpips_path = root / "scores" / f"{cfg.method}_lpips.json"
        if score_path.exists() and lpips_path.exists():
            saved = json.loads(score_path.read_text(encoding="utf-8"))
            if saved["generation_sha256"] != artifact_hash(generation_path):
                raise ValueError("Existing score provenance mismatch")
            generated = json.loads(generation_path.read_text(encoding="utf-8"))["rows"]
            identities = {(r["id"], r["seed"], r["image_sha256"]) for r in generated}
            if (
                len(saved["rows"]) != len(generated)
                or {(r["id"], r["seed"], r["image_sha256"]) for r in saved["rows"]} != identities
            ):
                raise ValueError("Existing score coverage mismatch")
            if not all(
                math.isfinite(float(r[m])) for r in saved["rows"] for m in cfg.protocol["metrics"]
            ):
                raise ValueError("Nonfinite existing score")
            print("Verified existing scoring; skip:", cfg.method, seed, flush=True)
            continue
        if state.check_session_budget("scoring", reserve=cfg.score_reserve_seconds):
            execute_score(state, cfg.method, seed)
            rows = json.loads(score_path.read_text(encoding="utf-8"))["rows"]
            summary = {
                "method": cfg.method,
                "training_seed": seed,
                "images": len(rows),
                "native_protocol": state.protocol_hash,
                "means": {
                    metric: sum(float(r[metric]) for r in rows) / len(rows)
                    for metric in cfg.protocol["metrics"]
                },
            }
            save_json(root / "scores" / f"{cfg.method}_summary.json", summary)
            print(f"Summary ({cfg.method}/seed_{seed}):", summary["means"], flush=True)


def run_report(state: SessionState) -> Dict[int, List[Dict[str, Any]]]:
    """Runs paired prompt-level bootstrap comparison across all benchmark methods for active seeds."""
    results: Dict[int, List[Dict[str, Any]]] = {}
    if not state.config.run_experiment:
        return results
    for seed in state.config.active_train_seeds:
        results[seed] = execute_report(state, seed)
    return results


def run_experiment(config: ExperimentConfig) -> SessionState:
    """Executes the requested experiment role/stage end-to-end."""
    state = initialize_protocol(config)
    if not config.run_experiment:
        return state

    if config.role == "prepare" or config.stage == "prepare":
        prepare_shared_assets(state)
    elif config.role == "report" or config.stage == "report":
        run_report(state)
    else:
        assets_ready = True
        if config.stage != "score":
            assets_ready = prepare_shared_assets(state)
        if assets_ready:
            run_training(state)
            run_generation(state)
        run_scoring(state)

    show_session_outputs(state)
    return state


def _parse_prompt_slice(raw: str) -> tuple[int, Optional[int]]:
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("prompt-slice must be formatted as START:END (e.g., 0:50 or 0:)")
    start = int(parts[0]) if parts[0] else 0
    end = int(parts[1]) if parts[1] else None
    return (start, end)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiment.run",
        description="SD3.5 Flow Alignment & Preference Optimization Benchmark Runner",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List all supported baseline methods and exit.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="rect_flow",
        choices=list(METHODS),
        help="Benchmark method to run (default: rect_flow; ignored for --stage prepare/report).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=list(VALID_STAGES),
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[2026],
        help="Training seed(s) from [2026, 2027, 2028].",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Writable output directory (defaults to /kaggle/working/sd35_native_full_v1 on Kaggle or ./sd35_native_full_v1).",
    )
    parser.add_argument(
        "--input-run-roots",
        type=Path,
        nargs="*",
        default=[],
        help="Read-only prior run roots containing protocol.json to merge/reuse.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing eval_manifest.json and exclusion_manifests.json.",
    )
    parser.add_argument(
        "--auto-prepare",
        action="store_true",
        help="Allow method stages to build missing shared caches automatically.",
    )
    parser.add_argument(
        "--session-budget",
        type=float,
        default=36000.0,
        help="Soft session time budget in seconds (default: 36000).",
    )
    parser.add_argument(
        "--max-new-images",
        type=int,
        default=None,
        help="Optional cap on newly generated images in this invocation.",
    )
    parser.add_argument(
        "--image-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of image seeds to generate (subset of 42 43 44 45).",
    )
    parser.add_argument(
        "--prompt-slice",
        type=_parse_prompt_slice,
        default=(0, None),
        help="Optional prompt slice START:END (e.g., 0:50).",
    )
    parser.add_argument(
        "--train-device",
        type=str,
        default="cuda:0",
        help="Primary training/denoiser device (default: cuda:0).",
    )
    parser.add_argument(
        "--aux-device",
        type=str,
        default="cuda:1",
        help="Auxiliary VAE/reward/evaluator device (default: cuda:1).",
    )
    parser.add_argument(
        "--dry-validate",
        action="store_true",
        help="Validate configuration and prompt manifests on CPU without running models.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        print("Supported SD3.5 benchmark methods:")
        for name in list_methods():
            spec = METHOD_SPECS[name]
            mode = "trainable" if spec.requires_training else "inference-only"
            print(f"  - {name:12s} [{mode:14s}] {spec.description}")
        return 0

    role = "prepare" if args.stage == "prepare" else "report" if args.stage == "report" else "method"
    kwargs: Dict[str, Any] = {
        "method": args.method,
        "stage": args.stage,
        "role": role,
        "input_run_roots": list(args.input_run_roots),
        "active_train_seeds": list(args.seed),
        "run_experiment": not args.dry_validate,
        "auto_prepare": bool(args.auto_prepare or args.stage == "prepare"),
        "train_device": args.train_device,
        "aux_device": args.aux_device,
        "session_budget_seconds": args.session_budget,
        "image_seed_filter": args.image_seeds,
        "prompt_slice": args.prompt_slice,
        "max_new_images": args.max_new_images,
    }
    if args.run_root is not None:
        kwargs["run_root"] = args.run_root
    if args.data_dir is not None:
        kwargs["data_dir"] = args.data_dir

    config = ExperimentConfig(**kwargs)
    run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
