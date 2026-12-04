"""Protocol constants, prompt manifest loaders, and runtime ExperimentConfig."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Repository-relative default locations
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data"
DEFAULT_KAGGLE_RUN_ROOT: Path = Path("/kaggle/working/sd35_native_full_v1")

# Protocol provenance hashes preserved from Flow_Alignment_SD35_NATIVE_FULL.ipynb
SOURCE_SHA256: str = "ca4dfbe6b25664f13312bf9730408d0dd5d2a0cb22220ab4d7422ebf6e61ffc1"
ORIGINAL_NOTEBOOK_SHA256: str = "f08694b0a95a5a297af22a1fbf4f32f7e26220a504f245921782715c8b996ab7"
SPLIT_SOURCE_SHA256: str = "d132e024c49c0875c210b5e0aa884cc1526103bb9398972ec58b607bad6d6b0f"

# Canonical method ordering (rect_flow is the primary method; others are baselines)
PRIMARY_METHOD: str = "rect_flow"
METHODS: Tuple[str, ...] = (
    "base",
    "flow_dpo",
    "flow_grpo",
    "dgpo",
    "linear_dpo",
    "pnapo",
    "pfm",
    "pc_diffusion",
    "flowchef",
    "fk_flow",
    "ogfm",
    "steering_field",
    "alignflow",
    "fmrg",
    "mfm",
    "rect_flow",
)
INFERENCE_ONLY_METHODS: Tuple[str, ...] = (
    "base",
    "flowchef",
    "fk_flow",
    "ogfm",
    "steering_field",
)
TRAINABLE_METHODS: Tuple[str, ...] = (
    "flow_dpo",
    "flow_grpo",
    "dgpo",
    "linear_dpo",
    "pnapo",
    "pfm",
    "pc_diffusion",
    "alignflow",
    "fmrg",
    "mfm",
    "rect_flow",
)
OFFLINE_CACHE_METHODS: Tuple[str, ...] = (
    "flow_dpo",
    "linear_dpo",
    "pfm",
    "pc_diffusion",
    "alignflow",
)
LORA_CHECKPOINT_METHODS: Tuple[str, ...] = (
    "flow_dpo",
    "flow_grpo",
    "dgpo",
    "linear_dpo",
    "pnapo",
    "alignflow",
    "fmrg",
    "mfm",
    "rect_flow",
)
SIDECAR_CHECKPOINT_METHODS: Tuple[str, ...] = (
    "pfm",
    "pc_diffusion",
)
STEERING_ACTIVE_METHODS: Tuple[str, ...] = (
    "pc_diffusion",
    "flowchef",
    "ogfm",
    "steering_field",
    "fmrg",
    "mfm",
)
VALID_STAGES: Tuple[str, ...] = ("prepare", "train", "generate", "score", "report", "all")

# Exact protocol configuration dictionary (do not mutate in-place)
DEFAULT_PROTOCOL_CONFIG: Dict[str, Any] = {
    "model_id": "stabilityai/stable-diffusion-3.5-medium",
    "drop_t5": False,
    "resolution": 512,
    "t5_max_length": 512,
    "fail_on_t5_truncation": False,
    "sampling_steps": 20,
    "rollout_steps": 8,
    "cfg": 5.0,
    "training_seeds": [2026, 2027, 2028],
    "image_seeds": [42, 43, 44, 45],
    "data_seed": 2026,
    "pair_dataset": "xzuyn/pickapic_v2_only_some",
    "pair_train": 512,
    "pair_validation": 128,
    "max_scanned_rows": 100000,
    "bootstrap_resamples": 5000,
    "metrics": ["hpsv2", "pickscore", "clip"],
    "train": {
        "flow_dpo": {
            "steps": 512,
            "batch_size": 1,
            "grad_accum": 4,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "beta": 2000.0,
            "timestep_sampling": "logit_normal",
        },
        "flow_grpo": {
            "steps": 100,
            "group_size": 4,
            "sde_noise_scale": 0.7,
            "clip_eps": 1e-4,
            "kl_beta": 0.01,
            "ppo_epochs": 2,
            "subsample_steps": 4,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
        },
        "dgpo": {
            "steps": 100,
            "group_size": 4,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "beta_dpo": 100.0,
        },
        "linear_dpo": {
            "steps": 512,
            "batch_size": 1,
            "grad_accum": 4,
            "lr": 5e-6,
            "rank": 8,
            "alpha": 8.0,
            "beta_bar": 500.0,
            "eta": 0.01,
            "ema_decay": 0.995,
        },
        "pnapo": {
            "steps": 100,
            "num_offpolicy_pairs": 32,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "beta": 5000.0,
            "n1": 50,
            "n2": 100,
        },
        "pfm": {
            "steps": 512,
            "batch_size": 4,
            "lr": 1e-4,
            "sigma_cfm": 0.01,
            "hidden_dim": 128,
        },
        "pc_diffusion": {
            "steps": 512,
            "batch_size": 2,
            "lr": 1e-5,
            "beta_t": 10.0,
            "num_diffusion_steps": 20,
            "hidden_dim": 128,
        },
        "alignflow": {
            "steps": 512,
            "batch_size": 1,
            "grad_accum": 4,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "sdot_iters": 200,
            "sdot_eps": 0.05,
        },
        "fmrg": {
            "steps": 100,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "sg_weight": 0.5,
        },
        "mfm": {
            "steps": 100,
            "num_mc": 2,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "glass_weight": 0.5,
            "reward_temp": 1.0,
        },
        "rect_flow": {
            "steps": 100,
            "lr": 1e-5,
            "rank": 8,
            "alpha": 8.0,
            "delta": 0.05,
            "p_full": 0.25,
        },
    },
}


def load_eval_manifest(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Loads the E1 evaluation prompt manifest (100 validation, 200 test)."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = base / "eval_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_exclusion_manifests(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Loads benchmark exclusion manifests used to guarantee 0% prompt leakage."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = base / "exclusion_manifests.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class ExperimentConfig:
    """Runtime configuration for running any stage of the SD3.5 benchmark."""

    method: str = "rect_flow"
    stage: str = "all"
    role: str = "method"  # "prepare" | "method" | "report"
    run_root: Path = field(
        default_factory=lambda: (
            DEFAULT_KAGGLE_RUN_ROOT
            if Path("/kaggle/working").exists()
            else Path.cwd() / "sd35_native_full_v1"
        )
    )
    data_dir: Path = DEFAULT_DATA_DIR
    input_run_roots: List[Path] = field(default_factory=list)
    active_train_seeds: List[int] = field(default_factory=lambda: [2026])
    hf_token: str = ""
    run_experiment: bool = True
    auto_prepare: bool = False
    enforce_kaggle_run_root: bool = False

    # Hardware device assignments (default T4x2 split: cuda:0 train, cuda:1 aux)
    train_device: str = "cuda:0"
    aux_device: str = "cuda:1"

    # Soft session budgets (seconds)
    session_budget_seconds: float = 36000.0
    prepare_reserve_seconds: float = 6000.0
    train_reserve_seconds: float = 9000.0
    score_reserve_seconds: float = 3600.0

    # Sharding / incremental generation controls
    image_seed_filter: Optional[List[int]] = None
    prompt_slice: Tuple[int, Optional[int]] = (0, None)
    max_new_images: Optional[int] = None

    # Protocol config copy
    protocol: Dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROTOCOL_CONFIG))

    def __post_init__(self) -> None:
        self.run_root = Path(self.run_root)
        self.data_dir = Path(self.data_dir)
        self.input_run_roots = [Path(p) for p in self.input_run_roots]
        self.method = self.method.strip().lower()
        self.stage = self.stage.strip().lower()
        self.role = self.role.strip().lower()

        if self.stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{self.stage}'. Expected one of {VALID_STAGES}")
        if self.role == "method" and self.method not in METHODS:
            raise ValueError(f"Unknown method '{self.method}'. Expected one of {METHODS}")
        if not self.active_train_seeds:
            raise ValueError("active_train_seeds cannot be empty")
        allowed_seeds = set(self.protocol["training_seeds"])
        if not set(self.active_train_seeds) <= allowed_seeds:
            raise ValueError(
                f"active_train_seeds {self.active_train_seeds} must be a subset of {sorted(allowed_seeds)}"
            )
        if self.image_seed_filter is not None:
            allowed_img_seeds = set(self.protocol["image_seeds"])
            if not set(self.image_seed_filter) <= allowed_img_seeds:
                raise ValueError(
                    f"image_seed_filter {self.image_seed_filter} must be a subset of {sorted(allowed_img_seeds)}"
                )

    @property
    def manifests_dir(self) -> Path:
        """Directory under run_root where active protocol prompt manifests are stored."""
        return self.run_root / "manifests"

    def validate_manifests(
        self,
        eval_manifest: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Loads and validates validation/test splits, returning (val_rows, test_rows)."""
        from experiment.core.utils import validate_splits

        manifest = eval_manifest if eval_manifest is not None else load_eval_manifest(self.data_dir)
        test_rows = manifest["splits"]["test"]
        val_rows = manifest["splits"]["validation"]
        if len(test_rows) != 200 or len(self.protocol["image_seeds"]) != 4:
            raise ValueError(
                f"Protocol expects 200 test prompts and 4 image seeds; got {len(test_rows)} and {len(self.protocol['image_seeds'])}"
            )
        validate_splits({"validation": val_rows, "test": test_rows})
        return val_rows, test_rows
