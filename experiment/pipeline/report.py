"""Paired prompt-level bootstrap comparison report across all benchmark methods."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

from experiment.config import METHODS
from experiment.core.utils import artifact_hash, normalized_prompt, save_json
from experiment.setup import SessionState


def pair_scores(
    reference: List[Dict[str, Any]],
    candidate: List[Dict[str, Any]],
    metric: str,
) -> Dict[str, float]:
    """Computes per-prompt mean paired score deltas (candidate - reference)."""
    import numpy as np

    def _build(rows: List[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
        output: Dict[tuple, Dict[str, Any]] = {}
        for row in rows:
            key = (str(row["id"]), int(row["seed"]), int(row.get("sample_index", 0)))
            if key in output:
                raise ValueError(f"duplicate paired identity {key}")
            value = float(row[metric])
            if not math.isfinite(value):
                raise ValueError("non-finite metric")
            output[key] = row
        return output

    a, b = _build(reference), _build(candidate)
    if not a or set(a) != set(b):
        raise ValueError("reference and candidate must have exactly the same paired identities")
    grouped: Dict[str, List[float]] = {}
    for key in sorted(a):
        ra, rb = a[key], b[key]
        if normalized_prompt(str(ra["prompt"])) != normalized_prompt(str(rb["prompt"])):
            raise ValueError(f"prompt text mismatch for {key}")
        grouped.setdefault(key[0], []).append(float(rb[metric]) - float(ra[metric]))
    return {key: float(np.mean(value)) for key, value in grouped.items()}


def paired_prompt_bootstrap(
    reference: List[Dict[str, Any]],
    candidate: List[Dict[str, Any]],
    metric: str,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prompt-level paired bootstrap confidence interval (95% CI) and win/tie/loss counts."""
    import numpy as np

    deltas = np.array(list(pair_scores(reference, candidate, metric).values()), dtype=np.float64)
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(deltas, len(deltas), replace=True).mean() for _ in range(n_resamples)])
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "num_prompts": int(len(deltas)),
        "mean_delta": float(deltas.mean()),
        "ci_95": [float(lo), float(hi)],
        "wins": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "losses": int((deltas < 0).sum()),
    }


def execute_report(state: SessionState, seed: int) -> List[Dict[str, Any]]:
    """Verifies all benchmark methods' scores for `seed` and computes paired bootstrap comparison report."""
    cfg = state.config
    proto = cfg.protocol
    root = cfg.run_root / f"seed_{seed}"
    result: List[Dict[str, Any]] = []
    scored: Dict[str, List[Dict[str, Any]]] = {}
    expected = {(r["id"], s) for r in state.test_rows for s in proto["image_seeds"]}

    for method in METHODS:
        saved = json.loads((root / "scores" / f"{method}.json").read_text(encoding="utf-8"))
        generation = root / "images" / method / "generation_manifest.json"
        if saved["generation_sha256"] != artifact_hash(generation):
            raise ValueError("Score provenance mismatch")
        rows = saved["rows"]
        if len(rows) != len(expected) or {(r["id"], r["seed"]) for r in rows} != expected:
            raise ValueError("Incomplete/duplicate scoring coverage")
        for r in rows:
            if artifact_hash(r["filepath"]) != r["image_sha256"]:
                raise ValueError("Image changed since scoring")
            if not all(math.isfinite(float(r[metric])) for metric in proto["metrics"]):
                raise ValueError("Nonfinite scores")
        scored[method] = rows

    for category in ["all"] + sorted({r["category"] for r in state.test_rows}):
        ids = {r["id"] for r in state.test_rows if category == "all" or r["category"] == category}
        for method in METHODS[1:]:
            for metric in proto["metrics"]:
                stats = paired_prompt_bootstrap(
                    [r for r in scored["base"] if r["id"] in ids],
                    [r for r in scored[method] if r["id"] in ids],
                    metric,
                    n_resamples=proto["bootstrap_resamples"],
                    seed=proto["data_seed"],
                )
                result.append(
                    {
                        "train_seed": seed,
                        "category": category,
                        "method": method,
                        "metric": metric,
                        **stats,
                    }
                )
    save_json(root / "summary.json", result)
    try:
        import pandas as pd

        print(pd.DataFrame(result).to_string(index=False))
    except ImportError:
        print(json.dumps(result, indent=2))
    return result
