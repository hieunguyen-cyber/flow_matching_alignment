"""Structural, AST, protocol, manifest, and CLI verification tests."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiment.baselines import METHOD_SPECS, get_trainer, list_methods
from experiment.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_PROTOCOL_CONFIG,
    INFERENCE_ONLY_METHODS,
    METHODS,
    REPO_ROOT,
    SOURCE_SHA256,
    TRAINABLE_METHODS,
    ExperimentConfig,
    load_eval_manifest,
    load_exclusion_manifests,
)
from experiment.models import get_model, get_model_registry
from experiment.core.utils import normalized_prompt, save_json, validate_splits
from experiment.run import main as cli_main
from experiment.setup import initialize_protocol, selected_artifact, validate_protocol_payload


class TestRepositoryStructure(unittest.TestCase):
    def test_kaggle_notebooks_preserved_with_sha256(self) -> None:
        nb_dir = REPO_ROOT / "experiment" / "notebook_kaggle"
        manifest_path = nb_dir / "build_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 18)
        for entry in manifest:
            nb_path = nb_dir / entry["file"]
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            digest = hashlib.sha256(nb_path.read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"], f"SHA-256 mismatch for {entry['file']}")

    def test_no_notebooks_left_in_repo_root(self) -> None:
        root_nbs = list(REPO_ROOT.glob("*.ipynb"))
        self.assertEqual(root_nbs, [], f"Unexpected notebooks in repo root: {root_nbs}")

    def test_all_experiment_modules_parse_cleanly_without_mangled_prefixes(self) -> None:
        exp_dir = REPO_ROOT / "experiment"
        py_files = sorted(exp_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 25)
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))
            self.assertNotIn("ed_models_", source, f"Leftover mangled prefix in {py_file}")
            self.assertNotIn("ed_evaluators_", source, f"Leftover mangled prefix in {py_file}")
            self.assertNotIn("ed_pipelines_", source, f"Leftover mangled prefix in {py_file}")
            self.assertNotIn("fa_baselines_", source, f"Leftover mangled prefix in {py_file}")
            self.assertNotIn("fa_sd35_trainers__", source, f"Leftover mangled prefix in {py_file}")

    def test_all_supported_methods_present(self) -> None:
        baselines_dir = REPO_ROOT / "experiment" / "baselines"
        self.assertEqual(list_methods(), METHODS)
        self.assertEqual(
            METHODS,
            (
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
            ),
        )
        for removed in ("tdp", "sr_flow_r1", "sr_flow_r2"):
            self.assertNotIn(removed, METHOD_SPECS)
            self.assertFalse((baselines_dir / f"{removed}.py").exists())
        self.assertFalse((REPO_ROOT / "papers" / "generative_modeling_via_drifting_arxiv2026.pdf").exists())
        registry = get_model_registry()
        for method in METHODS:
            self.assertIn(method, METHOD_SPECS)
            self.assertIn(method, registry)
            self.assertIsNotNone(get_model(method))
            self.assertTrue((baselines_dir / f"{method}.py").is_file(), f"Missing baseline module: {method}.py")
        for method in TRAINABLE_METHODS:
            self.assertTrue(callable(get_trainer(method)))
        for method in INFERENCE_ONLY_METHODS:
            with self.assertRaises(ValueError):
                get_trainer(method)


class TestProtocolAndManifests(unittest.TestCase):
    def test_eval_and_exclusion_manifests_valid(self) -> None:
        eval_manifest = load_eval_manifest(DEFAULT_DATA_DIR)
        val_rows = eval_manifest["splits"]["validation"]
        test_rows = eval_manifest["splits"]["test"]
        self.assertEqual(len(val_rows), 100)
        self.assertEqual(len(test_rows), 200)
        counts = validate_splits({"validation": val_rows, "test": test_rows})
        self.assertEqual(counts, {"validation": 100, "test": 200})

        exclusions = load_exclusion_manifests(DEFAULT_DATA_DIR)
        self.assertIsInstance(exclusions, dict)
        self.assertGreater(len(exclusions), 0)

    def test_experiment_config_validation(self) -> None:
        cfg = ExperimentConfig(method="rect_flow", stage="all", run_experiment=False)
        val_rows, test_rows = cfg.validate_manifests()
        self.assertEqual(len(val_rows), 100)
        self.assertEqual(len(test_rows), 200)

        with self.assertRaises(ValueError):
            ExperimentConfig(method="nonexistent_method", run_experiment=False)
        with self.assertRaises(ValueError):
            ExperimentConfig(method="base", stage="invalid_stage", run_experiment=False)
        with self.assertRaises(ValueError):
            ExperimentConfig(method="base", active_train_seeds=[9999], run_experiment=False)

    def test_protocol_payload_validation_and_artifact_selection(self) -> None:
        eval_manifest = load_eval_manifest(DEFAULT_DATA_DIR)
        good_payload = {
            "configuration": DEFAULT_PROTOCOL_CONFIG,
            "model_revision": "abc123",
            "dataset_revision": "def456",
            "test": eval_manifest,
            "source_sha256": SOURCE_SHA256,
        }
        validate_protocol_payload(good_payload, DEFAULT_PROTOCOL_CONFIG, eval_manifest)

        bad_payload = dict(good_payload, source_sha256="wrong")
        with self.assertRaises(ValueError):
            validate_protocol_payload(bad_payload, DEFAULT_PROTOCOL_CONFIG, eval_manifest)

        cfg = ExperimentConfig(method="flow_dpo", stage="all", role="method", run_experiment=False)
        self.assertTrue(selected_artifact(Path("protocol.json"), cfg))
        self.assertTrue(selected_artifact(Path("seed_2026/checkpoints/flow_dpo/best.pt"), cfg))
        self.assertFalse(selected_artifact(Path("seed_2026/checkpoints/dgpo/best.pt"), cfg))
        self.assertFalse(selected_artifact(Path("seed_2026/images/flow_dpo/generation_progress.json"), cfg))

    def test_dry_validate_initializes_session_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(
                method="rect_flow",
                stage="all",
                run_root=Path(tmp) / "run",
                run_experiment=False,
            )
            state = initialize_protocol(cfg)
            self.assertEqual(len(state.test_rows), 200)
            self.assertEqual(len(state.val_rows), 100)
            self.assertTrue(state.check_session_budget("test", reserve=10.0))

            sample_json = Path(tmp) / "atomic.json"
            save_json(sample_json, {"ok": True, "norm": normalized_prompt("  Hello   World ")})
            loaded = json.loads(sample_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["norm"], "hello world")


class TestCLI(unittest.TestCase):
    def test_cli_list_methods(self) -> None:
        rc = cli_main(["--list-methods"])
        self.assertEqual(rc, 0)

    def test_cli_dry_validate_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "experiment.run", "--method", "rect_flow", "--stage", "all", "--dry-validate"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("CPU validation only", proc.stdout)


if __name__ == "__main__":
    unittest.main()
