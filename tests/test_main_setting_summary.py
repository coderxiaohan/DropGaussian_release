"""Main-method summaries preserve measured metrics and reject other policies."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.all.summarize_mvsdrop_setting import aggregate, collect, write_outputs

ROOT = Path(__file__).resolve().parents[1]


MOCK_TRAIN_RENDER = r'''
import json
import os
from pathlib import Path
import sys

script, *args = sys.argv[1:]
kind = Path(script).name
if kind == "summarize_mvsdrop_setting.py":
    # Exercise the real summarizer so pipeline/manifest incompatibilities fail.
    os.execv(sys.executable, [sys.executable, script, *args])

def value(flag, default=None):
    selected = default
    for index, argument in enumerate(args):
        if argument == flag:
            selected = args[index + 1]
        elif argument.startswith(flag + "="):
            selected = argument.split("=", 1)[1]
    return selected

root = Path(value("-m"))
if kind == "train.py":
    iteration = value("--iterations")
    cloud = root / "point_cloud" / ("iteration_" + iteration) / "point_cloud.ply"
    cloud.parent.mkdir(parents=True)
    cloud.write_text("mock point cloud")
    manifest = {
        "status": "completed", "gaussian_count": 1234, "training_time": 10,
        "peak_vram": 100, "metricboost_mode": "dropgaussian", "init_mode": "mvs_anywhere",
        "n_views": int(value("--n_views")), "iterations": int(iteration),
        "densification_method": "gdr", "densification_and_pruning": "gdr_with_original_pruning",
        "final_pruning": None,
        "initialization_source": {"complement_initialization": {"effective_mode": "coverage"}},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
elif kind == "render.py":
    (root / ("metrics_" + value("--iteration") + ".txt")).write_text("PSNR : 21\nSSIM : .8\nLPIPS : .1\n")
else:
    raise AssertionError("Unexpected pipeline entry: " + kind)
'''


class MainSettingSummaryTest(unittest.TestCase):
    def manifest(self, **updates):
        return {
            "status": "completed", "gaussian_count": 1000, "training_time": 10,
            "peak_vram": 100, "metricboost_mode": "dropgaussian", "init_mode": "mvs_anywhere",
            "n_views": 3, "iterations": 10000, "densification_and_pruning": "gdr_with_original_pruning",
            "densification_method": "gdr", "final_pruning": None,
            "initialization_source": {"complement_initialization": {"effective_mode": "coverage"}},
            **updates,
        }

    def scene(self, root, scene="fern", **updates):
        path = root / scene
        path.mkdir(exist_ok=True)
        (path / "metrics_10000.txt").write_text("PSNR : 21\nSSIM : 0.8\nLPIPS : 0.1\n")
        (path / "manifest.json").write_text(json.dumps(self.manifest(**updates)))
        return path

    def test_coverage_and_blender_random_main_policies_are_supported(self):
        for fields in ({}, {"init_mode": "colmap_dense", "initialization_source": {
                "fusion_policy": "blender_random_dropgaussian", "mvs_cache_used": False}}):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.scene(root, **fields)
                rows = collect(root, 10000)
                summary = aggregate(rows)
                self.assertEqual(summary["densification_method"], "gdr")
                self.assertEqual(summary["scene_count"], 1)
                self.assertEqual(summary["psnr"], 21)
                write_outputs(root, rows, summary)
                self.assertTrue((root / "metrics_per_scene.csv").is_file())
                self.assertEqual(json.loads((root / "metrics_summary.json").read_text()), summary)
                self.assertIn("PSNR : 21", (root / "metrics_mean.txt").read_text())

    def test_legacy_las_results_preserve_original_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = self.scene(root, densification_method="las",
                               densification_and_pruning="las_with_original_pruning")
            manifest_before = (scene / "manifest.json").read_bytes()
            rows = collect(root, 10000)
            summary = aggregate(rows)
            self.assertEqual(rows[0]["densification_method"], "las")
            self.assertEqual(summary["densification_method"], "las")
            self.assertEqual(summary["densification_and_pruning"], "las_with_original_pruning")
            self.assertEqual(summary["psnr"], 21)
            self.assertEqual((scene / "manifest.json").read_bytes(), manifest_before)

    def test_legacy_and_current_method_labels_cannot_be_silently_combined(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.scene(root)
            self.scene(root, "flower", densification_method="las",
                       densification_and_pruning="las_with_original_pruning")
            with self.assertRaisesRegex(ValueError, "mixes densification_method"):
                collect(root, 10000)

    def test_other_methods_or_initializers_are_rejected(self):
        cases = ({"densification_method": "original"},
                 {"densification_method": "las"},
                 {"densification_and_pruning": "las_with_original_pruning"},
                 {"densification_and_pruning": "original_dropgaussian"},
                 {"densification_method": None}, {"final_pruning": {}},
                 {"density_control": {}}, {"fastgs_pruning": {}},
                 {"initialization_source": {}},
                 {"initialization_source": {"complement_initialization": {"effective_mode": "concat"}}})
        for changes in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.scene(root, **changes)
                with self.assertRaisesRegex(ValueError, "complement_gdr policy required"):
                    collect(root, 10000)

    def test_inconsistent_protocol_and_nonfinite_metrics_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.scene(root)
            path = self.scene(root, "flower", n_views=6)
            with self.assertRaisesRegex(ValueError, "mixes n_views"):
                collect(root, 10000)
            (path / "manifest.json").write_text(json.dumps(self.manifest()))
            (path / "metrics_10000.txt").write_text("PSNR : 1e999\nSSIM : 0.8\nLPIPS : 0.1\n")
            with self.assertRaisesRegex(ValueError, "non-finite metrics"):
                collect(root, 10000)

    def test_actual_main_pipeline_runs_real_summarizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repository with spaces"
            common = repo / "scripts/all"
            common.mkdir(parents=True)
            for name in ("train_mvsdrop_benchmark.sh", "summarize_mvsdrop_setting.py"):
                shutil.copyfile(ROOT / "scripts/all" / name, common / name)
            data = root / "data"
            (data / "fern").mkdir(parents=True)
            output = root / "fresh setting"
            fake_python = root / "mock python"
            fake_python.write_text(f"#!{sys.executable}\n" + MOCK_TRAIN_RENDER)
            fake_python.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("MVS_", "FASTGS_", "DPP_", "TBP_", "DENSITY_"))
                   and k not in ("VCP_STRATEGY", "DENSIFICATION_METHOD", "RESOLUTION", "CUDA_VISIBLE_DEVICES")}
            env.update(PYTHON_BIN=str(fake_python), DATASET="llff", SCENES="fern", DATA_ROOT=str(data),
                       OUTPUT_ROOT=str(output), N_VIEWS="3", ITERATIONS="10000", MODE="mvs",
                       GPU_ID="0", SEED="0", PORT="0")
            command = ["bash", str(common / "train_mvsdrop_benchmark.sh")]
            result = subprocess.run(command,
                                    cwd=root, env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((output / "metrics_summary.json").read_text())
            self.assertEqual(summary["densification_method"], "gdr")
            self.assertEqual(summary["densification_and_pruning"], "gdr_with_original_pruning")
            self.assertEqual(summary["psnr"], 21)
            self.assertEqual(summary["gaussians"], 1234)
            self.assertIn("densification_method", (output / "metrics_per_scene.csv").read_text())
            self.assertTrue((output / "metrics_mean.txt").is_file())

    def test_summary_cli_runs_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-I", str(
                ROOT / "scripts/all/summarize_mvsdrop_setting.py"), "--help"],
                cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
