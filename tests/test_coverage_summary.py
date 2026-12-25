"""The coverage study uses a fixed matrix, paired seeds and equal dataset weights."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts.research.coverage_evidence.summarize import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, DATASETS, GROUPS, SEEDS,
    analyze, collect, parse_metrics, stratified_scene_bootstrap, summarize,
)


ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture(root, metrics=None):
    snapshot = digest("fixed snapshot")
    protocol = {"datasets": DATASETS, "groups": GROUPS, "seeds": SEEDS,
                "iterations": 10000, "selection_seed": 0, "source_snapshot_sha256": snapshot}
    write_json(root / "protocol.json", protocol)
    jobs = {}
    for setting, dataset in DATASETS.items():
        for scene in dataset["scenes"]:
            audit_path = root / "audit" / setting / scene / "audit.json"
            audit = {
                "dataset": dataset["dataset"], "n_views": dataset["n_views"], "scene": scene,
                "source_path": f"/data/{dataset['dataset']}/{scene}", "selection_seed": 0,
                "base_initialization_sha256": digest(f"base/{setting}/{scene}"),
                "candidate_sha256": digest(f"candidate/{setting}/{scene}"),
                "base_count": 10000, "candidate_count": 500000, "eligible_count": 200000, "selected_count": 100000,
                "train_camera_names": [f"train{index}" for index in range(dataset["n_views"])],
                "test_camera_names": ["test0", "test1"],
                "groups": {group: {"mode": mode, "selected_indices_sha256": digest(f"indices/{setting}/{scene}/{group}"),
                                    "output_sha256": digest(f"output/{setting}/{scene}/{group}"),
                                    "initial_point_count": 110000, "initialization_seconds": 5.0}
                           for group, mode in GROUPS.items()},
            }
            write_json(audit_path, audit)
            audit_hash = hashlib.sha256(audit_path.read_bytes()).hexdigest()
            for group, mode in GROUPS.items():
                for seed in SEEDS:
                    key = f"{setting}/{scene}/{group}/seed{seed}"
                    run = root / "runs" / key
                    evidence = {"group": group, "audit_path": str(audit_path), "audit_sha256": audit_hash,
                                "selection_seed": 0, "base_initialization_sha256": audit["base_initialization_sha256"],
                                "candidate_sha256": audit["candidate_sha256"],
                                "selected_indices_sha256": audit["groups"][group]["selected_indices_sha256"],
                                "output_sha256": audit["groups"][group]["output_sha256"], "initialization_seconds": 5.0}
                    training_protocol = {
                        "dataset_name": dataset["dataset"], "source_path": audit["source_path"], "resolution": 8,
                        "white_background": False, "rand_pcd": False, "n_views": dataset["n_views"],
                        "iterations": 10000, "seed": seed, "train_camera_names": audit["train_camera_names"],
                        "test_camera_names": audit["test_camera_names"],
                        "base_initialization_sha256": audit["base_initialization_sha256"],
                    }
                    manifest = {"status": "completed", "seed": seed, "mask_seed": seed, "scene": scene,
                                "n_views": dataset["n_views"], "iterations": 10000, "completed_iterations": 10000,
                                "densification_method": "gdr", "densification_and_pruning": "gdr_with_original_pruning",
                                "final_pruning": None, "metricboost_mode": "dropgaussian", "init_mode": "mvs_anywhere",
                                "initial_point_count": 110000, "gaussian_count": 90000, "training_time": 80.0,
                                "model_path": str(run), "protocol": training_protocol, "coverage_evidence": evidence,
                                "initialization_source": {"complement_initialization": {
                                    "effective_mode": mode, "total_budget": 0, "selected_base_count": 10000,
                                    "selected_mvs_count": 100000, "output_point_count": 110000,
                                    "complete_base_preserved": True, "candidate_sha256": audit["candidate_sha256"],
                                }}}
                    record = {"status": "completed", "audit_sha256": audit_hash, "source_snapshot_sha256": snapshot,
                              "initialization_seconds": 5.0,
                              "evaluation_protocol": {"iteration": 10000, "resolution": 8, "skip_train": True}}
                    write_json(run / "manifest.json", manifest)
                    write_json(run / "research_record.json", record)
                    if metrics is None:
                        values = {"psnr": 20.0 + seed * .2 + {"U": 0, "D": .1, "C": .3}[group],
                                  "ssim": .8 + {"U": 0, "D": .01, "C": .02}[group],
                                  "lpips": .2 - {"U": 0, "D": .01, "C": .03}[group]}
                    else:
                        values = metrics(setting, scene, group, seed)
                    (run / "metrics_10000.txt").write_text("\n".join(f"{name.upper()} : {value}" for name, value in values.items()) + "\n")
                    jobs[key] = {"status": "completed"}
    write_json(root / "_launcher" / "status.json", {"jobs": jobs})
    return root


class CoverageSummaryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = fixture(Path(self.temp.name))

    def run_path(self, group="C", seed=0):
        return self.root / "runs" / "llff3" / "fern" / group / f"seed{seed}"

    def test_complete_study_reports_known_effect_and_all_rows(self):
        result = summarize(self.root)
        self.assertTrue(result["complete"])
        self.assertEqual(result["conclusion"], "supports_coverage_weighting")
        self.assertTrue(all(result["criteria"].values()))
        self.assertEqual(result["valid_completed_runs"], 135)
        self.assertAlmostEqual(result["comparisons"]["C-D"]["dataset_equal_mean"]["psnr"], .2)
        self.assertAlmostEqual(result["comparisons"]["C-U"]["dataset_equal_mean"]["psnr"], .3)
        self.assertAlmostEqual(result["bootstrap"]["ci95"][0], .2)
        self.assertEqual(result["bootstrap"]["replicates"], 10000)
        self.assertEqual(result["bootstrap"]["unit"], "scene_mean_over_three_training_seeds")
        for name, expected in (("per_run.csv", 135), ("per_scene.csv", 15), ("summary.csv", 6)):
            with (self.root / "summary" / name).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), expected)
        report = (self.root / "summary" / "report.md").read_text()
        self.assertIn("包含 Scene 初始化", report)
        self.assertIn("不能替代", report)

    def test_missing_run_does_not_pass_or_bootstrap(self):
        (self.run_path(seed=2) / "metrics_10000.txt").unlink()
        result = summarize(self.root)
        self.assertEqual(result["conclusion"], "incomplete")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["criteria"])
        self.assertIsNone(result["bootstrap"])
        self.assertEqual(result["complete_paired_scenes"], 14)
        self.assertEqual(result["valid_completed_runs"], 134)
        self.assertEqual(result["unfinished_runs"][0]["status"], "missing")
        self.assertNotIn("满足本轮覆盖权重证据标准", (self.root / "summary" / "report.md").read_text())

    def test_failed_launcher_status_overrides_existing_metrics(self):
        status_path = self.root / "_launcher" / "status.json"
        status = read_json(status_path)
        status["jobs"]["llff3/fern/C/seed0"] = {"status": "failed", "error": "render failed"}
        write_json(status_path, status)
        result = summarize(self.root, write=False)
        self.assertEqual(result["conclusion"], "incomplete")
        self.assertEqual(result["unfinished_runs"][0]["status"], "failed")
        self.assertEqual(result["unfinished_runs"][0]["error"], "render failed")

    def test_running_status_blocks_completed_verdict_until_evaluation_finished(self):
        status_path = self.root / "_launcher" / "status.json"
        status = read_json(status_path)
        status["jobs"]["llff3/fern/C/seed0"] = {"status": "running"}
        write_json(status_path, status)
        result = summarize(self.root, write=False)
        self.assertEqual(result["unfinished_runs"][0]["status"], "running")
        self.assertEqual(result["conclusion"], "incomplete")

    def test_two_datasets_are_equally_weighted_despite_different_scene_counts(self):
        _, rows, errors = collect(self.root)
        for row in rows:
            row["psnr"] = 20 + ((2 if row["setting"] == "llff3" else 1) if row["group"] == "C" else 0)
        _, _, result = analyze(rows, errors)
        self.assertEqual(result["comparisons"]["C-D"]["dataset_equal_mean"]["psnr"], 1.5)
        self.assertNotEqual(result["comparisons"]["C-D"]["dataset_equal_mean"]["psnr"], 23 / 15)
        self.assertEqual(result["bootstrap"]["estimate"], 1.5)

    def test_bootstrap_resamples_scene_seed_means_not_independent_seeds(self):
        _, rows, errors = collect(self.root)
        for row in rows:
            row["psnr"] = 20 + ((-10, 0, 10.3)[row["seed"]] if row["group"] == "C" else 0)
        scene_rows, _, result = analyze(rows, errors)
        self.assertAlmostEqual(result["bootstrap"]["estimate"], .1)
        self.assertAlmostEqual(result["bootstrap"]["ci95"][0], .1)
        self.assertAlmostEqual(result["bootstrap"]["ci95"][1], .1)
        self.assertEqual(result["conclusion"], "insufficient_evidence")
        self.assertFalse(result["criteria"]["positive_primary_psnr_each_training_seed"])
        self.assertTrue(result["criteria"]["primary_bootstrap_lower_bound_positive"])
        np.random.seed(123)
        before = np.random.get_state()
        self.assertEqual(stratified_scene_bootstrap(scene_rows), result["bootstrap"])
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_bootstrap_matches_independent_stratified_reference(self):
        _, rows, errors = collect(self.root)
        for row in rows:
            index = DATASETS[row["setting"]]["scenes"].index(row["scene"])
            row["psnr"] = 20 + (index * .1 + .1 if row["group"] == "C" else 0)
        scene_rows, _, result = analyze(rows, errors)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = np.zeros(BOOTSTRAP_REPLICATES)
        for setting in DATASETS:
            delta = np.array([row["C_minus_D_psnr"] for row in scene_rows if row["setting"] == setting])
            selected = rng.integers(len(delta), size=(BOOTSTRAP_REPLICATES, len(delta)))
            samples += np.mean(delta[selected], axis=1) * .5
        np.testing.assert_allclose(result["bootstrap"]["ci95"], np.percentile(samples, [2.5, 97.5]), rtol=0, atol=0)

    def test_improved_psnr_alone_is_insufficient_and_regressions_are_listed(self):
        _, rows, errors = collect(self.root)
        for row in rows:
            if row["group"] == "C":
                row["lpips"] += .1
        _, _, result = analyze(rows, errors)
        self.assertEqual(result["conclusion"], "insufficient_evidence")
        self.assertFalse(result["criteria"]["equal_dataset_lpips_nonpositive_against_both"])
        self.assertEqual(len(result["scene_regressions"]), 30)
        self.assertTrue(all("lpips" in row["regressed_metrics"] for row in result["scene_regressions"]))

    def test_manifest_and_protocol_mismatches_are_rejected(self):
        path = self.run_path() / "manifest.json"
        original = read_json(path)
        changes = [lambda item: item.update(seed=1),
                   lambda item: item.update(gaussian_count=0),
                   lambda item: item.update(final_pruning={}),
                   lambda item: item["protocol"].update(train_camera_names=["wrong"]),
                   lambda item: item["protocol"].update(resolution=4),
                   lambda item: item["coverage_evidence"].update(selected_indices_sha256=digest("wrong")),
                   lambda item: item.update(initial_point_count=100001),
                   lambda item: item["initialization_source"]["complement_initialization"].update(total_budget=110000)]
        for change in changes:
            with self.subTest(change=change):
                manifest = copy.deepcopy(original)
                change(manifest)
                write_json(path, manifest)
                result = summarize(self.root, write=False)
                self.assertEqual(result["conclusion"], "incomplete")
                self.assertEqual(result["unfinished_runs"][0]["status"], "invalid")
        write_json(path, original)

    def test_source_snapshot_and_eval_protocol_mismatches_are_rejected(self):
        path = self.run_path() / "research_record.json"
        original = read_json(path)
        for changes in ({"source_snapshot_sha256": digest("different source")}, {"status": "failed"},
                        {"initialization_seconds": 8.0},
                        {"evaluation_protocol": {"iteration": 10000, "resolution": 4, "skip_train": True}}):
            with self.subTest(changes=changes):
                write_json(path, {**original, **changes})
                result = summarize(self.root, write=False)
                self.assertEqual(result["unfinished_runs"][0]["status"], "invalid")

    def test_summary_files_cannot_escape_explicit_run_root(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            external = Path(elsewhere) / "historical.csv"
            external.write_text("historical result")
            (self.root / "summary").mkdir()
            (self.root / "summary" / "per_run.csv").symlink_to(external)
            with self.assertRaisesRegex(ValueError, "escapes run root"):
                summarize(self.root)
            self.assertEqual(external.read_text(), "historical result")

    def test_audit_mutation_invalidates_all_nine_scene_runs(self):
        path = self.root / "audit" / "llff3" / "fern" / "audit.json"
        audit = read_json(path)
        audit["unreviewed_change"] = True
        write_json(path, audit)
        result = summarize(self.root, write=False)
        self.assertEqual(len(result["unfinished_runs"]), 9)
        self.assertTrue(all("audit hash mismatch" in row["error"] for row in result["unfinished_runs"]))

    def test_protocol_cannot_remove_a_difficult_scene_or_duplicate_one(self):
        path = self.root / "protocol.json"
        original = read_json(path)
        for scenes in (DATASETS["llff3"]["scenes"][:-1], ["fern"] * 8):
            with self.subTest(scenes=scenes):
                protocol = copy.deepcopy(original)
                protocol["datasets"]["llff3"]["scenes"] = scenes
                write_json(path, protocol)
                result = summarize(self.root, write=False)
                self.assertEqual(result["conclusion"], "incomplete")
                self.assertEqual(result["expected_runs"], 135)
                self.assertTrue(result["global_errors"])
                self.assertIsNone(result["criteria"])

    def test_extra_runs_and_duplicate_json_keys_do_not_count_as_repeats(self):
        unexpected = self.root / "runs" / "llff3" / "fern" / "C" / "seed3" / "manifest.json"
        write_json(unexpected, {})
        result = summarize(self.root, write=False)
        self.assertEqual(result["conclusion"], "incomplete")
        self.assertTrue(any("unexpected or duplicate run" in error for error in result["global_errors"]))
        unexpected.unlink()
        path = self.run_path() / "manifest.json"
        path.write_text('{"status": "completed", "status": "failed"}')
        result = summarize(self.root, write=False)
        self.assertIn("duplicate JSON key", result["unfinished_runs"][0]["error"])

    def test_metric_duplicates_and_nonfinite_values_are_rejected(self):
        path = self.run_path() / "metrics_10000.txt"
        for text in ("PSNR : 20\nPSNR : 21\nSSIM : .8\nLPIPS : .1\n",
                     "PSNR : nan\nSSIM : .8\nLPIPS : .1\n",
                     "PSNR : 20\nSSIM : .8\n"):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    parse_metrics(path)
                self.assertEqual(summarize(self.root, write=False)["conclusion"], "incomplete")

    def test_missing_launcher_is_supported_and_cli_is_usable(self):
        (self.root / "_launcher" / "status.json").unlink()
        completed = subprocess.run([sys.executable, str(ROOT / "scripts/research/coverage_evidence/summarize.py"),
                                    "--run-root", str(self.root)], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(completed.stdout)["conclusion"], "supports_coverage_weighting")


if __name__ == "__main__":
    unittest.main()
