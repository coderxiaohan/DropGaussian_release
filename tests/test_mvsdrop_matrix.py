import json
import tempfile
import unittest
from pathlib import Path

from scripts.all.summarize_mvsdrop_matrix import collect_matrix, markdown_table
from scripts.all.summarize_mvsdrop_setting import collect, aggregate


class MVSDropMatrixTest(unittest.TestCase):
    def test_external_baseline_and_method_are_compared(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "method"
            baseline = Path(directory) / "baseline"
            method_dir = root / "mvs" / "llff3"
            baseline_dir = baseline / "llff3"
            method_dir.mkdir(parents=True)
            baseline_dir.mkdir(parents=True)
            baseline_dir.joinpath("metrics_mean.txt").write_text(
                "PSNR : 20\nSSIM : 0.7\nLPIPS : 0.2\n", encoding="utf-8"
            )
            method_dir.joinpath("metrics_mean.txt").write_text(
                "PSNR : 21\nSSIM : 0.8\nLPIPS : 0.1\n", encoding="utf-8"
            )
            for result_dir in (baseline_dir, method_dir):
                result_dir.joinpath("metrics_summary.json").write_text(
                    json.dumps({"scene_count": 8, "densification_and_pruning": "original_dropgaussian", "final_pruning": None}), encoding="utf-8"
                )
            rows = collect_matrix(root, baseline)
            self.assertEqual(rows[0]["delta_psnr"], 1.0)
            self.assertAlmostEqual(rows[0]["delta_lpips"], -0.1)
            self.assertIn("Direct MVS + original DropGaussian", markdown_table(rows))

    def test_partial_aggregate_is_not_reported_as_full_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_dir = root / "mvs" / "mipnerf36012"
            result_dir.mkdir(parents=True)
            result_dir.joinpath("metrics_mean.txt").write_text(
                "PSNR : 99\nSSIM : 0.99\nLPIPS : 0.01\n", encoding="utf-8"
            )
            result_dir.joinpath("metrics_summary.json").write_text(
                json.dumps({"scene_count": 1, "densification_and_pruning": "original_dropgaussian", "final_pruning": None}), encoding="utf-8"
            )
            rows = collect_matrix(root)
            mip12 = next(
                row
                for row in rows
                if row["dataset"] == "Mip-NeRF360" and row["views"] == 12
            )
            self.assertIsNone(mip12["method_psnr"])

    def test_missing_external_baseline_falls_back_to_local_matched_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "matrix"
            external = Path(directory) / "older_baselines"
            local = root / "dropgaussian" / "llff6"
            local.mkdir(parents=True)
            external.mkdir(parents=True)
            local.joinpath("metrics_mean.txt").write_text(
                "PSNR : 24\nSSIM : 0.8\nLPIPS : 0.1\n", encoding="utf-8"
            )
            local.joinpath("metrics_summary.json").write_text(
                json.dumps({"scene_count": 8, "densification_and_pruning": "original_dropgaussian", "final_pruning": None}), encoding="utf-8"
            )
            rows = collect_matrix(root, external)
            llff6 = next(
                row
                for row in rows
                if row["dataset"] == "LLFF" and row["views"] == 6
            )
            self.assertEqual(llff6["baseline_psnr"], 24.0)

    def test_matrix_rejects_old_or_custom_controller_aggregates(self):
        for fields in ({}, {"densification_and_pruning": "egd_dpp"},
                       {"densification_and_pruning": "original_dropgaussian", "fastgs_pruning": {}}):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result = root / "mvs/llff3"
                result.mkdir(parents=True)
                (result / "metrics_mean.txt").write_text("PSNR : 21\nSSIM : 0.8\nLPIPS : 0.1\n")
                (result / "metrics_summary.json").write_text(json.dumps({"scene_count": 8, "final_pruning": None, **fields}))
                with self.assertRaisesRegex(ValueError, "original DropGaussian policy required"):
                    collect_matrix(root)

    def test_setting_summary_records_native_policy_and_rejects_legacy_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "fern"
            scene.mkdir()
            (scene / "metrics_10000.txt").write_text("PSNR : 21\nSSIM : 0.8\nLPIPS : 0.1\n")
            manifest = {
                "status": "completed", "gaussian_count": 1000, "training_time": 10,
                "peak_vram": 100, "metricboost_mode": "dropgaussian", "init_mode": "mvs_anywhere",
                "n_views": 3, "iterations": 10000, "densification_and_pruning": "original_dropgaussian",
                "final_pruning": None,
            }
            manifest_path = scene / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            summary = aggregate(collect(root, 10000))
            self.assertEqual(summary["densification_and_pruning"], "original_dropgaussian")
            self.assertIsNone(summary["final_pruning"])
            for changes in ({"density_control": {}}, {"fastgs_pruning": {}}, {"final_pruning": {}}):
                with self.subTest(changes=changes):
                    manifest_path.write_text(json.dumps({**manifest, **changes}))
                    with self.assertRaisesRegex(ValueError, "original DropGaussian policy required"):
                        collect(root, 10000)


if __name__ == "__main__":
    unittest.main()
