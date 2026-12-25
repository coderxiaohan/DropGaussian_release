"""Render recovery preserves training, experiment identity, and failed-attempt evidence."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPO = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repair = load("coverage_render_repair_test", "scripts/research/coverage_evidence/repair_render.py")
runner = load("coverage_render_repair_runner", "scripts/research/coverage_evidence/runner.py")


class RenderRepairTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "_launcher").mkdir()
        (self.root / "source").mkdir()
        self.protocol = {**runner.FIXED_PROTOCOL, "python_bin": sys.executable,
                         "source_snapshot_sha256": "same-snapshot",
                         "data_roots": {"llff": "/data/llff", "mipnerf360": "/data/mip"}}
        self.key = "llff3/fern/U/seed0"
        self.jobs = runner.jobs_for(self.protocol)
        self.jobs[self.key]["status"] = "failed"
        runner.write_json(self.root / "_launcher/status.json", {"jobs": self.jobs})
        self.model = self.root / "runs" / self.key
        point = self.model / "point_cloud/iteration_10000/point_cloud.ply"
        point.parent.mkdir(parents=True)
        point.write_bytes(b"existing trained model")
        self.source_image = self.root / "source/test-image.png"
        self.source_image.write_bytes(b"audited test image")
        audit_path = self.root / "audit/llff3/fern/audit.json"
        audit_path.parent.mkdir(parents=True)
        runner.write_json(audit_path, {
            "selection_seed": 0, "selected_count": 1, "eligible_count": 1, "base_count": 1,
            "groups": {key: {"mode": mode, "initial_point_count": 2} for key, mode in runner.GROUPS.items()},
            "source_files": {str(self.source_image): runner.file_sha256(self.source_image)}})
        audit_sha = runner.file_sha256(audit_path)
        self.manifest = {"status": "completed", "completed_iterations": 10000, "iterations": 10000,
                         "coverage_evidence": {"group": "U", "audit_sha256": audit_sha}}
        runner.write_json(self.model / "manifest.json", self.manifest)
        self.record = {"status": "failed", "error": "MKL render failure", "group": "U", "training_seed": 0,
                       "audit_sha256": audit_sha, "audit_path": str(audit_path),
                       "source_snapshot_sha256": "same-snapshot",
                       "evaluation_protocol": runner.EVALUATION, "pipeline_seconds": 65,
                       "train_command": runner.train_command(self.root, self.protocol, self.jobs[self.key])}
        runner.write_json(self.model / "research_record.json", self.record)
        (self.model / "render.log").write_text("original MKL failure\n")
        (self.model / "train.log").write_text("unchanged training evidence\n")
        self.gpu = {"index": 1, "uuid": "GPU-repair-test"}

    def eligibility(self):
        return repair.recoverable(self.root, runner, self.protocol, self.key, self.jobs[self.key])

    def run_repair(self, popen):
        with mock.patch.object(repair.manual, "selected_gpu", return_value=self.gpu), \
                mock.patch.object(repair.subprocess, "Popen", side_effect=popen), \
                mock.patch.object(runner, "process_start", return_value="test-start"), \
                mock.patch.object(runner, "summarize"):
            repair.repair_dataset(self.root, runner, self.protocol, "llff3", "1")

    def fake_process(self, code=0):
        return mock.Mock(pid=123456, **{"wait.return_value": code, "poll.return_value": code})

    def test_eligible_only_after_complete_training_with_matching_identity(self):
        self.assertEqual(self.eligibility(), (self.record, None))
        cases = [("status", "running"), ("completed_iterations", 7000), ("iterations", 30000)]
        for field, value in cases:
            with self.subTest(field=field):
                runner.write_json(self.model / "manifest.json", {**self.manifest, field: value})
                self.assertIsNone(self.eligibility()[0])
        runner.write_json(self.model / "manifest.json", self.manifest)
        runner.write_json(self.model / "research_record.json", {**self.record, "training_seed": 2})
        self.assertIsNone(self.eligibility()[0])

    def test_missing_model_skipped_without_launch_or_gpu_use(self):
        (self.model / "point_cloud/iteration_10000/point_cloud.ply").unlink()
        with mock.patch.object(repair.manual, "selected_gpu") as gpu, \
                mock.patch.object(repair.subprocess, "Popen") as popen:
            repair.repair_dataset(self.root, runner, self.protocol, "llff3", "1")
        gpu.assert_not_called()
        popen.assert_not_called()
        self.assertFalse((self.model / "recovery_history").exists())

    def test_same_dataset_launcher_lock_prevents_recovery(self):
        with repair.manual.lock_file(self.root / "_launcher/manual_llff3.lock"), \
                mock.patch.object(repair.manual, "selected_gpu") as gpu, \
                mock.patch.object(repair.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "Another launcher"):
                repair.repair_dataset(self.root, runner, self.protocol, "llff3", "1")
        gpu.assert_not_called()
        popen.assert_not_called()

    def test_dry_run_does_not_modify_artifacts_or_query_gpu(self):
        original = (self.model / "research_record.json").read_bytes()
        with mock.patch.object(repair.manual, "selected_gpu") as gpu, \
                mock.patch.object(repair.subprocess, "Popen") as popen:
            repair.repair_dataset(self.root, runner, self.protocol, "llff3", None, dry_run=True)
        gpu.assert_not_called()
        popen.assert_not_called()
        self.assertEqual((self.model / "research_record.json").read_bytes(), original)
        self.assertFalse((self.model / "recovery_history").exists())

    def test_changed_audited_source_refuses_before_render_or_record_changes(self):
        original = (self.model / "research_record.json").read_bytes()
        self.source_image.write_bytes(b"changed test image")
        with mock.patch.object(repair.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(ValueError, "Audited source changed"):
                repair.repair_one(self.root, runner, self.protocol, "llff3", self.key, self.record, self.gpu, ())
        launch.assert_not_called()
        self.assertEqual((self.model / "research_record.json").read_bytes(), original)
        self.assertFalse((self.model / "recovery_history").exists())

    def test_render_success_archives_failure_and_never_runs_training(self):
        original_record = (self.model / "research_record.json").read_bytes()
        original_manifest = (self.model / "manifest.json").read_bytes()
        (self.model / "metrics_10000.txt").write_text("stale metrics")

        def launch(command, **kwargs):
            self.assertEqual(command, runner.render_command(self.root, self.protocol, self.model))
            self.assertEqual(kwargs["env"]["MKL_THREADING_LAYER"], "GNU")
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], self.gpu["uuid"])
            self.assertEqual(len(kwargs["pass_fds"]), 3)
            self.assertTrue(kwargs["start_new_session"])
            self.assertFalse((self.model / "metrics_10000.txt").exists())
            kwargs["stdout"].write("new successful render\n")
            (self.model / "metrics_10000.txt").write_text("PSNR : 23.4\nSSIM : 0.8\nLPIPS : 0.2\n")
            return self.fake_process()

        self.run_repair(launch)
        record = json.loads((self.model / "research_record.json").read_text())
        self.assertEqual(record["status"], "completed")
        self.assertNotIn("error", record)
        history = self.root / record["render_recoveries"][-1]["history_path"]
        self.assertEqual((history / "research_record.json").read_bytes(), original_record)
        self.assertEqual((history / "render.log").read_text(), "original MKL failure\n")
        self.assertEqual((history / "metrics_10000.txt").read_text(), "stale metrics")
        self.assertEqual((self.model / "manifest.json").read_bytes(), original_manifest)
        self.assertEqual((self.model / "train.log").read_text(), "unchanged training evidence\n")
        self.assertEqual((self.model / "point_cloud/iteration_10000/point_cloud.ply").read_bytes(), b"existing trained model")
        state = json.loads((self.root / "_launcher/status.json").read_text())
        self.assertEqual(state["jobs"][self.key]["status"], "completed")
        self.assertEqual(state["jobs"]["mipnerf36012/bicycle/U/seed0"]["status"], "pending")

    def test_failure_retained_and_each_retry_gets_unique_history(self):
        for _ in range(2):
            self.run_repair(lambda *args, **kwargs: self.fake_process(1))
        record = json.loads((self.model / "research_record.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(len(record["render_recoveries"]), 2)
        history = [entry["history_path"] for entry in record["render_recoveries"]]
        self.assertEqual(len(set(history)), 2)
        self.assertTrue(all((self.root / path / "research_record.json").is_file() for path in history))

    def test_stale_or_nonfinite_metrics_cannot_mark_success(self):
        (self.model / "metrics_10000.txt").write_text("PSNR : 99\nSSIM : 1\nLPIPS : 0\n")
        self.run_repair(lambda *args, **kwargs: self.fake_process())
        self.assertEqual(json.loads((self.model / "research_record.json").read_text())["status"], "failed")

        def launch(*args, **kwargs):
            (self.model / "metrics_10000.txt").write_text("PSNR : nan\nSSIM : 0.8\nLPIPS : 0.2\n")
            return self.fake_process()

        self.run_repair(launch)
        self.assertEqual(json.loads((self.model / "research_record.json").read_text())["status"], "failed")

    def test_cancel_only_terminates_spawned_process_group(self):
        process = self.fake_process()
        process.poll.return_value = None
        process.wait.side_effect = [KeyboardInterrupt("test cancel"), 0]
        with mock.patch.object(repair.os, "killpg") as kill:
            with self.assertRaises(KeyboardInterrupt):
                self.run_repair(lambda *args, **kwargs: process)
        kill.assert_called_once_with(process.pid, repair.signal.SIGTERM)
        self.assertEqual(json.loads((self.model / "research_record.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
