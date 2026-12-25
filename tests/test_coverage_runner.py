"""Research launcher isolation, fixed protocol and GPU ownership checks."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import contextlib
import io

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("coverage_runner", ROOT / "scripts/research/coverage_evidence/runner.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CoverageRunnerTest(unittest.TestCase):
    def protocol(self):
        return {"datasets": runner.DATASETS, "groups": runner.GROUPS, "seeds": [0, 1, 2],
                "python_bin": sys.executable, "data_roots": {"llff": "/data/llff", "mipnerf360": "/data/360"}}

    def test_fixed_matrix_and_identical_training_protocol(self):
        jobs = runner.jobs_for(self.protocol())
        self.assertEqual(len(jobs), 135)
        self.assertEqual(sum(j["seed"] == 0 for j in jobs.values()), 45)
        self.assertEqual(len({(j["setting"], j["scene"]) for j in jobs.values()}), 15)
        commands = []
        for group in "UDC":
            job = jobs[f"llff3/fern/{group}/seed0"]
            command = runner.train_command(Path("/new"), self.protocol(), job)
            self.assertIn("--coverage_evidence_audit", command)
            self.assertEqual(command[command.index("--mvs_complement_mode") + 1], runner.GROUPS[group])
            command[command.index("-m") + 1] = "MODEL"
            command[command.index("--mvs_complement_mode") + 1] = "MODE"
            commands.append(command)
        self.assertEqual(commands[0], commands[1])
        self.assertEqual(commands[1], commands[2])

    def test_resident_process_unknown_util_and_memory_exclude_gpu(self):
        gpu = "0, GPU-a, 20, 0\n1, GPU-b, 20, 0\n2, GPU-c, 20, [N/A]\n3, GPU-d, 2048, 0\n4, GPU-e, 20, 99\n"
        with mock.patch.object(runner.subprocess, "check_output", side_effect=[gpu, "GPU-a\n"]):
            self.assertEqual(runner.free_gpus(), [{"index": 1, "uuid": "GPU-b"}])

    def test_gpu_query_error_is_not_idle(self):
        with mock.patch.object(runner.subprocess, "check_output", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                runner.free_gpus()

    def test_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "experiment"
            result = subprocess.run([sys.executable, str(SPEC.origin), "--run-root", str(target),
                                     "--stage", "all", "--dry-run"], text=True, capture_output=True, check=True)
            self.assertIn('"total_planned_runs": 135', result.stdout)
            self.assertEqual(result.stdout.count("--coverage_evidence_audit"), 135)
            self.assertFalse(target.exists())

    def test_worker_refuses_newly_occupied_gpu_before_creating_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(runner, "verify_snapshot"), mock.patch.object(runner, "free_gpus", return_value=[]):
                with self.assertRaisesRegex(RuntimeError, "became occupied"):
                    runner.worker(root, self.protocol(), "llff3/fern/C/seed0", "GPU-a")
            self.assertFalse((root / "runs").exists())

    def test_existing_root_is_never_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            args = mock.Mock(run_root=Path(directory), resume=False)
            with self.assertRaisesRegex(ValueError, "exists"):
                runner.prepare_root(args)

    def test_changed_snapshot_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source").mkdir()
            (root / "source/train.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "source changed"):
                runner.verify_snapshot(root, {"source_files": {"train.py": "wrong"}})

    def test_all_fixed_protocol_fields_are_checked_on_resume(self):
        runner.check_protocol(dict(runner.FIXED_PROTOCOL))
        for field in ("selection_seed", "resolution", "mvs_budget", "bootstrap_replicates", "evaluation_protocol"):
            value = dict(runner.FIXED_PROTOCOL)
            value[field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                runner.check_protocol(value)

    def test_resume_dry_run_uses_recorded_data_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            protocol = {**runner.FIXED_PROTOCOL, "python_bin": sys.executable,
                        "data_roots": {"llff": "/custom/llff", "mipnerf360": "/custom/360"}}
            (target / "protocol.json").write_text(json.dumps(protocol))
            result = subprocess.run([sys.executable, str(SPEC.origin), "--run-root", str(target),
                                     "--stage", "seed0", "--resume", "--dry-run"], text=True, capture_output=True, check=True)
            self.assertIn("/custom/llff/fern", result.stdout)
            self.assertEqual(list(target.iterdir()), [target / "protocol.json"])

    def test_scheduler_two_slot_limit_seed_barrier_and_explicit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "_launcher").mkdir()
            active, launches = set(), []
            protocol = self.protocol()

            class Process:
                def __init__(self, command, **kwargs):
                    self.key = command[command.index("--worker") + 1]
                    self.pid = 100000 + len(launches)
                    if self.key.endswith(("seed1", "seed2")):
                        status = json.loads((root / "_launcher/status.json").read_text())
                        self_test.assertTrue(all(j["status"] in ("completed", "failed")
                                                 for j in status["jobs"].values() if j["seed"] == 0))
                    active.add(self.key)
                    launches.append(self.key)
                    self_test.assertLessEqual(len(active), 2)
                    self_test.assertTrue(kwargs["pass_fds"])

                def poll(self):
                    active.discard(self.key)
                    return 1 if self.key == "llff3/fern/U/seed0" else 0

            self_test = self
            gpus = [{"index": i, "uuid": f"coverage-unit-test-{i}"} for i in range(4)]
            with mock.patch.object(runner, "free_gpus", return_value=gpus), \
                    mock.patch.object(runner.subprocess, "Popen", side_effect=Process), \
                    mock.patch.object(runner, "process_start", return_value="test"), \
                    mock.patch.object(runner, "summarize"), mock.patch.object(runner.time, "sleep"), \
                    mock.patch.object(runner.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
                runner.schedule(root, protocol, "all")
            status = json.loads((root / "_launcher/status.json").read_text())
            self.assertEqual(len(launches), 135)
            self.assertEqual(len(set(launches)), 135)
            self.assertEqual(status["state"], "finished")
            self.assertEqual(sum(j["status"] == "completed" for j in status["jobs"].values()), 134)
            self.assertEqual(status["jobs"]["llff3/fern/U/seed0"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
