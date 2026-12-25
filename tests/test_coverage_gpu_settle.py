"""Strict GPU admission tolerates teardown lag without allocating on busy cards."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = load_module("coverage_settle_adapter_test", "scripts/research/coverage_evidence/shared_worker.py")
runner = load_module("coverage_settle_runner_test", "scripts/research/coverage_evidence/runner.py")


class FakeClock:
    def __init__(self):
        self.elapsed = 0
        self.sleeps = []

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        if seconds <= 0:
            raise AssertionError("retry must make progress")
        self.sleeps.append(seconds)
        self.elapsed += seconds


@contextmanager
def fake_clock():
    clock = FakeClock()
    with mock.patch.object(adapter.time, "monotonic", side_effect=clock.monotonic), \
            mock.patch.object(adapter.time, "sleep", side_effect=clock.sleep):
        yield clock


class IdleGPUWaitTest(unittest.TestCase):
    GPU = {"index": 1, "uuid": "GPU-one"}
    OTHER = {"index": 2, "uuid": "GPU-two"}

    def test_transient_busy_then_idle_returns_requested_device(self):
        query = mock.Mock(side_effect=[[], [self.OTHER], [self.GPU, self.OTHER]])
        with fake_clock() as clock:
            result = adapter.wait_for_idle_gpu(query, "1", timeout_seconds=20)
        self.assertEqual(result, self.GPU)
        self.assertEqual(query.call_count, 3)
        self.assertEqual(clock.sleeps, [1, 1])

    def test_uuid_is_pinned_even_if_another_device_is_always_idle(self):
        query = mock.Mock(side_effect=[[self.OTHER], [self.OTHER, self.GPU]])
        with fake_clock() as clock:
            result = adapter.wait_for_idle_gpu(query, "GPU-one", timeout_seconds=20)
        self.assertEqual(result, self.GPU)
        self.assertEqual(clock.sleeps, [1])

    def test_timeout_never_falls_back_and_sleep_is_bounded(self):
        query = mock.Mock(return_value=[self.OTHER])
        with fake_clock() as clock:
            with self.assertRaisesRegex(RuntimeError, "GPU-one.*within 2.5s.*no fallback"):
                adapter.wait_for_idle_gpu(query, "GPU-one", timeout_seconds=2.5, poll_seconds=1)
        self.assertEqual(clock.elapsed, 2.5)
        self.assertEqual(clock.sleeps, [1, 1, 0.5])
        self.assertEqual(query.call_count, 4)

    def test_zero_wait_checks_once_without_sleep(self):
        query = mock.Mock(return_value=[])
        with fake_clock() as clock:
            with self.assertRaisesRegex(RuntimeError, "within 0s"):
                adapter.wait_for_idle_gpu(query, "1", timeout_seconds=0)
        query.assert_called_once_with()
        self.assertEqual(clock.sleeps, [])

    def test_gpu_query_errors_propagate_instead_of_granting_admission(self):
        error = FileNotFoundError("nvidia-smi unavailable")
        query = mock.Mock(side_effect=error)
        with fake_clock() as clock:
            with self.assertRaises(FileNotFoundError) as raised:
                adapter.wait_for_idle_gpu(query, "1")
        self.assertIs(raised.exception, error)
        self.assertEqual(clock.sleeps, [])


class IdleWorkerIntegrationTest(unittest.TestCase):
    """Run the real worker; mock GPU discovery and training/render subprocesses."""
    KEY = "llff3/fern/U/seed0"
    GPU = IdleGPUWaitTest.GPU

    def setup_root(self, directory):
        root = Path(directory)
        source = root / "source/train.py"
        source.parent.mkdir(parents=True)
        source.write_text("unchanged training snapshot\n")
        protocol = {**runner.FIXED_PROTOCOL, "python_bin": sys.executable,
                    "source_snapshot_sha256": "fixed-snapshot",
                    "source_files": {"train.py": runner.file_sha256(source)},
                    "data_roots": {"llff": "/data/llff", "mipnerf360": "/data/mip"}}
        audit = root / "audit/llff3/fern/audit.json"
        audit.parent.mkdir(parents=True)
        audit.write_text(json.dumps({"groups": {"U": {"initialization_seconds": 1.5}}}))
        return root, protocol, audit

    def test_worker_rechecks_strict_admission_and_preserves_commands_environment(self):
        for prior in (None, "INTEL"):
            with self.subTest(prior=prior), tempfile.TemporaryDirectory() as directory:
                root, protocol, audit = self.setup_root(directory)
                model = root / "runs" / self.KEY
                expected_train = runner.train_command(root, protocol, runner.jobs_for(protocol)[self.KEY])
                expected_render = runner.render_command(root, protocol, model)
                query = mock.Mock(side_effect=[[], [self.GPU], [], [self.GPU]])

                def child(command, **kwargs):
                    self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-one")
                    self.assertEqual(kwargs["env"]["MKL_THREADING_LAYER"], "GNU")
                    self.assertEqual(kwargs["pass_fds"], (73,))
                    self.assertEqual(kwargs["cwd"], root / "source")
                    self.assertTrue(kwargs["check"])
                    self.assertIs(kwargs["stderr"], runner.subprocess.STDOUT)
                    if command == expected_render:
                        (model / "metrics_10000.txt").write_text("mock metrics\n")

                with mock.patch.object(runner, "free_gpus", query), \
                        mock.patch.object(adapter, "query_shared_gpu") as shared_query, \
                        mock.patch.object(runner, "load_audit", return_value=json.loads(audit.read_text())), \
                        mock.patch.object(runner.subprocess, "run", side_effect=child) as launch, \
                        mock.patch.dict(os.environ), fake_clock() as clock:
                    if prior is None:
                        os.environ.pop("MKL_THREADING_LAYER", None)
                    else:
                        os.environ["MKL_THREADING_LAYER"] = prior
                    adapter.run_adapted_worker(root, runner, protocol, self.KEY, "1", 73)
                    self.assertIs(runner.free_gpus, query)
                    self.assertEqual(os.environ.get("MKL_THREADING_LAYER"), prior)
                shared_query.assert_not_called()
                self.assertEqual(query.call_count, 4)
                self.assertEqual(clock.sleeps, [1, 1])
                self.assertEqual([call.args[0] for call in launch.call_args_list],
                                 [expected_train, expected_render])
                record = json.loads((model / "research_record.json").read_text())
                self.assertEqual(record["status"], "completed")
                self.assertEqual(record["train_command"], expected_train)
                self.assertEqual(record["source_snapshot_sha256"], "fixed-snapshot")
                self.assertEqual(record["resource_override"]["gpu_policy"], "idle_only")
                self.assertEqual(record["evaluation_protocol"], runner.EVALUATION)

    def test_admission_timeouts_create_no_model_or_subprocess(self):
        # Cover both initial adapter admission and a card becoming occupied
        # before the unchanged worker's independent check.
        for child_recheck in (False, True):
            with self.subTest(child_recheck=child_recheck), tempfile.TemporaryDirectory() as directory:
                root, protocol, _ = self.setup_root(directory)
                replies = iter([[self.GPU]] if child_recheck else [])
                query = mock.Mock(side_effect=lambda: next(replies, []))
                with mock.patch.object(runner, "free_gpus", query), \
                        mock.patch.object(runner.subprocess, "run") as launch, \
                        mock.patch.object(adapter, "query_shared_gpu") as shared_query, \
                        mock.patch.dict(os.environ, {"MKL_THREADING_LAYER": "INTEL"}), \
                        fake_clock() as clock:
                    with self.assertRaisesRegex(RuntimeError, "within 20s.*no fallback"):
                        adapter.run_adapted_worker(root, runner, protocol, self.KEY, "GPU-one", 73)
                    self.assertIs(runner.free_gpus, query)
                    self.assertEqual(os.environ["MKL_THREADING_LAYER"], "INTEL")
                self.assertEqual(clock.elapsed, 20)
                launch.assert_not_called()
                shared_query.assert_not_called()
                self.assertFalse((root / "runs").exists())

    def test_render_failure_keeps_record_and_restores_admission_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root, protocol, audit = self.setup_root(directory)
            query = mock.Mock(return_value=[self.GPU])
            error = runner.subprocess.CalledProcessError(1, ["frozen/render.py"])

            def child(command, **kwargs):
                if command[1].endswith("render.py"):
                    raise error

            with mock.patch.object(runner, "free_gpus", query), \
                    mock.patch.object(runner, "load_audit", return_value=json.loads(audit.read_text())), \
                    mock.patch.object(runner.subprocess, "run", side_effect=child), \
                    mock.patch.dict(os.environ, {"MKL_THREADING_LAYER": "INTEL"}), fake_clock():
                with self.assertRaises(runner.subprocess.CalledProcessError) as raised:
                    adapter.run_adapted_worker(root, runner, protocol, self.KEY, "1", 73)
                self.assertIs(raised.exception, error)
                self.assertIs(runner.free_gpus, query)
                self.assertEqual(os.environ["MKL_THREADING_LAYER"], "INTEL")
            record = json.loads((root / "runs" / self.KEY / "research_record.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["resource_override"]["gpu_policy"], "idle_only")
            self.assertIn("non-zero exit status 1", record["error"])


if __name__ == "__main__":
    unittest.main()
