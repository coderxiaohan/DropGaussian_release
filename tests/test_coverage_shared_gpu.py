"""Explicit shared-GPU admission changes resource policy, not frozen training."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shared = load_module("coverage_shared_test", "scripts/research/coverage_evidence/shared_worker.py")
manual = load_module("coverage_shared_manual_test", "scripts/research/coverage_evidence/manual.py")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class SharedGPUQueryTest(unittest.TestCase):
    def test_exact_index_and_uuid_allow_resident_process_and_high_utilization(self):
        output = ("0, GPU-zero, 49140, 31000, 18000, 0\n"
                  "2, GPU-two, 49140, 23000, 26000, 100\n")
        with mock.patch.object(shared.subprocess, "check_output", return_value=output) as query:
            by_index = shared.query_shared_gpu("2")
            by_uuid = shared.query_shared_gpu("GPU-two")
        self.assertEqual(by_index, by_uuid)
        self.assertEqual(by_index, {"index": 2, "uuid": "GPU-two", "memory_total_mib": 49140,
                                    "memory_used_mib": 23000, "memory_free_mib": 26000,
                                    "utilization_percent": 100})
        for call in query.call_args_list:
            self.assertEqual(call.args[0][0], "nvidia-smi")
            self.assertIn("--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
                          call.args[0])
            self.assertTrue(call.kwargs["text"])

    def test_missing_requested_device_never_uses_another_available_gpu(self):
        with mock.patch.object(shared.subprocess, "check_output",
                               return_value="1, GPU-one, 49140, 0, 49140, 0\n"):
            for requested in ("2", "GPU-two", "", "N/A"):
                with self.subTest(requested=requested), self.assertRaisesRegex(RuntimeError, "no fallback"):
                    shared.query_shared_gpu(requested)

    def test_unavailable_and_invalid_status_is_rejected(self):
        bad_rows = [
            "2, GPU-two, N/A, 20000, 20000, 0",
            "2, GPU-two, 49140, N/A, 20000, 0",
            "2, GPU-two, 49140, 20000, N/A, 0",
            "2, GPU-two, 49140, 20000, 20000, N/A",
            "2, GPU-two, 49140, 20000, 0, 0",
            "2, GPU-two, 49140, -1, 20000, 0",
            "2, GPU-two, 49140, 20000, -1, 0",
            "2, GPU-two, 49140, 40000, 20000, 0",
            "2, GPU-two, 0, 0, 1, 0",
            "2, GPU-two, 49140, 20000, 20000, -1",
            "2, GPU-two, 49140, 20000, 20000, 101",
            "2, GPU-two, 49140, 20000, nan, 0",
            "2, N/A, 49140, 20000, 20000, 0",
            "2, GPU-two, 49140, 20000, 20000",  # truncated query row
        ]
        for row in bad_rows:
            with self.subTest(row=row), mock.patch.object(shared.subprocess, "check_output", return_value=row):
                with self.assertRaises(RuntimeError):
                    shared.query_shared_gpu("2")

    def test_nvidia_query_failure_is_not_treated_as_permission(self):
        with mock.patch.object(shared.subprocess, "check_output", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                shared.query_shared_gpu("2")

    def test_environment_variable_does_not_implicitly_enable_sharing(self):
        runner = SimpleNamespace(free_gpus=mock.Mock(return_value=[]))
        with mock.patch.dict(os.environ, {"ALLOW_SHARED_GPU": "1", "GPU_ID": "2"}), \
                mock.patch.object(manual, "shared_adapter") as adapter:
            with self.assertRaisesRegex(RuntimeError, "not idle"):
                manual.selected_gpu(runner, "2")
        runner.free_gpus.assert_called_once_with()
        adapter.assert_not_called()

    def test_explicit_opt_in_selects_shared_card_without_using_idle_fallback(self):
        runner = SimpleNamespace(free_gpus=mock.Mock(side_effect=AssertionError("idle-only path")))
        adapter = SimpleNamespace(query_shared_gpu=mock.Mock(return_value={"index": 2, "uuid": "GPU-two"}))
        with mock.patch.object(manual, "shared_adapter", return_value=adapter):
            self.assertEqual(manual.selected_gpu(runner, "2", True), {"index": 2, "uuid": "GPU-two"})
        adapter.query_shared_gpu.assert_called_once_with("2")

    def test_cli_requires_flag_even_if_environment_requests_sharing(self):
        runner = SimpleNamespace(jobs_for=mock.Mock(return_value={}))
        with tempfile.TemporaryDirectory() as directory:
            base_args = ["manual.py", "--dataset", "mipnerf360", "--run-root", directory, "--gpu-id", "2"]
            for explicit in (False, True):
                args = base_args + (["--allow-shared-gpu"] if explicit else [])
                with self.subTest(explicit=explicit), mock.patch.object(sys, "argv", args), \
                        mock.patch.dict(os.environ, {"ALLOW_SHARED_GPU": "1"}), \
                        mock.patch.object(manual, "load_runner", return_value=(runner, {})), \
                        mock.patch.object(manual.signal, "signal"), \
                        mock.patch.object(manual, "run_dataset") as run:
                    manual.main()
                run.assert_called_once_with(Path(directory), runner, {}, "mipnerf36012", "seed0", "2", explicit)


class SharedWorkerTest(unittest.TestCase):
    KEY = "mipnerf36012/bicycle/U/seed0"
    PROBE = {"index": 2, "uuid": "GPU-two", "memory_total_mib": 49140,
             "memory_used_mib": 23000, "memory_free_mib": 26000, "utilization_percent": 0}

    def runner(self):
        return SimpleNamespace(check_protocol=mock.Mock(), verify_snapshot=mock.Mock(),
                               free_gpus=mock.Mock(return_value=[]), worker=mock.Mock(),
                               file_sha256=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
                               write_json=write_json)

    def test_delegates_unchanged_worker_and_restores_admission_and_environment(self):
        for prior_layer in (None, "INTEL"):
            with self.subTest(prior_layer=prior_layer), tempfile.TemporaryDirectory() as directory:
                root, protocol, runner = Path(directory), {"snapshot": "preserved"}, self.runner()
                original_query = runner.free_gpus
                model = root / "runs" / self.KEY

                def frozen_worker(*args):
                    self.assertEqual(args, (root, protocol, self.KEY, "GPU-two", 71))
                    self.assertEqual(os.environ["MKL_THREADING_LAYER"], "GNU")
                    self.assertIsNot(runner.free_gpus, original_query)
                    self.assertEqual(runner.free_gpus(), [self.PROBE])
                    model.mkdir(parents=True)
                    write_json(model / "research_record.json", {
                        "status": "completed", "train_command": ["frozen/train.py", "--seed", "0"],
                        "source_snapshot_sha256": "fixed", "pipeline_seconds": 12.5})

                runner.worker.side_effect = frozen_worker
                with mock.patch.dict(os.environ):
                    if prior_layer is None:
                        os.environ.pop("MKL_THREADING_LAYER", None)
                    else:
                        os.environ["MKL_THREADING_LAYER"] = prior_layer
                    with mock.patch.object(shared, "query_shared_gpu", return_value=self.PROBE) as query:
                        shared.run_shared_worker(root, runner, protocol, self.KEY, "2", 71)
                    self.assertEqual(os.environ.get("MKL_THREADING_LAYER"), prior_layer)
                self.assertIs(runner.free_gpus, original_query)
                runner.worker.assert_called_once_with(root, protocol, self.KEY, "GPU-two", 71)
                runner.check_protocol.assert_called_once_with(protocol)
                runner.verify_snapshot.assert_called_once_with(root, protocol)
                self.assertEqual(query.call_args_list, [mock.call("2"), mock.call("GPU-two")])
                record = json.loads((model / "research_record.json").read_text())
                self.assertEqual(record["status"], "completed")
                self.assertEqual(record["train_command"], ["frozen/train.py", "--seed", "0"])
                self.assertEqual(record["source_snapshot_sha256"], "fixed")
                self.assertEqual(record["pipeline_seconds"], 12.5)
                self.assertEqual(record["resource_override"]["gpu_policy"], "explicit_manual_sharing")
                self.assertEqual(record["resource_override"]["gpu_probe"], self.PROBE)
                self.assertEqual(record["resource_override"]["adapter_sha256"],
                                 runner.file_sha256(Path(shared.__file__)))

    def test_failed_worker_keeps_failure_record_and_rethrows_same_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            root, runner = Path(directory), self.runner()
            original_query = runner.free_gpus
            original_error = RuntimeError("frozen rendering failed")
            record_path = root / "runs" / self.KEY / "research_record.json"

            def fail_worker(*args):
                write_json(record_path, {"status": "failed", "error": "original diagnostic",
                                         "finished_at": "saved timestamp"})
                raise original_error

            runner.worker.side_effect = fail_worker
            with mock.patch.dict(os.environ, {"MKL_THREADING_LAYER": "INTEL"}), \
                    mock.patch.object(shared, "query_shared_gpu", return_value=self.PROBE):
                with self.assertRaises(RuntimeError) as raised:
                    shared.run_shared_worker(root, runner, {}, self.KEY, "GPU-two", 71)
                self.assertIs(raised.exception, original_error)
                self.assertEqual(os.environ["MKL_THREADING_LAYER"], "INTEL")
            self.assertIs(runner.free_gpus, original_query)
            record = json.loads(record_path.read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["error"], "original diagnostic")
            self.assertEqual(record["finished_at"], "saved timestamp")
            self.assertEqual(record["resource_override"]["gpu_policy"], "explicit_manual_sharing")

    def test_worker_failure_before_record_does_not_create_fake_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root, runner = Path(directory), self.runner()
            original_query = runner.free_gpus
            runner.worker.side_effect = RuntimeError("device unavailable at recheck")
            with mock.patch.dict(os.environ), mock.patch.object(shared, "query_shared_gpu", return_value=self.PROBE):
                os.environ.pop("MKL_THREADING_LAYER", None)
                with self.assertRaisesRegex(RuntimeError, "device unavailable"):
                    shared.run_shared_worker(root, runner, {}, self.KEY, "GPU-two")
                self.assertNotIn("MKL_THREADING_LAYER", os.environ)
            self.assertIs(runner.free_gpus, original_query)
            self.assertFalse((root / "runs").exists())

    def test_existing_run_is_never_modified_even_when_worker_would_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root, runner = Path(directory), self.runner()
            record_path = root / "runs" / self.KEY / "research_record.json"
            write_json(record_path, {"status": "completed", "original": "unchanged"})
            original = record_path.read_bytes()
            with mock.patch.object(shared, "query_shared_gpu") as query:
                with self.assertRaisesRegex(FileExistsError, "Refusing to change existing run"):
                    shared.run_shared_worker(root, runner, {}, self.KEY, "GPU-two")
            self.assertEqual(record_path.read_bytes(), original)
            query.assert_not_called()
            runner.worker.assert_not_called()

    def test_protocol_failure_prevents_query_worker_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root, runner = Path(directory), self.runner()
            runner.verify_snapshot.side_effect = ValueError("Frozen experiment source changed")
            with mock.patch.object(shared, "query_shared_gpu") as query:
                with self.assertRaisesRegex(ValueError, "Frozen experiment source changed"):
                    shared.run_shared_worker(root, runner, {}, self.KEY, "GPU-two")
            query.assert_not_called()
            runner.worker.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])


class SharedAdapterIdentityTest(unittest.TestCase):
    def test_snapshot_is_content_addressed_and_stable_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = Path(shared.__file__).read_bytes()
            expected = root / f"shared_worker_{hashlib.sha256(source).hexdigest()}.py"
            path = manual.snapshot_adapter(root)
            original_mtime = path.stat().st_mtime_ns
            self.assertEqual(path, expected)
            self.assertEqual(path.read_bytes(), source)
            self.assertEqual(manual.snapshot_adapter(root), expected)
            self.assertEqual(path.stat().st_mtime_ns, original_mtime)
            path.write_bytes(b"changed content")
            with self.assertRaisesRegex(ValueError, "adapter changed"):
                manual.snapshot_adapter(root)
            self.assertEqual(path.read_bytes(), b"changed content")

    def test_legacy_worker_uses_frozen_identity_check(self):
        runner = SimpleNamespace(worker_alive=mock.Mock(return_value=True))
        job, root = {"pid": 123}, Path("/run")
        self.assertTrue(manual.worker_alive(runner, job, root))
        runner.worker_alive.assert_called_once_with(job, root)

    def test_shared_worker_checks_pid_start_script_and_root(self):
        root = Path("/run/evidence")
        script = str(root / "_launcher/shared_worker_digest.py")
        job = {"pid": 123, "process_start": "456", "worker_script": script}
        runner = SimpleNamespace(process_start=mock.Mock(return_value="456"))
        valid = [b"python", script.encode(), b"--run-root", str(root).encode()]
        for parts, expected in [(valid, True), ([b"python", b"/another.py", str(root).encode()], False),
                                ([b"python", script.encode(), b"/another/root"], False)]:
            with self.subTest(parts=parts), mock.patch.object(Path, "read_bytes", return_value=b"\0".join(parts)):
                self.assertEqual(manual.worker_alive(runner, job, root), expected)
        runner.process_start.return_value = "789"
        with mock.patch.object(Path, "read_bytes") as read:
            self.assertFalse(manual.worker_alive(runner, job, root))
            read.assert_not_called()

    def test_unknown_start_or_disappeared_process_is_not_alive(self):
        root = Path("/run/evidence")
        job = {"pid": 123, "worker_script": str(root / "_launcher/shared.py")}
        runner = SimpleNamespace(process_start=mock.Mock(return_value=None))
        with mock.patch.object(Path, "read_bytes", return_value=(job["worker_script"] + "\0" + str(root)).encode()):
            self.assertFalse(manual.worker_alive(runner, job, root))
        job["process_start"] = "456"
        runner.process_start.return_value = "456"
        with mock.patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            self.assertFalse(manual.worker_alive(runner, job, root))

    def test_render_repair_identity_requires_frozen_script_and_exact_model_argument(self):
        root = Path("/run/evidence")
        script = str(root / "source/render.py")
        model = str(root / "runs/llff3/fern/U/seed0")
        runner = SimpleNamespace(process_start=mock.Mock(return_value="456"))
        job = {"pid": 123, "process_start": "456", "worker_script": script,
               "setting": "llff3", "scene": "fern", "group": "U", "seed": 0}
        cases = [(["python", script, "-m", model], True),
                 (["python", script, "-m", "/another/model"], False),
                 (["python", "/another/render.py", "-m", model], False),
                 (["python", script, model], False),
                 (["python", script, "-m"], False)]
        for parts, expected in cases:
            with self.subTest(parts=parts), mock.patch.object(Path, "read_bytes", return_value="\0".join(parts).encode()):
                self.assertEqual(manual.worker_alive(runner, job, root), expected)


class FrozenWorkerIntegrationTest(unittest.TestCase):
    """Exercise the unchanged runner worker itself; only GPU query and child execution are mocked."""

    def test_original_worker_commands_records_and_failure_semantics_are_preserved(self):
        runner = load_module("coverage_shared_real_runner_test", "scripts/research/coverage_evidence/runner.py")
        key = SharedWorkerTest.KEY
        for render_fails in (False, True):
            with self.subTest(render_fails=render_fails), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source/train.py"
                source.parent.mkdir(parents=True)
                source.write_bytes(b"frozen source for snapshot verification\n")
                source_hash = runner.file_sha256(source)
                protocol = {**runner.FIXED_PROTOCOL, "python_bin": sys.executable,
                            "source_snapshot_sha256": "unchanged snapshot fingerprint",
                            "source_files": {"train.py": source_hash},
                            "data_roots": {"llff": "/data/llff", "mipnerf360": "/data/mip"}}
                model = root / "runs" / key
                audit = root / "audit/mipnerf36012/bicycle/audit.json"
                write_json(audit, {"groups": {"U": {"initialization_seconds": 2.5}}})
                job = runner.jobs_for(protocol)[key]
                expected_train = runner.train_command(root, protocol, job)
                expected_render = runner.render_command(root, protocol, model)
                original_admission = runner.free_gpus

                def fake_child(command, **kwargs):
                    self.assertEqual(kwargs["cwd"], root / "source")
                    self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-two")
                    self.assertEqual(kwargs["env"]["MKL_THREADING_LAYER"], "GNU")
                    self.assertEqual(kwargs["pass_fds"], (71,))
                    self.assertTrue(kwargs["check"])
                    self.assertIs(kwargs["stderr"], runner.subprocess.STDOUT)
                    self.assertEqual(command, expected_train if command[1].endswith("train.py") else expected_render)
                    if command == expected_render:
                        if render_fails:
                            raise runner.subprocess.CalledProcessError(1, command)
                        (model / "metrics_10000.txt").write_text("mock final metrics\n")

                with mock.patch.object(shared, "query_shared_gpu", return_value=SharedWorkerTest.PROBE) as query, \
                        mock.patch.object(runner, "verify_snapshot", wraps=runner.verify_snapshot) as verify, \
                        mock.patch.object(runner, "load_audit", return_value=json.loads(audit.read_text())), \
                        mock.patch.object(runner.subprocess, "run", side_effect=fake_child) as child:
                    if render_fails:
                        with self.assertRaises(runner.subprocess.CalledProcessError):
                            shared.run_shared_worker(root, runner, protocol, key, "2", 71)
                    else:
                        shared.run_shared_worker(root, runner, protocol, key, "2", 71)
                self.assertEqual([call.args[0] for call in child.call_args_list], [expected_train, expected_render])
                self.assertEqual(query.call_args_list, [mock.call("2"), mock.call("GPU-two")])
                self.assertEqual(verify.call_count, 2)
                self.assertEqual(runner.file_sha256(source), source_hash)
                self.assertIs(runner.free_gpus, original_admission)
                record = json.loads((model / "research_record.json").read_text())
                self.assertEqual(record["status"], "failed" if render_fails else "completed")
                self.assertEqual(record["train_command"], expected_train)
                self.assertEqual(record["source_snapshot_sha256"], protocol["source_snapshot_sha256"])
                self.assertEqual(record["evaluation_protocol"], runner.EVALUATION)
                self.assertEqual(record["initialization_seconds"], 2.5)
                self.assertEqual(record["gpu_uuid"], "GPU-two")
                self.assertEqual(record["training_seed"], 0)
                self.assertEqual(record["selection_seed"], 0)
                self.assertIn("finished_at", record)
                self.assertGreaterEqual(record["pipeline_seconds"], 0)
                self.assertEqual(record["resource_override"]["gpu_policy"], "explicit_manual_sharing")
                if render_fails:
                    self.assertIn("non-zero exit status 1", record["error"])


if __name__ == "__main__":
    unittest.main()
