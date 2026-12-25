"""Manual dataset runners preserve the shared protocol, GPU ownership and state."""
import importlib.util
import json
import multiprocessing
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


manual = load_module("manual_coverage_test", "scripts/research/coverage_evidence/manual.py")
runner = load_module("runner_coverage_manual_test", "scripts/research/coverage_evidence/runner.py")


def concurrent_update(root, setting, key, ready):
    ready.wait(timeout=5)
    for step in range(15):
        manual.update_status(Path(root), runner, {}, setting, "running", key,
                             {"status": "completed", "test_update": step})


class CoverageManualTest(unittest.TestCase):
    def protocol(self):
        return {**runner.FIXED_PROTOCOL, "python_bin": sys.executable,
                "source_snapshot_sha256": "fixed-snapshot",
                "data_roots": {"llff": "/data/llff", "mipnerf360": "/data/mip"}}

    def make_root(self, directory):
        root = Path(directory)
        (root / "_launcher").mkdir()
        runner.write_json(root / "_launcher/status.json", {
            "jobs": runner.jobs_for(self.protocol()), "state": "interrupted",
            "created_at": "preserve-this-date"})
        return root

    def test_exact_dataset_stage_matrix_is_disjoint_and_complete(self):
        expected = {("llff3", "seed0"): 24, ("llff3", "repeat"): 48,
                    ("mipnerf36012", "seed0"): 21, ("mipnerf36012", "repeat"): 42}
        all_keys = set()
        for (setting, stage), count in expected.items():
            with self.subTest(setting=setting, stage=stage):
                jobs = manual.selected_jobs(runner, self.protocol(), setting, stage)
                self.assertEqual(len(jobs), count)
                self.assertEqual({j["setting"] for j in jobs.values()}, {setting})
                self.assertEqual({j["seed"] for j in jobs.values()}, {0} if stage == "seed0" else {1, 2})
                self.assertEqual({j["group"] for j in jobs.values()}, {"U", "D", "C"})
                self.assertTrue(all_keys.isdisjoint(jobs))
                all_keys.update(jobs)
        self.assertEqual(all_keys, set(runner.jobs_for(self.protocol())))

    def test_gpu_index_or_uuid_selects_exact_card(self):
        available = [{"index": 1, "uuid": "GPU-one"}, {"index": 4, "uuid": "GPU-four"}]
        with mock.patch.object(runner, "free_gpus", return_value=available):
            self.assertEqual(manual.selected_gpu(runner, "4"), available[1])
            self.assertEqual(manual.selected_gpu(runner, "GPU-one"), available[0])

    def test_gpu_missing_or_busy_never_falls_back(self):
        with mock.patch.object(runner, "free_gpus", return_value=[{"index": 1, "uuid": "GPU-free"}]):
            for gpu_id in ("0", "GPU-busy", "", "N/A"):
                with self.subTest(gpu_id=gpu_id), self.assertRaisesRegex(RuntimeError, "never switches GPUs"):
                    manual.selected_gpu(runner, gpu_id)

    def test_gpu_query_failure_does_not_launch(self):
        with mock.patch.object(runner, "free_gpus", side_effect=FileNotFoundError), \
                mock.patch.object(manual.subprocess, "Popen") as launch:
            with self.assertRaises(FileNotFoundError):
                manual.selected_gpu(runner, "0")
            launch.assert_not_called()

    def test_repeat_checks_other_dataset_seed0_pending_and_running(self):
        jobs = runner.jobs_for(self.protocol())
        for job in jobs.values():
            if job["seed"] == 0:
                job["status"] = "completed"
        key = "mipnerf36012/bicycle/U/seed0"
        for state in ("pending", "running"):
            jobs[key]["status"] = state
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "BOTH datasets"):
                manual.check_repeat_barrier({"jobs": jobs}, "repeat")
        jobs[key]["status"] = "failed"
        manual.check_repeat_barrier({"jobs": jobs}, "repeat")

    def test_seed0_does_not_require_other_dataset(self):
        manual.check_repeat_barrier({"jobs": runner.jobs_for(self.protocol())}, "seed0")

    def test_manual_shared_lock_excludes_old_automatic_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock"
            with manual.lock_file(path, shared=True):
                with manual.lock_file(path, shared=True):
                    with self.assertRaisesRegex(RuntimeError, "Another launcher"):
                        with manual.lock_file(path):
                            self.fail("Automatic launcher acquired the lock")
            with manual.lock_file(path):
                with self.assertRaisesRegex(RuntimeError, "Another launcher"):
                    with manual.lock_file(path, shared=True):
                        self.fail("Manual launcher acquired the automatic launcher's lock")

    def test_same_dataset_is_rejected_before_gpu_or_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_root(directory)
            with manual.lock_file(root / "_launcher/manual_llff3.lock"), \
                    mock.patch.object(manual, "selected_gpu") as gpu, \
                    mock.patch.object(manual.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(RuntimeError, "Another launcher"):
                    manual.run_dataset(root, runner, self.protocol(), "llff3", "seed0", "0")
                gpu.assert_not_called()
                launch.assert_not_called()

    def test_failed_gpu_check_creates_no_run_or_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_root(directory)
            with mock.patch.object(runner, "load_audit"), \
                    mock.patch.object(runner, "free_gpus", return_value=[]), \
                    mock.patch.object(manual.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(RuntimeError, "not idle"):
                    manual.run_dataset(root, runner, self.protocol(), "llff3", "seed0", "0")
                launch.assert_not_called()
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "_launcher/manual_llff3.json").exists())
            state = json.loads((root / "_launcher/status.json").read_text())
            self.assertTrue(all(j["status"] == "pending" for j in state["jobs"].values()))

    def test_status_updates_preserve_other_dataset_and_report_after_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_root(directory)
            llff_key, mip_key = "llff3/fern/U/seed0", "mipnerf36012/bicycle/C/seed0"
            manual.update_status(root, runner, self.protocol(), "llff3", "running", llff_key,
                                 {"status": "completed", "gpu_uuid": "GPU-a"})

            def check_report(report_root, protocol):
                state = json.loads((report_root / "_launcher/status.json").read_text())
                self.assertEqual(state["jobs"][mip_key]["status"], "completed")
                with self.assertRaisesRegex(RuntimeError, "Another launcher"):
                    with manual.lock_file(report_root / "_launcher/manual_status.lock"):
                        self.fail("Report write was not serialized")

            with mock.patch.object(runner, "summarize", side_effect=check_report) as summarize:
                manual.update_status(root, runner, self.protocol(), "mipnerf36012", "finished", mip_key,
                                     {"status": "completed"}, report=True)
                summarize.assert_called_once()
            state = json.loads((root / "_launcher/status.json").read_text())
            self.assertEqual(state["created_at"], "preserve-this-date")
            self.assertEqual(state["jobs"][llff_key]["gpu_uuid"], "GPU-a")
            self.assertEqual(state["jobs"][llff_key]["status"], "completed")
            self.assertEqual(set(state["manual_launchers"]), {"llff3", "mipnerf36012"})
            self.assertEqual(len(state["jobs"]), 135)

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "requires Linux fork")
    def test_concurrent_dataset_updates_do_not_lose_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_root(directory)
            context = multiprocessing.get_context("fork")
            ready = context.Event()
            keys = {"llff3": "llff3/fern/U/seed0", "mipnerf36012": "mipnerf36012/bicycle/C/seed0"}
            processes = [context.Process(target=concurrent_update, args=(str(root), setting, key, ready))
                         for setting, key in keys.items()]
            try:
                for process in processes:
                    process.start()
                ready.set()
                for process in processes:
                    process.join(timeout=10)
                    self.assertEqual(process.exitcode, 0)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
            state = json.loads((root / "_launcher/status.json").read_text())
            for key in keys.values():
                self.assertEqual(state["jobs"][key]["test_update"], 14)
                self.assertEqual(state["jobs"][key]["status"], "completed")
            self.assertEqual(set(state["manual_launchers"]), set(keys))
            self.assertEqual(len(state["jobs"]), 135)


if __name__ == "__main__":
    unittest.main()
