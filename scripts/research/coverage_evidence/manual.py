"""Run one audited dataset sequentially on a user-selected GPU, in the foreground."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "output/coverage_evidence/run_20261224_core_v1"
SETTINGS = {"llff": "llff3", "mipnerf360": "mipnerf36012"}


@contextmanager
def lock_file(path, shared=False, blocking=False):
    with Path(path).open("a+") as handle:
        operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:
            operation |= fcntl.LOCK_NB
        try:
            fcntl.flock(handle, operation)
        except BlockingIOError:
            raise RuntimeError(f"Another launcher owns {path}") from None
        yield handle


def load_runner(root):
    path = root / "source/scripts/research/coverage_evidence/runner.py"
    spec = importlib.util.spec_from_file_location("frozen_coverage_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    protocol = json.loads((root / "protocol.json").read_text())
    runner.check_protocol(protocol)
    runner.verify_snapshot(root, protocol)
    if protocol["python_bin"] != sys.executable:
        raise ValueError(f"Use the recorded Python environment: {protocol['python_bin']}")
    return runner, protocol


def selected_jobs(runner, protocol, setting, stage):
    seeds = {0} if stage == "seed0" else {1, 2}
    return {key: job for key, job in runner.jobs_for(protocol).items()
            if job["setting"] == setting and job["seed"] in seeds}


def check_repeat_barrier(status, stage):
    if stage == "repeat" and any(job["seed"] == 0 and job["status"] in ("pending", "running")
                                 for job in status["jobs"].values()):
        raise ValueError("Finish seed0 for BOTH datasets before --stage repeat")


def shared_adapter():
    spec = importlib.util.spec_from_file_location(
        "coverage_shared_worker", Path(__file__).with_name("shared_worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selected_gpu(runner, gpu_id, allow_shared_gpu=False, settle_seconds=0):
    if allow_shared_gpu:
        return shared_adapter().query_shared_gpu(gpu_id)
    if settle_seconds:
        return shared_adapter().wait_for_idle_gpu(runner.free_gpus, gpu_id, timeout_seconds=settle_seconds)
    for gpu in runner.free_gpus():
        if str(gpu["index"]) == gpu_id or gpu["uuid"] == gpu_id:
            return gpu
    raise RuntimeError(f"GPU {gpu_id} is not idle or its status is unavailable; no task started. "
                       "Choose a free GPU_ID. This script never switches GPUs or waits in the background.")


def worker_alive(runner, job, root):
    script = job.get("worker_script")
    if not script:
        return runner.worker_alive(job, root)
    started = runner.process_start(job["pid"])
    if started is None or started != job.get("process_start"):
        return False
    try:
        command = Path(f"/proc/{job['pid']}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    if script == str(root / "source/render.py"):
        model = root / "runs" / job["setting"] / job["scene"] / job["group"] / f"seed{job['seed']}"
        try:
            model_arg = command[command.index(b"-m") + 1]
        except (ValueError, IndexError):
            return False
        return script.encode() in command and model_arg == str(model).encode()
    return str(root).encode() in command and script.encode() in command


def snapshot_adapter(launcher):
    source = Path(__file__).with_name("shared_worker.py").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    target = launcher / f"shared_worker_{digest}.py"
    try:
        with target.open("xb") as stream:
            stream.write(source)
    except FileExistsError:
        if target.read_bytes() != source:
            raise ValueError("Recorded shared worker adapter changed")
    return target


def update_status(root, runner, protocol, setting, state, key=None, fields=None, report=False):
    # Both datasets share one matrix/report. Hold this lock through summarization
    # so neither JSON updates nor report writes race with the other dataset.
    with lock_file(root / "_launcher/manual_status.lock", blocking=True):
        path = root / "_launcher/status.json"
        status = json.loads(path.read_text())
        if key is not None:
            status["jobs"][key].update(fields or {})
        status.setdefault("manual_launchers", {})[setting] = {
            "pid": os.getpid(), "state": state, "updated_at": runner.now()}
        status.update(state="manual", updated_at=runner.now())
        runner.write_json(path, status)
        if report:
            runner.summarize(root, protocol)


def run_dataset(root, runner, protocol, setting, stage, gpu_id, allow_shared_gpu=False):
    launcher = root / "_launcher"
    jobs = selected_jobs(runner, protocol, setting, stage)
    with ExitStack() as stack:
        # Automatic launchers use exclusive lock; two dataset launchers share it.
        root_lock = stack.enter_context(lock_file(launcher / "lock", shared=True))
        dataset_lock = stack.enter_context(lock_file(launcher / f"manual_{setting}.lock"))
        with lock_file(launcher / "manual_status.lock", blocking=True):
            status = json.loads((launcher / "status.json").read_text())
            for key in jobs:
                job = status["jobs"][key]
                if job["status"] == "running":
                    if worker_alive(runner, job, root):
                        raise RuntimeError(f"Previous worker still active: {key}")
                    record_path = root / "runs" / key / "research_record.json"
                    record = json.loads(record_path.read_text()) if record_path.exists() else {}
                    job.update(status="completed" if record.get("status") == "completed" else "failed",
                               recovery_note="Recovered previous manual worker status")
            check_repeat_barrier(status, stage)
            runner.write_json(launcher / "status.json", status)
        pending = [key for key in jobs if status["jobs"][key]["status"] == "pending"]
        if not pending:
            print("No pending tasks in this dataset/stage. Existing results were retained.", flush=True)
            update_status(root, runner, protocol, setting, "finished", report=True)
            return
        # All audits must exist before any training; never silently regenerate them.
        for scene in protocol["datasets"][setting]["scenes"]:
            runner.load_audit(root / "audit" / setting / scene / "audit.json")
        gpu = selected_gpu(runner, gpu_id, allow_shared_gpu)
        gpu_lock = stack.enter_context(lock_file(Path(f"/tmp/coverage-evidence-{os.getuid()}-{gpu['uuid']}.lock")))
        held_fds = (root_lock.fileno(), dataset_lock.fileno(), gpu_lock.fileno())
        worker_script = snapshot_adapter(launcher)
        controller_source = Path(__file__).read_bytes()
        controller_hash = hashlib.sha256(controller_source).hexdigest()
        controller_copy = launcher / f"manual_controller_{setting}_{controller_hash}.py"
        if controller_copy.exists():
            if controller_copy.read_bytes() != controller_source:
                raise ValueError("Recorded manual controller changed")
        else:
            controller_copy.write_bytes(controller_source)
        runner.write_json(launcher / f"manual_{setting}.json", {
            "pid": os.getpid(), "stage": stage, "gpu_uuid": gpu["uuid"], "gpu_index": gpu["index"],
            "controller_sha256": runner.file_sha256(controller_copy), "controller_script": str(controller_copy),
            "started_at": runner.now(),
            "gpu_policy": "explicit_manual_sharing" if allow_shared_gpu else "idle_only",
            "worker_script": str(worker_script), "gpu_probe": gpu,
            "source_snapshot_sha256": protocol["source_snapshot_sha256"]})
        if allow_shared_gpu:
            print(f"Sharing GPU {gpu['index']}: {gpu['memory_free_mib']} MiB free at launch; "
                  "existing processes remain running.", flush=True)
        update_status(root, runner, protocol, setting, "running")
        process = None
        current_key = None
        try:
            for index, key in enumerate(pending, 1):
                selected_gpu(runner, gpu["uuid"], allow_shared_gpu, settle_seconds=20)
                current_key = key
                command = [protocol["python_bin"], str(worker_script),
                           "--run-root", str(root), "--worker", key, "--gpu", gpu["uuid"],
                           "--gpu-lock-fd", str(gpu_lock.fileno())]
                if allow_shared_gpu:
                    command.append("--allow-shared-gpu")
                else:
                    command.append("--wait-for-idle-gpu")
                log = launcher / (key.replace("/", "_") + ".log")
                with log.open("x") as stream:
                    process = subprocess.Popen(command, cwd=root / "source", stdout=stream,
                                               stderr=subprocess.STDOUT, start_new_session=True, pass_fds=held_fds,
                                               env={**os.environ, "MKL_THREADING_LAYER": "GNU"})
                    update_status(root, runner, protocol, setting, "running", key, {
                        "status": "running", "pid": process.pid, "process_start": runner.process_start(process.pid),
                        "worker_script": str(worker_script),
                        "gpu_policy": "explicit_manual_sharing" if allow_shared_gpu else "idle_only",
                        "gpu_uuid": gpu["uuid"], "gpu_index": gpu["index"], "started_at": runner.now()})
                    print(f"[{index}/{len(pending)}] {key} on GPU {gpu['index']} | {log}", flush=True)
                    code = process.wait()
                update_status(root, runner, protocol, setting, "running", key, {
                    "status": "completed" if code == 0 else "failed", "returncode": code,
                    "finished_at": runner.now()}, report=True)
                process = None
                current_key = None
            update_status(root, runner, protocol, setting, "finished", report=True)
        except BaseException:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            update_status(root, runner, protocol, setting, "interrupted", current_key,
                          {"status": "failed", "error": "Manual launcher interrupted", "finished_at": runner.now()},
                          report=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SETTINGS, required=True)
    parser.add_argument("--run-root", type=Path, default=Path(os.environ.get("RUN_ROOT", str(DEFAULT_ROOT))))
    parser.add_argument("--stage", choices=("seed0", "repeat"), default="seed0")
    parser.add_argument("--gpu-id", default=os.environ.get("GPU_ID"))
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="Explicitly allow resident processes on the selected GPU; default requires an idle card")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.run_root.resolve(strict=True)
    runner, protocol = load_runner(root)
    setting = SETTINGS[args.dataset]
    jobs = selected_jobs(runner, protocol, setting, args.stage)
    if args.dry_run:
        print(json.dumps({"dataset": args.dataset, "setting": setting, "stage": args.stage,
                          "training_runs": len(jobs), "gpu_id": args.gpu_id, "max_parallel": 1,
                          "gpu_policy": "explicit_manual_sharing" if args.allow_shared_gpu else "idle_only",
                          "run_root": str(root)}, indent=2))
        for job in jobs.values():
            print(shlex.join(runner.train_command(root, protocol, job)))
        return
    if args.gpu_id is None:
        parser.error("Set GPU_ID=<physical GPU index> or pass --gpu-id; no automatic GPU selection")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Manual launcher received signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    run_dataset(root, runner, protocol, setting, args.stage, args.gpu_id, args.allow_shared_gpu)


if __name__ == "__main__":
    main()
