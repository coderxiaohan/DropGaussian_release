#!/usr/bin/env python3
"""Retry evaluation of completed coverage-study models; never restart training."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time


_spec = importlib.util.spec_from_file_location("coverage_repair_manual", Path(__file__).with_name("manual.py"))
manual = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(manual)


def recoverable(root, runner, protocol, key, job):
    """Only repair failed evaluation after a complete, correctly identified run."""
    if job.get("status") != "failed":
        return None, "job is not failed"
    model = root / "runs" / key
    files = {name: model / name for name in
             ("manifest.json", "research_record.json", "point_cloud/iteration_10000/point_cloud.ply")}
    if not model.resolve().is_relative_to((root / "runs").resolve()):
        return None, "model path escapes run directory"
    for path in files.values():
        if not path.is_file() or not path.resolve().is_relative_to(model.resolve()):
            return None, "completed model or metadata missing/unsafe"
    try:
        manifest = json.loads(files["manifest.json"].read_text())
        record = json.loads(files["research_record.json"].read_text())
        evidence = manifest.get("coverage_evidence", {})
        audit_path = root / "audit" / job["setting"] / job["scene"] / "audit.json"
        valid = (manifest.get("status") == "completed"
                 and manifest.get("completed_iterations") == 10000
                 and manifest.get("iterations") == 10000
                 and record.get("status") == "failed"
                 and record.get("source_snapshot_sha256") == protocol["source_snapshot_sha256"]
                 and record.get("evaluation_protocol") == runner.EVALUATION
                 and record.get("train_command") == runner.train_command(root, protocol, job)
                 and record.get("group") == job["group"]
                 and record.get("training_seed") == job["seed"]
                 and evidence.get("group") == job["group"]
                 and evidence.get("audit_sha256") == record.get("audit_sha256")
                 and record.get("audit_path") == str(audit_path)
                 and record.get("audit_sha256") == runner.file_sha256(audit_path))
        if not valid:
            return None, "training incomplete or experiment identity mismatch"
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None, "unreadable or invalid metadata"
    return record, None


def valid_metrics(path):
    values = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"(PSNR|SSIM|LPIPS)\s*:\s*(\S+)\s*", line.strip())
        if match:
            if match[1] in values:
                raise ValueError("Duplicate evaluation metric")
            values[match[1]] = float(match[2])
    if set(values) != {"PSNR", "SSIM", "LPIPS"} or not all(map(math.isfinite, values.values())):
        raise ValueError("Evaluation must produce finite PSNR, SSIM and LPIPS")
    return values


def stop_owned(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def repair_one(root, runner, protocol, setting, key, record, gpu, held_fds):
    model = root / "runs" / key
    # Re-evaluation must still use the audited image/camera/source bytes.
    audit_path = root / "audit" / setting / key.split("/")[1] / "audit.json"
    if runner.file_sha256(audit_path) != record["audit_sha256"]:
        raise ValueError("Audit changed before render recovery")
    runner.validate_source_files(runner.load_audit(audit_path))
    history_parent = model / "recovery_history"
    history_parent.mkdir(exist_ok=True)
    if history_parent.is_symlink():
        raise ValueError("Recovery history must not be a symlink")
    history = Path(tempfile.mkdtemp(prefix="render_", dir=history_parent))
    # Preserve every old small artifact before creating a new evaluation attempt.
    for name in ("research_record.json", "render.log", "metrics_10000.txt"):
        path = model / name
        if path.exists():
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unsafe recovery artifact: {path}")
            shutil.copy2(path, history / name)
    metric_path = model / "metrics_10000.txt"
    if metric_path.exists():
        metric_path.unlink()
    command = runner.render_command(root, protocol, model)
    recovery = {"started_at": runner.now(), "kind": "render_only", "previous_error": record.get("error"),
                "history_path": str(history.relative_to(root)), "render_command": command,
                "gpu_uuid": gpu["uuid"], "MKL_THREADING_LAYER": "GNU",
                "previous_pipeline_seconds": record.get("pipeline_seconds"),
                "controller_sha256": runner.file_sha256(Path(__file__))}
    record = dict(record)
    record["render_recoveries"] = [*record.get("render_recoveries", []), recovery]
    record.update(status="running")
    runner.write_json(model / "research_record.json", record)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu["uuid"], "MKL_THREADING_LAYER": "GNU",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    process = None
    started = time.perf_counter()
    failure = None
    try:
        with (model / "render.log").open("w") as stream:
            process = subprocess.Popen(command, cwd=root / "source", env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True, pass_fds=held_fds)
            manual.update_status(root, runner, protocol, setting, "repairing_render", key, {
                "status": "running", "pid": process.pid, "process_start": runner.process_start(process.pid),
                "gpu_uuid": gpu["uuid"], "gpu_index": gpu["index"],
                "worker_script": str(root / "source/render.py"), "render_recovery": str(history.relative_to(root))})
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
        recovery["metrics"] = valid_metrics(metric_path)
        record.update(status="completed")
        record.pop("error", None)
    except BaseException as error:
        stop_owned(process)
        record.update(status="failed", error=str(error))
        recovery["error"] = str(error)
        failure = error
    finally:
        recovery.update(finished_at=runner.now(), render_seconds=time.perf_counter() - started,
                        status=record["status"])
        prior = recovery["previous_pipeline_seconds"]
        if isinstance(prior, (int, float)) and math.isfinite(prior):
            record["pipeline_seconds"] = prior + recovery["render_seconds"]
        record["finished_at"] = recovery["finished_at"]
        runner.write_json(model / "research_record.json", record)
        manual.update_status(root, runner, protocol, setting, "repairing_render", key, {
            "status": record["status"], "finished_at": record["finished_at"],
            "returncode": 0 if record["status"] == "completed" else 1,
            "error": record.get("error"), "render_recovery": str(history.relative_to(root))}, report=True)
    if failure is not None and not isinstance(failure, Exception):
        raise failure
    return record["status"] == "completed"


def repair_dataset(root, runner, protocol, setting, gpu_id, dry_run=False):
    launcher = root / "_launcher"
    with ExitStack() as stack:
        root_lock = stack.enter_context(manual.lock_file(launcher / "lock", shared=True))
        dataset_lock = stack.enter_context(manual.lock_file(launcher / f"manual_{setting}.lock"))
        with manual.lock_file(launcher / "manual_status.lock", blocking=True):
            status = json.loads((launcher / "status.json").read_text())
        candidates = []
        for key, job in runner.jobs_for(protocol).items():
            if job["setting"] != setting or status["jobs"][key]["status"] != "failed":
                continue
            record, reason = recoverable(root, runner, protocol, key, {**job, "status": "failed"})
            if record is None:
                print(f"SKIP {key}: {reason}", flush=True)
            else:
                candidates.append((key, record))
        print(f"Recoverable render-only tasks: {len(candidates)}", flush=True)
        if dry_run or not candidates:
            for key, _ in candidates:
                print(key, flush=True)
            return
        gpu = manual.selected_gpu(runner, gpu_id)
        gpu_lock = stack.enter_context(manual.lock_file(Path(f"/tmp/coverage-evidence-{os.getuid()}-{gpu['uuid']}.lock")))
        held_fds = (root_lock.fileno(), dataset_lock.fileno(), gpu_lock.fileno())
        for index, (key, record) in enumerate(candidates, 1):
            manual.selected_gpu(runner, gpu["uuid"], settle_seconds=20)
            print(f"[{index}/{len(candidates)}] Render-only recovery {key} on GPU {gpu['index']}", flush=True)
            repair_one(root, runner, protocol, setting, key, record, gpu, held_fds)
        manual.update_status(root, runner, protocol, setting, "repair_finished", report=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=manual.SETTINGS, required=True)
    parser.add_argument("--run-root", type=Path, default=Path(os.environ.get("RUN_ROOT", str(manual.DEFAULT_ROOT))))
    parser.add_argument("--gpu-id", default=os.environ.get("GPU_ID"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu_id is None and not args.dry_run:
        parser.error("Set GPU_ID=<physical GPU index> or pass --gpu-id")
    root = args.run_root.resolve(strict=True)
    runner, protocol = manual.load_runner(root)

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Render recovery received signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    repair_dataset(root, runner, protocol, manual.SETTINGS[args.dataset], args.gpu_id, args.dry_run)


if __name__ == "__main__":
    main()
