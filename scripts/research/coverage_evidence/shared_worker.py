"""Explicit manual GPU sharing adapter for an unchanged frozen experiment worker."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def wait_for_idle_gpu(free_gpus, gpu_id, timeout_seconds=20, poll_seconds=1):
    """Allow utilization samples to settle, without relaxing the idle policy."""
    deadline = time.monotonic() + timeout_seconds
    announced = False
    while True:
        for gpu in free_gpus():
            if gpu_id in (str(gpu["index"]), gpu["uuid"]):
                return gpu
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"GPU {gpu_id} did not become idle within {timeout_seconds:g}s; "
                               "no fallback GPU is selected")
        if not announced:
            print(f"Rechecking GPU {gpu_id} for up to {timeout_seconds:g}s after task exit...", flush=True)
            announced = True
        time.sleep(min(poll_seconds, remaining))


def query_shared_gpu(gpu_id):
    """Resolve exactly one requested device; unknown/broken devices are rejected."""
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 6:
            continue
        index, uuid, total, used, free, utilization = (value.strip() for value in row)
        if gpu_id not in (index, uuid):
            continue
        try:
            index, total, used, free, utilization = map(int, (index, total, used, free, utilization))
        except ValueError:
            raise RuntimeError(f"GPU {gpu_id} reports unavailable status; refusing to use it") from None
        if (not uuid.startswith("GPU-") or index < 0 or total <= 0 or used < 0 or free <= 0
                or used + free > total or not 0 <= utilization <= 100):
            raise RuntimeError(f"GPU {gpu_id} reports invalid memory/status or no free memory")
        return {"index": index, "uuid": uuid, "memory_total_mib": total,
                "memory_used_mib": used, "memory_free_mib": free, "utilization_percent": utilization}
    raise RuntimeError(f"Requested GPU {gpu_id} was not found; no fallback GPU is selected")


def run_adapted_worker(root, runner, protocol, key, gpu, gpu_lock_fd=None, allow_shared_gpu=False):
    runner.check_protocol(protocol)
    runner.verify_snapshot(root, protocol)
    model = root / "runs" / key
    if model.exists():
        raise FileExistsError(f"Refusing to change existing run: {model}")
    original_query = runner.free_gpus
    probe = (query_shared_gpu(gpu) if allow_shared_gpu else
             wait_for_idle_gpu(original_query, gpu))
    resource_record = {
        "gpu_policy": "explicit_manual_sharing" if allow_shared_gpu else "idle_only",
        "gpu_probe": probe,
        "adapter_sha256": runner.file_sha256(Path(__file__)),
        "mkl_threading_layer": "GNU",
        "note": ("Resident GPU tasks are allowed by explicit user choice; no memory reservation is guaranteed."
                 if allow_shared_gpu else "Idle thresholds unchanged; admission retries for at most 20 seconds."),
    }
    original_threading = os.environ.get("MKL_THREADING_LAYER")
    # Adapt only the GPU admission check in this isolated worker process. The
    # frozen worker still owns commands, logs, records, environment and errors.
    # Query again inside it to avoid relying on a stale parent-process reading.
    runner.free_gpus = (lambda: [query_shared_gpu(probe["uuid"])]) if allow_shared_gpu else (
        lambda: [wait_for_idle_gpu(original_query, probe["uuid"])])
    os.environ["MKL_THREADING_LAYER"] = "GNU"
    try:
        runner.worker(root, protocol, key, probe["uuid"], gpu_lock_fd)
    finally:
        runner.free_gpus = original_query
        if original_threading is None:
            os.environ.pop("MKL_THREADING_LAYER", None)
        else:
            os.environ["MKL_THREADING_LAYER"] = original_threading
        record_path = model / "research_record.json"
        if record_path.is_file():
            record = json.loads(record_path.read_text())
            record["resource_override"] = resource_record
            runner.write_json(record_path, record)


def run_shared_worker(root, runner, protocol, key, gpu, gpu_lock_fd=None):
    return run_adapted_worker(root, runner, protocol, key, gpu, gpu_lock_fd, allow_shared_gpu=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--gpu-lock-fd", type=int, required=True)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--allow-shared-gpu", action="store_true")
    policy.add_argument("--wait-for-idle-gpu", action="store_true")
    args = parser.parse_args()
    root = args.run_root.resolve(strict=True)
    spec = importlib.util.spec_from_file_location(
        "frozen_coverage_runner", root / "source/scripts/research/coverage_evidence/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["python_bin"] != sys.executable:
        raise ValueError("Use the recorded Python environment")
    run_adapted_worker(root, runner, protocol, args.worker, args.gpu, args.gpu_lock_fd,
                       allow_shared_gpu=args.allow_shared_gpu)


if __name__ == "__main__":
    main()
