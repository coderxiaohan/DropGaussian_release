"""Fixed 135-run coverage experiment; CPU audit first, at most two idle GPUs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from utils.coverage_evidence import file_sha256, load_audit, validate_source_files

DATASETS = {
    "llff3": {"dataset": "llff", "n_views": 3,
              "scenes": "fern flower fortress horns leaves orchids room trex".split()},
    "mipnerf36012": {"dataset": "mipnerf360", "n_views": 12,
                    "scenes": "bicycle bonsai counter garden kitchen room stump".split()},
}
GROUPS = {"U": "balanced", "D": "depth_weighted", "C": "coverage"}
EVALUATION = {"iteration": 10000, "resolution": 8, "skip_train": True}
FIXED_PROTOCOL = {
    "schema_version": 1, "datasets": DATASETS, "groups": GROUPS, "seeds": [0, 1, 2],
    "selection_seed": 0, "iterations": 10000, "resolution": 8,
    "mvs_budget": 100000, "candidate_budget": 500000, "total_budget": 0,
    "coverage_pixels": 2.0, "depth_relative_scale": 0.02, "grid_pixels": 4,
    "max_parallel": 2, "bootstrap_replicates": 10000, "bootstrap_seed": 20261224,
    "primary_comparison": "C-D", "secondary_comparison": "C-U", "evaluation_protocol": EVALUATION,
}


def check_protocol(protocol):
    for field, expected in FIXED_PROTOCOL.items():
        if protocol.get(field) != expected:
            raise ValueError(f"Existing run changes fixed protocol field {field}")


def process_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def worker_alive(job, root):
    pid = job["pid"]
    start = process_start(pid)
    if start is None or start != job.get("process_start"):
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return str(root / "source/scripts/research/coverage_evidence/runner.py").encode() in command


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def jobs_for(protocol):
    jobs = {}
    for seed in protocol["seeds"]:
        for setting, config in protocol["datasets"].items():
            for scene_index, scene in enumerate(config["scenes"]):
                # Fixed rotation distributes method order; never depends on metrics.
                groups = list(GROUPS)
                offset = (scene_index + seed) % 3
                for group in groups[offset:] + groups[:offset]:
                    key = f"{setting}/{scene}/{group}/seed{seed}"
                    jobs[key] = {"setting": setting, "scene": scene, "group": group,
                                 "seed": seed, "status": "pending"}
    return jobs


def snapshot_sources(destination):
    paths = [REPO / "train.py", REPO / "render.py"]
    for directory in ("utils", "scene", "arguments", "gaussian_renderer", "lpipsPyTorch",
                      "scripts/research/coverage_evidence"):
        paths += sorted((REPO / directory).rglob("*.py"))
    paths += [REPO / "scripts/research/coverage_evidence/run.sh"]
    hashes = {}
    for path in paths:
        relative = path.relative_to(REPO)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = file_sha256(target)
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def verify_snapshot(root, protocol):
    for filename, expected in protocol["source_files"].items():
        if file_sha256(root / "source" / filename) != expected:
            raise ValueError(f"Frozen experiment source changed: {filename}")


def prepare_root(args):
    root = args.run_root.resolve()
    if root.exists():
        if not args.resume:
            raise ValueError("Run directory exists; use a fresh --run-root or explicit --resume")
        protocol = json.loads((root / "protocol.json").read_text())
        check_protocol(protocol)
        if protocol["python_bin"] != sys.executable:
            raise ValueError("Resume must use the original Python environment")
        verify_snapshot(root, protocol)
        return root, protocol
    if args.resume:
        raise ValueError("Cannot resume a missing run directory")
    root.mkdir(parents=True)
    hashes, digest = snapshot_sources(root / "source")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except subprocess.SubprocessError:
        commit = None
    protocol = {
        "schema_version": 1, "created_at": now(), "datasets": DATASETS, "groups": GROUPS,
        "seeds": [0, 1, 2], "selection_seed": 0, "iterations": 10000,
        "resolution": 8, "mvs_budget": 100000, "candidate_budget": 500000, "total_budget": 0,
        "coverage_pixels": 2.0, "depth_relative_scale": 0.02, "grid_pixels": 4,
        "max_parallel": 2, "bootstrap_replicates": 10000, "bootstrap_seed": 20261224,
        "primary_comparison": "C-D", "secondary_comparison": "C-U",
        "python_bin": sys.executable, "origin_repository": str(REPO), "origin_commit": commit,
        "source_files": hashes, "source_snapshot_sha256": digest,
        "data_roots": {"llff": str(args.llff_root.resolve()),
                       "mipnerf360": str(args.mipnerf360_root.resolve())},
        "evaluation_protocol": EVALUATION,
        "limits": ["fixed initialization selection seed 0", "LLFF3 and Mip-NeRF36012 only",
                   "base reconstruction camera provenance is unverified",
                   "training seeds do not vary initialization sampling",
                   "shared candidate eligibility already includes positive coverage score"],
    }
    write_json(root / "protocol.json", protocol)
    with (root / "environment.txt").open("w") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    return root, protocol


def train_command(root, protocol, job):
    config = DATASETS[job["setting"]]
    model = root / "runs" / job["setting"] / job["scene"] / job["group"] / f"seed{job['seed']}"
    audit = root / "audit" / job["setting"] / job["scene"] / "audit.json"
    source = Path(protocol["data_roots"][config["dataset"]]) / job["scene"]
    return [protocol["python_bin"], str(root / "source/train.py"),
            "-s", str(source), "-m", str(model), "--dataset_name", config["dataset"],
            "--eval", "-r", "8", "--n_views", str(config["n_views"]),
            "--iterations", "10000", "--test_iterations", "500", "1000", "2000", "4000", "7000", "10000",
            "--save_iterations", "10000", "--seed", str(job["seed"]), "--port", "0",
            "--densification_method", "gdr", "--init_mode", "mvs_anywhere",
            "--mvs_init_strategy", "replace", "--mvs_complement_mode", GROUPS[job["group"]],
            "--mvs_complement_total_points", "0", "--mvs_complement_max_points", "100000",
            "--mvs_complement_candidate_points", "500000", "--mvs_complement_coverage_pixels", "2.0",
            "--mvs_complement_depth_scale", "0.02", "--coverage_evidence_audit", str(audit)]


def render_command(root, protocol, model):
    return [protocol["python_bin"], str(root / "source/render.py"), "-m", str(model),
            "-r", "8", "--iteration", "10000", "--skip_train"]


def ensure_audits(root, protocol):
    for setting, config in DATASETS.items():
        for scene in config["scenes"]:
            directory = root / "audit" / setting / scene
            audit_file = directory / "audit.json"
            if directory.exists():
                audit = load_audit(audit_file)  # incomplete audits cannot be silently overwritten
                validate_source_files(audit)
                continue
            source = Path(protocol["data_roots"][config["dataset"]]) / scene
            command = [protocol["python_bin"], str(root / "source/scripts/research/coverage_evidence/audit.py"),
                       "--source-path", str(source), "--dataset", config["dataset"],
                       "--n-views", str(config["n_views"]), "--output-dir", str(directory)]
            print(f"Auditing {setting}/{scene}", flush=True)
            status_path = root / "_launcher/status.json"
            status = json.loads(status_path.read_text())
            status.update(state="auditing", current_audit=f"{setting}/{scene}", updated_at=now())
            write_json(status_path, status)
            logs = root / "_launcher/audit_logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / f"{setting}_{scene}.log").open("x") as stream:
                subprocess.run(command, cwd=root / "source", stdout=stream, stderr=subprocess.STDOUT, check=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg"})
            load_audit(audit_file)


def free_gpus():
    """A zero-utilization device with a resident compute process is NOT free."""
    gpu_output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    app_output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"], text=True)
    occupied = {line.strip() for line in app_output.splitlines() if line.strip()}
    available = []
    for row in csv.reader(gpu_output.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            continue
        index, uuid, memory, utilization = (v.strip() for v in row)
        try:
            idle = int(memory) <= 1024 and int(utilization) <= 10
        except ValueError:
            idle = False  # unknown/N/A is never treated as an idle GPU
        if idle and uuid not in occupied:
            available.append({"index": int(index), "uuid": uuid})
    return available


def summarize(root, protocol):
    subprocess.run([protocol["python_bin"], str(root / "source/scripts/research/coverage_evidence/summarize.py"),
                    "--run-root", str(root)], cwd=root / "source", check=True)


def worker(root, protocol, key, gpu, gpu_lock_fd=None):
    job = jobs_for(protocol)[key]
    verify_snapshot(root, protocol)
    if gpu not in {row["uuid"] for row in free_gpus()}:
        raise RuntimeError("Selected GPU became occupied before training; refusing to share it")
    model = root / "runs" / key
    model.mkdir(parents=True, exist_ok=False)
    audit_path = root / "audit" / job["setting"] / job["scene"] / "audit.json"
    audit = load_audit(audit_path)
    record = {"created_at": now(), "group": job["group"], "training_seed": job["seed"],
              "selection_seed": 0, "audit_path": str(audit_path), "audit_sha256": file_sha256(audit_path),
              "initialization_seconds": audit["groups"][job["group"]]["initialization_seconds"],
              "source_snapshot_sha256": protocol["source_snapshot_sha256"],
              "evaluation_protocol": EVALUATION, "gpu_uuid": gpu,
              "train_command": train_command(root, protocol, job), "status": "running"}
    write_json(model / "research_record.json", record)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu,
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    started = time.perf_counter()
    try:
        for name, command in (("train", record["train_command"]), ("render", render_command(root, protocol, model))):
            with (model / f"{name}.log").open("x") as stream:
                subprocess.run(command, cwd=root / "source", env=environment,
                               stdout=stream, stderr=subprocess.STDOUT, check=True,
                               pass_fds=(() if gpu_lock_fd is None else (gpu_lock_fd,)))
        if not (model / "metrics_10000.txt").is_file():
            raise RuntimeError("Rendering did not produce final metrics")
        record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record.update(finished_at=now(), pipeline_seconds=time.perf_counter() - started)
        write_json(model / "research_record.json", record)


def schedule(root, protocol, stage):
    path = root / "_launcher/status.json"
    status = json.loads(path.read_text()) if path.exists() else {"jobs": jobs_for(protocol), "created_at": now()}
    for key, job in status["jobs"].items():
        if job["status"] == "running":
            if worker_alive(job, root):
                raise RuntimeError("A previous worker is still active; refusing duplicate launch")
            record_path = root / "runs" / key / "research_record.json"
            record = json.loads(record_path.read_text()) if record_path.exists() else {}
            if record.get("status") == "completed":
                job.update(status="completed", recovered_from_record=True)
            else:
                job.update(status="failed", error="Previous launcher/worker interrupted")
    active = {}
    target_seeds = [0] if stage == "seed0" else ([1, 2] if stage == "repeat" else [0, 1, 2])
    if stage == "repeat" and any(j["seed"] == 0 and j["status"] == "pending" for j in status["jobs"].values()):
        raise ValueError("Run the seed0 stage before the repeat stage")
    status.update(stage=stage, launcher_pid=os.getpid(), state="running")
    last_wait_message = 0

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Launcher received signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while True:
            finished = []
            for key, entry in active.items():
                process, stream, lock = entry
                code = process.poll()
                if code is not None:
                    stream.close()
                    lock.close()
                    status["jobs"][key].update(status="completed" if code == 0 else "failed",
                                              returncode=code, finished_at=now())
                    finished.append(key)
            for key in finished:
                del active[key]
            if finished:
                write_json(path, status)
                summarize(root, protocol)
            pending = [(key, status["jobs"][key]) for key in jobs_for(protocol)
                       if status["jobs"][key]["seed"] in target_seeds
                       and status["jobs"][key]["status"] == "pending"]
            if not pending and not active:
                break
            # All seed0 jobs finish (success or explicit failure) before seeds1/2.
            if any(j["seed"] == 0 and j["status"] in ("pending", "running") for j in status["jobs"].values()):
                pending = [(key, job) for key, job in pending if job["seed"] == 0]
            occupied = {status["jobs"][key]["gpu_uuid"] for key in active}
            try:
                available = [gpu for gpu in free_gpus() if gpu["uuid"] not in occupied]
                status.pop("gpu_query_error", None)
            except (OSError, subprocess.SubprocessError) as error:
                available = []
                status["gpu_query_error"] = str(error)
            for gpu in available:
                if len(active) >= 2 or not pending:
                    break
                lock = open(f"/tmp/coverage-evidence-{os.getuid()}-{gpu['uuid']}.lock", "a+")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                key, job = pending.pop(0)
                log = root / "_launcher" / (key.replace("/", "_") + ".log")
                stream = log.open("x")
                command = [protocol["python_bin"], str(root / "source/scripts/research/coverage_evidence/runner.py"),
                           "--run-root", str(root), "--worker", key, "--gpu", gpu["uuid"],
                           "--gpu-lock-fd", str(lock.fileno())]
                process = subprocess.Popen(command, cwd=root / "source", stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True,
                                           pass_fds=(lock.fileno(),))
                job.update(status="running", pid=process.pid, process_start=process_start(process.pid),
                           gpu_uuid=gpu["uuid"], gpu_index=gpu["index"], started_at=now())
                active[key] = (process, stream, lock)
                print(f"Started {key} on GPU {gpu['index']} (PID {process.pid})", flush=True)
            status.update(updated_at=now(), state="running" if active else "waiting_for_idle_gpu")
            write_json(path, status)
            if not active and time.monotonic() - last_wait_message > 300:
                print("Waiting for a GPU with no compute processes, <=1GiB used and <=10% utilization.", flush=True)
                last_wait_message = time.monotonic()
            time.sleep(30)
        status.update(state="finished", finished_at=now())
    except BaseException:
        status.update(state="interrupted", updated_at=now())
        for key, (process, stream, lock) in active.items():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)  # only children of this launcher
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            stream.close()
            lock.close()
            status["jobs"][key].update(status="failed", error="Launcher interrupted", finished_at=now())
        raise
    finally:
        write_json(path, status)
        summarize(root, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "seed0", "repeat", "all"), default="audit")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--llff-root", type=Path, default=Path("/home/wuxiaohan/wxh/data/nerf_llff_data"))
    parser.add_argument("--mipnerf360-root", type=Path, default=Path("/home/wuxiaohan/wxh/data/mipnerf360"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--gpu", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_root is None:
        args.run_root = REPO / "output/coverage_evidence" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if args.worker:
        root = args.run_root.resolve()
        worker(root, json.loads((root / "protocol.json").read_text()), args.worker, args.gpu, args.gpu_lock_fd)
        return
    if args.dry_run:
        if args.resume:
            protocol = json.loads((args.run_root / "protocol.json").read_text())
            check_protocol(protocol)
        else:
            protocol = {"datasets": DATASETS, "groups": GROUPS, "seeds": [0, 1, 2], "python_bin": sys.executable,
                        "data_roots": {"llff": str(args.llff_root.resolve()), "mipnerf360": str(args.mipnerf360_root.resolve())}}
        jobs = jobs_for(protocol)
        seeds = [0] if args.stage == "seed0" else ([1, 2] if args.stage == "repeat" else [0, 1, 2])
        print(json.dumps({"run_root": str(args.run_root), "stage": args.stage, "audits": 15,
                          "training_runs": 0 if args.stage == "audit" else sum(j["seed"] in seeds for j in jobs.values()),
                          "total_planned_runs": 135, "max_parallel": 2}, indent=2))
        if args.stage != "audit":
            for job in jobs.values():
                if job["seed"] in seeds:
                    print(shlex.join(train_command(args.run_root.resolve(), protocol, job)))
        return
    root, protocol = prepare_root(args)
    launcher = root / "_launcher"
    launcher.mkdir(exist_ok=True)
    with (launcher / "lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = launcher / "status.json"
        if not status_path.exists():
            write_json(status_path, {"state": "auditing", "created_at": now(), "jobs": jobs_for(protocol)})
        try:
            ensure_audits(root, protocol)
        except BaseException as error:
            status = json.loads(status_path.read_text())
            status.update(state="audit_failed", error=str(error), updated_at=now())
            write_json(status_path, status)
            summarize(root, protocol)
            raise
        summarize(root, protocol)
        if args.stage != "audit":
            schedule(root, protocol, args.stage)
        else:
            status = json.loads(status_path.read_text())
            status.update(state="audit_complete", updated_at=now())
            write_json(status_path, status)


if __name__ == "__main__":
    main()
