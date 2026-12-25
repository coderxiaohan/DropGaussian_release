#!/usr/bin/env python3
"""Summarize the fixed, paired coverage-selection study without selecting scenes.

The independent unit in the interval calculation is a scene, with its three
training seeds averaged first. The two datasets always receive equal weight.
An incomplete or inconsistent study can produce descriptive tables, never an
acceptance verdict. Only files below the explicitly supplied run root are read
as experiment results; historical main-method summaries are not included.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np


DATASETS = {
    "llff3": {"dataset": "llff", "n_views": 3,
              "scenes": ["fern", "flower", "fortress", "horns", "leaves", "orchids", "room", "trex"]},
    "mipnerf36012": {"dataset": "mipnerf360", "n_views": 12,
                     "scenes": ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]},
}
GROUPS = {"U": "balanced", "D": "depth_weighted", "C": "coverage"}
SEEDS = [0, 1, 2]
METRICS = ("psnr", "ssim", "lpips")
MEASUREMENTS = METRICS + ("initial_point_count", "gaussian_count", "initialization_seconds", "training_time")
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261224
METRIC_PATTERN = re.compile(r"^(PSNR|SSIM|LPIPS)\s*:\s*(\S+)\s*$")
RUN_FIELDS = ["setting", "dataset", "scene", "group", "mode", "seed", "status", "job_status", "error",
              *MEASUREMENTS, "run_path", "source_snapshot_sha256", "audit_sha256"]
SCENE_FIELDS = ["setting", "dataset", "scene", "seed_count",
                *[f"{group}_{name}" for group in GROUPS for name in MEASUREMENTS],
                *[f"C_minus_{group}_{name}" for group in ("D", "U") for name in MEASUREMENTS]]
SUMMARY_FIELDS = ["setting", "dataset", "group", "scene_count", "expected_scene_count", "complete", *MEASUREMENTS]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(value, name):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             f"invalid or missing {name}")
    return value


def _number(value, name, *, integer=False, positive=False):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
             f"non-finite or missing {name}")
    _require(value > 0 if positive else value >= 0, f"invalid {name}")
    if integer:
        _require(isinstance(value, int), f"integer required: {name}")
    return value


def validate_protocol(protocol):
    """Reject altered scene/seed matrices rather than silently changing a study."""
    _require(protocol.get("groups") == GROUPS, "protocol groups must be U=balanced, D=depth_weighted, C=coverage")
    _require(protocol.get("seeds") == SEEDS, "protocol seeds must be [0, 1, 2]")
    _require(protocol.get("iterations") == 10000, "protocol iterations must be 10000")
    datasets = protocol.get("datasets", {})
    _require(set(datasets) == set(DATASETS), "protocol requires exactly llff3 and mipnerf36012")
    for setting, expected in DATASETS.items():
        actual = datasets[setting]
        _require(actual.get("dataset") == expected["dataset"] and actual.get("n_views") == expected["n_views"],
                 f"dataset/view mismatch: {setting}")
        scenes = actual.get("scenes", [])
        _require(isinstance(scenes, list) and len(scenes) == len(expected["scenes"])
                 and set(scenes) == set(expected["scenes"]), f"missing, duplicate or unexpected scenes: {setting}")
    if "selection_seed" in protocol:
        _require(protocol["selection_seed"] == 0, "selection_seed must be 0")
    if "source_snapshot_sha256" in protocol:
        _hash(protocol["source_snapshot_sha256"], "protocol source snapshot")
    fixed = {"resolution": 8, "mvs_budget": 100000, "candidate_budget": 500000, "total_budget": 0,
             "coverage_pixels": 2.0, "depth_relative_scale": .02, "grid_pixels": 4, "max_parallel": 2,
             "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
             "primary_comparison": "C-D", "secondary_comparison": "C-U",
             "evaluation_protocol": {"iteration": 10000, "resolution": 8, "skip_train": True}}
    for key, expected in fixed.items():
        if key in protocol:
            _require(protocol[key] == expected, f"fixed protocol {key} mismatch")


def parse_metrics(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = METRIC_PATTERN.fullmatch(line.strip())
        if match:
            name = match[1].lower()
            _require(name not in result, f"duplicate metric: {name}")
            result[name] = float(match[2])
    _require(set(result) == set(METRICS), "metrics must contain PSNR, SSIM and LPIPS")
    _require(all(math.isfinite(value) for value in result.values()), "non-finite metrics")
    return result


def _contained(root, path):
    resolved = Path(path).resolve()
    _require(resolved.is_relative_to(root), f"result path escapes run root: {path}")
    return resolved


def _audit(root, setting, scene):
    path = _contained(root, root / "audit" / setting / scene / "audit.json")
    audit = _json(path)
    expected = DATASETS[setting]
    _require(audit.get("dataset") == expected["dataset"] and audit.get("n_views") == expected["n_views"]
             and audit.get("scene") == scene, "audit dataset/scene/view mismatch")
    _require(audit.get("selection_seed") == 0, "audit selection_seed must be 0")
    for key, required in (("total_budget", 0), ("candidate_limit", 500000), ("added_point_limit", 100000),
                          ("coverage_pixels", 2.0), ("depth_relative_scale", .02)):
        if key in audit:
            _require(audit[key] == required, f"fixed audit {key} mismatch")
    base_count = _number(audit.get("base_count"), "audit base_count", integer=True, positive=True)
    candidate_count = _number(audit.get("candidate_count"), "audit candidate_count", integer=True, positive=True)
    eligible_count = _number(audit.get("eligible_count"), "audit eligible_count", integer=True, positive=True)
    selected_count = _number(audit.get("selected_count"), "audit selected_count", integer=True, positive=True)
    _require(eligible_count <= candidate_count <= 500000, "audit candidate count exceeds bounds")
    _require(selected_count == min(100000, eligible_count), "audit actual K differs from min(100000, eligible_count)")
    _hash(audit.get("base_initialization_sha256"), "audit base hash")
    _hash(audit.get("candidate_sha256"), "audit candidate hash")
    train_names = audit.get("train_camera_names")
    test_names = audit.get("test_camera_names")
    _require(isinstance(train_names, list) and len(train_names) == expected["n_views"]
             and all(isinstance(name, str) and name for name in train_names)
             and len(set(train_names)) == len(train_names), "invalid audit training cameras")
    _require(isinstance(test_names, list) and len(test_names) > 0
             and all(isinstance(name, str) and name for name in test_names)
             and len(set(test_names)) == len(test_names)
             and not set(train_names).intersection(test_names), "invalid audit test cameras")
    _require(isinstance(audit.get("source_path"), str) and bool(audit["source_path"]), "audit source_path missing")
    _require(set(audit.get("groups", {})) == set(GROUPS), "audit groups differ from protocol")
    for group, mode in GROUPS.items():
        entry = audit["groups"][group]
        _require(entry.get("mode") == mode, "audit group/mode mismatch")
        _require(entry.get("initial_point_count") == base_count + selected_count, "audit group initial count differs")
        _hash(entry.get("selected_indices_sha256"), "audit selected index hash")
        _hash(entry.get("output_sha256"), "audit output hash")
        _number(entry.get("initialization_seconds"), "audit initialization_seconds")
    return path, audit


def _validated_run(root, row, protocol, audit_path, audit):
    run = Path(row["run_path"])
    manifest = _json(_contained(root, run / "manifest.json"))
    record = _json(_contained(root, run / "research_record.json"))
    _require(manifest.get("status") == "completed", "training manifest not completed")
    _require(record.get("status") == "completed", "research pipeline not completed")
    for key, expected in (("group", row["group"]), ("training_seed", row["seed"]), ("selection_seed", 0)):
        if key in record:
            _require(record[key] == expected, f"research record {key} mismatch")
    _require(manifest.get("densification_method") == "gdr"
             and manifest.get("densification_and_pruning") == "gdr_with_original_pruning"
             and "final_pruning" in manifest and manifest["final_pruning"] is None
             and not {"density_control", "fastgs_pruning"}.intersection(manifest), "GDR/original pruning protocol mismatch")
    _require(manifest.get("metricboost_mode") == "dropgaussian" and manifest.get("init_mode") == "mvs_anywhere",
             "DropGaussian/MVS protocol mismatch")
    for key, value in (("seed", row["seed"]), ("mask_seed", row["seed"]), ("scene", row["scene"]),
                       ("n_views", DATASETS[row["setting"]]["n_views"]), ("iterations", 10000), ("completed_iterations", 10000)):
        _require(manifest.get(key) == value, f"manifest {key} mismatch")
    evidence = manifest.get("coverage_evidence", {})
    group = audit["groups"][row["group"]]
    _require(evidence.get("group") == row["group"] and evidence.get("selection_seed") == 0,
             "coverage_evidence group/selection_seed mismatch")
    recorded_path = Path(evidence.get("audit_path", ""))
    if not recorded_path.is_absolute():
        recorded_path = root / recorded_path
    _require(_contained(root, recorded_path) == audit_path, "coverage_evidence audit path mismatch")
    audit_hash = _sha256(audit_path)
    _require(evidence.get("audit_sha256") == audit_hash == record.get("audit_sha256"), "audit hash mismatch")
    for name in ("base_initialization_sha256", "candidate_sha256"):
        _require(evidence.get(name) == audit[name], f"evidence {name} mismatch")
    for name in ("selected_indices_sha256", "output_sha256"):
        _require(evidence.get(name) == group[name], f"evidence {name} mismatch")
    training_protocol = manifest.get("protocol", {})
    for key, expected in (("dataset_name", row["dataset"]), ("source_path", audit["source_path"]),
                          ("n_views", audit["n_views"]), ("seed", row["seed"]), ("iterations", 10000),
                          ("train_camera_names", audit["train_camera_names"]), ("test_camera_names", audit["test_camera_names"]),
                          ("base_initialization_sha256", audit["base_initialization_sha256"]), ("resolution", 8),
                          ("white_background", False), ("rand_pcd", False)):
        _require(training_protocol.get(key) == expected, f"training protocol {key} mismatch")
    initial = audit["base_count"] + audit["selected_count"]
    _require(manifest.get("initial_point_count") == initial, "actual initial point count mismatch")
    complement = manifest.get("initialization_source", {}).get("complement_initialization", {})
    for key, expected in (("effective_mode", row["mode"]), ("total_budget", 0),
                          ("selected_base_count", audit["base_count"]), ("selected_mvs_count", audit["selected_count"]),
                          ("output_point_count", initial), ("complete_base_preserved", True),
                          ("candidate_sha256", audit["candidate_sha256"])):
        _require(complement.get(key) == expected, f"complement {key} mismatch")
    snapshot = _hash(record.get("source_snapshot_sha256"), "source snapshot")
    if "source_snapshot_sha256" in protocol:
        _require(snapshot == protocol["source_snapshot_sha256"], "source snapshot differs from protocol")
    _require(record.get("evaluation_protocol") == {"iteration": 10000, "resolution": 8, "skip_train": True},
             "evaluation protocol mismatch")
    if "model_path" in manifest:
        _require(Path(manifest["model_path"]).resolve() == run.resolve(), "manifest model_path mismatch")
    initialization = _number(evidence.get("initialization_seconds"), "initialization_seconds")
    _require(initialization == group["initialization_seconds"], "initialization timing differs from CPU audit")
    if "initialization_seconds" in record:
        _require(record["initialization_seconds"] == initialization, "initialization timing mismatch")
    result = {
        **parse_metrics(_contained(root, run / "metrics_10000.txt")), "initial_point_count": initial,
        "gaussian_count": _number(manifest.get("gaussian_count"), "gaussian_count", integer=True, positive=True),
        "training_time": _number(manifest.get("training_time"), "training_time", positive=True),
        "initialization_seconds": initialization, "source_snapshot_sha256": snapshot, "audit_sha256": audit_hash,
    }
    return result


def collect(run_root):
    root = Path(run_root).resolve()
    _require(root.is_dir(), f"run root does not exist: {root}")
    protocol = _json(_contained(root, root / "protocol.json"))
    global_errors = []
    try:
        validate_protocol(protocol)
    except (ValueError, TypeError, KeyError) as error:
        global_errors.append(str(error))
    jobs = {}
    status_path = root / "_launcher" / "status.json"
    if status_path.is_file():
        try:
            jobs = _json(_contained(root, status_path)).get("jobs", {})
            _require(isinstance(jobs, dict), "launcher jobs must be an object keyed by setting/scene/group/seedN")
        except (ValueError, TypeError) as error:
            jobs = {}
            global_errors.append(str(error))
    rows, expected_paths, real_paths = [], set(), set()
    for setting, dataset in DATASETS.items():
        for scene in dataset["scenes"]:
            try:
                audit_path, audit = _audit(root, setting, scene)
                audit_error = None
            except (OSError, ValueError, KeyError, TypeError) as error:
                audit_path, audit, audit_error = None, None, str(error)
            for group, mode in GROUPS.items():
                for seed in SEEDS:
                    key = f"{setting}/{scene}/{group}/seed{seed}"
                    run = root / "runs" / key
                    expected_paths.add(run / "manifest.json")
                    job = jobs.get(key, {})
                    job_status = job.get("status", "") if isinstance(job, dict) else str(job)
                    row = {"setting": setting, "dataset": dataset["dataset"], "scene": scene, "group": group,
                           "mode": mode, "seed": seed, "run_path": str(run), "job_status": job_status,
                           "status": "missing", "error": ""}
                    rows.append(row)
                    if job_status in {"failed", "cancelled", "canceled", "interrupted"}:
                        row.update(status="failed", error=str(job.get("error", job.get("reason", job_status))) if isinstance(job, dict) else job_status)
                        continue
                    try:
                        resolved = _contained(root, run)
                        _require(resolved not in real_paths, "duplicate run path through symlink")
                        real_paths.add(resolved)
                        required = [run / name for name in ("manifest.json", "metrics_10000.txt", "research_record.json")]
                        missing = [path.name for path in required if not path.is_file()]
                        if missing:
                            row.update(status=job_status if job_status in {"pending", "running"} else "missing",
                                       error="missing: " + ", ".join(missing))
                            continue
                        if job_status and job_status != "completed":
                            row.update(status=job_status if job_status in {"pending", "running"} else "invalid",
                                       error="launcher has not completed train/render/evaluation")
                            continue
                        if audit_error:
                            raise ValueError("audit invalid: " + audit_error)
                        row.update(_validated_run(root, row, protocol, audit_path, audit), status="completed")
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        row.update(status="invalid", error=str(error))
    for path in sorted((root / "runs").glob("**/manifest.json")):
        if path not in expected_paths:
            global_errors.append(f"unexpected or duplicate run: {path.relative_to(root)}")
    expected_keys = {f"{row['setting']}/{row['scene']}/{row['group']}/seed{row['seed']}" for row in rows}
    for key in sorted(set(jobs) - expected_keys):
        global_errors.append(f"unexpected launcher job: {key}")
    snapshot_hashes = {row["source_snapshot_sha256"] for row in rows if row["status"] == "completed"}
    if len(snapshot_hashes) > 1:
        global_errors.append("completed runs mix source snapshot hashes")
    return protocol, rows, global_errors


def paired_scene_means(rows):
    by_key = {(row["setting"], row["scene"], row["group"], row["seed"]): row
              for row in rows if row["status"] == "completed"}
    result = []
    for setting, dataset in DATASETS.items():
        for scene in dataset["scenes"]:
            if not all((setting, scene, group, seed) in by_key for group in GROUPS for seed in SEEDS):
                continue
            entry = {"setting": setting, "dataset": dataset["dataset"], "scene": scene, "seed_count": len(SEEDS)}
            for group in GROUPS:
                for name in MEASUREMENTS:
                    entry[f"{group}_{name}"] = mean(by_key[setting, scene, group, seed][name] for seed in SEEDS)
            for group in ("D", "U"):
                for name in MEASUREMENTS:
                    entry[f"C_minus_{group}_{name}"] = entry[f"C_{name}"] - entry[f"{group}_{name}"]
            result.append(entry)
    return result


def dataset_means(scene_rows):
    result = []
    for setting, dataset in DATASETS.items():
        selected = [row for row in scene_rows if row["setting"] == setting]
        for group in GROUPS:
            row = {"setting": setting, "dataset": dataset["dataset"], "group": group,
                   "scene_count": len(selected), "expected_scene_count": len(dataset["scenes"]),
                   "complete": len(selected) == len(dataset["scenes"])}
            row.update({name: mean(item[f"{group}_{name}"] for item in selected) if selected else None
                        for name in MEASUREMENTS})
            result.append(row)
    return result


def stratified_scene_bootstrap(scene_rows):
    """Resample scene means within each dataset, then average datasets equally."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.zeros(BOOTSTRAP_REPLICATES, dtype=np.float64)
    observed = []
    for setting in DATASETS:
        deltas = np.array([row["C_minus_D_psnr"] for row in scene_rows if row["setting"] == setting], dtype=np.float64)
        _require(len(deltas) == len(DATASETS[setting]["scenes"]), "bootstrap requires every planned scene")
        indices = rng.integers(0, len(deltas), size=(BOOTSTRAP_REPLICATES, len(deltas)))
        samples += deltas[indices].mean(axis=1) / len(DATASETS)
        observed.append(float(deltas.mean()))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"comparison": "C-D", "metric": "psnr", "estimate": mean(observed),
            "ci95": [float(low), float(high)], "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
            "unit": "scene_mean_over_three_training_seeds", "strata": "dataset", "dataset_weighting": "equal"}


def analyze(rows, global_errors):
    scenes = paired_scene_means(rows)
    datasets = dataset_means(scenes)
    incomplete = [row for row in rows if row["status"] != "completed"]
    complete = len(rows) == 135 and not incomplete and not global_errors
    comparisons = {}
    for group in ("D", "U"):
        per_dataset = {}
        for setting in DATASETS:
            selected = [row for row in scenes if row["setting"] == setting]
            if selected:
                per_dataset[setting] = {name: mean(row[f"C_minus_{group}_{name}"] for row in selected) for name in MEASUREMENTS}
        equal = ({name: mean(item[name] for item in per_dataset.values()) for name in MEASUREMENTS}
                 if len(per_dataset) == len(DATASETS) else None)
        comparisons[f"C-{group}"] = {"per_dataset": per_dataset, "dataset_equal_mean": equal}
    regressions = []
    for row in scenes:
        for group in ("D", "U"):
            negative = [name for name in METRICS if (row[f"C_minus_{group}_{name}"] > 0 if name == "lpips"
                                                    else row[f"C_minus_{group}_{name}"] < 0)]
            if negative:
                regressions.append({"setting": row["setting"], "scene": row["scene"], "comparison": f"C-{group}",
                                    "regressed_metrics": negative,
                                    **{name: row[f"C_minus_{group}_{name}"] for name in METRICS}})
    result = {"conclusion": "incomplete", "complete": complete, "expected_runs": 135,
              "valid_completed_runs": len(rows) - len(incomplete), "complete_paired_scenes": len(scenes),
              "global_errors": global_errors,
              "unfinished_runs": [{key: row[key] for key in ("setting", "scene", "group", "seed", "status", "error")}
                                  for row in incomplete],
              "comparisons": comparisons, "scene_regressions": regressions,
              "seed_primary_psnr": None, "bootstrap": None, "criteria": None,
              "scope": "LLFF 3 views and Mip-NeRF360 12 views; selection seed 0; training seeds 0, 1, 2",
              "limitations": ["Training seeds measure optimization variability, not variability of complement sampling.",
                              "Coverage projections describe selected points; they do not establish geometric ground-truth accuracy.",
                              "Results do not establish benefit on DTU, Blender, other view counts or other point budgets.",
                              "Base reconstruction camera provenance remains unverified unless independently documented.",
                              "Wall-clock timings include shared-host contention and are not controlled speed benchmarks."]}
    if complete:
        by_key = {(row["setting"], row["scene"], row["group"], row["seed"]): row for row in rows}
        seed_effects = {}
        for seed in SEEDS:
            seed_effects[str(seed)] = mean(mean(by_key[setting, scene, "C", seed]["psnr"]
                                               - by_key[setting, scene, "D", seed]["psnr"]
                                               for scene in dataset["scenes"])
                                            for setting, dataset in DATASETS.items())
        bootstrap = stratified_scene_bootstrap(scenes)
        criteria = {
            "positive_dataset_psnr_against_both": all(delta["psnr"] > 0 for comparison in comparisons.values()
                                                       for delta in comparison["per_dataset"].values()),
            "equal_dataset_ssim_nonnegative_against_both": all(item["dataset_equal_mean"]["ssim"] >= 0
                                                                for item in comparisons.values()),
            "equal_dataset_lpips_nonpositive_against_both": all(item["dataset_equal_mean"]["lpips"] <= 0
                                                                 for item in comparisons.values()),
            "positive_primary_psnr_each_training_seed": all(value > 0 for value in seed_effects.values()),
            "primary_bootstrap_lower_bound_positive": bootstrap["ci95"][0] > 0,
        }
        result.update(seed_primary_psnr=seed_effects, bootstrap=bootstrap, criteria=criteria,
                      conclusion="supports_coverage_weighting" if all(criteria.values()) else "insufficient_evidence")
    return scenes, datasets, result


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _report(result):
    labels = {"incomplete": "实验未完整结束，尚不作方法有效性结论。",
              "supports_coverage_weighting": "在预先指定的两个设置和固定采样种子下，结果满足本轮覆盖权重证据标准。",
              "insufficient_evidence": "完整结果未满足预先固定的全部标准，覆盖权重具有独立收益的证据不足。"}
    lines = ["# 覆盖补全核心机制验证", "", labels[result["conclusion"]], "",
             f"有效完成 {result['valid_completed_runs']}/135 次训练；完整配对场景 {result['complete_paired_scenes']}/15。",
             "每个场景先平均三个训练种子，再在数据集内平均场景；最后对两个数据集等权平均。",
             "初始点数与候选池通过审计记录核对；C−D 为主要比较，C−U 为辅助比较。", "",
             "| 比较 | 设置 | ΔPSNR ↑ | ΔSSIM ↑ | ΔLPIPS ↓ |", "|---|---|---:|---:|---:|"]
    for name, comparison in result["comparisons"].items():
        for setting, metrics in comparison["per_dataset"].items():
            lines.append(f"| {name} | {setting} | {metrics['psnr']:+.6f} | {metrics['ssim']:+.8f} | {metrics['lpips']:+.8f} |")
        metrics = comparison["dataset_equal_mean"]
        if metrics:
            lines.append(f"| {name} | 数据集等权 | {metrics['psnr']:+.6f} | {metrics['ssim']:+.8f} | {metrics['lpips']:+.8f} |")
    if not result["complete"]:
        lines += ["", "表中仅为已有完整配对场景的描述性结果，缺失场景不按零计，也不据此选择方法。"]
    if result["bootstrap"]:
        estimate = result["bootstrap"]
        lines += ["", f"C−D 的 PSNR 等权均值差为 {estimate['estimate']:+.6f} dB；按数据集分层、以场景为单位的",
                  f"10000 次 bootstrap 95% 区间为 [{estimate['ci95'][0]:+.6f}, {estimate['ci95'][1]:+.6f}] dB。",
                  "三个训练种子在重采样前已按场景求均值，没有将其作为独立场景。", "",
                  "各训练种子的 C−D 等权 PSNR 差：" + "; ".join(f"seed {seed}: {value:+.6f} dB"
                                                                         for seed, value in result["seed_primary_psnr"].items()), "",
                  "固定标准："]
        lines.extend(f"- {name}: {'满足' if value else '未满足'}" for name, value in result["criteria"].items())
    lines += ["", "## 失败、缺失与协议问题", ""]
    issues = result["global_errors"] + [f"{row['setting']}/{row['scene']}/{row['group']}/seed{row['seed']}: "
                                       f"{row['status']}; {row['error']}" for row in result["unfinished_runs"]]
    lines.extend(f"- {issue}" for issue in issues)
    if not issues:
        lines.append("没有记录到失败、缺失或协议不一致。")
    lines += ["", "## 退步场景（三个训练种子均值）", ""]
    for row in result["scene_regressions"]:
        lines.append(f"- {row['setting']}/{row['scene']} {row['comparison']}: ΔPSNR {row['psnr']:+.6f}, "
                     f"ΔSSIM {row['ssim']:+.8f}, ΔLPIPS {row['lpips']:+.8f}; " + ", ".join(row["regressed_metrics"]))
    if not result["scene_regressions"]:
        lines.append("当前完整配对场景没有观察到三指标中的退步；缺失场景不在此判断内。")
    lines += ["", "## 适用范围", "", result["scope"], "",
              "覆盖投影是选点行为诊断，不能替代测试视角指标或真实几何精度。基础重建的相机来源仍需独立证明。",
              "本轮不证明其他数据集、视角数量、补点预算或补点采样种子有效。耗时未控制共享服务器上的资源竞争。",
              "训练耗时沿用训练 manifest 的计时口径（包含 Scene 初始化）。初始化时间来自统一 CPU 审计，",
              "包含场景与候选加载、共同评分、该组选点及点云组装，不含指纹、投影图及 GPU 高斯分配；二者不能相加。", ""]
    return "\n".join(lines)


def summarize(run_root, *, write=True):
    root = Path(run_root).resolve()
    protocol, rows, errors = collect(root)
    scenes, datasets, result = analyze(rows, errors)
    result["protocol_sha256"] = _sha256(root / "protocol.json")
    if write:
        output = _contained(root, root / "summary")
        output.mkdir(exist_ok=True)
        _write_csv(_contained(root, output / "per_run.csv"), RUN_FIELDS, rows)
        _write_csv(_contained(root, output / "per_scene.csv"), SCENE_FIELDS, scenes)
        _write_csv(_contained(root, output / "summary.csv"), SUMMARY_FIELDS, datasets)
        _contained(root, output / "comparison.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        _contained(root, output / "report.md").write_text(_report(result), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.run_root)
    print(json.dumps({key: result[key] for key in ("conclusion", "valid_completed_runs", "expected_runs", "complete_paired_scenes")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
