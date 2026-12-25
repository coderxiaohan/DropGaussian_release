"""Fail-closed binding between a CPU selection audit and a research training run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


GROUPS = {"U": "balanced", "D": "depth_weighted", "C": "coverage"}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def indices_sha256(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def load_audit(path):
    path = Path(path).resolve(strict=True)
    audit = json.loads(path.read_text())
    if audit.get("selection_seed") != 0 or audit.get("selected_count", 0) <= 0:
        raise ValueError("Coverage evidence requires nonempty audited selection with seed 0")
    if audit["selected_count"] != min(100000, audit["eligible_count"]):
        raise ValueError("Audited actual K differs from the fixed selection budget")
    if set(audit["groups"]) != set(GROUPS):
        raise ValueError("Audit must contain the three common-pool groups")
    for group, mode in GROUPS.items():
        row = audit["groups"][group]
        if row["mode"] != mode or row["initial_point_count"] != audit["base_count"] + audit["selected_count"]:
            raise ValueError("Audit groups do not have matching actual counts/modes")
    return audit


def validate_source_files(audit):
    sources = audit.get("source_files", {})
    if not sources:
        raise ValueError("Coverage evidence audit has no source fingerprints")
    for filename, expected in sources.items():
        if file_sha256(filename) != expected:
            raise ValueError(f"Audited source changed: {filename}")


def validate_research_request(dataset, opt):
    """Only the fixed, audited LLFF3/Mip12 research protocol is admitted."""
    audit = load_audit(dataset.coverage_evidence_audit)
    if (dataset.dataset_name, dataset.n_views) not in (("llff", 3), ("mipnerf360", 12)):
        raise ValueError("Coverage evidence is restricted to LLFF3 and Mip-NeRF36012")
    expected = {
        "dataset_name": audit["dataset"], "n_views": audit["n_views"],
        "init_mode": "mvs_anywhere", "mvs_init_strategy": "replace",
        "mvs_complement_total_points": 0, "mvs_complement_max_points": 100000,
        "mvs_complement_candidate_points": 500000,
        "mvs_complement_coverage_pixels": 2.0, "mvs_complement_depth_scale": 0.02,
        "resolution": 8, "eval": True, "white_background": False, "rand_pcd": False,
        "images": "images", "sh_degree": 3,
    }
    for name, value in expected.items():
        if getattr(dataset, name, None) != value:
            raise ValueError(f"Coverage evidence fixes {name}={value!r}")
    if dataset.mvs_complement_mode not in GROUPS.values():
        raise ValueError("Coverage evidence requires U, D or C selection")
    if Path(dataset.source_path).resolve() != Path(audit["source_path"]).resolve():
        raise ValueError("Research scene differs from its initialization audit")
    # Match ALL baseline optimization defaults, not just densification choices.
    from argparse import ArgumentParser
    from arguments import OptimizationParams
    parser = ArgumentParser()
    params = OptimizationParams(parser)
    reference = params.extract(parser.parse_args([]))
    for name, value in vars(reference).items():
        if getattr(opt, name, None) != value:
            raise ValueError(f"Coverage evidence fixes optimizer {name}={value!r}")
    validate_source_files(audit)
    return audit


def validate_initialization(dataset, base_sha256, train_names, test_names, metadata, arrays):
    """Check the actual selected cloud before Gaussian/CUDA initialization."""
    audit = load_audit(dataset.coverage_evidence_audit)
    group = next(key for key, mode in GROUPS.items() if mode == dataset.mvs_complement_mode)
    expected = audit["groups"][group]
    checks = (
        (base_sha256, audit["base_initialization_sha256"], "base cloud"),
        (train_names, audit["train_camera_names"], "training cameras"),
        (test_names, audit["test_camera_names"], "test cameras"),
        (metadata["candidate_sha256"], audit["candidate_sha256"], "candidate pool"),
        (metadata["output_sha256"], expected["output_sha256"], "selected cloud"),
        (metadata["selected_base_count"], audit["base_count"], "base count"),
        (metadata["selected_mvs_count"], audit["selected_count"], "actual added count"),
        (metadata["output_point_count"], expected["initial_point_count"], "initial count"),
        (metadata["eligible_mvs_count"], audit["eligible_count"], "eligible count"),
        (metadata["complete_base_preserved"], True, "base preservation"),
        (metadata["total_budget"], 0, "total cap"),
        (indices_sha256(arrays["selected_mvs_indices"]), expected["selected_indices_sha256"], "selected indices"),
    )
    for actual, target, label in checks:
        if actual != target:
            raise ValueError(f"Coverage evidence {label} does not match CPU audit")
    eligible_digest = indices_sha256(np.flatnonzero(arrays["candidate_scores"] > 0))
    if eligible_digest != audit["eligible_indices_sha256"]:
        raise ValueError("Coverage evidence eligibility mask differs from audit")
    return {
        "group": group, "audit_path": str(Path(dataset.coverage_evidence_audit).resolve()),
        "audit_sha256": file_sha256(dataset.coverage_evidence_audit), "selection_seed": 0,
        "base_initialization_sha256": base_sha256, "candidate_sha256": audit["candidate_sha256"],
        "selected_indices_sha256": expected["selected_indices_sha256"],
        "output_sha256": expected["output_sha256"],
        "initialization_seconds": expected["initialization_seconds"],
    }
