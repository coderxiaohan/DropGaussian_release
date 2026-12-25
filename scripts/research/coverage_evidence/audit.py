"""CPU-only initialization audit for the fixed U / D / C research protocol.

This module never constructs a GaussianModel, writes source data, or reads
test-image pixels for selection. Camera readers are imported lazily because
the repository's scene package also imports the installed CUDA extensions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import mvs_complement
from utils.mvs_init import load_mvs_point_cloud
from utils.train_view_controls import camera_geometry, geometry_cameras_with_intrinsics


MODES = {"U": "balanced", "D": "depth_weighted", "C": "coverage"}
GRID_PIXELS = 4
CANDIDATE_LIMIT = 500_000
ADDED_POINT_LIMIT = 100_000


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_cloud_sha256(cloud):
    """Match Scene.base_initialization_sha256, including shape prefixes."""
    digest = hashlib.sha256()
    for values in (cloud.points, cloud.colors):
        array = np.ascontiguousarray(values, dtype=np.float32)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def joined_cloud_sha256(base, candidates, indices):
    """Match Scene's output digest without allocating the joined cloud."""
    digest = hashlib.sha256()
    for name in ("points", "colors"):
        digest.update(np.ascontiguousarray(getattr(base, name), dtype=np.float32).tobytes())
        digest.update(np.ascontiguousarray(getattr(candidates, name)[indices], dtype=np.float32).tobytes())
    return digest.hexdigest()


def indices_sha256(indices):
    return hashlib.sha256(np.ascontiguousarray(indices, dtype="<i8").tobytes()).hexdigest()


hash_indices = indices_sha256


def _read_scene(source, dataset, n_views):
    from scene.dataset_readers import readColmapSceneInfo
    return readColmapSceneInfo(str(source), images=None, eval=True,
                               n_views=n_views, dataset_name=dataset)


def _correct_cameras(source, cameras):
    from scene.colmap_loader import read_intrinsics_binary, read_intrinsics_text
    camera_bin = source / "sparse/0/cameras.bin"
    camera_txt = source / "sparse/0/cameras.txt"
    if camera_bin.is_file() or camera_txt.is_file():
        records = (read_intrinsics_binary(str(camera_bin)) if camera_bin.is_file()
                   else read_intrinsics_text(str(camera_txt)))
        return geometry_cameras_with_intrinsics(cameras, records)
    return list(cameras), {"source": "provided_camera_info"}


def _camera_records(cameras):
    records = []
    for camera in cameras:
        intrinsics, extrinsics = camera_geometry(camera)
        image = camera.image
        size = (list(image.size) if hasattr(image, "size") and not isinstance(image, np.ndarray)
                else [int(np.asarray(image).shape[1]), int(np.asarray(image).shape[0])])
        records.append({"image_name": str(camera.image_name), "image_size": size,
                        "K": intrinsics.tolist(), "world_to_camera": extrinsics.tolist()})
    return records


def _json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def camera_geometry_fingerprint(cameras):
    return _json_sha256(_camera_records(cameras))


def _summary(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite candidate statistics cannot enter the research audit.")
    if not len(values):
        return {"count": 0, "minimum": None, "maximum": None, "mean": None, "quantiles": {}}
    q = np.quantile(values, [0., .01, .1, .25, .5, .75, .9, .99, 1.])
    return {"count": int(len(values)), "minimum": float(q[0]), "maximum": float(q[-1]),
            "mean": float(np.mean(values)),
            "quantiles": dict(zip(("0", ".01", ".1", ".25", ".5", ".75", ".9", ".99", "1"),
                                  map(float, q)))}


def valid_cell_mask(valid, cell_pixels=GRID_PIXELS):
    """A grid cell is valid if at least one of its depth pixels is valid."""
    height, width = valid.shape
    shape = ((height + cell_pixels - 1) // cell_pixels,
             (width + cell_pixels - 1) // cell_pixels)
    padded = np.zeros((shape[0] * cell_pixels, shape[1] * cell_pixels), dtype=bool)
    padded[:height, :width] = valid
    return padded.reshape(shape[0], cell_pixels, shape[1], cell_pixels).any(axis=(1, 3))


def projected_cell_mask(points, intrinsics, extrinsics, depth, valid, depth_scale=.02):
    """Only projections with positive depth-agreement weight occupy a cell."""
    cells = np.zeros_like(valid_cell_mask(valid))
    for start in range(0, len(points), mvs_complement._CHUNK_SIZE):
        uv, weight = mvs_complement._project_support(
            points[start:start + mvs_complement._CHUNK_SIZE], intrinsics,
            extrinsics, depth, valid, depth_scale)
        xy = np.floor(uv[weight > 0] / GRID_PIXELS).astype(np.int64)
        cells[xy[:, 1], xy[:, 0]] = True
    return cells


def _plot_projection(path, name, valid, base, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    # All scenes/views/methods use exactly the same palette and meaning.
    colors = ["#eeeeee", "#ffffff", "#365b88", "#e79432"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap.N)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), squeeze=False)
    for axis, group in zip(axes[0], ("base", "U", "D", "C")):
        grid = valid.astype(np.uint8)
        grid[base] = 2
        additional = np.zeros_like(base) if group == "base" else selected[group] & ~base & valid
        grid[additional] = 3
        axis.imshow(grid, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
        axis.set_title(f"{group}: +{int(additional.sum())} cells")
        axis.set_xlabel("4-pixel cell column")
        axis.set_ylabel("4-pixel cell row")
    fig.suptitle(f"{name}: supported projections at MVS depth-cache resolution")
    fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(
        colors, ("No valid depth", "Valid, unoccupied", "Base occupied", "Newly occupied"))],
        loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, .08, 1, .92))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _coverage_diagnostics(output, base, candidates, cameras, depths, valid, selections):
    plot_dir = output / "projections"
    plot_dir.mkdir()
    grids, records = {}, []
    for view, camera in enumerate(cameras):
        height, width = depths[view].shape
        intrinsics, extrinsics = mvs_complement._depth_geometry(camera, width, height)
        valid_grid = valid_cell_mask(valid[view])
        base_grid = projected_cell_mask(base.points, intrinsics, extrinsics, depths[view], valid[view])
        selected_grids = {
            group: projected_cell_mask(candidates.points[indices], intrinsics, extrinsics,
                                       depths[view], valid[view])
            for group, indices in selections.items()
        }
        prefix = f"view_{view:03d}"
        grids[prefix + "_valid"] = valid_grid
        grids[prefix + "_base"] = base_grid
        for group, grid in selected_grids.items():
            grids[prefix + "_" + group] = grid
        _plot_projection(plot_dir / f"{prefix}.png", str(camera.image_name),
                         valid_grid, base_grid, selected_grids)
        records.append({
            "image_name": str(camera.image_name), "depth_size": [width, height],
            "cell_pixels": GRID_PIXELS, "valid_cells": int(valid_grid.sum()),
            "base_occupied_valid_cells": int((base_grid & valid_grid).sum()),
            "projection_path": f"projections/{prefix}.png",
            "groups": {group: {"newly_occupied_valid_cells": int((grid & ~base_grid & valid_grid).sum()),
                                "combined_occupied_valid_cells": int(((grid | base_grid) & valid_grid).sum())}
                       for group, grid in selected_grids.items()},
        })
    np.savez_compressed(output / "coverage_grids.npz", **grids)
    return records


def _source_fingerprints(source, scene, mvs_path, depth_path):
    paths = {Path(scene.ply_path).resolve(), Path(mvs_path).resolve(), depth_path.resolve()}
    paths.update(path.resolve() for pattern in ("sparse/0/cameras.*", "sparse/0/images.*", "poses_bounds.npy")
                 for path in source.glob(pattern) if path.is_file())
    meta = Path(mvs_path).parent / "mvs_cache_meta.json"
    if meta.is_file():
        paths.add(meta.resolve())
    # Reader may map a sorted RGB filename differently from CameraInfo.image_path.
    # PIL's actual filename identifies the image that the reader really opened.
    for camera in [*scene.train_cameras, *scene.test_cameras]:
        actual = getattr(camera.image, "filename", None) or getattr(camera, "image_path", None)
        if actual:
            paths.add(Path(actual).resolve())
    return {str(path): file_sha256(path) for path in sorted(paths)}


def audit_scene(source_path, dataset, n_views, output_dir):
    """Write one fresh scene audit and return its JSON-compatible metadata."""
    source = Path(source_path).expanduser().resolve()
    requested_output = Path(output_dir).expanduser()
    output = requested_output.resolve()
    if dataset not in {"llff", "mipnerf360"}:
        raise ValueError("Coverage evidence audits support llff and mipnerf360 only.")
    if isinstance(n_views, bool) or not isinstance(n_views, int) or n_views < 2:
        raise ValueError("n_views must be an integer of at least two.")
    dense_path = source / f"{n_views}_views/dense/fused.ply"
    if not dense_path.is_file():
        raise FileNotFoundError(f"Required existing dense base is missing; source data will not be modified: {dense_path}")
    if requested_output.is_symlink() or output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit directory: {output}")
    if source in output.parents:
        raise ValueError("Audit outputs cannot be placed inside the source dataset.")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    scene = _read_scene(source, dataset, n_views)
    if Path(scene.ply_path).resolve() != dense_path.resolve() or scene.point_cloud_source != "colmap_dense":
        raise ValueError("Audit must use the existing dense baseline geometry without a fallback.")
    base = scene.point_cloud
    mvs_complement._cloud_arrays(base, "base_pcd")
    if not len(base.points):
        raise ValueError("Base geometry is empty.")
    train_names = [str(camera.image_name) for camera in scene.train_cameras]
    test_names = [str(camera.image_name) for camera in scene.test_cameras]
    if len(train_names) != n_views or set(train_names) & set(test_names):
        raise ValueError("Unexpected training-view count or train/test camera overlap.")
    candidates, mvs_path, mvs_metadata = load_mvs_point_cloud(
        source, n_views=n_views, train_camera_names=train_names, max_points=CANDIDATE_LIMIT)
    mvs_complement._cloud_arrays(candidates, "mvs_pcd")
    if not mvs_metadata.get("camera_provenance_verified", False):
        raise ValueError("Coverage evidence requires a training-view-verified MVS cache.")
    cameras, calibration = _correct_cameras(source, scene.train_cameras)
    depth_path = Path(mvs_path).parent / "mvs_depths_masks.npz"
    arrays, views = mvs_complement.score_complement_candidates(
        base.points, candidates.points, cameras, depth_path,
        coverage_pixels=2., depth_relative_scale=.02)
    common_seconds = time.perf_counter() - started
    eligible = np.flatnonzero(np.asarray(arrays["candidate_scores"]) > 0)
    count = min(ADDED_POINT_LIMIT, len(eligible))
    if count == 0:
        raise ValueError("No eligible MVS candidates: this scene cannot enter the paired experiment.")
    if np.any(np.asarray(arrays["candidate_support_views"])[eligible] < 2):
        raise ValueError("Positive coverage candidates must have at least two supporting training views.")
    selections, groups = {}, {}
    for group, mode in MODES.items():
        start = time.perf_counter()
        indices = mvs_complement.select_complement_indices(arrays, mode, count)
        selection_seconds = time.perf_counter() - start
        indices = np.asarray(indices, dtype=np.int64)
        if (len(indices) != count or len(np.unique(indices)) != count
                or not np.isin(indices, eligible).all()):
            raise ValueError(f"{group} did not select the required unique, common-pool candidate count.")
        selections[group] = indices
        # Mirror the CPU cloud assembly cost but never persist or retain three
        # large joined clouds. Gaussian allocation remains outside this audit.
        joined = tuple(np.concatenate((getattr(base, name), getattr(candidates, name)[indices]))
                       for name in ("points", "colors", "normals"))
        assembly_seconds = time.perf_counter() - start
        del joined
        groups[group] = {
            "mode": mode, "selected_indices_sha256": indices_sha256(indices),
            "output_sha256": joined_cloud_sha256(base, candidates, indices),
            "initial_point_count": int(len(base.points) + count),
            "selected_count": int(count), "selection_seconds": selection_seconds,
            "initialization_seconds": common_seconds + assembly_seconds,
        }
    depths, valid, _ = mvs_complement._training_depths(depth_path, cameras)
    coverage = _coverage_diagnostics(output, base, candidates, cameras, depths, valid, selections)
    statistics = {name: {"all": _summary(value), "eligible": _summary(np.asarray(value)[eligible]),
                         "selected": {group: _summary(np.asarray(value)[indices])
                                      for group, indices in selections.items()}}
                  for name, value in arrays.items() if np.asarray(value).shape == (len(candidates.points),)}
    intersections = {}
    for left, right in (("U", "D"), ("U", "C"), ("D", "C")):
        shared = len(np.intersect1d(selections[left], selections[right]))
        intersections[f"{left}_{right}"] = {"intersection_count": shared,
                                             "union_count": 2 * count - shared,
                                             "jaccard": shared / (2 * count - shared)}
    source_files = _source_fingerprints(source, scene, mvs_path, depth_path)
    camera_records = {"selection_train": _camera_records(cameras),
                      "render_train": _camera_records(scene.train_cameras),
                      "render_test": _camera_records(scene.test_cameras)}
    record = {
        "schema_version": 1, "dataset": dataset, "scene": source.name, "n_views": n_views,
        "source_path": str(source), "train_camera_names": train_names, "test_camera_names": test_names,
        "base_path": str(dense_path), "base_initialization_sha256": base_cloud_sha256(base),
        "candidate_path": str(mvs_path), "candidate_sha256": mvs_metadata["selected_sha256"],
        "base_count": int(len(base.points)), "candidate_count": int(len(candidates.points)),
        "eligible_count": int(len(eligible)), "selected_count": int(count),
        "eligible_indices_sha256": indices_sha256(eligible),
        "depth_cache_path": str(depth_path), "depth_cache_sha256": file_sha256(depth_path),
        "groups": groups, "sampling_seed": 0, "selection_seed": 0, "total_budget": 0,
        "candidate_limit": CANDIDATE_LIMIT, "added_point_limit": ADDED_POINT_LIMIT,
        "coverage_pixels": 2., "depth_relative_scale": .02,
        "candidate_pool_policy": "at_least_two_depth_supported_training_views_and_positive_coverage_score",
        "base_provenance": "inherited_baseline_asset_not_train_view_verified",
        "base_camera_provenance_verified": False,
        "mvs_camera_provenance_verified": True,
        "depth_cache_calibration_provenance": "ordered_image_names_checked; legacy_cache_has_no_pose_or_intrinsic_hash",
        "calibration": calibration, "camera_geometry": camera_records,
        "camera_geometry_sha256": _json_sha256(camera_records),
        "selection_camera_geometry_sha256": camera_geometry_fingerprint(cameras),
        "source_files": source_files, "source_fingerprint_sha256": _json_sha256(source_files),
        "mvs_loader_metadata": mvs_metadata, "score_views": views,
        "candidate_statistics": statistics, "selection_intersections": intersections,
        "coverage_diagnostics": coverage,
        "coverage_diagnostic_definition": "4x4 depth-cache pixel cells; valid if any valid depth pixel; occupied only by projections with positive depth-agreement weight",
        "coverage_diagnostic_limitation": "selection explanation, not ground-truth geometry accuracy or held-out rendering evidence",
        "initialization_seconds_definition": "CPU scene and candidate loading plus common scoring plus group sampling and cloud assembly; excludes hashing, diagnostic plots and Gaussian allocation",
        "common_initialization_seconds": common_seconds,
        "audit_seconds": time.perf_counter() - started,
    }
    np.savez_compressed(output / "selections.npz", **selections)
    np.savez_compressed(output / "candidate_components.npz", **arrays, eligible_indices=eligible)
    (output / "audit.json").write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--dataset", choices=("llff", "mipnerf360"), required=True)
    parser.add_argument("--n-views", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    record = audit_scene(args.source_path, args.dataset, args.n_views, args.output_dir)
    print(json.dumps({key: record[key] for key in ("dataset", "scene", "base_count", "candidate_count", "eligible_count", "selected_count")}, indent=2))


if __name__ == "__main__":
    main()
