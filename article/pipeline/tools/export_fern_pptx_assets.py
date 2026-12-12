#!/usr/bin/env python3
"""Export borderless, measured fern replay-event images for an editable PPTX.

This CPU-only exporter visualizes saved arrays. It neither changes the model nor
performs training. R5 is an observed replay at iteration 8000, not a recovered
historical state of the original completed experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT / "article/pipeline/fern_llff3/R5_pruning"
DEFAULT_OUTPUT = ROOT / "article/pipeline/pptx_assets"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def export_error_heatmaps(output, replay_source):
    """Use one linear, pooled-P99 scale for all PPT RGB-error illustrations.

    These are display assets, not the EGD/DPP masks or algorithm thresholds.
    Old magma exports and every source array remain unchanged.
    """
    sources = []
    pack = ROOT / "article/pipeline/fern_llff3"
    for name in ("IMG_4027", "IMG_4036", "IMG_4045"):
        sources.append((pack / f"R4_errors/{name}_posthoc_iter10000_arrays.npz",
                        "error_rgb_l1", "render_rgb", "gt_rgb", 2,
                        f"r4_{name}_error_turbo.png", "original final model", 10000))
    for stage in ("before", "after"):
        sources.append((replay_source / f"render_{stage}_float.npz",
                        "mean_absolute_rgb_error", "rgb", "ground_truth", 0,
                        f"r5_error_{stage}_turbo.png", f"replayed DPP event: {stage}", 8000))
    errors, digests = {}, {}
    for path, key, render_key, gt_key, channel_axis, filename, _, _ in sources:
        digests[str(path.resolve())] = sha256(path)
        arrays = load_arrays(path)
        error = arrays[key]
        assert error.shape == (378, 504) and np.isfinite(error).all()
        assert (error >= 0).all()
        np.testing.assert_allclose(
            error, np.abs(arrays[render_key] - arrays[gt_key]).mean(axis=channel_axis),
            atol=1e-7, rtol=1e-6)
        errors[filename] = error
    # All five native-size images contribute equally. One scalar is reused for
    # every view and both replay stages; there is no per-image auto-contrast.
    upper = float(np.quantile(np.concatenate([a.ravel() for a in errors.values()]), .99))
    assert upper > 0
    colormap = matplotlib.colormaps["turbo"]
    assets = {}
    for path, key, _, _, _, filename, state, iteration in sources:
        error = errors[filename]
        pixels = colormap(np.clip(error / upper, 0, 1), bytes=True)[..., :3]
        Image.fromarray(pixels).save(output / filename)
        assets[filename] = {
            "source": str(path.resolve()), "raw_key": key, "state": state,
            "iteration": iteration, "source_sha256": digests[str(path.resolve())],
            "sha256": sha256(output / filename), "colormap": "turbo",
            "color_interval": [0.0, upper], "raw_mean": float(error.mean()),
            "raw_min": float(error.min()), "raw_max": float(error.max()),
            "display_clipped_fraction": float((error > upper).mean()),
        }
    ramp = np.tile(np.linspace(0, 1, 600), (24, 1))
    Image.fromarray(colormap(ramp, bytes=True)[..., :3]).save(output / "error_shared_colorbar_turbo.png")
    fig, axes = plt.subplots(1, len(sources), figsize=(18, 3.5), layout="constrained")
    for ax, (_, _, _, _, _, filename, state, iteration) in zip(axes, sources):
        shown = ax.imshow(errors[filename], cmap="turbo", vmin=0, vmax=upper,
                          interpolation="nearest")
        ax.set_title(f"{filename.split('_error')[0]}\n{state} · {iteration}", fontsize=9)
        ax.axis("off")
    fig.colorbar(shown, ax=list(axes), orientation="horizontal", fraction=.08, pad=.05,
                 label="Mean absolute RGB error · shared linear scale · display clipped at pooled P99",
                 extend="max")
    fig.savefig(output / "error_heatmaps_shared_preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert all(sha256(path) == digest for path, digest in digests.items())
    manifest = {
        "artifact_kind": "display_only_shared_scale_error_heatmaps",
        "colormap": "turbo", "normalization": "linear", "color_interval": [0.0, upper],
        "upper_rule": "99th percentile pooled over all three R4 training views and both R5 replay stages",
        "quantile": .99, "source_sha256": digests, "source_arrays_unchanged": True,
        "display_policy": "Same scale for every image. Values above the upper bound saturate only in PNGs. No spatial smoothing, gamma change, per-image normalization, resizing or modification of source arrays/masks/algorithm thresholds.",
        "interpretation": "R4 is the final original model at 10000; R5 is an independent replay event at 8000. Shared colors do not make these a matched intervention comparison. Only R5 before/after is the same event; immediate changes are not final generalization outcomes.",
        "colorbar": "error_shared_colorbar_turbo.png", "assets": assets,
        "command": "python article/pipeline/tools/export_fern_pptx_assets.py --heatmaps-only",
    }
    (output / "manifest_error_heatmaps.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"heatmaps": len(assets), "shared_range": [0, upper],
                      "source_arrays_unchanged": True, "output": str(output)}, indent=2))


def points_png(path, xy, depth, visible, mask, colors, width, height, diameter):
    indexes = np.flatnonzero(visible & mask)
    indexes = indexes[np.argsort(depth[indexes], kind="stable")[::-1]]
    if isinstance(colors, np.ndarray):
        colors = np.clip(colors[indexes], 0, 1)
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.scatter(xy[indexes, 0], xy[indexes, 1], c=colors,
               s=(diameter * 72 / dpi) ** 2, alpha=1,
               linewidths=0, edgecolors="none")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    with Image.open(path) as image:
        assert image.size == (width, height), (path, image.size)
    return int(len(indexes))


def export_final_centers(output):
    """Project the actual iteration-10000 model in R4's saved training camera."""
    pack = ROOT / "article/pipeline/fern_llff3"
    image_manifest_path = pack / "manifest_images.json"
    image_manifest = json.loads(image_manifest_path.read_text())
    assert image_manifest["iteration"] == 10000
    model = Path(image_manifest["source_model"])
    ply_path = model / "point_cloud/iteration_10000/point_cloud.ply"
    digest = sha256(ply_path)
    assert digest == image_manifest["source_files_sha256"][str(ply_path)]
    camera_path = pack / "R1_inputs/IMG_4036_camera.json"
    camera = json.loads(camera_path.read_text())
    assert camera["image_name"] == "IMG_4036"
    assert "IMG_4036" in image_manifest["split_verification"]["training_names"]
    width, height = camera["training_size_wh"]
    assert (width, height) == (504, 378)
    vertex = PlyData.read(ply_path)["vertex"]
    xyz = np.column_stack([vertex[k] for k in ("x", "y", "z")]).astype(np.float32)
    dc_sh = np.column_stack([vertex[f"f_dc_{i}"] for i in range(3)]).astype(np.float32)
    assert len(xyz) == image_manifest["gaussian_count"]
    # Match Camera -> getWorld2View2(default translate=0, scale=1), then
    # getProjectionMatrix(znear=.01,zfar=100), including float32 storage.
    world_to_camera = np.asarray(camera["world_to_camera"], dtype=np.float64)
    world_view = np.linalg.inv(np.linalg.inv(world_to_camera)).astype(np.float32).T
    projection = np.zeros((4, 4), dtype=np.float32)
    znear, zfar = 0.01, 100.0
    projection[0, 0] = 1 / math.tan(camera["fov_x_radians"] / 2)
    projection[1, 1] = 1 / math.tan(camera["fov_y_radians"] / 2)
    projection[3, 2] = 1
    projection[2, 2] = zfar / (zfar - znear)
    projection[2, 3] = -zfar * znear / (zfar - znear)
    full_projection = world_view @ projection.T
    homogeneous = np.column_stack((xyz, np.ones(len(xyz), dtype=np.float32)))
    clip = homogeneous @ full_projection
    view = homogeneous @ world_view
    ndc = clip[:, :2] / clip[:, 3:4]
    uv = (ndc + 1) * np.array([width, height]) / 2 - 0.5
    in_frame = ((view[:, 2] > 0.2) & np.isfinite(uv).all(axis=1) &
                (uv[:, 0] >= 0) & (uv[:, 0] < width) &
                (uv[:, 1] >= 0) & (uv[:, 1] < height))
    # SH2RGB from utils/sh_utils.py: C0 * DC + .5; clipped only for display.
    dc_rgb = np.clip(0.28209479177387814 * dc_sh + 0.5, 0, 1)
    name = "final_point_centers_IMG_4036"
    visible_count = points_png(output / f"{name}.png", uv, view[:, 2], in_frame,
                               np.ones(len(xyz), dtype=bool), dc_rgb, width, height, 1.4)
    np.savez_compressed(output / f"{name}_data.npz", xyz=xyz, dc_sh=dc_sh, dc_rgb=dc_rgb,
                        projected_xy=uv, camera_z=view[:, 2], in_camera_frame=in_frame,
                        world_view_transform_row_vector=world_view,
                        full_proj_transform_row_vector=full_projection)
    metadata = {
        "artifact_kind": "actual_final_iteration10000_Gaussian_center_projection",
        "model": str(model), "iteration":10000, "scene":"LLFF fern", "n_views":3,
        "camera":"IMG_4036", "camera_role":"training view", "canvas":[width,height],
        "source_ply":str(ply_path), "source_ply_sha256":digest,
        "matches_R4_final_model_manifest_sha256":True,
        "source_camera":str(camera_path), "source_camera_sha256":sha256(camera_path),
        "source_images_manifest":str(image_manifest_path),
        "matching_R4_render":"R4_errors/IMG_4036_render_iter10000.png",
        "point_count":len(xyz), "in_frame_point_count":visible_count,
        "projection":"R4 Camera construction reproduced on CPU from saved w2c/FoV; getWorld2View2 default translate=0/scale=1; float32 full projection; pixel=((ndc+1)*size-1)/2",
        "selection":"All finite center projections with camera z>0.2 and center inside image; no subsampling or occlusion test",
        "color":"clipped SH DC RGB = clip(0.28209479177387814 * f_dc + .5, 0, 1); approximate point color, not a full SH-rendered image",
        "display":"White background, 1.4px opaque point glyphs, no axes/title/border. Glyph size affects display only, not coordinates/physical Gaussian scale/density.",
        "state_warning":"Actual completed source run at iteration 10000, not the iteration-8000 replay. This center projection and R4 rendering share the final checkpoint and training camera but are different visualizations.",
        "raw_data":f"{name}_data.npz", "image":f"{name}.png",
        "command":"python article/pipeline/tools/export_fern_pptx_assets.py --final-only",
    }
    (output / f"{name}_manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps({"output":str(output / f"{name}.png"), "point_count":len(xyz),
                      "in_frame_count":visible_count, "source_SHA256_match":True}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--final-only", action="store_true",
                        help="Export the final iteration-10000 checkpoint centers, not replay-event assets")
    parser.add_argument("--heatmaps-only", action="store_true",
                        help="Export brighter error display assets with a shared linear pooled-P99 scale")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.heatmaps_only:
        export_error_heatmaps(args.output, args.source)
        return
    if args.final_only:
        export_final_centers(args.output)
        return
    camera = json.loads((args.source / "camera.json").read_text())
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    assert source_manifest["artifact_kind"] == "observed_replayed_training_event"
    assert source_manifest["captured_iteration"] == 8000
    width, height = camera["width"], camera["height"]
    assert (width, height) == (504, 378)
    p = load_arrays(args.source / "camera_projection_arrays.npz")
    masks = load_arrays(args.source / "event_masks_scores.npz")
    before = load_arrays(args.source / "gaussians_before.npz")
    after = load_arrays(args.source / "gaussians_after.npz")
    for key in ("candidate_mask", "protected_mask", "candidate_protected_intersection_mask",
                "pruned_mask", "survivor_mask"):
        np.testing.assert_array_equal(p[key], masks[key])
    np.testing.assert_array_equal(masks["pruned_mask"],
                                  masks["candidate_mask"] & ~masks["protected_mask"])
    np.testing.assert_array_equal(masks["survivor_mask"], ~masks["pruned_mask"])
    for key in before:
        np.testing.assert_array_equal(after[key], before[key][masks["after_to_before_index"]])
    visible = p["in_camera_frame"]
    assert len(visible) == len(before["xyz"])
    assert np.isfinite(p["projected_xy"][visible]).all()
    variants = [
        ("r5_point_before.png", np.ones(len(visible), dtype=bool), p["dc_rgb"], 1.4, "All Gaussian centers before DPP"),
        ("r5_point_after.png", masks["survivor_mask"], p["dc_rgb"], 1.4, "Surviving Gaussian centers after DPP"),
        ("r5_candidates.png", masks["candidate_mask"], "#f08b21", 1.4, "DPP candidates before protection filtering"),
        ("r5_protected.png", masks["protected_mask"], "#8c3ce4", 2.2, "All same-event protected Gaussian centers"),
        ("r5_pruned.png", masks["pruned_mask"], "#e84645", 1.4, "Actually deleted Gaussian centers"),
        ("r5_protected_candidates.png", masks["candidate_protected_intersection_mask"], "#8c3ce4", 2.2,
         "Candidate intersection with protection: centers actually spared by protection"),
    ]
    assets = {}
    for filename, mask, colors, diameter, description in variants:
        shown = points_png(args.output / filename, p["projected_xy"], p["camera_z"], visible,
                           mask, colors, width, height, diameter)
        assets[filename] = {
            "description": description, "total_selected_count": int(mask.sum()),
            "in_frame_count": shown, "glyph_diameter_pixels": diameter,
            "color": "clipped DC spherical-harmonic RGB; not a rendered pixel color" if isinstance(colors, np.ndarray) else colors,
        }
    for stage in ("before", "after"):
        raw_path = args.source / f"render_{stage}_float.npz"
        arrays = load_arrays(raw_path)
        error = arrays["mean_absolute_rgb_error"]
        calculated = np.abs(arrays["rgb"] - arrays["ground_truth"]).mean(axis=0)
        np.testing.assert_allclose(error, calculated, atol=1e-7, rtol=1e-6)
        assert error.shape == (height, width)
        normalized = np.clip(error / 0.2, 0, 1)
        colorized = matplotlib.colormaps["magma"](normalized, bytes=True)[..., :3]
        filename = f"r5_error_{stage}_magma.png"
        Image.fromarray(colorized).save(args.output / filename)
        assets[filename] = {
            "description": f"Mean absolute RGB error {stage} the replayed DPP event",
            "raw_source": str(raw_path.resolve()), "raw_key": "mean_absolute_rgb_error",
            "colormap": "magma", "color_interval": [0.0, 0.2],
            "saturated_pixel_fraction": float((error > 0.2).mean()),
            "raw_min": float(error.min()), "raw_max": float(error.max()),
            "mean_absolute_error": float(error.mean()),
        }
    sources = ["camera.json", "camera_projection_arrays.npz", "event_masks_scores.npz",
               "gaussians_before.npz", "gaussians_after.npz", "render_before_float.npz",
               "render_after_float.npz", "manifest.json"]
    manifest = {
        "artifact_kind": "pptx_assets_from_observed_replayed_training_event",
        "source_directory": str(args.source.resolve()), "scene": "LLFF fern", "n_views": 3,
        "view": camera["image_name"], "view_role": "training view", "iteration": 8000,
        "event_state": source_manifest["interpretation_limits"]["event_state"],
        "historical_implementation_limit": source_manifest["interpretation_limits"]["historical_implementation"],
        "canvas": [width, height], "annotations": "None embedded: no title, axes, legend, border, or added padding",
        "projection": "Uses saved native renderer-camera projection arrays and in-camera-frame mask unchanged; no occlusion test or Gaussian footprint rendering",
        "sampling": "No subsampling; every in-frame point belonging to each requested set is plotted",
        "display_only": "Opaque 1.4-pixel point glyphs (2.2 pixels for protection sets) improve visibility only. Neither coordinates, membership, opacity, Gaussian scale nor model density are changed. Glyph overlap is not quantitative coverage. Before/after use the same glyph size and same source colors for surviving points.",
        "heatmap_policy": "Both maps use magma over fixed [0,0.2] mean absolute RGB error; clipping applies only to display. Original float arrays are untouched. No per-image contrast normalization, interpolation, or resampling.",
        "checks": {"saved_projection_masks_match_event_masks": True,
                   "pruned_equals_candidates_minus_protected": True,
                   "all_survivor_attributes_exactly_preserved": True,
                   "error_matches_saved_render_and_training_image": True},
        "assets": assets,
        "source_sha256": {name: sha256(args.source / name) for name in sources},
        "command": "python article/pipeline/tools/export_fern_pptx_assets.py",
    }
    (args.output / "manifest_pptx_assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "canvas": [width, height],
                      "assets": assets}, indent=2))
    export_error_heatmaps(args.output, args.source)


if __name__ == "__main__":
    main()
