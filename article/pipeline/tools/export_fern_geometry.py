#!/usr/bin/env python3
"""Export measured fern initialization geometry, without training or AI images.

The run's input.ply is base-first, as asserted by its saved complement metadata.
The source identities are verified against the original base PLY and the exact
seed-0 MVS candidate sampling/index map before any figure is exported.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "output/mvs_complement_egd_fastgs/coverage/keep_base/llff3/fern"
DEFAULT_DATA = Path("/home/wuxiaohan/wxh/data/nerf_llff_data/fern")
BLUE = "#2377d4"
ORANGE = "#f08b21"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cloud(path):
    vertices = PlyData.read(path)["vertex"]
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(np.float32)
    rgb = np.column_stack([vertices[k] for k in ("red", "green", "blue")]).astype(np.uint8)
    return xyz, rgb


def save_cloud(path, xyz, rgb):
    values = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, key in enumerate(("x", "y", "z")):
        values[key] = xyz[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        values[key] = rgb[:, i]
    PlyData([PlyElement.describe(values, "vertex")], text=False).write(path)


def load_colmap():
    # Import this CPU-only module without executing scene/__init__.py.
    spec = importlib.util.spec_from_file_location("pipeline_colmap_loader", ROOT / "scene/colmap_loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def point_plot(path, xy, z, source, variant, bounds, *, rgb_bg=None,
               transparent=False, title=None, note=None, width=1920, height=1440,
               point_rgb=None, show_legend=True):
    dpi = 200
    if title:
        fig = plt.figure(figsize=(width / dpi, (height + 170) / dpi), dpi=dpi)
        ax = fig.add_axes([0, 85 / (height + 170), 1, height / (height + 170)])
    else:
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("none" if transparent else "white")
    if rgb_bg is not None:
        ax.imshow(rgb_bg, extent=(0, width, height, 0), alpha=0.62, interpolation="nearest")
    chosen = np.isfinite(xy).all(axis=1)
    if variant == "base":
        chosen &= source == 0
    elif variant == "mvs":
        chosen &= source == 1
    indexes = np.flatnonzero(chosen)
    # Far-first marker draw order, NOT an occlusion/visibility test.
    indexes = indexes[np.argsort(z[indexes], kind="stable")[::-1]]
    colors = np.where(source[indexes, None] == 0,
                      np.array(matplotlib.colors.to_rgb(BLUE)),
                      np.array(matplotlib.colors.to_rgb(ORANGE)))
    if point_rgb is not None:
        colors = point_rgb[indexes].astype(np.float32) / 255.0
    ax.scatter(xy[indexes, 0], xy[indexes, 1], c=colors, s=0.32,
               alpha=0.8, linewidths=0, rasterized=True)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[3], bounds[2])
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    if title:
        fig.text(0.025, 0.978, title, va="top", fontsize=15, weight="bold", color="#23354d")
        fig.text(0.025, 0.016, note, fontsize=9, color="#35465a")
        handles = [Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=5, label="Base geometry"),
                   Line2D([], [], color=ORANGE, marker="o", linestyle="", markersize=5, label="Selected MVS")]
        if show_legend:
            fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.007), frameon=False, fontsize=9)
    fig.savefig(path, dpi=dpi, transparent=transparent)
    plt.close(fig)


def comparison_sheet(paths, destination, title):
    panels = [Image.open(path).convert("RGB") for path in paths]
    thumb_width = 1000
    thumb_height = round(panels[0].height * thumb_width / panels[0].width)
    fig, axes = plt.subplots(1, 3, figsize=(15, 15 * thumb_height / (3 * thumb_width) + 0.5), dpi=200)
    for ax, panel in zip(axes, panels):
        ax.imshow(panel)
        ax.axis("off")
    fig.suptitle(title, fontsize=15, weight="bold", y=0.99)
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0, top=0.94, wspace=0.01)
    fig.savefig(destination, facecolor="white", dpi=200)
    plt.close(fig)


def export_compact(output, mvs_output, view):
    """Render an extra small-canvas set with opaque, readable point glyphs.

    No geometry, sample membership, or physical Gaussian scale is changed.
    Source data come from the already verified full export's NPZ artifacts.
    """
    width, height, dpi = 504, 378, 100
    glyph_diameter_px = 1.7
    geometry_path = output / "geometry_data.npz"
    candidate_path = mvs_output / "candidate_cloud_data.npz"
    existing_manifest = json.loads((output / "manifest_geometry.json").read_text())
    if existing_manifest["visualization_view"] != view:
        raise ValueError("Requested view does not match the previously exported camera data")
    with np.load(geometry_path, allow_pickle=False) as values:
        K = values["K"].copy()
        camera_xyz = values["camera_xyz"]
        source = values["source"]
    original_width, original_height = existing_manifest["projection_size"]
    K[0] *= width / original_width
    K[1] *= height / original_height

    def project(points):
        homogeneous = points @ K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        keep = ((points[:, 2] > 0) & np.isfinite(uv).all(axis=1) &
                (uv[:, 0] >= 0) & (uv[:, 0] < width) &
                (uv[:, 1] >= 0) & (uv[:, 1] < height))
        return uv, keep

    def draw(path, uv, z, keep, labels):
        indexes = np.flatnonzero(keep)
        indexes = indexes[np.argsort(z[indexes], kind="stable")[::-1]]
        colors = np.where(labels[indexes, None] == 0,
                          np.array(matplotlib.colors.to_rgb(BLUE)),
                          np.array(matplotlib.colors.to_rgb(ORANGE)))
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.scatter(uv[indexes, 0], uv[indexes, 1], c=colors,
                   s=(glyph_diameter_px * 72 / dpi) ** 2, alpha=1.0,
                   linewidths=0, edgecolors="none")
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)
        return int(len(indexes))

    uv, inside = project(camera_xyz)
    counts = {}
    files = []
    for variant in ("base", "mvs", "combined"):
        keep = inside.copy()
        if variant == "base":
            keep &= source == 0
        elif variant == "mvs":
            keep &= source == 1
        filename = f"{variant}_projection_{view}_compact.png"
        counts[variant] = draw(output / filename, uv, camera_xyz[:, 2], keep, source)
        files.append(filename)
    common = {
        "kind": "compact_504x378_scientific_point_projection",
        "view": view, "canvas_pixels": [width, height], "projection_K": K.tolist(),
        "point_glyph_diameter_pixels": glyph_diameter_px, "alpha": 1.0,
        "base_hex": BLUE, "mvs_hex": ORANGE,
        "draw_order": "camera-z far-first; marker overlap is not surface visibility",
        "clipping": "finite points with positive camera z and projected centers inside the image; no depth/occlusion test",
        "sampling": "All in-frame points retained; no random or deterministic subsampling",
        "interpretation": "Larger, opaque glyphs improve readability only. Point coordinates, membership, physical Gaussian scales and initialization density are unchanged. Glyph overlap can visually fill gaps, so these images are not quantitative coverage maps or Gaussian renders.",
        "command": "python article/pipeline/tools/export_fern_geometry.py --compact-only",
    }
    r2 = dict(common, source_npz=str(geometry_path.resolve()),
              source_npz_sha256=sha256(geometry_path), displayed_counts=counts, files=files)
    (output / "manifest_geometry_compact.json").write_text(json.dumps(r2, indent=2) + "\n")
    with np.load(candidate_path, allow_pickle=False) as values:
        candidate_xyz = values["camera_xyz"]
    cuv, ckeep = project(candidate_xyz)
    candidate_file = f"candidate_cloud_projection_{view}_compact.png"
    visible = draw(mvs_output / candidate_file, cuv, candidate_xyz[:, 2], ckeep,
                   np.ones(len(candidate_xyz), dtype=np.uint8))
    r3 = dict(common, source_npz=str(candidate_path.resolve()),
              source_npz_sha256=sha256(candidate_path), candidate_count=len(candidate_xyz),
              displayed_count=visible, files=[candidate_file])
    (mvs_output / "r3_candidate_cloud_compact_manifest.json").write_text(json.dumps(r3, indent=2) + "\n")
    print(json.dumps({"R2": counts, "R3_candidates_in_frame": visible,
                      "size": [width, height], "files": files + [candidate_file]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--view", default="IMG_4036")
    parser.add_argument("--output", type=Path, default=ROOT / "article/pipeline/fern_llff3/R2_geometry")
    parser.add_argument("--mvs-output", type=Path, default=ROOT / "article/pipeline/fern_llff3/R3_mvs_prior")
    parser.add_argument("--compact-only", action="store_true",
                        help="Only add readable 504x378 projections from previously verified exported NPZ data")
    args = parser.parse_args()
    if args.compact_only:
        export_compact(args.output, args.mvs_output, args.view)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.model / "complement_initialization.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["base_first_output_order"] is True
    assert metadata["complete_base_preserved"] is True
    assert args.view in metadata["training_image_names"]
    with np.load(args.model / "complement_initialization.npz", allow_pickle=False) as arrays:
        base_indices = arrays["selected_base_indices"]
        mvs_indices = arrays["selected_mvs_indices"]
        selected_scores = arrays["candidate_scores"][mvs_indices]
        selected_support = arrays["candidate_support_views"][mvs_indices]
    xyz, rgb = read_cloud(args.model / "input.ply")
    nb, nm = len(base_indices), len(mvs_indices)
    assert nb == metadata["selected_base_count"] and nm == metadata["selected_mvs_count"]
    assert len(xyz) == nb + nm == metadata["output_point_count"]
    base_path = Path(metadata["base_path"])
    bx, bc = read_cloud(base_path)
    np.testing.assert_array_equal(xyz[:nb], bx[base_indices])
    np.testing.assert_array_equal(rgb[:nb], bc[base_indices])
    mvs_path = Path(metadata["depth_cache_path"]).parent / "mvs_input.ply"
    mx, mc = read_cloud(mvs_path)
    original_count = len(mx)
    finite = np.isfinite(mx).all(axis=1)
    valid_source_indices = np.flatnonzero(finite)
    mx, mc = mx[finite], mc[finite]
    candidate_count = int(metadata["mvs_candidate_count"])
    if len(mx) > candidate_count:
        candidate_indices = np.sort(np.random.default_rng(0).choice(len(mx), candidate_count, replace=False))
    else:
        candidate_indices = np.arange(len(mx))
    candidate_xyz, candidate_rgb = mx[candidate_indices], mc[candidate_indices]
    digest = hashlib.sha256()
    digest.update(candidate_xyz.astype(np.float32).tobytes())
    digest.update((candidate_rgb.astype(np.float32) / 255.0).tobytes())
    assert digest.hexdigest() == metadata["candidate_sha256"], "MVS candidate pool changed"
    np.testing.assert_array_equal(xyz[nb:], candidate_xyz[mvs_indices])
    np.testing.assert_array_equal(rgb[nb:], candidate_rgb[mvs_indices])
    source = np.r_[np.zeros(nb, dtype=np.uint8), np.ones(nm, dtype=np.uint8)]

    colmap = load_colmap()
    images = colmap.read_extrinsics_binary(str(args.dataset / "sparse/0/images.bin"))
    record = next(im for im in images.values() if Path(im.name).stem == args.view)
    rotation = record.qvec2rotmat()
    translation = record.tvec
    calibrated = next(c for c in metadata["calibration"]["cameras"] if c["image_name"] == args.view)
    K_original = np.array(calibrated["actual_image_K"])
    image_path = args.dataset / "images" / record.name
    image = Image.open(image_path).convert("RGB")
    width, height = 1920, 1440
    K = K_original.copy()
    K[0] *= width / image.width
    K[1] *= height / image.height
    camera_xyz = xyz.astype(np.float64) @ rotation.T + translation
    homogeneous = camera_xyz @ K.T
    uv = homogeneous[:, :2] / homogeneous[:, 2:]
    in_frame = ((camera_xyz[:, 2] > 0) & np.isfinite(uv).all(axis=1) &
                (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    perspective = uv.copy()
    perspective[~in_frame] = np.nan
    resized_rgb = image.resize((width, height), Image.Resampling.LANCZOS)
    # Uniform orthographic view from the same camera orientation; complete scene,
    # including outliers, no percentile clipping, no point subsampling.
    ortho = camera_xyz[:, :2]
    candidate_camera_xyz = candidate_xyz.astype(np.float64) @ rotation.T + translation
    candidate_ortho = candidate_camera_xyz[:, :2]
    lower = np.minimum(ortho.min(axis=0), candidate_ortho.min(axis=0))
    upper = np.maximum(ortho.max(axis=0), candidate_ortho.max(axis=0))
    center = (lower + upper) / 2
    extent = (upper - lower) * 1.04
    extent[0] = max(extent[0], extent[1] * width / height)
    extent[1] = max(extent[1], extent[0] * height / width)
    bounds = [center[0] - extent[0]/2, center[0] + extent[0]/2,
              center[1] - extent[1]/2, center[1] + extent[1]/2]
    labels = {"base": f"Base geometry: {nb:,} points", "mvs": f"Selected MVS: {nm:,} points",
              "combined": f"Base + selected MVS: {len(xyz):,} points"}
    orthographic_panels, projection_panels = [], []
    for variant in ("base", "mvs", "combined"):
        target = args.output / f"{variant}_orthographic_full_labeled.png"
        point_plot(target, ortho, camera_xyz[:, 2], source, variant, bounds,
                   title=labels[variant], note=f"Full cloud; fixed orthographic view aligned with {args.view}; no subsampling / occlusion test")
        orthographic_panels.append(target)
        point_plot(args.output / f"{variant}_orthographic_full_transparent.png", ortho, camera_xyz[:, 2],
                   source, variant, bounds, transparent=True)
        target = args.output / f"{variant}_projection_{args.view}_labeled.png"
        point_plot(target, perspective, camera_xyz[:, 2], source, variant, [0,width,0,height],
                   rgb_bg=resized_rgb, title=labels[variant],
                   note=f"{args.view} (training view); geometric projection, NOT a Gaussian render; no occlusion test")
        projection_panels.append(target)
        point_plot(args.output / f"{variant}_projection_{args.view}_white.png", perspective,
                   camera_xyz[:, 2], source, variant, [0,width,0,height])
        point_plot(args.output / f"{variant}_projection_{args.view}_transparent.png", perspective,
                   camera_xyz[:, 2], source, variant, [0,width,0,height], transparent=True)
    comparison_sheet(orthographic_panels, args.output / "comparison_orthographic_full.png",
                     "Fern initialization: same full-cloud orthographic view, all points retained")
    comparison_sheet(projection_panels, args.output / f"comparison_projection_{args.view}.png",
                     "Fern initialization: same training view and projection; not visibility-filtered")
    save_cloud(args.output / "base_original_rgb.ply", xyz[:nb], rgb[:nb])
    save_cloud(args.output / "selected_mvs_original_rgb.ply", xyz[nb:], rgb[nb:])
    np.savez_compressed(args.output / "geometry_data.npz", xyz=xyz, rgb_uint8=rgb, source=source,
                        selected_base_indices=base_indices, selected_mvs_candidate_indices=mvs_indices,
                        selected_mvs_source_ply_indices=valid_source_indices[candidate_indices[mvs_indices]],
                        selected_mvs_scores=selected_scores, selected_mvs_support_views=selected_support,
                        camera_xyz=camera_xyz, uv=uv, in_frame=in_frame, K=K, K_original=K_original,
                        rotation_world_to_camera=rotation, translation_world_to_camera=translation,
                        ortho_bounds=np.array(bounds))
    manifest = {
        "kind": "R2_geometry_grounded_scientific_visualization",
        "model": str(args.model.resolve()), "dataset": str(args.dataset.resolve()),
        "source_metadata": str(metadata_path.resolve()), "input_ply": str((args.model / "input.ply").resolve()),
        "base_ply": str(base_path), "mvs_ply": str(mvs_path),
        "base_source": metadata["base_point_cloud_source"],
        "base_provenance": metadata["base_provenance"],
        "base_reconstruction_training_camera_provenance_verified": False,
        "counts": {"base": nb, "selected_mvs": nm, "combined": len(xyz),
                   "original_mvs_ply": original_count, "mvs_candidate_pool": candidate_count,
                   "base_in_frame": int(in_frame[:nb].sum()), "mvs_in_frame": int(in_frame[nb:].sum())},
        "verification": {"base_xyz_rgb_exact_match": True, "mvs_xyz_rgb_exact_match": True,
                         "candidate_pool_sha256_match": True},
        "training_views": metadata["training_image_names"], "visualization_view": args.view,
        "training_image": str(image_path), "image_original_size": list(image.size),
        "projection_size": [width,height], "projection_K": K.tolist(),
        "rotation_world_to_camera": rotation.tolist(), "translation_world_to_camera": translation.tolist(),
        "projection_policy": "pinhole approximation matching saved complement-selection calibration; radial distortion ignored; front/in-frame clipping only; no occlusion or depth-support filter",
        "orthographic_policy": "camera-aligned x/y projection; fixed shared bounds covering every point; no clipping or subsampling; not a Gaussian render",
        "orthographic_bounds_fitted_to": "union of all base points and the complete 500k MVS candidate pool; same bounds also used by R3 candidate-cloud assets",
        "orthographic_bounds": bounds,
        "plot_style": {"base_hex": BLUE, "selected_mvs_hex": ORANGE, "point_size_pt2":0.32,
                       "alpha":0.8, "rgb_background_alpha":0.62,
                       "draw_order":"camera-z far-first; visual marker overlap is not surface visibility"},
        "sampling": "No point subsampling performed by this exporter. Recovered original run's MVS sampling and complement-selected indexes only.",
        "interpretation": "Images show retained initialization geometry and projection coverage, not proof of correct geometry or literal visibility. Source colors are preserved in PLY/NPZ; blue/orange are provenance display colors only.",
        "source_hashes": {str(p):sha256(p) for p in [args.model/"input.ply", metadata_path,
                          args.model/"complement_initialization.npz", base_path, mvs_path, image_path]},
        "assets": sorted(p.name for p in args.output.iterdir() if p.is_file() and p.name != "manifest_geometry.json"),
        "command": "python article/pipeline/tools/export_fern_geometry.py",
    }
    (args.output / "manifest_geometry.json").write_text(json.dumps(manifest, indent=2) + "\n")
    args.mvs_output.mkdir(parents=True, exist_ok=True)
    candidate_source = np.ones(len(candidate_xyz), dtype=np.uint8)
    for colors, suffix in [(None, ""), (candidate_rgb, "RGB_")]:
        for transparent, extension in [(False, ""), (True, "_transparent")]:
            point_plot(args.mvs_output / f"candidate_cloud_{suffix}orthographic{extension}.png",
                       candidate_ortho, candidate_camera_xyz[:, 2], candidate_source, "mvs", bounds,
                       transparent=transparent, point_rgb=colors)
    point_plot(args.mvs_output / "candidate_cloud_orthographic_labeled.png", candidate_ortho,
               candidate_camera_xyz[:, 2], candidate_source, "mvs", bounds,
               title=f"MVS candidate pool: {len(candidate_xyz):,} points (before complement selection)",
               note=f"Same full-cloud orthographic view as R2; {args.view} orientation; no subsampling / occlusion test",
               show_legend=False)
    np.savez_compressed(args.mvs_output / "candidate_cloud_data.npz", xyz=candidate_xyz,
                        rgb_uint8=candidate_rgb, original_source_ply_indices=valid_source_indices[candidate_indices],
                        camera_xyz=candidate_camera_xyz, ortho_bounds=np.array(bounds))
    candidate_manifest = {
        "kind":"R3_MVS_candidate_pool_scientific_visualization",
        "source_mvs_ply":str(mvs_path), "source_count":original_count,
        "candidate_count":len(candidate_xyz), "candidate_pool_sha256":digest.hexdigest(),
        "candidate_pool_sha256_matches_saved_run":True,
        "candidate_construction":"Exact original loader's seed-0 sorted uniform subset of finite source PLY points; no additional sampling by figure exporter",
        "visualized_point_count":len(candidate_xyz), "view_orientation":args.view,
        "camera_policy":"Same camera rotation and shared full-cloud orthographic bounds as R2; no occlusion test",
        "ortho_bounds":bounds, "raw_data":"candidate_cloud_data.npz",
        "figure_files":["candidate_cloud_orthographic.png", "candidate_cloud_orthographic_transparent.png",
                        "candidate_cloud_RGB_orthographic.png", "candidate_cloud_RGB_orthographic_transparent.png",
                        "candidate_cloud_orthographic_labeled.png"],
        "interpretation":"These are the cached MVS points loaded into the complement candidate pool, not final selected points or a Gaussian render. The original MVS cache itself was already fused/filtered by its generation pipeline.",
        "source_sha256":sha256(mvs_path), "command":"python article/pipeline/tools/export_fern_geometry.py"
    }
    (args.mvs_output / "r3_candidate_cloud_manifest.json").write_text(json.dumps(candidate_manifest, indent=2)+"\n")
    print(json.dumps({"output":str(args.output), "counts":manifest["counts"],
                      "verification":manifest["verification"], "assets":len(manifest["assets"])}, indent=2))


if __name__ == "__main__":
    main()
