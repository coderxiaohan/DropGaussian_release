#!/usr/bin/env python3
"""Export real fern pipeline imagery without constructing Scene or training.

Run from the repository root:
  CUDA_VISIBLE_DEVICES=6 /home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python \
      article/pipeline/tools/export_fern_images.py

R4 is a post-hoc diagnosis of the final iteration-10000 PLY, not a replay of
the iteration-8000 pruning event. Its masks are image-space error regions,
not Gaussian-level densification/pruning/protection decisions.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
LEGACY_DEPENDENCIES = (
    "gaussian_renderer/fastgs_pruning.py",
    "utils/view_consistent_density.py",
)
missing = [path for path in LEGACY_DEPENDENCIES if not (REPO / path).is_file()]
if missing:
    raise SystemExit(
        "Historical EGD/DPP image exporter requires the saved implementation "
        "exp/mvs-vcd-vcp@e052a19. Run it from that revision; no output was written. "
        "Missing dependencies: " + ", ".join(missing)
    )
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
import torch

from gaussian_renderer import render
from gaussian_renderer.fastgs_pruning import fastgs_error_mask
from scene.cameras import Camera
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat
from scene.gaussian_model import GaussianModel
from utils.general_utils import PILtoTorch
from utils.graphics_utils import focal2fov
from utils.view_consistent_density import high_error_mask


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_namespace(path):
    expression = ast.parse(Path(path).read_text(), mode="eval").body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name) or expression.func.id != "Namespace" or expression.args:
        raise ValueError("Expected a keyword-only argparse Namespace")
    return SimpleNamespace(**{item.arg: ast.literal_eval(item.value) for item in expression.keywords})


def rgb8(values):
    """The same round-half-up conversion used by torchvision.save_image."""
    return np.clip(np.asarray(values) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_rgb(path, values):
    Image.fromarray(rgb8(values), mode="RGB").save(path)


def snapshot(folder):
    return {str(p.relative_to(folder)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in folder.rglob("*") if p.is_file()}


def camera_record(name, intrinsic, extrinsic, saved, image_path, rgb, resolution):
    width, height = intrinsic.width, intrinsic.height
    if intrinsic.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL"}:
        fx = fy = float(intrinsic.params[0])
        cx, cy = map(float, intrinsic.params[1:3])
    elif intrinsic.model == "PINHOLE":
        fx, fy, cx, cy = map(float, intrinsic.params[:4])
    else:
        raise ValueError(f"Unsupported camera model: {intrinsic.model}")
    w2c = np.eye(4)
    w2c[:3, :3] = qvec2rotmat(extrinsic.qvec)
    w2c[:3, 3] = extrinsic.tvec
    c2w = np.linalg.inv(w2c)
    np.testing.assert_allclose(c2w[:3, :3], saved["rotation"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(c2w[:3, 3], saved["position"], rtol=0, atol=1e-10)
    np.testing.assert_allclose([fx, fy], [saved["fx"], saved["fy"]], rtol=0, atol=1e-8)
    assert [width, height] == [saved["width"], saved["height"]] == list(rgb.size)
    size = [round(rgb.width / resolution), round(rgb.height / resolution)]
    fov_x, fov_y = focal2fov(fx, width), focal2fov(fy, height)
    return {
        "image_name": name, "source_image": str(image_path), "source_sha256": sha256(image_path),
        "saved_camera_id": saved["id"], "colmap_image_id": extrinsic.id,
        "colmap_camera_id": intrinsic.id, "colmap_camera_model": intrinsic.model,
        "colmap_raw_parameters": intrinsic.params.tolist(),
        "original_size_wh": [width, height], "training_size_wh": size,
        "resolution_divisor": resolution, "fov_x_radians": fov_x, "fov_y_radians": fov_y,
        "K_colmap_original": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "K_renderer_training_centered": [[fx * size[0] / width, 0, size[0] / 2],
                                         [0, fy * size[1] / height, size[1] / 2], [0, 0, 1]],
        "intrinsic_note": "The rasterizer uses FoV and centered projection; raw COLMAP principal point/distortion are recorded separately, not silently applied.",
        "world_to_camera": w2c.tolist(), "camera_to_world": c2w.tolist(),
        "camera_convention": "COLMAP/OpenCV world-to-camera; Camera.R stores rotation transposed",
        "resizing": "utils.general_utils.PILtoTorch: PIL.Image.resize default for the RGB source, exactly as current training loader",
    }


def match_existing_gt(model, split, names, tensors):
    """Recover numbered image identity from exact decoded GT pixels."""
    matched = []
    folder = model / split / "ours_10000"
    for gt_path in sorted((folder / "gt").glob("*.png")):
        actual = np.asarray(Image.open(gt_path).convert("RGB"))
        hits = [name for name in names if np.array_equal(actual, rgb8(tensors[name]))]
        if len(hits) != 1:
            raise ValueError(f"Expected one exact GT match for {gt_path}, got {hits}")
        render_path = folder / "renders" / gt_path.name
        if not render_path.is_file():
            raise FileNotFoundError(render_path)
        matched.append({"numbered_filename": gt_path.name, "image_name": hits[0],
                        "gt_path": str(gt_path), "gt_sha256": sha256(gt_path),
                        "render_path": str(render_path), "render_sha256": sha256(render_path),
                        "verification": "exact decoded RGB pixel match to original-source training resize"})
    if sorted(item["image_name"] for item in matched) != sorted(names):
        raise ValueError(f"Existing {split} images do not cover the declared split")
    return matched


def image_difference(new_rgb, old_path):
    old = np.asarray(Image.open(old_path).convert("RGB"))
    new = rgb8(new_rgb)
    delta = np.abs(new.astype(np.int16) - old.astype(np.int16))
    return {"reference_path": str(old_path), "mean_absolute_8bit_difference": float(delta.mean()),
            "maximum_8bit_difference": int(delta.max()),
            "exact_channel_fraction": float((delta == 0).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=REPO / "output/mvs_complement_egd_fastgs/coverage/keep_base/llff3/fern")
    parser.add_argument("--output", type=Path, default=REPO / "article/pipeline/fern_llff3")
    args = parser.parse_args()
    model, output = args.model.resolve(), args.output.resolve()
    if output == model or model in output.parents:
        raise ValueError("Export destination must be outside the source model directory")
    before = snapshot(model)
    manifest = json.loads((model / "manifest.json").read_text())
    cfg = parse_namespace(model / "cfg_args")
    protocol = manifest["protocol"]
    assert cfg.resolution == protocol["resolution"] == 8
    assert cfg.n_views == protocol["n_views"] == 3
    assert manifest["completed_iterations"] == 10000 and manifest["status"] == "completed"
    assert not cfg.white_background and cfg.eval and cfg.images == "images"
    dataset = Path(cfg.source_path).resolve()
    assert dataset == Path(protocol["source_path"]).resolve()
    extrinsics = read_extrinsics_binary(str(dataset / "sparse/0/images.bin"))
    intrinsics = read_intrinsics_binary(str(dataset / "sparse/0/cameras.bin"))
    ordered = sorted(extrinsics.values(), key=lambda item: Path(item.name).stem)
    all_names = [Path(item.name).stem for item in ordered]
    tests = [name for index, name in enumerate(all_names) if index % 8 == 0]
    pool = [name for index, name in enumerate(all_names) if index % 8 != 0]
    selected = [round(float(value)) for value in np.linspace(0, len(pool) - 1, cfg.n_views)]
    trains = [name for index, name in enumerate(pool) if index in selected]
    assert trains == protocol["train_camera_names"] == ["IMG_4027", "IMG_4036", "IMG_4045"]
    assert tests == protocol["test_camera_names"] == ["IMG_4026", "IMG_4034", "IMG_4042"]
    saved_cameras = json.loads((model / "cameras.json").read_text())
    assert [row["img_name"] for row in saved_cameras] == tests + trains
    saved_by_name = {row["img_name"]: row for row in saved_cameras}
    by_name = {Path(item.name).stem: item for item in ordered}
    records, original, resized = {}, {}, {}
    for name in trains + tests:
        ext = by_name[name]
        image_path = dataset / cfg.images / Path(ext.name).name
        original[name] = Image.open(image_path).convert("RGB")
        records[name] = camera_record(name, intrinsics[ext.camera_id], ext, saved_by_name[name], image_path, original[name], cfg.resolution)
        resized[name] = PILtoTorch(original[name], tuple(records[name]["training_size_wh"]))[:3].permute(1, 2, 0).numpy()
    existing = {split: match_existing_gt(model, split, names, resized)
                for split, names in (("train", trains), ("test", tests))}
    assert [row["image_name"] for row in existing["test"]] == tests
    selected_test_indices = [0, len(tests) // 2]
    selected_tests = [tests[index] for index in selected_test_indices]
    paths = {key: output / name for key, name in (("r1", "R1_inputs"), ("r4", "R4_errors"), ("r6", "R6_novel_views"))}
    for folder in paths.values():
        folder.mkdir(parents=True, exist_ok=True)
    for name in trains:
        original[name].save(paths["r1"] / f"{name}_original_rgb.png")
        save_rgb(paths["r1"] / f"{name}_training_rgb.png", resized[name])
        write_json(paths["r1"] / f"{name}_camera.json", records[name])
    write_json(paths["r1"] / "training_cameras.json", {
        "ordered_training_names": trains, "training_camera_count": 3,
        "cameras": [records[name] for name in trains], "existing_numbered_gt_mapping": existing["train"]})
    print("Verified splits and exact GT identity:", json.dumps(existing), flush=True)

    ply = model / "point_cloud/iteration_10000/point_cloud.ply"
    source_files = [model / "manifest.json", model / "cfg_args", model / "cameras.json", ply]
    hashes_before = {str(path): sha256(path) for path in source_files}
    gaussians = GaussianModel(cfg.sh_degree)
    gaussians.load_ply(str(ply))
    assert gaussians.get_xyz.shape[0] == manifest["gaussian_count"]
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    q = float(manifest["density_control"]["config"]["error_quantile"])
    dpp_threshold = float(manifest["fastgs_pruning"]["config"]["loss_threshold"])
    assert q == 0.75 and dpp_threshold == 0.1
    rendered, errors, masks_egd, masks_dpp, summaries = {}, {}, {}, {}, {}
    with torch.no_grad():
        for index, name in enumerate(trains + selected_tests):
            record = records[name]
            w2c = np.asarray(record["world_to_camera"])
            image_tensor = torch.from_numpy(resized[name]).permute(2, 0, 1).contiguous()
            camera = Camera(colmap_id=record["colmap_camera_id"], R=w2c[:3, :3].T, T=w2c[:3, 3],
                            FoVx=record["fov_x_radians"], FoVy=record["fov_y_radians"],
                            image=image_tensor, gt_alpha_mask=None, image_name=name, uid=index,
                            bounds=None, data_device="cuda")
            image = render(camera, gaussians, pipe, background, is_train=False)["render"]
            torch.cuda.synchronize()
            assert bool(torch.isfinite(image).all())
            rendered[name] = image.permute(1, 2, 0).cpu().numpy().astype(np.float32)
            if name in trains:
                error = (image - camera.original_image).abs().mean(dim=0)
                errors[name] = error.cpu().numpy()
                masks_egd[name] = high_error_mask(image, camera.original_image, q).cpu().numpy()
                masks_dpp[name] = fastgs_error_mask(image, camera.original_image, dpp_threshold).cpu().numpy()
                low, high = float(error.min()), float(error.max())
                normalized = ((errors[name] - low) / (high - low)) if high != low else np.zeros_like(errors[name])
                summaries[name] = {"rgb_l1_mean": float(error.mean()), "rgb_l1_min": low, "rgb_l1_max": high,
                                   "egd_quantile": q, "egd_cutoff": float(torch.quantile(error.flatten(), q)),
                                   "egd_mask_fraction": float(masks_egd[name].mean()),
                                   "dpp_normalized_threshold": dpp_threshold, "dpp_mask_fraction": float(masks_dpp[name].mean())}
                np.savez_compressed(paths["r4"] / f"{name}_posthoc_iter10000_arrays.npz",
                                    render_rgb=rendered[name], gt_rgb=resized[name], error_rgb_l1=errors[name],
                                    error_minmax_per_view=normalized, egd_pixel_mask=masks_egd[name], dpp_pixel_mask=masks_dpp[name])
            del camera, image
    print("Rendered five cameras with dropout off; Gaussian count", len(gaussians.get_xyz), flush=True)

    vmax = float(np.quantile(np.concatenate([errors[name].ravel() for name in trains]), 0.995))
    norm = Normalize(vmin=0, vmax=vmax, clip=True)
    cmap = matplotlib.colormaps["magma"]
    for name in trains:
        save_rgb(paths["r4"] / f"{name}_render_iter10000.png", rendered[name])
        save_rgb(paths["r4"] / f"{name}_gt.png", resized[name])
        Image.fromarray(np.asarray(cmap(norm(errors[name])) * 255, dtype=np.uint8)[..., :3]).save(paths["r4"] / f"{name}_l1_heatmap.png")
        for label, mask in (("egd", masks_egd[name]), ("dpp", masks_dpp[name])):
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(paths["r4"] / f"{name}_{label}_pixel_mask.png")
            overlay = rendered[name].copy()
            overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array([1, 0.15, 0.1], dtype=np.float32)
            save_rgb(paths["r4"] / f"{name}_{label}_pixel_overlay.png", overlay)
        summaries[name]["heatmap_clipped_fraction"] = float((errors[name] > vmax).mean())
    fig, axes = plt.subplots(3, 5, figsize=(15, 7.4), constrained_layout=True)
    titles = ["Training RGB", "Render @ 10000", "RGB L1 error", "EGD pixel mask (q=0.75)", "DPP pixel mask (>0.1)"]
    for row, name in enumerate(trains):
        values = [resized[name], rendered[name], errors[name], masks_egd[name], masks_dpp[name]]
        for col, value in enumerate(values):
            axes[row, col].imshow(value, cmap=cmap if col == 2 else "gray", norm=norm if col == 2 else None,
                                  vmin=0 if col >= 3 else None, vmax=1 if col >= 3 else None)
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10)
            if col == 0:
                axes[row, col].set_ylabel(name, fontsize=10)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, 2], shrink=0.7, label="mean absolute RGB error; shared scale")
    fig.suptitle("Fern / 3 training views / post-hoc iteration 10000 diagnostics / dropout OFF", fontsize=12)
    fig.savefig(paths["r4"] / "R4_posthoc_error_masks_contact_sheet.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 0.8), constrained_layout=True)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal", label="RGB L1 error (shared three-view scale; clipped at pooled P99.5)")
    fig.savefig(paths["r4"] / "shared_error_colorbar.png", dpi=180, transparent=True)
    plt.close(fig)
    r4_note = {
        "diagnosis": "Post-hoc final-model iteration 10000; NOT iteration-8000 event evidence",
        "dropout": False, "render_source": "float32 GPU output before PNG quantization; renderer itself clamps RGB to [0,1]",
        "array_layout": "render_rgb and gt_rgb: H,W,3 float32; error maps: H,W float32; masks: H,W bool",
        "error_definition": "mean(abs(render_rgb - training_gt_rgb), RGB channels)",
        "egd_pixel_mask": "utils.view_consistent_density.high_error_mask: error > torch.quantile(error.flatten(), 0.75)",
        "dpp_pixel_mask": "gaussian_renderer.fastgs_pruning.fastgs_error_mask: (error-min)/(max-min) > 0.1; constant error maps are empty",
        "mask_scope": "Image-space high-error regions only. Neither mask is a Gaussian deletion mask, EGD support-vote result, or event-local protected lineage.",
        "heatmap_scale": {"vmin": 0, "vmax": vmax, "cmap": "magma", "policy": "pooled RGB-L1 P99.5 across all three training images, identical scale, values above vmax clipped in PNG only"},
        "views": summaries,
    }
    write_json(paths["r4"] / "diagnostics_metadata.json", r4_note)

    novel_records = []
    for index, name in zip(selected_test_indices, selected_tests):
        prefix = f"test_{index:05d}_{name}"
        save_rgb(paths["r6"] / f"{prefix}_render_iter10000.png", rendered[name])
        save_rgb(paths["r6"] / f"{prefix}_gt.png", resized[name])
        np.savez_compressed(paths["r6"] / f"{prefix}_float_rgb.npz", render_rgb=rendered[name], gt_rgb=resized[name])
        old = existing["test"][index]
        novel_records.append({"test_index": index, "image_name": name, "camera": records[name],
                              "existing_numbered_pair": old, "fresh_render_comparison": image_difference(rendered[name], old["render_path"])})
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4), constrained_layout=True)
    for row, name in enumerate(selected_tests):
        axes[row, 0].imshow(rendered[name]); axes[row, 1].imshow(resized[name])
        for col in range(2):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(f"{name} / test index {selected_test_indices[row]}")
    axes[0, 0].set_title("Novel-view render @ 10000"); axes[0, 1].set_title("Held-out ground truth")
    fig.suptitle("Fern held-out views: fixed first and middle test entries", fontsize=12)
    fig.savefig(paths["r6"] / "R6_fixed_novel_views_contact_sheet.png", dpi=180)
    plt.close(fig)
    write_json(paths["r6"] / "heldout_selection_and_cameras.json", {"selection_rule": "index 0 and floor(number_of_test_views/2), selected before rendering; no quality-based selection", "full_test_order": tests, "selected": novel_records})
    assert before == snapshot(model), "Source model directory changed during export"
    assert hashes_before == {str(path): sha256(path) for path in source_files}, "Source hashes changed"
    code_paths = [Path(__file__).resolve(), REPO / "gaussian_renderer/__init__.py", REPO / "gaussian_renderer/fastgs_pruning.py", REPO / "utils/view_consistent_density.py", REPO / "utils/general_utils.py", REPO / "scene/cameras.py"]
    exported = [path for folder in paths.values() for path in sorted(folder.rglob("*")) if path.is_file()]
    result = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(), "source_model": str(model),
        "dataset": str(dataset), "iteration": 10000, "gaussian_count": int(gaussians.get_xyz.shape[0]),
        "source_files_sha256": hashes_before, "source_directory_unchanged": True,
        "code_sha256": {str(path.relative_to(REPO)): sha256(path) for path in code_paths},
        "execution": {"python": sys.executable, "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0), "dropout": False, "training_started": False, "scene_constructed": False},
        "split_verification": {"rule": "name-sorted COLMAP views; test indices divisible by 8; train linspace subset of remaining views", "all_view_order": all_names, "training_names": trains, "test_names": tests, "manifest_and_saved_cameras_agree": True},
        "existing_numbered_image_identity": existing,
        "r4_diagnosis": r4_note,
        "r6_selection": {"test_indices": selected_test_indices, "test_names": selected_tests},
        "artifacts": [{"path": str(path.relative_to(output)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in exported],
        "reproduce": f"CUDA_VISIBLE_DEVICES=6 {sys.executable} article/pipeline/tools/export_fern_images.py",
    }
    write_json(output / "manifest_images.json", result)
    print(json.dumps({"output": str(output), "artifacts": len(exported), "selected_test_views": selected_tests, "source_directory_unchanged": True, "heatmap_vmax": vmax, "novel_render_comparison": [item["fresh_render_comparison"] for item in novel_records]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
