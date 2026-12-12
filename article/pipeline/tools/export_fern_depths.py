#!/usr/bin/env python3
"""Export true cached MVS depth arrays and display-only colour maps (no inference)."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "output/mvs_complement_egd_fastgs/coverage/keep_base/llff3/fern"
DEFAULT_OUTPUT = ROOT / "article/pipeline/fern_llff3/R3_mvs_prior"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source_metadata = args.model_path / "complement_initialization.json"
    metadata = json.loads(source_metadata.read_text())
    cache_path = Path(metadata["depth_cache_path"])
    cache_hash = sha256(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        depths = cache["depths"]
        masks = cache["masks"]
        names = cache["image_names"].tolist()
    if names != metadata["training_image_names"]:
        raise ValueError("MVS cache view order does not match the source training run")
    if depths.shape != masks.shape or depths.ndim != 3 or len(names) != len(depths):
        raise ValueError("Unexpected depth cache shapes")
    valid = masks.astype(bool) & np.isfinite(depths) & (depths > 0)
    if int(valid.sum()) != metadata["valid_depth_pixel_count"]:
        raise ValueError("Depth validity count differs from recorded initialization")
    valid_depths = depths[valid]
    lo, hi = [float(x) for x in np.percentile(valid_depths, [1, 99])]
    if not hi > lo:
        raise ValueError("Degenerate depth range")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "cached_depths_masks.npz", depths=depths, masks=masks,
                        valid=valid, image_names=np.asarray(names))
    cmap = plt.get_cmap("turbo_r")
    norm = matplotlib.colors.Normalize(vmin=lo, vmax=hi, clip=True)
    view_records = []
    for index, name in enumerate(names):
        depth, good = depths[index], valid[index]
        safe_depth = np.where(good, depth, lo)
        rgba = (cmap(norm(safe_depth)) * 255).round().astype(np.uint8)
        rgba[..., 3] = good.astype(np.uint8) * 255
        rgb = rgba[..., :3].copy()
        rgb[~good] = 245
        Image.fromarray(rgb).save(output / f"{name}_mvs_depth.png")
        Image.fromarray(rgba).save(output / f"{name}_mvs_depth_transparent.png")
        Image.fromarray(good.astype(np.uint8) * 255).save(output / f"{name}_valid_mask.png")
        np.save(output / f"{name}_depth.npy", depth, allow_pickle=False)
        fig, ax = plt.subplots(figsize=(9.6, 7.8), dpi=160)
        ax.imshow(rgb)
        ax.set_axis_off()
        ax.set_title(f"{name} | Cached MVS depth (not ground truth)", fontsize=14)
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                          ax=ax, fraction=0.045, pad=0.025)
        cb.set_label("Camera-z depth (scene units)")
        fig.text(0.5, 0.035, "Shared scale across 3 training views; invalid pixels light gray; display P1-P99",
                 ha="center", fontsize=10)
        fig.savefig(output / f"{name}_mvs_depth_labeled.png", facecolor="white")
        plt.close(fig)
        values = depth[good]
        view_records.append({
            "image_name": name, "array_index": index,
            "native_width_height": [int(depth.shape[1]), int(depth.shape[0])],
            "valid_pixel_count": int(good.sum()), "valid_pixel_fraction": float(good.mean()),
            "valid_depth_min_max": [float(values.min()), float(values.max())],
            "display_clipped_low_fraction": float((values < lo).mean()),
            "display_clipped_high_fraction": float((values > hi).mean()),
            "files": [f"{name}_mvs_depth.png", f"{name}_mvs_depth_transparent.png",
                      f"{name}_valid_mask.png", f"{name}_depth.npy", f"{name}_mvs_depth_labeled.png"],
        })
    fig, axes = plt.subplots(1, len(names), figsize=(15, 4.4), dpi=180)
    for ax, name in zip(np.atleast_1d(axes), names):
        with Image.open(output / f"{name}_mvs_depth.png") as im:
            ax.imshow(im)
        ax.set_title(name, fontsize=14)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.015, right=0.9, top=0.84, bottom=0.13, wspace=0.025)
    cax = fig.add_axes([0.925, 0.2, 0.012, 0.55])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label="Camera-z depth (scene units)")
    fig.suptitle("R3 | MVSAnywhere cached depths - training views only", fontsize=18)
    fig.text(0.5, 0.035, "Native depth 1920 x 1440 | Same display scale | Near: red, far: blue | Invalid: gray",
             ha="center", fontsize=11)
    fig.savefig(output / "R3_depth_contact_sheet.png", facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 1.2), dpi=160)
    fig.subplots_adjust(bottom=0.5, top=0.82)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax,
                 orientation="horizontal", label="Camera-z depth (scene units); shared P1-P99 display range")
    fig.savefig(output / "shared_depth_colorbar.png", facecolor="white")
    plt.close(fig)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": str(args.model_path.resolve()),
        "source_cache": str(cache_path), "source_cache_sha256": cache_hash,
        "source_metadata_sha256": sha256(source_metadata),
        "script_sha256": sha256(Path(__file__)),
        "kind": "existing_MVSAnywhere_predictions_not_ground_truth",
        "inference_reexecuted": False, "network_trained": False,
        "raw_arrays_preserved": True, "raw_dtype": str(depths.dtype),
        "validity": "original_cache_mask AND finite_depth AND depth>0",
        "valid_depth_pixel_count": int(valid.sum()),
        "units": "scene units; camera-z interpretation used by geometry-complement code; not calibrated meters",
        "calibration_provenance": metadata["depth_cache_calibration_provenance"],
        "display": {"colormap": "turbo_r", "vmin": lo, "vmax": hi,
                    "range_policy": "pooled P1/P99 of valid cached depths, identical across three views",
                    "raw_data_clipped": False, "PNG_only_clipped": True,
                    "invalid_background_rgb": [245, 245, 245]},
        "views": view_records,
        "warnings": ["Depth validity is the cached filtering mask, not a calibrated confidence probability.",
                     "These are predicted depths in input views, not novel-view ground-truth depth.",
                     "Native depth grid is different from the 504x378 training/render grid."],
    }
    produced = [output / "cached_depths_masks.npz", output / "R3_depth_contact_sheet.png",
                output / "shared_depth_colorbar.png"]
    produced.extend(output / filename for record in view_records for filename in record["files"])
    manifest["outputs_sha256"] = {path.name: sha256(path) for path in produced}
    if sha256(cache_path) != cache_hash:
        raise RuntimeError("Source MVS cache changed during export")
    (output / "manifest_depths.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output), "image_names": names,
                      "valid_pixels": int(valid.sum()), "shared_depth_range": [lo, hi],
                      "output_files": len(produced) + 1}, indent=2))


if __name__ == "__main__":
    main()
