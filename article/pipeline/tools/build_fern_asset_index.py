#!/usr/bin/env python3
"""Validate exported real Fern assets and assemble an uncropped preview sheet."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "article/pipeline"
ASSETS = PACKAGE / "fern_llff3"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size=size)


def first_existing(*names: str) -> Path:
    for name in names:
        path = ASSETS / name
        if path.is_file():
            return path
    raise FileNotFoundError(names)


def main() -> None:
    images_manifest = json.loads((ASSETS / "manifest_images.json").read_text())
    geometry_manifest = json.loads((ASSETS / "R2_geometry/manifest_geometry.json").read_text())
    depths_manifest = json.loads((ASSETS / "R3_mvs_prior/manifest_depths.json").read_text())
    replay = json.loads((ASSETS / "R5_pruning/manifest.json").read_text())
    if replay["status"] != "captured_replayed_event":
        raise RuntimeError("R5 replay has not completed successfully")
    train_names = images_manifest["split_verification"]["training_names"]
    test_names = images_manifest["split_verification"]["test_names"]
    assert set(train_names).isdisjoint(test_names)
    assert [view["image_name"] for view in depths_manifest["views"]] == train_names
    assert images_manifest["source_directory_unchanged"]
    assert geometry_manifest["training_views"] == train_names
    assert all(geometry_manifest["verification"].values())
    assert geometry_manifest["counts"]["base"] + geometry_manifest["counts"]["selected_mvs"] == geometry_manifest["counts"]["combined"]
    event = replay["observed_event"]
    assert event["input_count"] - event["pruned"] == event["output_count"]
    panels = [
        ("R1  Sparse training inputs", "Real RGB / 3 training views / fern",
         [(ASSETS / f"R1_inputs/{name}_training_rgb.png", name) for name in train_names],
         "Original 4032 x 3024 PNGs and camera parameters are also included."),
        ("R2  Geometry complement", "Fixed IMG_4036 camera / projected points, not Gaussian rendering",
         [(first_existing("R2_geometry/base_projection_IMG_4036_compact.png", "R2_geometry/base_projection_IMG_4036_white.png"), "Base: 16,828"),
          (first_existing("R2_geometry/combined_projection_IMG_4036_compact.png", "R2_geometry/combined_projection_IMG_4036_white.png"), "Base + MVS: 116,828")],
         "Blue: inherited base geometry; orange: 100,000 selected MVS points."),
        ("R3  MVSAnywhere prior", "Cached predictions / training views only / shared depth scale",
         [(ASSETS / "R3_mvs_prior/IMG_4036_mvs_depth.png", "Predicted depth: IMG_4036"),
          (first_existing("R3_mvs_prior/candidate_cloud_projection_IMG_4036_compact.png", "R3_mvs_prior/candidate_cloud_orthographic.png"), "MVS candidate pool: 500,000")],
         "Invalid depth is gray; raw arrays preserved; depth is not ground truth."),
        ("R4  Training-view diagnostics", "Final model / iteration 10,000 / dropout OFF / IMG_4036",
         [(ASSETS / "R4_errors/IMG_4036_gt.png", "Training image"),
          (ASSETS / "R4_errors/IMG_4036_render_iter10000.png", "Rendered image"),
          (ASSETS / "R4_errors/IMG_4036_l1_heatmap.png", "RGB L1 error")],
         "Post-hoc diagnostics; EGD / DPP pixel masks are separate PNGs."),
        ("R5  DPP pruning event", "Independent replay / iteration 8,000 / IMG_4036",
         [(ASSETS / "R5_pruning/render_before.png", "Before DPP"),
          (ASSETS / "R5_pruning/pruned_projection.png", "Actual removed centers"),
          (ASSETS / "R5_pruning/render_after.png", "After DPP")],
         f"{event['input_count']:,} -> {event['output_count']:,} Gaussians; {event['pruned']:,} removed in this replay."),
        ("R6  Held-out novel views", "Original final model / iteration 10,000 / fixed test-view selection",
         [(ASSETS / "R6_novel_views/test_00000_IMG_4026_render_iter10000.png", "IMG_4026 (test)"),
          (ASSETS / "R6_novel_views/test_00001_IMG_4034_render_iter10000.png", "IMG_4034 (test)")],
         "These are model renders, not input images; corresponding GT is included."),
    ]
    card_w, card_h, gap, pad = 900, 470, 24, 24
    canvas = Image.new("RGB", (3 * card_w + 4 * gap, 2 * card_h + 3 * gap + 80), "#f3f6fa")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 18), "FERN | REAL PIPELINE ASSETS", font=font(36, True), fill="#182b45")
    draw.text((gap, 61), "Preview only: use the original separate PNGs in your pipeline figure.", font=font(20), fill="#4d6075")
    selection = []
    for panel_index, (title, subtitle, items, note) in enumerate(panels):
        x = gap + (panel_index % 3) * (card_w + gap)
        y = 100 + (panel_index // 3) * (card_h + gap)
        draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=18, fill="white", outline="#d6e1ed", width=2)
        draw.text((x + pad, y + 20), title, font=font(29, True), fill="#203a5b")
        draw.text((x + pad, y + 63), subtitle, font=font(17), fill="#4d6075")
        item_w = (card_w - 2 * pad - 12 * (len(items) - 1)) // len(items)
        for item_index, (path, label) in enumerate(items):
            box_x = x + pad + item_index * (item_w + 12)
            box_y = y + 109
            with Image.open(path) as raw:
                rgba = raw.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                white.alpha_composite(rgba)
                # Fit, never crop: point-cloud extents and error-map regions are preserved.
                thumb = ImageOps.contain(white.convert("RGB"), (item_w, 280), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (box_x + (item_w - thumb.width) // 2, box_y + (280 - thumb.height) // 2))
            draw.text((box_x + item_w / 2, y + 397), label, font=font(18), fill="#203a5b", anchor="mt")
            selection.append({"panel": title, "label": label, "source": str(path.relative_to(ASSETS))})
        draw.text((x + pad, y + 438), note, font=font(16), fill="#4d6075")
    canvas.save(PACKAGE / "fern_assets_preview.png")
    pngs = []
    for path in sorted(ASSETS.rglob("*.png")):
        if "replay_run" in path.parts or any(part.startswith("setup_failure_") for part in path.parts):
            continue
        with Image.open(path) as im:
            size, mode = im.size, im.mode
            im.verify()
        pngs.append({"path": str(path.relative_to(ASSETS)), "width_height": list(size),
                     "mode": mode, "bytes": path.stat().st_size, "sha256": digest(path)})
    source_manifests = [ASSETS / "manifest_images.json", ASSETS / "R2_geometry/manifest_geometry.json",
                        ASSETS / "R3_mvs_prior/manifest_depths.json", ASSETS / "R3_mvs_prior/r3_candidate_cloud_manifest.json",
                        ASSETS / "R5_pruning/manifest.json"]
    source_manifests.extend(path for path in (
        ASSETS / "R2_geometry/manifest_geometry_compact.json",
        ASSETS / "R3_mvs_prior/r3_candidate_cloud_compact_manifest.json",
    ) if path.is_file())
    index = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "LLFF", "scene": "fern", "n_training_views": 3,
        "source_model": images_manifest["source_model"],
        "training_images": train_names, "all_test_images": test_names,
        "novel_render_views_used": ["IMG_4026", "IMG_4034"],
        "initial_counts": {"base": 16828, "MVS_candidate_pool": 500000,
                           "MVS_selected": 100000, "combined": 116828},
        "final_model_gaussians": images_manifest["gaussian_count"],
        "r4_iteration": 10000, "r5_iteration": 8000,
        "r5_is_independent_replay": True, "r5_event": event,
        "preview_composition": "Aspect-ratio-preserving thumbnails; no crop; originals unchanged",
        "preview_selection": selection,
        "source_manifests": {str(p.relative_to(ASSETS)): digest(p) for p in source_manifests},
        "png_count": len(pngs), "png_files": pngs,
        "no_AI_generated_experimental_images": True,
        "limitations": ["Inherited COLMAP dense base cloud has unverified reconstruction-camera provenance.",
                        "Legacy MVS cache has image names but no pose/intrinsics hash.",
                        "R2/R3 center projections do not evaluate occlusion or Gaussian compositing.",
                        "R4 is final-model post-hoc diagnostics; R5 is a newly observed event in a matching-configuration replay.",
                        "Historical source run used a different commit with dirty worktree; R5 is not a verified historical-code reproduction.",
                        "R5 event timings include observation/export overhead and are not algorithm performance measurements.",
                        "These assets explain the pipeline, not independent evidence of performance improvement."],
    }
    (ASSETS / "asset_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps({"verified_PNGs": len(pngs), "preview": str(PACKAGE / "fern_assets_preview.png"),
                      "index": str(ASSETS / "asset_index.json")}, indent=2))


if __name__ == "__main__":
    main()
