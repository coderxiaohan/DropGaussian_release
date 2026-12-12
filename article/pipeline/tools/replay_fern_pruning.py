#!/usr/bin/env python3
"""Observe a genuine iteration-8000 DPP event in an isolated Fern replay.

This is a new run from the recorded initialization/configuration. It is NOT a
recovery of the source run's missing intermediate state. No training, scoring,
densification, or deletion algorithm is replaced. Hooks only observe/export;
execution stops after the original code writes the first pruning event log.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
LEGACY_DEPENDENCIES = (
    "utils/fastgs_pruning.py",
    "utils/view_consistent_density.py",
    "gaussian_renderer/fastgs_pruning.py",
    "gaussian_renderer/density.py",
)
missing = [path for path in LEGACY_DEPENDENCIES if not (ROOT / path).is_file()]
if missing:
    raise SystemExit(
        "Historical EGD/DPP pruning replay requires the saved implementation "
        "exp/mvs-vcd-vcp@e052a19. Run it from that revision; no output was written. "
        "Missing dependencies: " + ", ".join(missing)
    )
SOURCE = ROOT / "output/mvs_complement_egd_fastgs/coverage/keep_base/llff3/fern"
DEST = ROOT / "article/pipeline/fern_llff3/R5_pruning"
MODEL = DEST / "replay_run"
EVENT_ITERATION = 8000
CAMERA_NAME = "IMG_4036"
sys.path.insert(0, str(ROOT))
# An absolute Conda Python path does not activate its compiler utilities.
# Resolve the already-installed ninja/nvcc from this interpreter's environment.
ENV_PREFIX = Path(sys.executable).resolve().parent.parent
os.environ["PATH"] = str(ENV_PREFIX / "bin") + os.pathsep + os.environ.get("PATH", "")
if (ENV_PREFIX / "bin/nvcc").is_file():
    os.environ.setdefault("CUDA_HOME", str(ENV_PREFIX))
for variable, executable in (("CC", "x86_64-conda-linux-gnu-gcc"),
                             ("CXX", "x86_64-conda-linux-gnu-g++"),
                             ("CUDAHOSTCXX", "x86_64-conda-linux-gnu-g++")):
    if (ENV_PREFIX / "bin" / executable).is_file():
        os.environ.setdefault(variable, str(ENV_PREFIX / "bin" / executable))

import numpy as np
from PIL import Image
import torch

import train
from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from utils.general_utils import safe_state
from utils.sh_utils import SH2RGB


class EventCaptured(Exception):
    """Intentional stop, after DPP and before iteration-8000 optimizer step."""


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def png(path, pixels):
    image = np.asarray(pixels)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def parser_from_source(source):
    parser = argparse.ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5000, 10000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", default=None)
    command = list(source["command"])
    command[command.index("-m") + 1] = str(MODEL)
    args = parser.parse_args(command[1:])
    if args.iterations != 10000 or args.seed != 0 or args.fastgs_prune_interval != EVENT_ITERATION:
        raise ValueError("Expected recorded seed0 / 10000-step / 8000-event protocol")
    if args.start_checkpoint:
        raise ValueError("This exporter expects the source's from-initialization replay")
    args.save_iterations.append(args.iterations)
    return args, lp, op, pp, command


class Observer:
    def __init__(self, source, manifest):
        self.source = source
        self.manifest = manifest
        self.iteration = None
        self.scene = None
        self.camera = None
        self.pipe = None
        self.background = None
        self.before = None
        self.after = None
        self.masks = None
        self.changes = None
        self.diagnostics = None
        self.render_metrics = {}

    def install(self):
        original_scene = train.Scene
        original_render = train.render
        original_evaluate = train.evaluate_fastgs_pruning
        evaluator_code = inspect.unwrap(original_evaluate).__code__
        original_apply = train.apply_fastgs_pruning
        original_report = train.training_report
        observer = self

        def observe_scene(*args, **kwargs):
            scene = original_scene(*args, **kwargs)
            observer.scene = scene
            initialization = scene.initialization_metadata
            expected = observer.source["initialization_source"]["selected_sha256"]
            actual = initialization["selected_sha256"]
            if actual != expected:
                raise RuntimeError(f"Initialization differs: expected {expected}, got {actual}")
            if scene.train_camera_names != observer.source["protocol"]["train_camera_names"]:
                raise RuntimeError("Replay training views differ from source")
            if int(scene.gaussians.get_xyz.shape[0]) != observer.source["initial_point_count"]:
                raise RuntimeError("Replay initialization point count differs from source")
            observer.camera = next(cam for cam in scene.getTrainCameras() if cam.image_name == CAMERA_NAME)
            observer.manifest["initialization_match"] = {
                "same_float32_xyz_rgb_sha256": True,
                "selected_sha256": actual,
                "base_sha256": scene.base_initialization_sha256,
                "point_count": int(scene.gaussians.get_xyz.shape[0]),
                "train_camera_names": scene.train_camera_names,
                "base_point_count": initialization["selected_base_point_count"],
                "mvs_point_count": initialization["mvs_point_count"],
            }
            observer.manifest["initialization_source"] = initialization
            observer.save_camera()
            write_json(DEST / "manifest.json", observer.manifest)
            print("REPLAY_INITIALIZATION_MATCH", actual, flush=True)
            return scene

        def observe_render(*args, **kwargs):
            if kwargs.get("is_train"):
                observer.iteration = kwargs.get("iteration")
            return original_render(*args, **kwargs)

        def observe_evaluate(gaussians, cameras, pipe, background, config, **kwargs):
            if observer.iteration != EVENT_ITERATION:
                raise RuntimeError(f"Unexpected pruning iteration: {observer.iteration}")
            observer.pipe, observer.background = pipe, background
            protection = kwargs.get("protection_mask")
            observer.before = observer.snapshot(gaussians, "before")
            captured = {}

            # Read the original evaluator's actual tensors on its return. This
            # does not reconstruct or substitute the score/deletion algorithm.
            def profile(frame, event, arg):
                if event == "return" and frame.f_code is evaluator_code:
                    for name in ("raw_score", "score", "score_mask", "opacity_mask"):
                        if name in frame.f_locals:
                            captured[name] = array(frame.f_locals[name])

            previous_profile = sys.getprofile()
            sys.setprofile(profile)
            try:
                decision = original_evaluate(gaussians, cameras, pipe, background, config, **kwargs)
            finally:
                sys.setprofile(previous_profile)
            if set(captured) != {"raw_score", "score", "score_mask", "opacity_mask"}:
                raise RuntimeError("Original scoring event did not produce complete evidence")
            candidate = captured["score_mask"] | captured["opacity_mask"]
            protected = array(protection).astype(bool)
            pruned = array(decision.prune_mask).astype(bool)
            observer.masks = {
                **captured,
                "candidate_mask": candidate,
                "protected_mask": protected,
                "candidate_protected_intersection_mask": candidate & protected,
                "pruned_mask": pruned,
                "survivor_mask": ~pruned,
                "before_gaussian_index": np.arange(len(pruned), dtype=np.int64),
                "after_to_before_index": np.flatnonzero(~pruned),
            }
            observer.diagnostics = dict(decision.diagnostics)
            for key, values in (("candidates_before_protection", candidate),
                                ("egd_protected_count", protected),
                                ("blocked_by_egd", candidate & protected),
                                ("requested", pruned)):
                if int(values.sum()) != decision.diagnostics[key]:
                    raise RuntimeError(f"Captured {key} disagrees with actual evaluator")
            if np.any(pruned & protected):
                raise RuntimeError("Protected points unexpectedly marked for deletion")
            np.savez_compressed(DEST / "event_masks_scores.npz", **observer.masks)
            return decision

        def observe_apply(gaussians, decision):
            changes = original_apply(gaussians, decision)
            observer.changes = dict(changes)
            observer.after = observer.snapshot(gaussians, "after")
            survivor = observer.masks["survivor_mask"]
            for name in ("xyz", "scale", "opacity", "rotation", "features"):
                if not np.array_equal(observer.before[name][survivor], observer.after[name]):
                    raise RuntimeError(f"Surviving Gaussian {name} changed unexpectedly")
            observer.export_projections()
            return changes

        def observe_report(*args, **kwargs):
            iteration = args[2]
            if iteration == EVENT_ITERATION and observer.changes is not None:
                # train.py has now appended its own real pruning event JSONL.
                observer.finish()
                raise EventCaptured()
            return original_report(*args, **kwargs)

        train.Scene = observe_scene
        train.render = observe_render
        train.evaluate_fastgs_pruning = observe_evaluate
        train.apply_fastgs_pruning = observe_apply
        train.training_report = observe_report

    def save_camera(self):
        camera = self.camera
        write_json(DEST / "camera.json", {
            "image_name": camera.image_name,
            "width": camera.image_width, "height": camera.image_height,
            "FoVx": camera.FoVx, "FoVy": camera.FoVy,
            "world_view_transform_row_vector": array(camera.world_view_transform).tolist(),
            "full_proj_transform_row_vector": array(camera.full_proj_transform).tolist(),
            "camera_center": array(camera.camera_center).tolist(),
            "pixel_convention": "x=((ndc_x+1)*width-1)/2; y=((ndc_y+1)*height-1)/2",
        })
        png(DEST / "ground_truth.png", array(camera.original_image))

    @torch.no_grad()
    def snapshot(self, gaussians, stage):
        state = {
            "xyz": array(gaussians.get_xyz),
            "scale": array(gaussians.get_scaling),
            "opacity": array(gaussians.get_opacity),
            "rotation": array(gaussians.get_rotation),
            "features": array(gaussians.get_features),
        }
        np.savez_compressed(DEST / f"gaussians_{stage}.npz", **state)
        gaussians.save_ply(str(DEST / f"gaussians_{stage}.ply"))
        torch.save({
            "iteration": EVENT_ITERATION,
            "phase": f"{stage}_dpp_after_egd_cleanup_before_optimizer_step",
            "gaussians_capture": cpu_tree(gaussians.capture()),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "note": "Observed state snapshot; not a full training-loop resume checkpoint.",
        }, DEST / f"state_{stage}.pt")
        rendered = render(self.camera, gaussians, self.pipe, self.background, is_train=False)
        pixels = array(rendered["render"])
        truth = array(self.camera.original_image)
        errors = np.abs(pixels - truth).mean(axis=0)
        np.savez_compressed(DEST / f"render_{stage}_float.npz", rgb=pixels,
                            ground_truth=truth, mean_absolute_rgb_error=errors,
                            rasterizer_visible=array(rendered["visibility_filter"]),
                            rasterizer_radius=array(rendered["radii"]))
        png(DEST / f"render_{stage}.png", pixels)
        png(DEST / f"error_{stage}_fixed_0_0.2.png", errors / 0.2)
        self.render_metrics[stage] = {
            "mean_absolute_rgb_error": float(errors.mean()),
            "psnr": float(-10 * np.log10(np.mean((pixels - truth) ** 2))),
            "point_count": int(len(state["xyz"])),
        }
        return state

    def export_projections(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        xyz = self.before["xyz"]
        homogeneous = np.column_stack((xyz, np.ones(len(xyz), dtype=np.float32)))
        clip = homogeneous @ array(self.camera.full_proj_transform)
        view = homogeneous @ array(self.camera.world_view_transform)
        ndc = clip[:, :2] / clip[:, 3:4]
        width, height = self.camera.image_width, self.camera.image_height
        pixels = (ndc + 1) * np.array([width, height]) / 2 - 0.5
        visible = (view[:, 2] > 0.2) & np.isfinite(pixels).all(axis=1)
        visible &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        visible &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        rgb = np.clip(SH2RGB(self.before["features"][:, 0, :]), 0, 1)
        masks = self.masks
        np.savez_compressed(DEST / "camera_projection_arrays.npz",
                            projected_xy=pixels, camera_z=view[:, 2],
                            in_camera_frame=visible, dc_rgb=rgb,
                            **{key: value for key, value in masks.items() if key.endswith("mask")})
        colors = {"candidate": "#d99520", "protected": "#159c95", "pruned": "#de554e", "intersection": "#7751b8"}

        def draw(ax, mask, color=None, size=0.6):
            indices = np.flatnonzero(mask & visible)
            indices = indices[np.argsort(view[indices, 2])[::-1]]
            ax.scatter(pixels[indices, 0], pixels[indices, 1], s=size,
                       c=rgb[indices] if color is None else color,
                       edgecolors="none", rasterized=True)
            ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
            ax.set_axis_off()

        whole = np.ones(len(xyz), dtype=bool)
        panels = [
            ("point_projection_before", whole, None, "Before DPP"),
            ("point_projection_after", masks["survivor_mask"], None, "After DPP"),
            ("candidate_projection", masks["candidate_mask"], colors["candidate"], "DPP candidates"),
            ("protected_projection", masks["protected_mask"], colors["protected"], "EGD-protected Gaussians"),
            ("pruned_projection", masks["pruned_mask"], colors["pruned"], "Actually removed Gaussians"),
            ("protected_candidate_projection", masks["candidate_protected_intersection_mask"], colors["intersection"], "Candidates retained by protection"),
        ]
        for filename, mask, color, title in panels:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
            draw(ax, mask, color, 3 if "protected" in filename else 0.65)
            ax.set_title(f"{title}  |  n={int(mask.sum()):,}\nReplayed iteration 8000 · {CAMERA_NAME}", fontsize=12)
            fig.tight_layout(pad=0.6)
            fig.savefig(DEST / f"{filename}.png", facecolor="white")
            fig.savefig(DEST / f"{filename}.pdf", facecolor="white")
            plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=180)
        draw(axes[0], whole)
        draw(axes[1], whole, "#e5e7eb", 0.5)
        draw(axes[1], masks["pruned_mask"], colors["pruned"], 1.0)
        draw(axes[1], masks["protected_mask"], colors["protected"], 7)
        draw(axes[1], masks["candidate_protected_intersection_mask"], colors["intersection"], 11)
        draw(axes[2], masks["survivor_mask"])
        axes[0].set_title(f"Before DPP · {len(xyz):,} Gaussians")
        axes[1].set_title(f"Removed {int(masks['pruned_mask'].sum()):,} · protected {int(masks['protected_mask'].sum()):,}")
        axes[2].set_title(f"After DPP · {len(self.after['xyz']):,} Gaussians")
        fig.suptitle(f"Observed pruning event in a replay · iteration 8000 · camera {CAMERA_NAME}", fontsize=13)
        legend = [Line2D([], [], marker="o", linestyle="", color=colors[key], label=label)
                  for key, label in (("pruned", "Actually removed"), ("protected", "EGD protected"), ("intersection", "Candidate vetoed by protection"))]
        fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 0.93))
        fig.savefig(DEST / "pruning_triptych.png", facecolor="white")
        fig.savefig(DEST / "pruning_triptych.pdf", facecolor="white")
        plt.close(fig)
        self.manifest["projection"] = {
            "type": "Gaussian center projection, not alpha-composited Gaussian render",
            "camera": CAMERA_NAME, "occlusion_culling": False,
            "point_color": "degree-zero SH RGB; no view-dependent SH",
            "depth_order": "far to near for center markers",
            "in_frame_counts": {key: int((value & visible).sum()) for key, value in masks.items() if key.endswith("mask")},
            "colors": colors,
        }

    def finish(self):
        log = MODEL / "fastgs_pruning.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        event = next(item for item in events if item.get("iteration") == EVENT_ITERATION)
        if event["pruned"] != self.changes["pruned"]:
            raise RuntimeError("Original event log disagrees with capture")
        write_json(DEST / "observed_event.json", event)
        self.manifest.update({
            "status": "captured_replayed_event",
            "observed_event": event,
            "render_metrics": self.render_metrics,
            "checks": {
                "candidate_counts_match_original_evaluator": True,
                "protected_gaussians_not_deleted": True,
                "survivor_attributes_exactly_unchanged_by_deletion": True,
                "original_training_event_log_written": True,
            },
        })
        print("REPLAY_EVENT_CAPTURED", json.dumps(event, sort_keys=True), flush=True)


def main():
    started = time.time()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=2; other GPUs are out of scope")
    if MODEL.exists():
        raise FileExistsError(f"Refusing to reuse existing replay output: {MODEL}")
    source = json.loads((SOURCE / "manifest.json").read_text())
    args, lp, op, pp, command = parser_from_source(source)
    DEST.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    manifest = {
        "status": "replay_started", "artifact_kind": "observed_replayed_training_event",
        "provenance_note": "New run with matching source initialization and configuration; not recovered original-run intermediate Gaussians or a pointwise-exact historical reproduction.",
        "source_run": str(SOURCE), "source_manifest_sha256": digest(SOURCE / "manifest.json"),
        "source_git_commit": source["git_commit"], "source_git_dirty": source["git_dirty"],
        "replay_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_recorded_event": source["fastgs_pruning"]["events"][0],
        "replay_training_arguments": command, "exporter_command": sys.argv,
        "training_configuration_iterations": args.iterations, "captured_iteration": EVENT_ITERATION,
        "stop_phase": "after original DPP event log; before iteration-8000 optimizer update",
        "seed": args.seed, "gpu_physical_index": 2, "cpu_threads": 4,
        "python_executable": sys.executable, "cuda_home": os.environ.get("CUDA_HOME"),
        "compiler_environment": {key: os.environ.get(key) for key in ("CC", "CXX", "CUDAHOSTCXX")},
        "camera_name": CAMERA_NAME, "render_dropout": False,
        "event_input_phase": "after actual EGD clone/split and native cleanup at iteration 8000",
        "protection_semantics": "this-event actual clone parents/children and split children surviving native cleanup",
        "error_visualization": "absolute RGB error mean, fixed grayscale interval [0, 0.2], clipped only for PNG; NPZ retains full float values",
        "algorithm_changes": [],
        "observation_hooks": ["Scene initialization verification", "training iteration observation", "actual evaluator return tensors", "pre/post original apply_fastgs_pruning", "stop after original pruning log"],
        "code_sha256": {str(path.relative_to(ROOT)): digest(path) for path in [
            Path(__file__), ROOT / "train.py", ROOT / "scene/gaussian_model.py",
            ROOT / "utils/fastgs_pruning.py", ROOT / "utils/view_consistent_density.py",
            ROOT / "utils/mvs_complement.py", ROOT / "gaussian_renderer/__init__.py",
            ROOT / "gaussian_renderer/fastgs_pruning.py"]},
    }
    write_json(DEST / "manifest.json", manifest)
    observer = Observer(source, manifest)
    with (DEST / "replay.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            train.args = args
            train.TENSORBOARD_FOUND = False
            observer.install()
            safe_state(args.quiet)
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.autograd.set_detect_anomaly(args.detect_anomaly)
            train.training(lp.extract(args), op.extract(args), pp.extract(args),
                           args.test_iterations, args.save_iterations,
                           args.checkpoint_iterations, args.start_checkpoint,
                           args.debug_from, args.seed)
            raise RuntimeError("Training returned without capturing the expected event")
        except EventCaptured:
            manifest["elapsed_wall_seconds"] = time.time() - started
            manifest["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            manifest["artifact_sha256"] = {str(path.relative_to(DEST)): digest(path)
                                            for path in sorted(DEST.glob("*"))
                                            if path.is_file() and path.name not in {"manifest.json", "replay.log"}}
            write_json(DEST / "manifest.json", manifest)
            write_json(MODEL / "manifest.json", manifest)
            print("Replay stopped cleanly after the captured DPP event.", flush=True)
        except Exception as error:
            manifest.update(status="failed", error=repr(error), elapsed_wall_seconds=time.time() - started)
            write_json(DEST / "manifest.json", manifest)
            traceback.print_exc()
            raise
    print(json.dumps({"status": manifest["status"], "destination": str(DEST),
                      "elapsed_wall_seconds": manifest["elapsed_wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
