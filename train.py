#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import json
import random
import subprocess
import time
import numpy as np
import torch
import torchvision
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.gdr import GDR_OPACITY_REDUCTION, GDR_REFERENCE_COMMIT, GDR_SPLIT_DISTANCE
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from torchvision.utils import save_image
from torch import nn
import copy
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def validate_main_method_options(dataset, opt):
    """Keep fresh training on the retained complement_gdr protocol.

    Scene and config loading retain the shared initialization primitives needed
    to render existing models. Only this training entry point chooses a method.
    """
    if opt.densification_method != "gdr":
        raise ValueError("Only complement_gdr training is supported: densification_method must be gdr")
    if getattr(dataset, "mvs_init_strategy", "replace") != "replace":
        raise ValueError("complement_gdr requires mvs_init_strategy=replace")
    if getattr(dataset, "coverage_evidence_audit", ""):
        from utils.coverage_evidence import validate_research_request
        validate_research_request(dataset, opt)
        return
    mode = dataset.mvs_complement_mode
    init_mode = dataset.init_mode
    coverage = init_mode == "mvs_anywhere" and mode == "coverage"
    blender_random = (
        os.path.isfile(os.path.join(dataset.source_path, "transforms_train.json"))
        and init_mode == "colmap_dense" and mode == "none"
        and bool(dataset.rand_pcd)
    )
    if not (coverage or blender_random):
        raise ValueError(
            "complement_gdr requires init_mode=mvs_anywhere and mvs_complement_mode=coverage; "
            "Blender may instead use colmap_dense, mode=none, and rand_pcd"
        )


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, seed):
    validate_main_method_options(dataset, opt)
    if getattr(dataset, "coverage_evidence_audit", "") and (checkpoint or seed not in (0, 1, 2)):
        raise ValueError("Coverage evidence runs start from scratch with training seed 0, 1 or 2")
    torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    initial_point_count = int(gaussians.get_xyz.shape[0])
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    test_imgs_dir = os.path.join(args.model_path, "test_imgs/")
    os.makedirs(test_imgs_dir, exist_ok = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    bg_mask = None
    loss_accum = 0
    pseudo_stack = None
    convergence_curve = []

    def report_and_save(iteration, loss, elapsed):
        evaluation = training_report(
            dataset, tb_writer, iteration, loss, l1_loss, elapsed,
            testing_iterations, scene, render, (pipe, background),
        )
        if evaluation is not None:
            convergence_curve.append(evaluation)
            with open(os.path.join(dataset.model_path, "convergence.json"), "w") as stream:
                json.dump(convergence_curve, stream, indent=2, sort_keys=True)
        if iteration in saving_iterations:
            print("\n[ITER {}] Saving Gaussians".format(iteration))
            scene.save(iteration)

    for iteration in range(first_iter, opt.iterations + 1):        
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        gt_image = viewpoint_cam.original_image.cuda()

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, is_train=True, iteration=iteration)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        Ll1 = l1_loss(image, gt_image)
        ssim_value = ssim(image, gt_image)
        loss = Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            if iteration > opt.densify_from_iter:
                loss_accum += loss.clone().detach().item()

            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Original DropGaussian ordering: report/save, ADC/reset, optimizer.
            report_and_save(iteration, loss, iter_start.elapsed_time(iter_end))

            # Densification
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = None
                    gaussians.densify_and_prune_gdr(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    torch.cuda.synchronize()
    repository_root = os.path.dirname(os.path.abspath(__file__))
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            text=True,
        ).strip()
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=repository_root,
                text=True,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        git_commit = None
        git_dirty = None
    # Record the initializer actually used, not merely the requested CLI mode.
    # In particular, the Blender complement protocol uses random base points.
    effective_init_mode = scene.initialization_metadata["mode"]
    protocol = {
        "dataset_name": str(dataset.dataset_name).lower(),
        "source_path": dataset.source_path,
        "resolution": int(dataset.resolution),
        "white_background": bool(dataset.white_background),
        "rand_pcd": scene.effective_rand_pcd,
        "n_views": int(dataset.n_views),
        "iterations": int(opt.iterations),
        "seed": int(seed),
        "train_camera_names": scene.train_camera_names,
        "test_camera_names": scene.test_camera_names,
        "base_initialization_sha256": scene.base_initialization_sha256,
    }
    manifest = {
        "status": "completed",
        "method": (
            "DirectMVS-DG"
            if effective_init_mode == "mvs_anywhere"
            else "DropGaussian"
        ) + "+GDR",
        "metricboost_mode": "dropgaussian",
        "init_mode": effective_init_mode,
        "requested_init_mode": dataset.init_mode,
        "initialization_source": scene.initialization_metadata,
        "source_path": dataset.source_path,
        "model_path": dataset.model_path,
        "scene": os.path.basename(os.path.normpath(dataset.source_path)),
        "seed": int(seed),
        "mask_seed": int(seed),
        "n_views": int(dataset.n_views),
        "iterations": int(opt.iterations),
        "completed_iterations": int(opt.iterations),
        "initial_point_count": initial_point_count,
        "gaussian_count": int(gaussians.get_xyz.shape[0]),
        "convergence_curve": convergence_curve,
        "final_pruning": None,
        "densification_and_pruning": "gdr_with_original_pruning",
        "densification_method": "gdr",
        "gdr_settings": {
            "split_distance": GDR_SPLIT_DISTANCE,
            "opacity_reduction": GDR_OPACITY_REDUCTION,
            "reference_commit": GDR_REFERENCE_COMMIT,
            "candidate_selection": "original_dropgaussian_gradient_threshold",
        },
        "training_time": time.perf_counter() - training_start,
        "peak_vram": int(torch.cuda.max_memory_allocated()),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "protocol": protocol,
        "command": list(sys.argv),
    }
    if getattr(dataset, "coverage_evidence_audit", ""):
        manifest["coverage_evidence"] = scene.coverage_evidence
        manifest["method"] = "CoverageEvidence-" + scene.coverage_evidence["group"] + "+GDR"
    with open(os.path.join(dataset.model_path, "manifest.json"), "w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(args, tb_writer, iteration, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        # tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        evaluation = {
            "iteration": int(iteration),
            "gaussian_count": int(scene.gaussians.get_xyz.shape[0]),
        }
        final_evaluation = iteration == max(testing_iterations)
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(len(scene.getTrainCameras()))]})

        for config in validation_configs:
            if final_evaluation:
                render_path = os.path.join(args.model_path, config['name'], "ours_{}".format(iteration), "renders")
                gts_path = os.path.join(args.model_path, config['name'], "ours_{}".format(iteration), "gt")
                os.makedirs(render_path, exist_ok=True)
                os.makedirs(gts_path, exist_ok=True)
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = render_pkg["render"]
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    if final_evaluation:
                        torchvision.utils.save_image(image, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
                        torchvision.utils.save_image(gt_image, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                evaluation[config['name'] + "_psnr"] = float(psnr_test.item())
                evaluation[config['name'] + "_l1"] = float(l1_test.item())
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()
        return evaluation
    return None

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5000, 10000,])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.seed)

    # All done
    print("\nTraining complete.")
