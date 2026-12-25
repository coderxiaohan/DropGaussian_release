"""GDR training preserves the original rendering and optimizer contracts."""

import ast
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from arguments import ModelParams, OptimizationParams, ParamGroup


REPO_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DROPGAUSSIAN = "c13da4a"


def _original_source(relative_path):
    return subprocess.check_output(
        ["git", "show", f"{ORIGINAL_DROPGAUSSIAN}:{relative_path}"],
        cwd=REPO_ROOT,
    )


def _class_source(source, name):
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.ClassDef) and node.name == name)
    return ast.get_source_segment(source, node)


class OriginalDropGaussianBaselineTest(unittest.TestCase):
    def test_renderer_matches_original_ast(self):
        path = "gaussian_renderer/__init__.py"
        current = ast.parse((REPO_ROOT / path).read_text())
        original = ast.parse(_original_source(path))
        self.assertEqual(ast.dump(current), ast.dump(original))

    def test_every_original_gaussian_model_method_is_unchanged(self):
        path = "scene/gaussian_model.py"
        original = _class_source(_original_source(path).decode(), "GaussianModel")
        current = _class_source((REPO_ROOT / path).read_text(), "GaussianModel")
        original_methods = {node.name: ast.dump(node) for node in ast.parse(original).body[0].body
                            if isinstance(node, ast.FunctionDef)}
        current_methods = {node.name: ast.dump(node) for node in ast.parse(current).body[0].body
                           if isinstance(node, ast.FunctionDef)}
        for name, body in original_methods.items():
            with self.subTest(method=name):
                self.assertEqual(current_methods[name], body)

    def test_optimizer_defaults_match_original_source_exactly(self):
        path = "arguments/__init__.py"
        namespace = {"ParamGroup": ParamGroup}
        exec(_class_source(_original_source(path).decode(), "OptimizationParams"), namespace)
        original_parser = ArgumentParser()
        namespace["OptimizationParams"](original_parser)
        current_parser = ArgumentParser()
        params = OptimizationParams(current_parser)
        current = vars(params.extract(current_parser.parse_args([])))
        self.assertEqual(current.pop("densification_method"), "gdr")
        self.assertEqual(current, vars(original_parser.parse_args([])))

    def test_densification_method_accepts_gdr_and_rejects_unknown_methods(self):
        parser = ArgumentParser()
        params = OptimizationParams(parser)
        self.assertEqual(params.extract(parser.parse_args(["--densification_method", "gdr"])).densification_method, "gdr")
        for method in ("original", "las", "unknown"):
            with self.subTest(method=method), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["--densification_method", method])


class MainMethodOptionsTest(unittest.TestCase):
    def setUp(self):
        parser = ArgumentParser()
        model = ModelParams(parser)
        optimizer = OptimizationParams(parser)
        args = parser.parse_args([])
        self.dataset, self.opt = model.extract(args), optimizer.extract(args)
        temporary = tempfile.TemporaryDirectory(prefix="complement-gdr-options-")
        self.addCleanup(temporary.cleanup)
        self.dataset.source_path = temporary.name
        node = next(node for node in ast.parse((REPO_ROOT / "train.py").read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "validate_main_method_options")
        namespace = {"os": os}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "train.py", "exec"), namespace)
        self.validate = namespace["validate_main_method_options"]

    def test_defaults_select_coverage_and_gdr(self):
        self.assertEqual(self.dataset.mvs_complement_mode, "coverage")
        self.assertEqual(self.opt.densification_method, "gdr")
        self.validate(self.dataset, self.opt)

    def test_retired_training_variants_are_rejected(self):
        for field, value in (("mvs_complement_mode", "none"),
                             ("mvs_complement_mode", "concat"),
                             ("mvs_complement_mode", "balanced"),
                             ("mvs_init_strategy", "adaptive"),
                             ("mvs_init_strategy", "auto"),
                             ("mvs_init_strategy", "augment"),
                             ("init_mode", "colmap_dense")):
            original = getattr(self.dataset, field)
            setattr(self.dataset, field, value)
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "complement_gdr"):
                self.validate(self.dataset, self.opt)
            setattr(self.dataset, field, original)
        self.opt.densification_method = "original"
        with self.assertRaisesRegex(ValueError, "densification_method"):
            self.validate(self.dataset, self.opt)

    def test_blender_random_exception_requires_actual_blender_input_and_random_flag(self):
        self.dataset.init_mode = "colmap_dense"
        self.dataset.mvs_complement_mode = "none"
        self.dataset.rand_pcd = True
        self.dataset.dataset_name = "blender"
        with self.assertRaises(ValueError):
            self.validate(self.dataset, self.opt)
        (Path(self.dataset.source_path) / "transforms_train.json").write_text("{}")
        self.validate(self.dataset, self.opt)
        self.dataset.rand_pcd = False
        with self.assertRaises(ValueError):
            self.validate(self.dataset, self.opt)
        self.dataset.init_mode = "mvs_anywhere"
        self.dataset.mvs_complement_mode = "coverage"
        self.validate(self.dataset, self.opt)


class ComplementGDRTrainingTest(unittest.TestCase):
    def run_iterations(self, first, last, *, white_background=False,
                       opacity_reset_interval=3000, densification_method="gdr"):
        """Execute the production loop and its real report/save helper on CPU."""
        temporary = tempfile.TemporaryDirectory(prefix="mvs-only-training-")
        self.addCleanup(temporary.cleanup)
        parser = ArgumentParser()
        OptimizationParams(parser)
        opt = parser.parse_args([])
        opt.iterations = last
        opt.opacity_reset_interval = opacity_reset_interval
        opt.densification_method = densification_method
        dataset = SimpleNamespace(white_background=white_background,
                                  model_path=temporary.name)
        events = []
        namespace = {}

        def record(event, result=None):
            def callback(*args, **kwargs):
                events.append((namespace["iteration"], event))
                return result
            return callback

        gaussians = SimpleNamespace(
            max_radii2D=torch.tensor([1.0, 2.0, 3.0]),
            update_learning_rate=mock.Mock(), oneupSHdegree=mock.Mock(),
            add_densification_stats=mock.Mock(),
            densify_and_prune=mock.Mock(side_effect=record("adc")),
            densify_and_prune_gdr=mock.Mock(side_effect=record("gdr")),
            reset_opacity=mock.Mock(side_effect=record("reset")),
            capture=mock.Mock(return_value="captured model"),
            optimizer=SimpleNamespace(
                step=mock.Mock(side_effect=record("optimizer")),
                zero_grad=mock.Mock(side_effect=record("zero_grad")),
            ),
        )
        camera = SimpleNamespace(original_image=mock.Mock())
        camera.original_image.cuda.return_value = torch.tensor([0.2])
        scene = SimpleNamespace(
            cameras_extent=2.5, model_path=temporary.name,
            getTrainCameras=mock.Mock(return_value=[camera]),
            save=mock.Mock(side_effect=record("save")),
        )
        render_pkg = {
            "render": torch.tensor([0.6], requires_grad=True),
            "viewspace_points": torch.zeros((3, 3)),
            "visibility_filter": torch.tensor([True, False, True]),
            "radii": torch.tensor([4.0, 8.0, 2.0]),
        }
        namespace.update(
            torch=torch, opt=opt, dataset=dataset, gaussians=gaussians, scene=scene,
            first_iter=first, iter_start=mock.Mock(), iter_end=mock.Mock(),
            viewpoint_stack=None, randint=lambda start, stop: start,
            debug_from=-1, pipe=SimpleNamespace(debug=False), background=torch.zeros(3),
            render=mock.Mock(return_value=render_pkg),
            l1_loss=lambda image, target: torch.abs(image - target).mean(),
            ssim=lambda image, target: torch.tensor(0.5),
            loss_accum=0.0, ema_loss_for_log=0.0, progress_bar=mock.Mock(),
            training_report=mock.Mock(side_effect=record("report")),
            tb_writer=None, testing_iterations=[first], saving_iterations=[first],
            checkpoint_iterations=[first], convergence_curve=[], json=json,
        )
        # The helper needs os only when evaluation produces a convergence row.
        # Here reports return None, keeping the fixture focused on event order.
        train_path = REPO_ROOT / "train.py"
        training = next(node for node in ast.parse(train_path.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "training")
        helper = next(node for node in training.body
                      if isinstance(node, ast.FunctionDef) and node.name == "report_and_save")
        loop = next(node for node in training.body if isinstance(node, ast.For))
        module = ast.Module(body=[helper, loop], type_ignores=[])
        with mock.patch("torch.save", side_effect=record("checkpoint")) as save, \
                mock.patch("builtins.print"):
            exec(compile(module, str(train_path), "exec"), namespace)
        return SimpleNamespace(events=events, gaussians=gaussians, scene=scene,
                               render_pkg=render_pkg, torch_save=save, opt=opt)

    def test_periodic_adc_uses_original_threshold_and_updates_visible_radii(self):
        run = self.run_iterations(600, 601)
        run.gaussians.densify_and_prune_gdr.assert_called_once_with(0.0005, 0.005, 2.5, None)
        run.gaussians.densify_and_prune.assert_not_called()
        self.assertEqual(run.gaussians.add_densification_stats.call_count, 2)
        for call in run.gaussians.add_densification_stats.call_args_list:
            self.assertIs(call.args[0], run.render_pkg["viewspace_points"])
            self.assertIs(call.args[1], run.render_pkg["visibility_filter"])
        torch.testing.assert_close(run.gaussians.max_radii2D, torch.tensor([4., 2., 3.]))
        run.gaussians.reset_opacity.assert_not_called()

    def test_gdr_replaces_adc_with_same_thresholds_order_and_stop_iteration(self):
        run = self.run_iterations(600, 601, opacity_reset_interval=600,
                                  densification_method="gdr")
        run.gaussians.densify_and_prune.assert_not_called()
        run.gaussians.densify_and_prune_gdr.assert_called_once_with(0.0005, 0.005, 2.5, None)
        self.assertEqual(run.events, [
            (600, "report"), (600, "save"), (600, "gdr"), (600, "reset"),
            (600, "optimizer"), (600, "zero_grad"), (600, "checkpoint"),
            (601, "report"),
        ])
        stopped = self.run_iterations(10000, 10000, densification_method="gdr")
        stopped.gaussians.densify_and_prune_gdr.assert_not_called()
        stopped.gaussians.add_densification_stats.assert_not_called()

    def test_report_and_save_precede_adc_reset_optimizer_and_checkpoint(self):
        run = self.run_iterations(600, 601, opacity_reset_interval=600)
        self.assertEqual(run.events, [
            (600, "report"), (600, "save"), (600, "gdr"), (600, "reset"),
            (600, "optimizer"), (600, "zero_grad"), (600, "checkpoint"),
            (601, "report"),
        ])
        run.gaussians.optimizer.zero_grad.assert_called_once_with(set_to_none=True)
        run.torch_save.assert_called_once_with(
            ("captured model", 600), run.scene.model_path + "/chkpnt600.pth")

    def test_white_background_resets_at_densification_start_without_early_adc(self):
        run = self.run_iterations(500, 501, white_background=True)
        run.gaussians.densify_and_prune_gdr.assert_not_called()
        run.gaussians.reset_opacity.assert_called_once_with()
        self.assertEqual(run.events[:6], [
            (500, "report"), (500, "save"), (500, "reset"),
            (500, "optimizer"), (500, "zero_grad"), (500, "checkpoint"),
        ])
        black_background = self.run_iterations(500, 501)
        black_background.gaussians.reset_opacity.assert_not_called()

    def test_short_run_final_iteration_still_densifies_and_resets(self):
        run = self.run_iterations(600, 600, opacity_reset_interval=600)
        self.assertEqual(run.events, [
            (600, "report"), (600, "save"), (600, "gdr"),
            (600, "reset"), (600, "checkpoint"),
        ])
        run.gaussians.densify_and_prune_gdr.assert_called_once_with(0.0005, 0.005, 2.5, None)
        run.gaussians.optimizer.step.assert_not_called()
        run.gaussians.optimizer.zero_grad.assert_not_called()

    def test_densification_stop_excludes_stats_adc_and_reset(self):
        run = self.run_iterations(10000, 10000, opacity_reset_interval=10000)
        run.gaussians.add_densification_stats.assert_not_called()
        run.gaussians.densify_and_prune_gdr.assert_not_called()
        run.gaussians.reset_opacity.assert_not_called()
        self.assertEqual(run.events, [
            (10000, "report"), (10000, "save"), (10000, "checkpoint"),
        ])


if __name__ == "__main__":
    unittest.main()
