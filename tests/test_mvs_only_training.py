"""Original DropGaussian training contracts, with CPU render/optimizer fixtures."""

import ast
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from arguments import OptimizationParams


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
    def test_gaussian_model_and_renderer_match_original_source_exactly(self):
        for path in ("scene/gaussian_model.py", "gaussian_renderer/__init__.py"):
            with self.subTest(path=path):
                self.assertEqual((REPO_ROOT / path).read_bytes(), _original_source(path))

    def test_optimizer_defaults_match_original_source_exactly(self):
        path = "arguments/__init__.py"
        self.assertEqual(
            _class_source((REPO_ROOT / path).read_text(), "OptimizationParams"),
            _class_source(_original_source(path).decode(), "OptimizationParams"),
        )


class OriginalDropGaussianTrainingTest(unittest.TestCase):
    def run_iterations(self, first, last, *, white_background=False,
                       opacity_reset_interval=3000):
        """Execute the production loop and its real report/save helper on CPU."""
        temporary = tempfile.TemporaryDirectory(prefix="mvs-only-training-")
        self.addCleanup(temporary.cleanup)
        parser = ArgumentParser()
        OptimizationParams(parser)
        opt = parser.parse_args([])
        opt.iterations = last
        opt.opacity_reset_interval = opacity_reset_interval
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
        run.gaussians.densify_and_prune.assert_called_once_with(0.0005, 0.005, 2.5, None)
        self.assertEqual(run.gaussians.add_densification_stats.call_count, 2)
        for call in run.gaussians.add_densification_stats.call_args_list:
            self.assertIs(call.args[0], run.render_pkg["viewspace_points"])
            self.assertIs(call.args[1], run.render_pkg["visibility_filter"])
        torch.testing.assert_close(run.gaussians.max_radii2D, torch.tensor([4., 2., 3.]))
        run.gaussians.reset_opacity.assert_not_called()

    def test_report_and_save_precede_adc_reset_optimizer_and_checkpoint(self):
        run = self.run_iterations(600, 601, opacity_reset_interval=600)
        self.assertEqual(run.events, [
            (600, "report"), (600, "save"), (600, "adc"), (600, "reset"),
            (600, "optimizer"), (600, "zero_grad"), (600, "checkpoint"),
            (601, "report"),
        ])
        run.gaussians.optimizer.zero_grad.assert_called_once_with(set_to_none=True)
        run.torch_save.assert_called_once_with(
            ("captured model", 600), run.scene.model_path + "/chkpnt600.pth")

    def test_white_background_resets_at_densification_start_without_early_adc(self):
        run = self.run_iterations(500, 501, white_background=True)
        run.gaussians.densify_and_prune.assert_not_called()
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
            (600, "report"), (600, "save"), (600, "adc"),
            (600, "reset"), (600, "checkpoint"),
        ])
        run.gaussians.densify_and_prune.assert_called_once_with(0.0005, 0.005, 2.5, None)
        run.gaussians.optimizer.step.assert_not_called()
        run.gaussians.optimizer.zero_grad.assert_not_called()

    def test_densification_stop_excludes_stats_adc_and_reset(self):
        run = self.run_iterations(10000, 10000, opacity_reset_interval=10000)
        run.gaussians.add_densification_stats.assert_not_called()
        run.gaussians.densify_and_prune.assert_not_called()
        run.gaussians.reset_opacity.assert_not_called()
        self.assertEqual(run.events, [
            (10000, "report"), (10000, "save"), (10000, "checkpoint"),
        ])


if __name__ == "__main__":
    unittest.main()
