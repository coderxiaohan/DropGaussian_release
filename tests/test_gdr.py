"""GDR geometry and optimizer integration checks, independent of scene datasets."""

import math
from types import SimpleNamespace
import unittest

import torch

from utils.gdr import gdr_split_geometry


class GDRGeometryTest(unittest.TestCase):
    def test_each_axis_uses_three_sigma_extent_and_symmetric_children(self):
        xyz = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 0.0, 4.0], [5.0, -1.0, 0.0]])
        scales = torch.tensor([[4.0, 2.0, 1.0], [2.0, 5.0, 3.0], [1.0, 2.0, 6.0]])
        rotations = torch.eye(3).repeat(3, 1, 1)

        children, child_scales = gdr_split_geometry(xyz, scales, rotations)

        offsets = torch.tensor([[5.4, 0.0, 0.0], [0.0, 6.75, 0.0], [0.0, 0.0, 8.1]])
        torch.testing.assert_close(children, torch.cat((xyz + offsets, xyz - offsets)))
        torch.testing.assert_close((children[:3] + children[3:]) / 2, xyz)
        transverse_rate = math.sqrt(1 - 0.45**2)
        expected_scales = torch.tensor([
            [2.2, 2 * transverse_rate, transverse_rate],
            [2 * transverse_rate, 2.75, 3 * transverse_rate],
            [transverse_rate, 2 * transverse_rate, 3.3],
        ])
        torch.testing.assert_close(child_scales, expected_scales.repeat(2, 1))
        torch.testing.assert_close(scales, torch.tensor([[4.0, 2.0, 1.0], [2.0, 5.0, 3.0], [1.0, 2.0, 6.0]]))

    def test_rotation_uses_long_axis_column_and_ties_choose_first_axis(self):
        xyz = torch.tensor([[2.0, 3.0, 4.0]], dtype=torch.float64)
        scales = torch.tensor([[2.0, 2.0, 1.0]], dtype=torch.float64)
        # A +90 degree z rotation sends the first local axis to world +y.
        rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)

        children, child_scales = gdr_split_geometry(xyz, scales, rotation)

        torch.testing.assert_close(children, torch.tensor([[2.0, 5.7, 4.0], [2.0, 0.3, 4.0]], dtype=torch.float64))
        expected = torch.tensor([[1.1, 2 * math.sqrt(1 - 0.45**2), math.sqrt(1 - 0.45**2)]], dtype=torch.float64)
        torch.testing.assert_close(child_scales, expected.repeat(2, 1))
        self.assertEqual(children.dtype, torch.float64)
        self.assertEqual(child_scales.device, scales.device)

    def test_empty_input_retains_matrix_shapes(self):
        children, child_scales = gdr_split_geometry(
            torch.empty((0, 3)), torch.empty((0, 3)), torch.empty((0, 3, 3))
        )

        self.assertEqual(children.shape, (0, 3))
        self.assertEqual(child_scales.shape, (0, 3))


@unittest.skipUnless(torch.cuda.is_available(), "GaussianModel requires CUDA")
class GDRModelTest(unittest.TestCase):
    @staticmethod
    def make_model(count=3):
        # Import lazily so the geometry tests also run without CUDA extensions.
        from scene.gaussian_model import GaussianModel

        model = GaussianModel(sh_degree=1)
        model.spatial_lr_scale = 1.0
        model._xyz = torch.nn.Parameter(torch.arange(count * 3, device="cuda", dtype=torch.float32).reshape(count, 3) / 10)
        model._features_dc = torch.nn.Parameter(torch.arange(count * 3, device="cuda", dtype=torch.float32).reshape(count, 1, 3) / 20)
        model._features_rest = torch.nn.Parameter(torch.arange(count * 9, device="cuda", dtype=torch.float32).reshape(count, 3, 3) / 30)
        # Include both sides of the original clone/split size threshold.
        scales = torch.tensor([[0.001, 0.002, 0.001], [0.2, 0.1, 0.3], [4.0, 2.0, 1.0]], device="cuda")[:count]
        model._scaling = torch.nn.Parameter(scales.log())
        rotations = torch.zeros((count, 4), device="cuda")
        rotations[:, 0] = 2.0  # Raw quaternions must survive unchanged.
        model._rotation = torch.nn.Parameter(rotations)
        opacities = torch.tensor([[0.8], [0.35], [0.2]], device="cuda")[:count]
        model._opacity = torch.nn.Parameter(torch.logit(opacities))
        model.max_radii2D = torch.full((count,), 7.0, device="cuda")
        # Zero learning rates retain known geometry while a real Adam step
        # creates nonzero optimizer moments for every parameter group.
        model.training_setup(SimpleNamespace(
            percent_dense=0.01,
            position_lr_init=0.0,
            position_lr_final=0.0,
            position_lr_delay_mult=0.01,
            position_lr_max_steps=10000,
            feature_lr=0.0,
            opacity_lr=0.0,
            scaling_lr=0.0,
            rotation_lr=0.0,
        ))
        loss = sum((group["params"][0].square() + group["params"][0]).sum() for group in model.optimizer.param_groups)
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        return model

    @staticmethod
    def snapshot(model):
        return {
            group["name"]: {
                "parameter": group["params"][0].detach().clone(),
                **{key: value.clone() for key, value in model.optimizer.state[group["params"][0]].items()},
            }
            for group in model.optimizer.param_groups
        }

    def assert_aligned(self, model, count):
        attrs = {"xyz": "_xyz", "f_dc": "_features_dc", "f_rest": "_features_rest", "opacity": "_opacity", "scaling": "_scaling", "rotation": "_rotation"}
        self.assertEqual(len(model.optimizer.state), len(attrs))
        for group in model.optimizer.param_groups:
            parameter = group["params"][0]
            self.assertIs(parameter, getattr(model, attrs[group["name"]]))
            self.assertEqual(parameter.shape[0], count)
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(model.optimizer.state[parameter][key].shape, parameter.shape)
        self.assertEqual(model.xyz_gradient_accum.shape, (count, 1))
        self.assertEqual(model.denom.shape, (count, 1))
        self.assertEqual(model.max_radii2D.shape, (count,))

    def test_small_and_large_candidates_replace_parents_and_preserve_adam_state(self):
        model = self.make_model()
        before = self.snapshot(model)
        selected = torch.tensor([0, 2], device="cuda")
        xyz = model.get_xyz.detach()[selected]
        scales = model.get_scaling.detach()[selected]
        offsets = torch.tensor([[0.0, 0.0027, 0.0], [5.4, 0.0, 0.0]], device="cuda")

        with torch.no_grad():
            model.densify_and_split_gdr(torch.tensor([[1.0], [0.1], [1.5]], device="cuda"), 1.0)

        self.assert_aligned(model, 5)
        torch.testing.assert_close(model.get_xyz, torch.cat((before["xyz"]["parameter"][1:2], xyz + offsets, xyz - offsets)))
        expected_scale = scales * math.sqrt(1 - 0.45**2)
        expected_scale[0, 1] = scales[0, 1] * 0.55
        expected_scale[1, 0] = scales[1, 0] * 0.55
        torch.testing.assert_close(model.get_scaling[1:], expected_scale.repeat(2, 1))
        for name, attribute in (("f_dc", "_features_dc"), ("f_rest", "_features_rest"), ("rotation", "_rotation")):
            parent = before[name]["parameter"]
            repeats = (2,) + (1,) * (parent.ndim - 1)
            torch.testing.assert_close(getattr(model, attribute), torch.cat((parent[1:2], parent[selected].repeat(*repeats))))
        torch.testing.assert_close(model.get_opacity[1:], torch.sigmoid(before["opacity"]["parameter"][selected]).repeat(2, 1) * 0.6)
        for group in model.optimizer.param_groups:
            state = model.optimizer.state[group["params"][0]]
            original = before[group["name"]]
            torch.testing.assert_close(state["step"], original["step"])
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(state[key][:1], original[key][1:2])
                torch.testing.assert_close(state[key][1:], torch.zeros_like(state[key][1:]))
        self.assertEqual(torch.count_nonzero(model.xyz_gradient_accum).item(), 0)
        self.assertEqual(torch.count_nonzero(model.denom).item(), 0)

    def test_no_candidates_reset_statistics_without_changing_parameters_or_moments(self):
        model = self.make_model()
        model.xyz_gradient_accum.fill_(0.1)
        model.denom.fill_(2)
        before = self.snapshot(model)

        with torch.no_grad():
            model.densify_and_prune_gdr(1.0, 0.005, 2.5, None)

        self.assert_aligned(model, 3)
        for group in model.optimizer.param_groups:
            parameter = group["params"][0]
            original = before[group["name"]]
            torch.testing.assert_close(parameter, original["parameter"])
            for key, value in model.optimizer.state[parameter].items():
                torch.testing.assert_close(value, original[key])
        for statistic in (model.xyz_gradient_accum, model.denom, model.max_radii2D):
            self.assertEqual(torch.count_nonzero(statistic).item(), 0)

    def test_average_gradient_ignores_unobserved_points_and_uses_threshold_equality(self):
        model = self.make_model()
        model.xyz_gradient_accum.copy_(torch.tensor([[0.0], [1.0], [0.5]], device="cuda"))
        model.denom.copy_(torch.tensor([[0.0], [1.0], [2.0]], device="cuda"))
        before = model.get_xyz.detach().clone()

        with torch.no_grad():
            model.densify_and_prune_gdr(1.0, 0.005, 2.5, None)

        self.assert_aligned(model, 4)
        torch.testing.assert_close(model.get_xyz[:2], before[[0, 2]])
        torch.testing.assert_close(model.get_xyz[2:].mean(dim=0), before[1])
        self.assertTrue(torch.isfinite(model.get_xyz).all().item())

    def test_children_below_opacity_threshold_are_pruned_in_same_cycle(self):
        model = self.make_model(count=2)
        with torch.no_grad():
            model._opacity.copy_(torch.logit(torch.tensor([[0.006], [0.5]], device="cuda")))
        model.xyz_gradient_accum.copy_(torch.tensor([[1.0], [0.0]], device="cuda"))
        model.denom.fill_(1)
        survivor = model.get_xyz.detach()[1:2].clone()

        with torch.no_grad():
            model.densify_and_prune_gdr(1.0, 0.005, 2.5, None)

        self.assert_aligned(model, 1)
        torch.testing.assert_close(model.get_xyz, survivor)
        torch.testing.assert_close(model.get_opacity, torch.tensor([[0.5]], device="cuda"))

    def test_single_unobserved_point_keeps_shapes_and_can_be_pruned(self):
        model = self.make_model(count=1)

        with torch.no_grad():
            model.densify_and_prune_gdr(1.0, 0.005, 2.5, None)
        self.assert_aligned(model, 1)

        with torch.no_grad():
            model._opacity.fill_(torch.logit(torch.tensor(0.001)).item())
            model.densify_and_prune_gdr(1.0, 0.005, 2.5, None)
        self.assert_aligned(model, 0)


if __name__ == "__main__":
    unittest.main()
