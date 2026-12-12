"""MVS points use the original DropGaussian attribute initialization."""

import importlib.util
from pathlib import Path
from types import ModuleType
import unittest
from unittest import mock

import numpy as np

from utils.graphics_utils import BasicPointCloud

try:
    import torch
except ImportError:
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_model():
    # Load only the Gaussian model; the CUDA KNN primitive is substituted below.
    package = ModuleType("simple_knn")
    extension = ModuleType("simple_knn._C")
    extension.distCUDA2 = mock.Mock(side_effect=AssertionError("initializer not used"))
    spec = importlib.util.spec_from_file_location(
        "mvs_initialization_test_target", REPO_ROOT / "scene/gaussian_model.py",
    )
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict("sys.modules", {"simple_knn": package, "simple_knn._C": extension}):
        spec.loader.exec_module(module)
    return module.GaussianModel


GaussianModel = _load_model() if torch is not None else None


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class DirectMvsInitializationTest(unittest.TestCase):
    def test_direct_points_get_original_gaussian_attributes(self):
        # Run the real initializer on CPU with only its device allocation and
        # CUDA KNN primitive substituted. No adaptive geometry is generated.
        cloud = BasicPointCloud(
            points=np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32),
            colors=np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
            normals=np.zeros((3, 3), dtype=np.float32),
        )
        model = GaussianModel(1)
        original_zeros, original_ones = torch.zeros, torch.ones

        def allocate_cpu(factory):
            def allocate(*args, **kwargs):
                if kwargs.get("device") == "cuda":
                    kwargs["device"] = "cpu"
                return factory(*args, **kwargs)
            return allocate

        knn = mock.Mock(return_value=torch.tensor([1.0, 4.0, 9.0]))
        with mock.patch.dict(GaussianModel.create_from_pcd.__globals__, {"distCUDA2": knn}), \
                mock.patch.object(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor), \
                mock.patch("torch.zeros", side_effect=allocate_cpu(original_zeros)), \
                mock.patch("torch.ones", side_effect=allocate_cpu(original_ones)), \
                mock.patch("builtins.print"):
            model.create_from_pcd(cloud, spatial_lr_scale=2.5)

        self.assertEqual(model.spatial_lr_scale, 2.5)
        torch.testing.assert_close(model.get_xyz, torch.from_numpy(cloud.points))
        knn.assert_called_once()
        torch.testing.assert_close(knn.call_args.args[0], torch.from_numpy(cloud.points))
        torch.testing.assert_close(
            model.get_scaling, torch.tensor([[1., 1., 1.], [2., 2., 2.], [3., 3., 3.]])
        )
        torch.testing.assert_close(
            model.get_rotation, torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
        )
        torch.testing.assert_close(model.get_opacity, torch.full((3, 1), 0.1))
        self.assertEqual(tuple(model.get_features.shape), (3, 4, 3))
        self.assertTrue(torch.all(model._features_rest == 0))
        self.assertEqual(tuple(model.max_radii2D.shape), (3,))


if __name__ == "__main__":
    unittest.main()
