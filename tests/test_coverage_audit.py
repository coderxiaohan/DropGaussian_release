"""Synthetic CPU checks for immutable, matched-count research initialization."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.research.coverage_evidence import audit
from utils.graphics_utils import BasicPointCloud


def cloud(points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.arange(len(points) * 3, dtype=np.float64).reshape(-1, 3) / max(1, len(points) * 3)
    return BasicPointCloud(points, colors, np.zeros_like(points))


def camera(name, path):
    return SimpleNamespace(image_name=name, image_path=str(path),
                           image=np.zeros((16, 16, 3), dtype=np.uint8),
                           width=16, height=16, K=np.array([[8., 0, 8], [0, 8., 8], [0, 0, 1.]]),
                           R=np.eye(3), T=np.zeros(3))


class CoverageAuditTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "fixture_scene"
        self.base_path = self.source / "2_views/dense/fused.ply"
        self.base_path.parent.mkdir(parents=True)
        self.base_path.write_bytes(b"existing base asset\n")
        self.mvs_path = self.source / "MVSAnywhere_2_views_fixture_init/mvs_input.ply"
        self.mvs_path.parent.mkdir(parents=True)
        self.mvs_path.write_bytes(b"existing MVS asset\n")
        self.depth_path = self.mvs_path.parent / "mvs_depths_masks.npz"
        depths = np.full((2, 16, 16), 2., dtype=np.float32)
        np.savez(self.depth_path, image_names=np.asarray(["a", "b"]), depths=depths,
                 masks=np.ones_like(depths, dtype=bool))
        self.cameras = []
        for name in ("a", "b", "held_out"):
            path = self.source / f"{name}.png"
            path.write_bytes(name.encode("ascii"))
            self.cameras.append(camera(name, path))
        self.base = cloud([[-1., 0., 2.]])
        self.candidates = cloud([[-1., 0., 2.], [-.8, 0., 2.], [0., 0., 2.], [1., 0., 2.], [0., 0., -1.]])
        self.scene = SimpleNamespace(point_cloud=self.base, train_cameras=self.cameras[:2],
                                     test_cameras=self.cameras[2:], ply_path=str(self.base_path),
                                     point_cloud_source="colmap_dense")
        digest = hashlib.sha256()
        for array in (self.candidates.points, self.candidates.colors):
            digest.update(np.asarray(array, dtype=np.float32).tobytes())
        self.candidate_meta = {"selected_sha256": digest.hexdigest(), "camera_provenance_verified": True}

    def run_audit(self, output="audit"):
        with patch.object(audit, "_read_scene", return_value=self.scene), \
             patch.object(audit, "_correct_cameras", return_value=(self.cameras[:2], {"source": "fixture"})), \
             patch.object(audit, "load_mvs_point_cloud", return_value=(self.candidates, self.mvs_path, self.candidate_meta)), \
             patch.object(audit, "ADDED_POINT_LIMIT", 2):
            return audit.audit_scene(self.source, "llff", 2, self.root / output)

    def test_audit_writes_matched_count_hashes_components_and_projections(self):
        source_hashes = {str(path): audit.file_sha256(path) for path in self.source.rglob("*") if path.is_file()}
        before_rng = np.random.get_state()
        record = self.run_audit()
        after_rng = np.random.get_state()
        self.assertEqual(before_rng[0], after_rng[0])
        np.testing.assert_array_equal(before_rng[1], after_rng[1])
        self.assertEqual(before_rng[2:], after_rng[2:])
        self.assertEqual(record["base_count"], 1)
        self.assertEqual(record["candidate_count"], 5)
        self.assertEqual(record["eligible_count"], 3)
        self.assertEqual(record["selected_count"], 2)
        self.assertEqual(record["selection_seed"], 0)
        self.assertFalse(record["base_camera_provenance_verified"])
        self.assertEqual(record["candidate_sha256"], self.candidate_meta["selected_sha256"])
        self.assertEqual(record["source_files"], source_hashes)
        self.assertEqual(record["depth_cache_sha256"], audit.file_sha256(self.depth_path))
        self.assertEqual(record["train_camera_names"], ["a", "b"])
        self.assertEqual(record["test_camera_names"], ["held_out"])
        output = self.root / "audit"
        self.assertEqual(json.loads((output / "audit.json").read_text()), record)
        with np.load(output / "selections.npz") as selections:
            for group, indices in selections.items():
                self.assertEqual(len(indices), 2)
                self.assertEqual(indices.dtype, np.dtype("int64"))
                self.assertTrue(set(indices).issubset({1, 2, 3}))
                info = record["groups"][group]
                self.assertEqual(info["initial_point_count"], 3)
                self.assertEqual(info["selected_indices_sha256"], audit.hash_indices(indices))
                digest = hashlib.sha256()
                for name in ("points", "colors"):
                    joined = np.concatenate((getattr(self.base, name), getattr(self.candidates, name)[indices]))
                    digest.update(np.asarray(joined, dtype=np.float32).tobytes())
                self.assertEqual(info["output_sha256"], digest.hexdigest())
                self.assertGreaterEqual(info["initialization_seconds"], info["selection_seconds"])
        with np.load(output / "candidate_components.npz") as components:
            self.assertEqual(components["eligible_indices"].tolist(), [1, 2, 3])
            self.assertEqual(set(components.files), {"candidate_scores", "candidate_support_views",
                             "candidate_depth_weights", "candidate_novelty_weights", "eligible_indices"})
            self.assertEqual(record["eligible_indices_sha256"], audit.hash_indices(components["eligible_indices"]))
        with np.load(output / "coverage_grids.npz") as grids:
            self.assertEqual(grids["view_000_valid"].shape, (4, 4))
            self.assertTrue(grids["view_000_valid"].all())
        self.assertEqual(len(list((output / "projections").glob("*.png"))), 2)
        self.assertEqual({str(path): audit.file_sha256(path) for path in self.source.rglob("*") if path.is_file()},
                         source_hashes)

    def test_refuses_overwrite_and_missing_dense_without_loader_or_source_mutation(self):
        output = self.root / "existing"
        output.mkdir()
        with patch.object(audit, "_read_scene") as reader:
            with self.assertRaises(FileExistsError):
                audit.audit_scene(self.source, "llff", 2, output)
            link = self.root / "dangling"
            link.symlink_to(self.root / "missing_link_target")
            with self.assertRaises(FileExistsError):
                audit.audit_scene(self.source, "llff", 2, link)
            with self.assertRaisesRegex(ValueError, "inside the source dataset"):
                audit.audit_scene(self.source, "llff", 2, self.source / "new_audit")
            self.base_path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "source data will not be modified"):
                audit.audit_scene(self.source, "llff", 2, self.root / "missing")
            reader.assert_not_called()
        self.assertFalse((self.root / "missing").exists())

    def test_empty_eligible_pool_and_cache_camera_mismatch_fail(self):
        depths = np.full((2, 16, 16), 2., dtype=np.float32)
        np.savez(self.depth_path, image_names=np.asarray(["a", "b"]), depths=depths,
                 masks=np.zeros_like(depths, dtype=bool))
        with self.assertRaisesRegex(ValueError, "No eligible MVS"):
            self.run_audit("empty")
        self.assertFalse((self.root / "empty/audit.json").exists())
        np.savez(self.depth_path, image_names=np.asarray(["a", "held_out"]), depths=depths,
                 masks=np.ones_like(depths, dtype=bool))
        with self.assertRaisesRegex(ValueError, "ordered training cameras"):
            self.run_audit("bad_cache")

    def test_nonfinite_point_and_unverified_cache_fail(self):
        self.candidates.points[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.run_audit("bad_points")
        self.candidates.points[1, 0] = -.8
        self.candidate_meta["camera_provenance_verified"] = False
        with self.assertRaisesRegex(ValueError, "training-view-verified"):
            self.run_audit("unverified")

    def test_grid_partial_boundaries_invalid_depth_and_occlusion(self):
        valid = np.zeros((5, 9), dtype=bool)
        valid[0, 0] = True
        valid[4, 8] = True
        mask = audit.valid_cell_mask(valid)
        np.testing.assert_array_equal(mask, [[True, False, False], [False, False, True]])
        points = np.asarray([[0., 0., 2.], [8., 4., 1.], [0., 0., 4.], [0., 0., -2.], [3., 3., 2.]])
        # Identity camera: first point hits valid (0,0); second is at (8,4)
        # but has wrong depth. Last point projects onto an invalid pixel.
        cells = audit.projected_cell_mask(points, np.eye(3), np.column_stack((np.eye(3), np.zeros(3))),
                                          np.full((5, 9), 2.), valid)
        np.testing.assert_array_equal(cells, [[True, False, False], [False, False, False]])

    def test_base_hash_includes_shape_and_float32_cast_and_camera_changes(self):
        digest = hashlib.sha256()
        for values in (self.base.points, self.base.colors):
            array = np.ascontiguousarray(values, dtype=np.float32)
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        self.assertEqual(audit.base_cloud_sha256(self.base), digest.hexdigest())
        initial = audit.camera_geometry_fingerprint(self.cameras[:2])
        self.cameras[0].T[0] = .1
        self.assertNotEqual(audit.camera_geometry_fingerprint(self.cameras[:2]), initial)
        self.assertEqual(audit.hash_indices([1, 2]), hashlib.sha256(np.asarray([1, 2], dtype="<i8").tobytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
