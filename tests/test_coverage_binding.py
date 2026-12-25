"""Actual initialization must match its CPU audit before optimization starts."""
from argparse import ArgumentParser
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from arguments import ModelParams, OptimizationParams
from utils.coverage_evidence import (GROUPS, file_sha256, indices_sha256, load_audit,
                                     validate_initialization, validate_research_request)


class CoverageBindingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        source = self.root / "source.bin"
        source.write_bytes(b"geometry")
        self.path = self.root / "audit.json"
        self.indices = np.array([0, 2], dtype=np.int64)
        self.audit = {
            "selection_seed": 0, "dataset": "llff", "n_views": 3, "source_path": str(self.root),
            "selected_count": 2, "eligible_count": 2, "base_count": 4, "candidate_count": 3,
            "base_initialization_sha256": "base", "candidate_sha256": "candidate",
            "train_camera_names": ["a", "b", "c"], "test_camera_names": ["test"],
            "eligible_indices_sha256": indices_sha256(self.indices),
            "source_files": {str(source): file_sha256(source)},
            "groups": {group: {"mode": mode, "initial_point_count": 6,
                               "selected_indices_sha256": indices_sha256(self.indices),
                               "output_sha256": "output", "initialization_seconds": 1.25}
                       for group, mode in GROUPS.items()},
        }
        self.path.write_text(json.dumps(self.audit))
        parser = ArgumentParser()
        mp, op = ModelParams(parser), OptimizationParams(parser)
        args = parser.parse_args(["--source_path", str(self.root), "--dataset_name", "llff", "--eval",
                                  "--n_views", "3", "-r", "8", "--coverage_evidence_audit", str(self.path)])
        self.dataset, self.opt = mp.extract(args), op.extract(args)
        self.metadata = {"candidate_sha256": "candidate", "output_sha256": "output",
                         "selected_base_count": 4, "selected_mvs_count": 2, "output_point_count": 6,
                         "eligible_mvs_count": 2, "complete_base_preserved": True, "total_budget": 0}
        self.arrays = {"selected_mvs_indices": self.indices, "candidate_scores": np.array([.1, 0., .9])}

    def binding(self):
        return validate_initialization(self.dataset, "base", ["a", "b", "c"], ["test"], self.metadata, self.arrays)

    def test_all_groups_have_valid_bound_requests_and_initialization(self):
        for group, mode in GROUPS.items():
            self.dataset.mvs_complement_mode = mode
            validate_research_request(self.dataset, self.opt)
            evidence = self.binding()
            self.assertEqual(evidence["group"], group)
            self.assertEqual(evidence["audit_sha256"], file_sha256(self.path))

    def test_changed_source_is_rejected(self):
        (self.root / "source.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            validate_research_request(self.dataset, self.opt)

    def test_optimizer_changes_are_rejected(self):
        self.opt.opacity_reset_interval = 4000
        with self.assertRaisesRegex(ValueError, "optimizer"):
            validate_research_request(self.dataset, self.opt)

    def test_counts_candidate_and_selection_mismatches_are_rejected(self):
        for field, value in (("selected_mvs_count", 1), ("candidate_sha256", "other"),
                             ("complete_base_preserved", False), ("output_sha256", "other")):
            with self.subTest(field=field), mock.patch.dict(self.metadata, {field: value}):
                with self.assertRaises(ValueError):
                    self.binding()
        self.arrays["selected_mvs_indices"] = np.array([1, 2])
        with self.assertRaisesRegex(ValueError, "indices"):
            self.binding()

    def test_same_cardinality_different_eligible_mask_is_rejected(self):
        self.arrays["candidate_scores"] = np.array([0., .1, .9])
        with self.assertRaisesRegex(ValueError, "eligibility"):
            self.binding()

    def test_empty_audit_and_changed_budget_are_rejected(self):
        self.audit["selected_count"] = 0
        self.path.write_text(json.dumps(self.audit))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            load_audit(self.path)

    def test_regular_training_still_rejects_research_modes_without_audit(self):
        root = Path(__file__).resolve().parents[1]
        import os
        node = next(node for node in ast.parse((root / "train.py").read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "validate_main_method_options")
        namespace = {"os": os}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "train.py", "exec"), namespace)
        for mode in ("balanced", "depth_weighted"):
            self.dataset.mvs_complement_mode = mode
            self.dataset.coverage_evidence_audit = ""
            with self.assertRaisesRegex(ValueError, "complement_gdr"):
                namespace["validate_main_method_options"](self.dataset, self.opt)
            self.dataset.coverage_evidence_audit = str(self.path)
            namespace["validate_main_method_options"](self.dataset, self.opt)


if __name__ == "__main__":
    unittest.main()
