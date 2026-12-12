"""Lightweight checks for the generated ablation tables (no training/CUDA)."""
import json
import unittest
from decimal import Decimal

import build_ablation as tables


class AblationTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = tables.load_rows()
        cls.provenance = json.loads((tables.HERE / "ablation_render.provenance.json").read_text())

    def test_complete_factorial_and_blender_subset(self):
        self.assertEqual(len(self.rows), 68)
        self.assertEqual({v[1:] for v in tables.VARIANTS.values()},
                         {(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)})
        self.assertEqual(tables.variants_for("blender"),
                         ("baseline", "egd_only", "dpp_only", "egd_dpp"))
        self.assertTrue(all(r["gci"] == "0" for (d, _, _), r in self.rows.items() if d == "blender"))

    def test_scene_counts_and_metrics(self):
        for (dataset, _, _), row in self.rows.items():
            if row["scene_count"]:
                self.assertEqual(int(row["scene_count"]), len(tables.DATASETS[dataset][2]))
            for metric in tables.METRICS:
                if row[metric]:
                    self.assertTrue(Decimal(row[metric]).is_finite())

    def test_files_and_latex_cells(self):
        for stem, groups, variants, _, blender in tables.table_spec():
            for ext in ("png", "pdf", "svg", "tex"):
                self.assertTrue((tables.HERE / f"{stem}.{ext}").stat().st_size > 500)
            tex = (tables.HERE / f"{stem}.tex").read_text()
            self.assertEqual(tex.count("{"), tex.count("}"))
            self.assertEqual(tex.count(r"\begin{"), tex.count(r"\end{"))
            metric_cols = 3 * len(groups)
            module_cols = 2 if blender else 3
            data_lines = [line for line in tex.splitlines()
                          if line.endswith(r"\\") and "multirow" not in line and "PSNR" not in line]
            self.assertEqual(len(data_lines), len(variants))
            for variant, line in zip(variants, data_lines):
                self.assertEqual(line.count("&"), module_cols + metric_cols)
                self.assertEqual(line.count(r"\checkmark"), sum(tables.VARIANTS[variant][1:]))

    def test_rankings_use_displayed_precision_and_actual_winners(self):
        for stem, groups, variants, _, _ in tables.table_spec():
            recorded = self.provenance["tables"][stem]["top_three"]
            for column in recorded:
                d, v, m = column["dataset"], column["n_views"], column["metric"]
                displayed = {variant: tables.formatted(self.rows[(d, v, variant)][m], m)
                             for variant in variants}
                values = sorted({Decimal(x) for x in displayed.values() if x != "—"}, reverse=m != "lpips")
                self.assertEqual([r["displayed_value"] for r in column["ranking"]],
                                 [str(x) for x in values[:3]])
                for rank in column["ranking"]:
                    expected = [name for name, value in displayed.items()
                                if value != "—" and Decimal(value) == Decimal(rank["displayed_value"])]
                    self.assertEqual(rank["variants"], expected)

    def test_csv_hash_and_missing_value(self):
        self.assertEqual(self.provenance["csv_sha256"], tables.sha(tables.CSV_PATH))
        self.assertEqual(tables.formatted("", "psnr"), "—")
        self.assertEqual(tables.formatted("21.3480594125", "psnr"), "21.35")


if __name__ == "__main__":
    unittest.main()
