"""Regression tests: rendering an edited aggregate must never overwrite it."""
import csv
import io
import json
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_ablation_mipnerf_mean as table


class MeanTableTest(unittest.TestCase):
    def test_default_render_preserves_csv_without_local_recomputation(self):
        current_bytes = (table.HERE / f"{table.STEM}.csv").read_bytes()
        with TemporaryDirectory(prefix="ablation-mean-test-") as directory:
            folder = Path(directory)
            csv_path = folder / f"{table.STEM}.csv"
            csv_path.write_bytes(current_bytes)
            with patch.object(table, "HERE", folder), \
                    patch.object(table, "average_rows", side_effect=AssertionError("must not recompute")), \
                    patch.object(table, "render") as render, \
                    patch.object(table, "export_tex"), redirect_stdout(io.StringIO()):
                table.main(["--source-note", "User reports rerun on another server."])
            self.assertEqual(csv_path.read_bytes(), current_bytes)
            render.assert_called_once()
            metadata = json.loads((folder / f"{table.STEM}.provenance.json").read_text())
            self.assertEqual(metadata["source_type"], "user_supplied_csv")
            self.assertFalse(metadata["remote_logs_independently_verified"])
            self.assertFalse(metadata["aggregation_verified_from_per_setting_results"])
            self.assertNotIn("records", metadata)
            self.assertEqual(metadata["source"], csv_path.name)

    def test_rank_from_current_csv(self):
        rows, best = table.read_existing_rows()
        for column in table.COLUMNS:
            expected = (max if column in ("psnr", "ssim") else min)(Decimal(row[column]) for row in rows)
            self.assertEqual(best[column], expected)
        with (table.HERE / f"{table.STEM}.csv").open(newline="") as stream:
            self.assertEqual(rows, list(csv.DictReader(stream)))


if __name__ == "__main__":
    unittest.main()
