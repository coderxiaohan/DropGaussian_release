"""Coverage complement + native ADC + DPP dispatch, without training or GPUs."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


# Reuse the shell fixture and fake train/render/evaluate/summarize pipeline.
# Loading by path also supports direct execution without a tests package.
_spec = importlib.util.spec_from_file_location(
    "complement_dpp_script_fixtures", Path(__file__).with_name("test_ablation_scripts.py")
)
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)

VARIANT = "complement_dpp"
DPP_DEFAULTS = {
    "--vcp_strategy": "fastgs",
    "--fastgs_prune_interval": "8000",
    "--fastgs_loss_threshold": "0.1",
    "--fastgs_prune_threshold": "0.9",
    "--fastgs_opacity_threshold": "0.1",
}
COMPLEMENT_DEFAULTS = {
    "--mvs_init_strategy": "replace",
    "--mvs_init_max_points": "100000",
    "--mvs_complement_mode": "coverage",
    "--mvs_complement_max_points": "100000",
    "--mvs_complement_total_points": "0",
    "--mvs_complement_candidate_points": "500000",
    "--mvs_complement_coverage_pixels": "2.0",
    "--mvs_complement_depth_scale": "0.02",
}


def clean_environment():
    return {
        key: value for key, value in fixtures.clean_environment().items()
        if not key.startswith(("DPP_", "FASTGS_", "TBP_")) and key != "VCP_STRATEGY"
    }


class ComplementDPPLauncherTest(unittest.TestCase):
    run_script = fixtures.AblationLauncherTest.run_script
    fixture = fixtures.AblationLauncherTest.fixture
    assert_success = fixtures.AblationLauncherTest.assert_success
    assert_rejected_without_dispatch = fixtures.AblationLauncherTest.assert_rejected_without_dispatch

    def assert_dpp_policy(self, args):
        self.assertEqual(fixtures.last_value(args, "--vcp_strategy"), "fastgs")
        self.assertEqual(args.count("--dpp_only"), 1)
        self.assertEqual(args.count("--fastgs_protect_egd"), 1)
        self.assertFalse(any(arg.startswith(("--vcd", "--tbp")) for arg in args))

    def test_entrypoints_have_valid_syntax_and_help_needs_no_data_or_python(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not created"
            for dataset in fixtures.DATASETS:
                with self.subTest(dataset=dataset):
                    path = fixtures.ROOT / fixtures.SCRIPTS / VARIANT / f"train_{dataset}.sh"
                    self.assertTrue(path.is_file(), path)
                    subprocess.run(["bash", "-n", str(path)], check=True)
                    result = self.run_script(VARIANT, dataset, args=("--help",), env=dict(
                        clean_environment(), OUTPUT_ROOT=str(output), DATA_ROOT="/missing-data",
                        PYTHON_BIN="/missing-python"))
                    self.assert_success(result)
                    for text in (VARIANT, "native ADC", "DPP_PRUNE_INTERVAL", "OUTPUT_ROOT", "GPU"):
                        self.assertIn(text, result.stdout)
            path = fixtures.ROOT / fixtures.SCRIPTS / VARIANT / "train_all_views.sh"
            self.assertTrue(path.is_file(), path)
            subprocess.run(["bash", "-n", str(path)], check=True)
            result = self.run_script(VARIANT, matrix=True, args=("--help",), env=dict(
                clean_environment(), OUTPUT_ROOT=str(output), DATA_ROOT="/missing-data",
                PYTHON_BIN="/missing-python"))
            self.assert_success(result)
            self.assertIn("serial", result.stdout)
            self.assertFalse(output.exists())

    def test_dry_runs_keep_complement_and_dpp_flags_together_without_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not created"
            for dataset, (views, _, _) in fixtures.DATASETS.items():
                for args, preview_env in ((("--dry-run",), {}), ((), {"DRY_RUN": "1"})):
                    with self.subTest(dataset=dataset, args=args):
                        result = self.run_script(VARIANT, dataset, args=args, env=dict(
                            clean_environment(), OUTPUT_ROOT=str(output), DATA_ROOT="/missing-data",
                            PYTHON_BIN="/missing-python", **preview_env))
                        self.assert_success(result)
                        command, = fixtures.commands(result.stdout)
                        mode = "dropgaussian" if dataset == "blender" else "mvs"
                        for value in (f"MODE={mode}", "DENSITY_CONTROL=vcp", "GPU_ID=0",
                                      f"N_VIEWS={views}", f"OUTPUT_ROOT={output}/{VARIANT}/{dataset}{views}"):
                            self.assertIn(value, command)
                        self.assert_dpp_policy(command)
                        for flag, value in DPP_DEFAULTS.items():
                            self.assertEqual(fixtures.last_value(command, flag), value)
                        if dataset == "blender":
                            self.assertFalse(any(arg.startswith("--mvs") for arg in command))
                            self.assertIn("10000", result.stderr)
                        else:
                            for flag, value in COMPLEMENT_DEFAULTS.items():
                                if flag.startswith("--mvs_complement"):
                                    self.assertEqual(fixtures.last_value(command, flag), value)
            self.assertFalse(output.exists())

    def test_full_pipeline_preserves_real_dataset_complement_and_evaluation_protocol(self):
        for dataset in ("llff", "dtu", "mipnerf360"):
            views, resolution, scene = fixtures.DATASETS[dataset]
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                repo, env, log = self.fixture(directory, dataset)
                env.update(GPU_ID="2", MODE="mvs", DENSITY_CONTROL="vcp",
                           MVS_COMPLEMENT_MODE="coverage")
                self.assert_success(self.run_script(VARIANT, dataset, repo=repo, env=env))
                calls = [json.loads(line) for line in log.read_text().splitlines()]
                expected = ["train.py", "render.py"]
                if dataset == "dtu":
                    expected.append("evaluate_dtu.py")
                expected.append("summarize_mvsdrop_setting.py")
                self.assertEqual([call["kind"] for call in calls], expected)
                args = calls[0]["args"]
                self.assert_dpp_policy(args)
                for flag, value in {
                    **DPP_DEFAULTS, **COMPLEMENT_DEFAULTS,
                    "--init_mode": "mvs_anywhere", "--density_control": "vcp",
                    "--n_views": str(views), "--dataset_name": dataset,
                    "--iterations": "10000", "-r": str(resolution),
                }.items():
                    self.assertEqual(fixtures.last_value(args, flag), value)
                self.assertNotIn("--rand_pcd", args)
                self.assertFalse(any(arg.startswith(("--mvs_surface", "--mvs_geometry")) for arg in args))
                self.assertEqual(calls[0]["gpu"], "2")
                setting = repo / "output/ablation" / VARIANT / f"{dataset}{views}"
                self.assertEqual(Path(fixtures.last_value(args, "-m")), setting / scene)
                self.assertEqual(fixtures.last_value(calls[1]["args"], "-r"), str(resolution))
                self.assertEqual(fixtures.last_value(calls[1]["args"], "--iteration"), "10000")
                self.assertEqual(Path(fixtures.last_value(calls[-1]["args"], "--experiment-root")), setting)
                self.assertTrue((setting / "metrics_mean.txt").is_file())
                if dataset == "dtu":
                    self.assertEqual(fixtures.last_value(calls[2]["args"], "--scene"), scene)
                    self.assertEqual(Path(fixtures.last_value(calls[2]["args"], "--model-path")),
                                     setting / scene)

    def test_blender_uses_original_random_initialization_and_ignores_mvs_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            repo, env, log = self.fixture(directory, "blender")
            env.update(MVS_INIT_PATH="/missing/cache.npz", MVS_INIT_STRATEGY="adaptive",
                       MVS_INIT_MAX_POINTS="invalid", MVS_COMPLEMENT_MAX_POINTS="invalid",
                       MVS_COMPLEMENT_TOTAL_POINTS="-1", MVS_COMPLEMENT_CANDIDATE_POINTS="0",
                       MVS_COMPLEMENT_COVERAGE_PIXELS="NaN", MVS_COMPLEMENT_DEPTH_SCALE="inf",
                       MVS_GEOMETRY_CORRECTION="tps", MVS_SURFACE_INIT="oas")
            result = self.run_script(VARIANT, "blender", repo=repo, env=env)
            self.assert_success(result)
            self.assertIn("10000", result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([call["kind"] for call in calls],
                             ["train.py", "render.py", "summarize_mvsdrop_setting.py"])
            args = calls[0]["args"]
            self.assert_dpp_policy(args)
            for flag, value in {
                **DPP_DEFAULTS, "--init_mode": "colmap_dense", "--density_control": "vcp",
                "--n_views": "8", "--dataset_name": "blender", "-r": "1",
            }.items():
                self.assertEqual(fixtures.last_value(args, flag), value)
            self.assertIn("--rand_pcd", args)
            self.assertIn("--white_background", args)
            self.assertFalse(any(arg.startswith("--mvs") for arg in args))
            setting = repo / "output/ablation" / VARIANT / "blender8"
            self.assertEqual(Path(fixtures.last_value(args, "-m")), setting / "lego")
            self.assertEqual(fixtures.last_value(calls[1]["args"], "-r"), "1")
            self.assertTrue((setting / "metrics_mean.txt").is_file())

    def test_custom_mvs_and_dpp_parameters_paths_and_literal_arguments_reach_training(self):
        with tempfile.TemporaryDirectory() as directory:
            repo, env, log = self.fixture(directory, "llff")
            output = Path(directory) / "results with spaces"
            env.update(OUTPUT_ROOT=str(output), N_VIEWS="6", GPU_ID="3", ITERATIONS="9000",
                       RESOLUTION="4", MVS_INIT_PATH="/cache with spaces/cloud.npz",
                       MVS_INIT_MAX_POINTS="170000", MVS_COMPLEMENT_MAX_POINTS="120000",
                       MVS_COMPLEMENT_TOTAL_POINTS="150000", MVS_COMPLEMENT_CANDIDATE_POINTS="600000",
                       MVS_COMPLEMENT_COVERAGE_PIXELS="3", MVS_COMPLEMENT_DEPTH_SCALE="2e-2",
                       DPP_PRUNE_INTERVAL="4000", DPP_LOSS_THRESHOLD="0.2",
                       DPP_PRUNE_THRESHOLD=".8", DPP_OPACITY_THRESHOLD="1e-2")
            literal = "$(touch should_not_exist); * ' quoted"
            self.assert_success(self.run_script(VARIANT, repo=repo, env=env, cwd=directory,
                                                args=("--literal", literal, "--empty", "")))
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            args = calls[0]["args"]
            self.assert_dpp_policy(args)
            for flag, value in {
                "--mvs_init_path": "/cache with spaces/cloud.npz", "--mvs_init_max_points": "170000",
                "--mvs_complement_mode": "coverage", "--mvs_complement_max_points": "120000",
                "--mvs_complement_total_points": "150000", "--mvs_complement_candidate_points": "600000",
                "--mvs_complement_coverage_pixels": "3", "--mvs_complement_depth_scale": "2e-2",
                "--fastgs_prune_interval": "4000", "--fastgs_loss_threshold": "0.2",
                "--fastgs_prune_threshold": ".8", "--fastgs_opacity_threshold": "1e-2",
                "--literal": literal, "--empty": "", "-m": str(output / VARIANT / "llff6/fern"),
                "--n_views": "6", "--iterations": "9000", "-r": "4",
            }.items():
                self.assertEqual(fixtures.last_value(args, flag), value)
            self.assertEqual(calls[0]["gpu"], "3")
            self.assertEqual(fixtures.last_value(calls[1]["args"], "--iteration"), "9000")
            self.assertEqual(fixtures.last_value(calls[1]["args"], "-r"), "4")
            self.assertFalse((Path(directory) / "should_not_exist").exists())

    def test_method_cli_overrides_cannot_change_the_combined_ablation(self):
        for option in ("--dpp_only", "--dp", "--fastgs_protect_egd", "--fas",
                       "--fastgs_prune_interval", "--vcp_strategy", "--vcd_error_quantile",
                       "--density_control", "--init_mode", "--mvs_complement_mode", "--mv"):
            for args in ((option, "invalid"), (option + "=invalid",)):
                with self.subTest(args=args):
                    self.assert_rejected_without_dispatch(self.run_script(
                        VARIANT, env=dict(clean_environment(), DRY_RUN="1"), args=args))
        self.assert_rejected_without_dispatch(self.run_script(
            VARIANT, args=("--dry-run", "--", "--dpp_only"), env=clean_environment()))

    def test_conflicting_method_environment_is_rejected(self):
        for changes in ({"MODE": "dropgaussian"}, {"MODE": "both"},
                        {"DENSITY_CONTROL": "vcd_vcp"}, {"DENSITY_CONTROL": "vcd"},
                        {"MVS_COMPLEMENT_MODE": "none"}, {"MVS_COMPLEMENT_MODE": "concat"},
                        {"DPP_ONLY": "0"}, {"DPP_ONLY": "1"}, {"DPP_UNDOCUMENTED": "1"},
                        {"FASTGS_PROTECT_EGD": "0"}, {"FASTGS_PRUNE_INTERVAL": "4000"},
                        {"VCP_STRATEGY": "tbp"}, {"VCP_STRATEGY": "fastgs"}, {"TBP_ENABLED": "1"}):
            with self.subTest(changes=changes):
                self.assert_rejected_without_dispatch(self.run_script(
                    VARIANT, env=dict(clean_environment(), DRY_RUN="1", **changes)))

    def test_numeric_validation_rejects_invalid_mvs_and_dpp_settings(self):
        invalid = (
            {"MVS_COMPLEMENT_MAX_POINTS": "0"}, {"MVS_COMPLEMENT_MAX_POINTS": "2.5"},
            {"MVS_COMPLEMENT_TOTAL_POINTS": "-1"}, {"MVS_COMPLEMENT_CANDIDATE_POINTS": "0"},
            {"MVS_COMPLEMENT_COVERAGE_PIXELS": "NaN"}, {"MVS_COMPLEMENT_DEPTH_SCALE": "1e999"},
            {"DPP_PRUNE_INTERVAL": "0"}, {"DPP_PRUNE_INTERVAL": "2.5"},
            {"DPP_LOSS_THRESHOLD": "NaN"}, {"DPP_PRUNE_THRESHOLD": "1.1"},
            {"DPP_OPACITY_THRESHOLD": "-0.1"},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                env = dict(clean_environment(), DRY_RUN="1", MVS_COMPLEMENT_TOTAL_POINTS="0",
                           DPP_PRUNE_INTERVAL="1")
                env.update(changes)
                self.assert_rejected_without_dispatch(self.run_script(VARIANT, env=env))
        for value in ("0", "1", ".5", "1e-2"):
            with self.subTest(valid_threshold=value):
                self.assert_success(self.run_script(VARIANT, env=dict(
                    clean_environment(), DRY_RUN="1", DPP_PRUNE_INTERVAL="1",
                    DPP_LOSS_THRESHOLD=value, DPP_PRUNE_THRESHOLD=value, DPP_OPACITY_THRESHOLD=value)))

    def test_default_matrix_has_nine_settings_and_gpu_precedence_without_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not created"
            result = self.run_script(VARIANT, matrix=True, args=("--dry-run",), env=dict(
                clean_environment(), OUTPUT_ROOT=str(output), N_VIEWS="999", GPU_ID="7",
                GPU_LLFF="2", GPU_LLFF_6="4", GPU_DTU_9="5",
                DATA_ROOT="/missing-data", PYTHON_BIN="/missing-python"))
            self.assert_success(result)
            preview = fixtures.commands(result.stdout)
            expected = (("llff", 3, 2), ("llff", 6, 4), ("llff", 9, 2),
                        ("dtu", 3, 7), ("dtu", 6, 7), ("dtu", 9, 5),
                        ("mipnerf360", 12, 7), ("mipnerf360", 24, 7), ("blender", 8, 7))
            self.assertEqual(len(preview), len(expected))
            for command, (dataset, views, gpu) in zip(preview, expected):
                mode = "dropgaussian" if dataset == "blender" else "mvs"
                for value in (f"N_VIEWS={views}", f"GPU_ID={gpu}", f"MODE={mode}",
                              "DENSITY_CONTROL=vcp", f"OUTPUT_ROOT={output}/{VARIANT}/{dataset}{views}"):
                    self.assertIn(value, command)
                self.assert_dpp_policy(command)
                self.assertEqual("--mvs_complement_mode" in command, dataset != "blender")
            self.assertFalse(output.exists())

    def test_custom_matrix_preserves_selected_order_and_gpu_zero_default(self):
        result = self.run_script(VARIANT, matrix=True, args=("--dry-run",), env=dict(
            clean_environment(), MATRIX="blender:4 mipnerf360:24 llff:6", GPU_LLFF_6="3"))
        self.assert_success(result)
        preview = fixtures.commands(result.stdout)
        self.assertEqual(len(preview), 3)
        for command, (dataset, views, gpu) in zip(preview, (
            ("blender", 4, 0), ("mipnerf360", 24, 0), ("llff", 6, 3)
        )):
            for value in (f"DATASET={dataset}", f"N_VIEWS={views}", f"GPU_ID={gpu}"):
                self.assertIn(value, command)
            self.assert_dpp_policy(command)

    def test_blender_over_eight_views_is_rejected(self):
        for views in ("9", "12", "99999999999999999999"):
            with self.subTest(views=views):
                result = self.run_script(VARIANT, "blender", env=dict(
                    clean_environment(), DRY_RUN="1", N_VIEWS=views))
                self.assert_rejected_without_dispatch(result)
                self.assertIn("N_VIEWS <= 8", result.stderr)

    def test_actual_matrix_preflights_all_settings_before_any_training(self):
        invalid = (
            {"MATRIX": "llff:3 blender:9"},
            {"MATRIX": "llff:3 llff:6", "DPP_PRUNE_THRESHOLD": "NaN"},
            {"MATRIX": "blender:8 llff:3", "MVS_COMPLEMENT_COVERAGE_PIXELS": "NaN"},
        )
        for changes in invalid:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                repo, env, log = self.fixture(directory, "llff")
                env.update(changes)
                self.assert_rejected_without_dispatch(self.run_script(VARIANT, repo=repo, env=env, matrix=True))
                self.assertFalse(log.exists())
                self.assertFalse((repo / "output").exists())

    def test_nonempty_output_is_preserved_and_preview_does_not_mutate_it(self):
        with tempfile.TemporaryDirectory() as directory:
            repo, env, log = self.fixture(directory, "llff")
            output = Path(directory) / "results"
            setting = output / VARIANT / "llff3"
            setting.mkdir(parents=True)
            marker = setting / ".keep"
            marker.write_text("prior results", encoding="utf-8")
            env["OUTPUT_ROOT"] = str(output)
            self.assert_rejected_without_dispatch(self.run_script(VARIANT, repo=repo, env=env))
            self.assert_success(self.run_script(VARIANT, repo=repo, env=env, args=("--dry-run",)))
            self.assertEqual(marker.read_text(), "prior results")
            self.assertEqual(list(setting.iterdir()), [marker])
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
