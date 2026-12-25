"""Fixed-view main-method wrappers and DTU coverage resource preflight."""

import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('_fixed_view_helpers', ROOT / 'tests/test_ablation_scripts.py')
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
_preflight_spec = importlib.util.spec_from_file_location('_actual_dtu_preflight', ROOT / 'scripts/ablation/_check_dtu_coverage.py')
_preflight = importlib.util.module_from_spec(_preflight_spec)
_preflight_spec.loader.exec_module(_preflight)


def clean_environment():
    return _helpers.clean_environment()


class FixedViewMainMethodTest(unittest.TestCase):
    def test_selected_compatible_anywhere_missing_depth_does_not_fall_back_to_former(self):
        with tempfile.TemporaryDirectory() as directory:
            _, env, _ = _helpers.AblationLauncherTest().fixture(directory, 'dtu')
            source = Path(env['DATA_ROOT']) / 'scan8_colmap'
            anywhere = source / 'MVSAnywhere_3_views_H_10_W_10_init'
            former = source / 'MVSFormer_3_views_H_20_W_20_init'
            shutil.copytree(anywhere, former)
            (anywhere / 'mvs_depths_masks.npz').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'selected cache is missing.*MVSAnywhere'):
                _preflight.check_scene(source, 3)

    def test_incompatible_anywhere_does_not_hide_compatible_former(self):
        with tempfile.TemporaryDirectory() as directory:
            _, env, _ = _helpers.AblationLauncherTest().fixture(directory, 'dtu')
            source = Path(env['DATA_ROOT']) / 'scan8_colmap'
            anywhere = source / 'MVSAnywhere_3_views_H_10_W_10_init'
            former = source / 'MVSFormer_3_views_H_20_W_20_init'
            shutil.copytree(anywhere, former)
            (anywhere / 'mvs_depths_masks.npz').unlink()
            (anywhere / 'mvs_cache_meta.json').write_text(json.dumps({'view_names': ['wrong'] * 3}))
            self.assertEqual(_preflight.check_scene(source, 3), former / 'mvs_input.ply')

    def test_selected_depth_cache_requires_matching_names_keys_and_shapes(self):
        for malformed in ('names', 'keys', 'shapes'):
            with self.subTest(malformed=malformed), tempfile.TemporaryDirectory() as directory:
                _, env, _ = _helpers.AblationLauncherTest().fixture(directory, 'dtu')
                source = Path(env['DATA_ROOT']) / 'scan8_colmap'
                cache = source / 'MVSAnywhere_3_views_H_10_W_10_init'
                names = _preflight.training_names(source, 3)
                arrays = dict(image_names=np.array(names), depths=np.ones((3, 2, 2)), masks=np.ones((3, 2, 2)))
                if malformed == 'names':
                    arrays['image_names'] = arrays['image_names'][::-1]
                elif malformed == 'keys':
                    arrays.pop('masks')
                else:
                    arrays['masks'] = np.ones((3, 1, 2))
                np.savez(cache / 'mvs_depths_masks.npz', **arrays)
                with self.assertRaises(ValueError):
                    _preflight.check_scene(source, 3)

    def test_all_nine_wrappers_fix_the_view_count_and_keep_main_method(self):
        settings = {'llff': (3, 6, 9), 'dtu': (3, 6, 9), 'mipnerf360': (12, 24), 'blender': (8,)}
        for dataset, views in settings.items():
            for view in views:
                with self.subTest(dataset=dataset, view=view):
                    path = ROOT / f'scripts/ablation/complement_gdr/train_{dataset}_{view}.sh'
                    subprocess.run(['bash', '-n', str(path)], check=True)
                    result = subprocess.run(['bash', str(path), '--dry-run'],
                        env=dict(clean_environment(), N_VIEWS='999', DATA_ROOT='/missing-data'),
                        capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    command = shlex.split(result.stdout)
                    self.assertIn(f'N_VIEWS={view}', command)
                    self.assertIn('DENSIFICATION_METHOD=gdr', command)
                    self.assertIn(f'OUTPUT_ROOT={ROOT}/output/gdr/ablation/complement_gdr/{dataset}{view}', command)

    def test_dtu_generic_fixed_and_matrix_entries_stop_before_output_without_depth(self):
        for script in ('train_dtu.sh', 'train_dtu_3.sh', 'train_all_views.sh'):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                repo, env, log = _helpers.AblationLauncherTest().fixture(directory, 'dtu')
                env['MATRIX'] = 'dtu:3'
                cache = Path(env['DATA_ROOT']) / 'scan8_colmap/MVSAnywhere_3_views_H_10_W_10_init'
                (cache / 'mvs_depths_masks.npz').unlink()
                result = subprocess.run(['bash', str(repo / 'scripts/ablation/complement_gdr' / script)],
                    env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('DTU coverage resource gap', result.stderr)
                self.assertFalse(log.exists())
                self.assertFalse((repo / 'output').exists())

    def test_explicit_cache_and_read_only_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, env, _ = _helpers.AblationLauncherTest().fixture(directory, 'dtu')
            cache = Path(env['DATA_ROOT']) / 'scan8_colmap/MVSAnywhere_9_views_H_10_W_10_init'
            cloud = cache / 'mvs_input.ply'
            script = repo / 'scripts/ablation/_check_dtu_coverage.sh'
            for path in (cache, cloud):
                result = subprocess.run(['bash', str(script), '9'], env=dict(
                    env, MVS_INIT_PATH=str(path)),
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            before = sorted(path.relative_to(root).as_posix() for path in root.rglob('*'))
            result = subprocess.run(['bash', str(script), '3', '--dry-run'], env=dict(
                clean_environment(), DATA_ROOT='/missing-data'), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(before, sorted(path.relative_to(root).as_posix() for path in root.rglob('*')))


if __name__ == '__main__':
    unittest.main()
