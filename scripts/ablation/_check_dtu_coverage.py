#!/usr/bin/env python3
"""Read-only DTU coverage preflight using the training loader's cache selection."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from utils.dataset_splits import dtu_split
from utils.mvs_init import resolve_mvs_init_path

# Avoid importing scene.__init__, Gaussian models, image loading, or a renderer.
_spec = importlib.util.spec_from_file_location('_dtu_preflight_colmap', REPO_ROOT / 'scene/colmap_loader.py')
_colmap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_colmap)


def training_names(source: Path, n_views: int) -> list[str]:
    sparse = source / 'sparse/0'
    try:
        images = _colmap.read_extrinsics_binary(sparse / 'images.bin')
        _colmap.read_intrinsics_binary(sparse / 'cameras.bin')
    except Exception:
        images = _colmap.read_extrinsics_text(sparse / 'images.txt')
        _colmap.read_intrinsics_text(sparse / 'cameras.txt')
    # Match readColmapSceneInfo/readColmapCameras: unique full filenames,
    # basename before the first dot, then lexical order and the DTU split.
    by_name = {image.name: image for image in images.values()}
    names = sorted(Path(name).name.split('.')[0] for name in by_name)
    selected, _ = dtu_split(names, n_views)
    if len(set(selected)) != len(selected) or any(not name for name in selected):
        raise ValueError('DTU training image names must be nonempty and unique')
    return selected


def _array_header(archive: zipfile.ZipFile, name: str):
    with archive.open(name + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        # Numpy's own version-aware header decoder; array payload is not loaded.
        shape, _, dtype = np.lib.format._read_array_header(stream, version)
    return shape, dtype


def check_scene(source: Path, n_views: int, explicit_path: str = '') -> Path:
    names = training_names(source, n_views)
    cloud, _, verified = resolve_mvs_init_path(
        source, n_views=n_views, train_camera_names=names, explicit_path=explicit_path)
    if not verified:
        raise ValueError(f'selected MVS cache lacks matching training-view provenance: {cloud}')
    depth = cloud.parent / 'mvs_depths_masks.npz'
    if not depth.is_file():
        raise FileNotFoundError(f'selected cache is missing mvs_depths_masks.npz: {cloud.parent}; no alternate cache substituted')
    with np.load(depth, allow_pickle=False) as values:
        if not {'image_names', 'depths', 'masks'}.issubset(values.files):
            raise ValueError(f'selected depth cache requires image_names, depths and masks: {depth}')
        cached_names = np.asarray(values['image_names'])
        if cached_names.ndim != 1 or [str(name) for name in cached_names] != names:
            raise ValueError(f'selected depth cache image_names differ from ordered DTU training names: {depth}')
    with zipfile.ZipFile(depth) as archive:
        depth_shape, depth_dtype = _array_header(archive, 'depths')
        mask_shape, mask_dtype = _array_header(archive, 'masks')
    if (len(depth_shape) != 3 or depth_shape[0] != len(names)
            or min(depth_shape[1:]) <= 0 or mask_shape != depth_shape):
        raise ValueError(f'selected depth/mask shapes must match nonempty VxHxW training views: {depth}')
    if not np.issubdtype(depth_dtype, np.number) or np.issubdtype(depth_dtype, np.complexfloating):
        raise ValueError(f'selected depths must have a real numeric dtype: {depth}')
    if not (np.issubdtype(mask_dtype, np.number) or mask_dtype == np.bool_) or np.issubdtype(mask_dtype, np.complexfloating):
        raise ValueError(f'selected masks must have a real numeric or boolean dtype: {depth}')
    return cloud


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--n-views', type=int, required=True)
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--mvs-init-path', default='')
    args = parser.parse_args()
    for scene in args.scenes:
        scene = scene.removesuffix('_colmap')
        source = args.data_root / f'{scene}_colmap'
        try:
            check_scene(source, args.n_views, args.mvs_init_path)
        except Exception as error:
            print(f'DTU coverage resource gap: {scene}, {args.n_views} views: {error}', file=sys.stderr)
            print('Prepare the cache selected by the existing initializer; no fallback initialization or training was started.', file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
