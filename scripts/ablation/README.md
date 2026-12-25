# complement_gdr

The retained main method combines coverage-selected MVS geometry completion with gradient-guided directional refinement (GDR). The original DropGaussian dropout, training loss, opacity reset and pruning remain unchanged. Real datasets retain the reconstructed base geometry and add supported MVS points; Blender keeps its original 10,000-point random initialization without MVS caches.

The split operator used by GDR is adapted from the long-axis split (LAS) in [ImprovedGS](https://github.com/XiaoBin2001/Improved-GS): points selected by the original gradient threshold split along their longest axis. Child centers are offset by ±1.35 times the parent's largest scale, and each child's opacity is 0.6 of its parent's. See [the GDR implementation](../../utils/gdr.py). This is a project naming change with unchanged mathematics and parameters; the method does not include the other ImprovedGS components.

Nine independent entry points fix the training-view count, even when the shell already contains `N_VIEWS`:

| Dataset | Scripts under `scripts/ablation/complement_gdr/` |
| --- | --- |
| LLFF | `train_llff_3.sh`, `train_llff_6.sh`, `train_llff_9.sh` |
| DTU | `train_dtu_3.sh`, `train_dtu_6.sh`, `train_dtu_9.sh` |
| Mip-NeRF360 | `train_mipnerf360_12.sh`, `train_mipnerf360_24.sh` |
| Blender | `train_blender_8.sh` |

Each entry automatically runs training, rendering, evaluation and per-setting summaries for every configured scene. Defaults are 10,000 iterations, seed 0 and GPU 0. Dataset-level `train_llff.sh`, `train_dtu.sh`, `train_mipnerf360.sh` and `train_blender.sh` accept `N_VIEWS`; their default counts are 3, 3, 12 and 8 respectively.

Use a fresh output parent and an available GPU:

```bash
PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python \
OUTPUT_ROOT=output/complement_gdr_full_seed0 GPU_ID=0 \
    bash scripts/ablation/complement_gdr/train_llff_3.sh

# Preview the complete nine-setting matrix (91 scene runs).
# Remove --dry-run to execute it serially.
PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python \
OUTPUT_ROOT=output/complement_gdr_matrix_seed0 GPU_ID=0 \
    bash scripts/ablation/complement_gdr/train_all_views.sh --dry-run
```

`OUTPUT_ROOT` is a parent directory: new results are written to `<OUTPUT_ROOT>/complement_gdr/<dataset><views>/<scene>`. Its default is `output/gdr/ablation`. Historical results under `output/las/ablation/complement_las/` remain in place with their original manifests and are not renamed or migrated. The summarizer accepts their recorded method names without relabeling them and rejects a mixture of old and new names within one setting. Nonempty settings are rejected; use a fresh parent for another seed or changed parameters. `--dry-run` and `--help` need no data or GPU and write nothing.

The matrix defaults to `llff:3 llff:6 llff:9 dtu:3 dtu:6 dtu:9 mipnerf360:12 mipnerf360:24 blender:8`. Set `MATRIX` to run a subset. GPU precedence is `GPU_<DATASET>_<VIEWS>` > `GPU_<DATASET>` > `GPU_ID` > 0. Execution remains serial, and a failed setting stops the matrix. Use `DATA_ROOT`, `SCENES` and explicit MVS cache paths only with compatible settings.

The dataset launchers accept `GPU_ID`, `SCENES`, `DATA_ROOT`, `ITERATIONS`, `RESOLUTION`, `PYTHON_BIN`, `OUTPUT_ROOT`, `DTU_MASK_ROOT`, `SEED` and `PORT`. Real datasets also accept `MVS_INIT_PATH` and numeric `MVS_COMPLEMENT_*` settings: `MAX_POINTS=100000`, `TOTAL_POINTS=0`, `CANDIDATE_POINTS=500000`, `COVERAGE_PIXELS=2.0`, `DEPTH_SCALE=0.02`. A zero total cap preserves all base geometry; a positive cap can subsample it. Method and protocol CLI overrides are rejected.

DTU launchers check the selected cache before training using the existing initializer's resolver and the actual training-view split. They validate depth-cache names, fields, shapes and types and fail explicitly when a selected resource is missing or incompatible. They do not change initialization to bypass missing depths. Detailed depth-value and image checks remain in the training loader. MVS caches must match the selected training views; the base reconstruction's training-view-only provenance is not independently verified.

Each setting produces `metrics_mean.txt`, `metrics_per_scene.csv` and `metrics_summary.json`. The shared runner and summarizer under `scripts/all/` are internal dependencies of these launchers. Only `complement_gdr` entry points are retained.
