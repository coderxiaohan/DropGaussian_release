<h1 align="center">DropGaussian: Structural Regularization<br>for Sparse-view Gaussian Splatting</h1>

Official Pytorch implementation [**"DropGaussian: Structural Regularization for Sparse-view Gaussian Splatting"**](https://openaccess.thecvf.com/content/CVPR2025/papers/Park_DropGaussian_Structural_Regularization_for_Sparse-view_Gaussian_Splatting_CVPR_2025_paper.pdf)
[Hyunwoo Park](https://github.com/HWP97?tab=repositories), [Gun Ryu](https://github.com/jerry-ryu), and [Wonjun Kim](https://sites.google.com/view/dcvl) (Corresponding Author) <br>
🎸***IEEE/CVF International Conference on Computer Vision and Pattern Recognition (CVPR)***, Jun. 2025.🎸

[![Video](https://img.shields.io/badge/YouTube-Video-c4302b?logo=youtube&logoColor=red)](https://youtu.be/EU6rPxXFV5k)
<p align="center"><img src='figures/Fig2.gif'></p>
<p align="center"><img src='figures/Fig1.jpg'></p>
<p align="center">[ Training pipeline ]</p>

## :eyes: Overview 
We propose a simple yet powerful regularization technique, **DropGaussian**, for neural rendering with sparse input views.

By randomly eliminating Gaussians during the training process, DropGaussian gives the opportunity for the remaining Gaussians to be more visible with larger gradients, which make them to meaningfully contribute to the optimization process of 3DGS.
This is fairly desirable to alleviate the overfitting problem occurring in sparse-view conditions.

We provide:

- 🚀 **Minimal plug-and-play code snippet** for quick integration
- ✅ **Full implementation** of DropGaussian

## 🚀 Quick Snippet

Here's a minimal example of how to use `DropGaussian` in your training loop:

```python
import torch
# (Assume the rest of the 3DGS pipeline is already set up)
# Create initial compensation factor (1 for each Gaussian)
compensation = torch.ones(opacity.shape[0], dtype=torch.float32, device="cuda")

# Apply DropGaussian with compensation
drop_rate = 0.1
d = torch.nn.Dropout(p=drop_rate)
compensation = d(compensation)

# Apply to opacity
opacity = opacity * compensation[:, None]
```
## ✅ Full implementation

## MVS initialization + original DropGaussian

Branch `exp/mvs-only-dropgaussian` retains MVS initialization from
`exp/mvs-vcd-vcp` and uses the original DropGaussian densification and pruning.
The full MVS + EGD + DPP implementation remains on `exp/mvs-vcd-vcp` at
commit `e052a19`.

### Training behavior

`scene/gaussian_model.py` and `gaussian_renderer/__init__.py` match upstream
DropGaussian commit `c13da4a` exactly. The training loop uses the same clone,
split, opacity pruning, opacity reset, and optimizer order. Its optimization
defaults also match that baseline:

- Densification runs after iteration 500, every 100 iterations, while
  `iteration < densify_until_iter` (default 10,000).
- Native clone/split selection uses gradient threshold `0.0005`; native pruning
  uses opacity threshold `0.005`, with `size_threshold=None` in the training loop.
- Opacity resets every 3,000 iterations and at iteration 500 for white backgrounds.
- Reporting/saving precedes densification/reset, followed by the optimizer step.
- DropGaussian dropout, the photometric loss, learning rates, and Gaussian
  initialization attributes retain the original behavior.

EGD/DPP, their VCD/VCP options, diagnostic renderers, protection masks, and
FastGS CUDA count backend have been removed. No additional late/final pruning
runs. Old density-control command-line options are no longer accepted.
Seed control, initialization provenance, convergence records, and benchmark
manifests are retained. New manifests record
`densification_and_pruning: "original_dropgaussian"`.

### MVS initialization

Two existing initialization choices remain available:

1. **Direct MVS:** replace the original point cloud with a cached MVS point
   cloud. This is the default for direct `train.py` calls:
   `--init_mode mvs_anywhere --mvs_init_strategy replace
   --mvs_complement_mode none --mvs_init_max_points 100000`.
2. **Geometry complement:** retain reconstructed baseline geometry and add MVS
   points that fill training-view coverage gaps. Use
   `--mvs_complement_mode coverage`; `concat` and `balanced` remain initialization
   comparisons. A total budget of zero retains all base points; a positive
   `--mvs_complement_total_points` may subsample the base cloud.

Both feed ordinary `create_from_pcd` initialization: nearest-neighbor isotropic
scales, identity rotations, and opacity 0.1. No confidence-dependent Gaussian
attributes, adaptive fusion, geometry warping, or surface-covariance module is
used. MVS does not affect densification or pruning after initialization.

The Blender complement protocol retains its existing exception: `coverage`,
`concat`, and `balanced` use the original 10,000 random points, without loading
MVS caches. Explicit direct MVS (`none`) still uses MVS on Blender. Consequently,
Blender `complement_only` and `baseline` have the same initialization policy.

Matching MVS caches must already exist; these scripts do not run MVSAnywhere.
The loader searches `MVS*_<N>_views_*_init/mvs_input.ply` below each scene or uses
`MVS_INIT_PATH`. Missing, empty, and known view-mismatched caches are errors.
Direct MVS accepts historical caches without camera metadata and records that
provenance is unverified. Coverage and balanced selection requires compatible
depth caches and verified MVS training-view metadata when preserving reconstructed
geometry. Baseline geometry provenance remains inherited from the input assets.

### Run the four datasets

Use the `DropGaussian` environment. Direct MVS with original DropGaussian:

```bash
N_VIEWS=3 GPU_ID=0 bash scripts/mvs/train_llff.sh
N_VIEWS=3 GPU_ID=1 bash scripts/mvs/train_dtu.sh
N_VIEWS=12 GPU_ID=2 bash scripts/mvs/train_mipnerf360.sh
N_VIEWS=8 GPU_ID=3 bash scripts/mvs/train_blender.sh
```

For geometry-complementary initialization:

```bash
N_VIEWS=3 GPU_ID=0 bash scripts/mvs_complement/train_llff.sh
N_VIEWS=3 GPU_ID=1 bash scripts/mvs_complement/train_dtu.sh
N_VIEWS=12 GPU_ID=2 bash scripts/mvs_complement/train_mipnerf360.sh
# Existing Blender protocol: random initialization, no MVS cache required.
N_VIEWS=8 GPU_ID=3 bash scripts/mvs_complement/train_blender.sh
bash scripts/mvs_complement/train_all_views.sh --dry-run
```

Original initialization is available through `scripts/train_<dataset>.sh`.
The [initialization comparisons](scripts/ablation/README.md) retain only
`baseline/` and `complement_only/`. `scripts/train_mvsinit_<dataset>.sh` remains
an alias for direct MVS. `scripts/all/` compares baseline with direct MVS using
matching splits, resolution, iterations, and seeds:

```bash
bash scripts/ablation/complement_only/train_all_views.sh --dry-run
bash scripts/all/run_all.sh --dry-run
```

New experiment defaults are isolated below `output/mvs_only/`. Paired workflows
require a clean committed checkout; nonempty output settings are rejected.
Use a fresh `OUTPUT_ROOT` for repeated experiments. Historical EGD/DPP results
must not be treated as results from this branch.

`N_VIEWS`, `GPU_ID`, `SCENES`, `DATA_ROOT`, `RESOLUTION`, `ITERATIONS`,
`PYTHON_BIN`, `OUTPUT_ROOT`, `DTU_MASK_ROOT`, `MVS_INIT_PATH`, and
`MVS_INIT_MAX_POINTS` remain available. Complement launchers additionally expose
`MVS_COMPLEMENT_MODE`, `MVS_COMPLEMENT_MAX_POINTS`,
`MVS_COMPLEMENT_TOTAL_POINTS`, `MVS_COMPLEMENT_CANDIDATE_POINTS`,
`MVS_COMPLEMENT_COVERAGE_PIXELS`, and `MVS_COMPLEMENT_DEPTH_SCALE`.

| Dataset | Configured scenes | Training views | Downsampling | Iterations |
| --- | ---: | --- | ---: | ---: |
| LLFF | 8 | 3 / 6 / 9 | 8 | 10,000 |
| DTU | 15 | 3 / 6 / 9 | 4 | 10,000 |
| Mip-NeRF360 | 7 | 12 / 24 | 8 | 10,000 |
| Blender | 8 | 8 | 1 | 10,000 |

Batch launchers execute sequentially. Their GPU priority is
`GPU_<DATASET>_<VIEWS>` > `GPU_<DATASET>` > `GPU_ID` > 0. Every MVS view setting
requires its corresponding cache. Checkpoint training still constructs the
initial scene before restoring the checkpoint, so retain its initialization
cache; rendering an already trained PLY does not require an MVS cache.

The papers, figures, tables, saved results, and reconstruction tools under
`article/` and `docs/` are historical material from the full-method or earlier
branches. They have not been relabeled as MVS-only results. Full-method replay
tools must be run from the saved `exp/mvs-vcd-vcp` branch.

### 📦 Installation
We provide an installation using Conda package and environment management:
```
git clone https://github.com/DCVL-3D/DropGaussian_release
cd DropGaussian_release
conda env create --file environment.yaml
conda activate DropGaussian
```

**Note:** This Conda environment assumes that **CUDA 12.1** is already installed on your system.

### 🗂️ Data Preparation

In the data preparation stage, we first reconstruct sparse-view inputs using **Structure-from-Motion (SfM)** with the provided camera poses from the datasets. Then, we perform dense stereo matching using COLMAP’s `patch_match_stereo` function, followed by `stereo_fusion` to generate the dense stereo point cloud.

<details>
<summary><strong> Setup Instructions</strong></summary>

```bash
mkdir dataset
cd dataset

# Download LLFF dataset
gdown 16VnMcF1KJYxN9QId6TClMsZRahHNMW5g

# Generate sparse point cloud using COLMAP (limited views) for LLFF
python tools/colmap_llff.py

# Download MipNeRF-360 dataset
wget http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
unzip -d mipnerf360 360_v2.zip

# Generate sparse point cloud using COLMAP (limited views) for MipNeRF-360
python tools/colmap_360.py
```

We also provide preprocessed sparse and dense point clouds for convenience.
You can download them via the link below:

👉 [Download Preprocessed Point Clouds](https://drive.google.com/drive/folders/1P3I9m_HU0jF50qwxIIhXhegOVk-kihdI?usp=sharing)
</details>

### 🧪 Training

The geometry-complementary commands and all-view matrix above are the recommended
entries for this branch. Original `scripts/train_<dataset>.sh` commands are
baseline controls and use the same original DropGaussian density operations. The original
COLMAP preprocessing below is still relevant to baseline assets and camera
loading; direct MVS experiments additionally require the precomputed MVS cache.

### 🎬 Rendering & Evaluation
You can perform **rendering and evaluation in a single step** using the following command:
#### 🔹 LLFF Dataset
```
python render.py -m ${MODEL_PATH} --eval -r 8
```
#### 🔹 MipNeRF-360 Dataset
```
python render.py -m ${MODEL_PATH} --eval -r 8
```

## License

This project is licensed under the **Apache License 2.0**, with the exception of certain components derived from the [Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) project.

- **Apache License 2.0**: All original code written for DropGaussian is released under the Apache 2.0 license. See [LICENSE](./LICENSE).
- **Non-commercial License (Inria & MPII)**: Some parts of the code are based on Gaussian Splatting, which is licensed for **non-commercial research use only**. See [LICENSE_GAUSSIAN_SPLATTING.md](./LICENSE_GAUSSIAN_SPLATTING.md) for full terms.

Please ensure that you comply with both licenses when using this repository.

## Acknowledgments
This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (RS-2023-NR076462) and Institute of Information Communications Technology Planning Evaluation (IITP) grant funded by the Korea government (MSIT) (No. 2018-0-00207, RS-2018-II180207, Immersive Media Research Laboratory).

Our implementation and experiments are built on top of open-source GitHub repositories. We thank all the authors who made their code public, which tremendously accelerates our project progress. If you find these works helpful, please consider citing them as well.

[GraphDeco-INRIA/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)  </br>
[VITA-Group/FSGS](https://github.com/VITA-Group/FSGS)  </br>

## Citation
If you find our work useful for your project, please consider citing the following paper.
```
@inproceedings{park2025dropgaussian,
  title={Dropgaussian: Structural regularization for sparse-view gaussian splatting},
  author={Park, Hyunwoo and Ryu, Gun and Kim, Wonjun},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={21600--21609},
  year={2025}
}
```
