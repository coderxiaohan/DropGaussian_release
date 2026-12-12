# MVS initialization ablations

`baseline` uses the original DropGaussian initializer. `complement_only` preserves reconstructed base geometry and adds coverage-selected MVS points. Both use original DropGaussian densification and pruning. Blender uses its original random initialization in both variants.

Run `bash scripts/ablation/complement_only/train_llff.sh --help` for validated configuration options. Each variant provides LLFF, DTU, Mip-NeRF360, Blender and `train_all_views.sh` entries. `--dry-run` previews commands without data, GPU or output writes.

Outputs default to `output/mvs_only/ablation/<variant>/<dataset><views>/<scene>`. Existing nonempty settings are rejected; use a fresh `OUTPUT_ROOT` for a new experiment. EGD, DPP, VCD/VCP and FastGS variants are unavailable on this branch.
