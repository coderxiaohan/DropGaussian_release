# 几何互补＋DPP 消融（无 EGD 增密门控）

本组在几何互补初始化的基础上，使用原生 ADC 增密与 DPP 剪枝，作为完整方法去掉 EGD 增密门控的对照。它不修改几何互补算法、DPP 删除规则、DropGaussian 正则化或优化参数。

- LLFF、DTU、Mip-NeRF360：保留原始重建点云，使用 MVSAnywhere 候选点按 `coverage` 策略补缺。
- 增密：原生梯度与尺寸规则，不以 EGD 多视角支持筛选 clone/split。
- 剪枝：保留 DPP 同轮保护。仅在 DPP 事件计算多视角支持，保护该轮实际原生增密谱系中具有支持的部分；原生清理仍然执行。
- Blender：沿用完整方法的原始 10,000 点随机初始化，不使用 MVS；本组与 `dpp_only` 配置等价，不能当作 Blender 的 MVS 初始化消融。

因此，“无 EGD 增密门控”不等于“完全没有多视角支持计算”。内部使用 `--density_control vcp --dpp_only --vcp_strategy fastgs --fastgs_protect_egd`；这里的 `--dpp_only` 指密度控制只增加 DPP，不限制初始化必须为原始点云。原始初始化的独立入口仍为 `scripts/ablation/dpp_only/`。

## 训练入口

```bash
# GPU 编号仅为示例，不代表当前空闲；每条命令跑该设置下全部已配置场景。
GPU_ID=0 N_VIEWS=3 bash scripts/ablation/complement_dpp/train_llff.sh
GPU_ID=1 N_VIEWS=3 bash scripts/ablation/complement_dpp/train_dtu.sh
GPU_ID=2 N_VIEWS=12 bash scripts/ablation/complement_dpp/train_mipnerf360.sh
GPU_ID=3 N_VIEWS=8 bash scripts/ablation/complement_dpp/train_blender.sh

# 先预览，不读取数据、不编译 CUDA、不写输出、不启动训练。
GPU_ID=0 bash scripts/ablation/complement_dpp/train_all_views.sh --dry-run

# 默认九种设置，串行训练、渲染、评估和汇总。
GPU_ID=0 bash scripts/ablation/complement_dpp/train_all_views.sh

# Blender 已有等价 dpp_only 结果时，可只补真实数据集的八种设置。
MATRIX="llff:3 llff:6 llff:9 dtu:3 dtu:6 dtu:9 mipnerf360:12 mipnerf360:24" \
GPU_ID=0 bash scripts/ablation/complement_dpp/train_all_views.sh
```

LLFF、DTU 的标准视角设置为 `3/6/9`，Mip-NeRF360 为 `12/24`，Blender 默认为 `8` 且拒绝大于 8 的值。默认每场景训练 10,000 次迭代，每个设置仅跑一次；九种设置合计 91 个场景实验，去掉 Blender 为 83 个。

支持 `SCENES=fern` 等场景子集。批量 GPU 优先级为 `GPU_<DATASET>_<VIEWS>` > `GPU_<DATASET>` > `GPU_ID` > `0`；例如 `GPU_LLFF_6=1 GPU_DTU=2`。设置不同 GPU 不会自动并行，矩阵仍串行执行。

## 结果位置

```text
output/ablation/complement_dpp/
├── llff3/<scene>/
├── llff6/<scene>/
├── llff9/<scene>/
├── dtu3/<scene>/
├── dtu6/<scene>/
├── dtu9/<scene>/
├── mipnerf36012/<scene>/
├── mipnerf36024/<scene>/
└── blender8/<scene>/
```

每个设置目录生成 `metrics_mean.txt`、`metrics_per_scene.csv`、`metrics_summary.json`；场景目录保留模型、渲染、`manifest.json`、`density_control.jsonl` 和 `fastgs_pruning.jsonl`。真实数据的初始化信息另见 `complement_initialization.json`。

`OUTPUT_ROOT` 为共同父目录，自动追加 `complement_dpp/<dataset><views>`，不要重复填写后缀。已有非空设置目录会被拒绝，不覆盖旧结果。重跑示例：

```bash
OUTPUT_ROOT="$PWD/output/ablation_repeat" GPU_ID=0 N_VIEWS=6 \
  bash scripts/ablation/complement_dpp/train_llff.sh
```

## 可配置数值与固定协议

沿用公共入口的 `GPU_ID`、`N_VIEWS`、`SCENES`、`DATA_ROOT`、`ITERATIONS`、`RESOLUTION`、`PYTHON_BIN`、`OUTPUT_ROOT`、`DTU_MASK_ROOT`、`SEED`、`PORT`。

真实数据使用 `MVS_INIT_PATH` 及 `MVS_COMPLEMENT_MAX_POINTS=100000`、`MVS_COMPLEMENT_TOTAL_POINTS=0`、`MVS_COMPLEMENT_CANDIDATE_POINTS=500000`、`MVS_COMPLEMENT_COVERAGE_PIXELS=2.0`、`MVS_COMPLEMENT_DEPTH_SCALE=0.02`。总预算为 0 时保留所有基础点；正预算可能下采样基础点。MVS 缓存须匹配训练视角，候选不足与无有效基础几何的回退须根据初始化日志解释。Blender 不使用这些 MVS 参数。

DPP 数值通过 `DPP_PRUNE_INTERVAL=8000`、`DPP_LOSS_THRESHOLD=0.1`、`DPP_PRUNE_THRESHOLD=0.9`、`DPP_OPACITY_THRESHOLD=0.1` 配置。默认在第 8,000 步剪枝、继续优化至第 10,000 步；调度须与有效原生增密事件重合，避开不透明度重置，并保留剪枝后训练。

方法组合固定，不接受 `--dpp*`、`--fastgs*`、`--density*`、`--mvs*` 等 CLI 覆盖，也不接受 `FASTGS_*`、`DPP_ONLY`、`VCP_STRATEGY` 环境覆盖。建议不设置 `MODE`、`DENSITY_CONTROL`、`MVS_COMPLEMENT_MODE`，冲突值会报错。原生密度操作和 DPP 算法均不因这个新入口改变。

## 如何比较

- 与完整方法比较：验证在几何互补＋DPP 基础上增加 EGD 增密门控的贡献。
- 与 `complement_only` 比较：验证几何互补＋原生增密基础上的 DPP 贡献。
- 与 `dpp_only` 比较：验证原生增密＋DPP 基础上的几何互补贡献，仅对启用互补的真实数据成立。

除 PSNR、SSIM、LPIPS，还应比较最终高斯数量、模型大小与实际开销。必须匹配初始化资产、视角、分辨率、迭代数和评测协议；这些脚本和检查通过不表示新增实验已完成或指标必然提升。
