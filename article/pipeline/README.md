# Fern 流程图真实素材

> 历史归档：本文及素材对应已保存的 `exp/mvs-vcd-vcp@e052a19`，包含 EGD/DPP，不代表当前 `exp/mvs-only-dropgaussian` 分支。正文与实验产物保持原样；重放或重新导出 EGD/DPP 素材请使用该历史版本。

这里保存 LLFF **fern / 三训练视角**的真实输入、MVS 缓存、点云投影与模型渲染，可用于替换论文流程图中的示意图片。没有使用生成式图片代替实验图；未修改训练算法、原模型结果或原数据集。

先看 [六类素材总览](fern_assets_preview.png)，再从下面的目录插入**独立原图**，不要截取总览图放大使用。文件清单、尺寸及 SHA256 见 [asset_index.json](fern_llff3/asset_index.json)。

## 1. 素材位置与使用建议

| 编号 | 目录 | 内容与推荐文件 |
| --- | --- | --- |
| R1 输入 | [R1_inputs](fern_llff3/R1_inputs) | `IMG_4027`、`IMG_4036`、`IMG_4045` 的 `*_original_rgb.png`（原图）、`*_training_rgb.png`（实际训练分辨率），以及相机参数 JSON。 |
| R2 基础几何与补充 | [R2_geometry](fern_llff3/R2_geometry) | `base_projection_IMG_4036_compact.png`、`mvs_projection_IMG_4036_compact.png`、`combined_projection_IMG_4036_compact.png` 适合小图块；`*_transparent.png` 适合叠放；[同视角对照](fern_llff3/R2_geometry/comparison_projection_IMG_4036.png)用来核查位置。 |
| R3 MVS 先验 | [R3_mvs_prior](fern_llff3/R3_mvs_prior) | 三张 `*_mvs_depth.png` 为真实缓存深度可视化；[深度对照](fern_llff3/R3_mvs_prior/R3_depth_contact_sheet.png)使用共享色标；`candidate_cloud_projection_IMG_4036_compact.png` 为候选点投影，`candidate_cloud_RGB_orthographic.png` 为原始 RGB 颜色的完整候选点云。 |
| R4 训练误差 | [R4_errors](fern_llff3/R4_errors) | 每个训练视角均有 GT、`*_render_iter10000.png`、`*_l1_heatmap.png`、`*_egd_pixel_mask.png`、`*_dpp_pixel_mask.png`；[诊断对照](fern_llff3/R4_errors/R4_posthoc_error_masks_contact_sheet.png)方便选图。 |
| R5 剪枝对象 | [R5_pruning](fern_llff3/R5_pruning) | 独立重放第 8000 次事件的 `render_before.png`、`render_after.png`；`candidate_projection.png`、`protected_projection.png`、`pruned_projection.png`、`protected_candidate_projection.png`；[剪枝三联图](fern_llff3/R5_pruning/pruning_triptych.png)。 |
| R6 新视角 | [R6_novel_views](fern_llff3/R6_novel_views) | `test_00000_IMG_4026_render_iter10000.png`、`test_00001_IMG_4034_render_iter10000.png`；另附对应 GT 和[新视角对照](fern_llff3/R6_novel_views/R6_fixed_novel_views_contact_sheet.png)。 |

将图插入 PPT 时保持纵横比；可以使用透明点云 PNG，但不要重新用 AI 描绘点云、补齐深度空洞或提高实验渲染细节。小尺寸点云图统一放大了绘图标记以提高可读性，**未增加点、移动点或改变实际高斯 scale**。它们不用于定量测量覆盖率。

## 2. 数据与视角对应

原实验目录：

```text
output/mvs_complement_egd_fastgs/coverage/keep_base/llff3/fern
```

对应方法是几何互补初始化 + EGD + 开启同轮增密保护的 DPP；目录中的 `fastgs` 是历史代码命名。

| 用途 | 真实图像名 | 原输出编号 |
| --- | --- | --- |
| 训练输入 1 | IMG_4027 | train/ours_10000/00000 |
| 训练输入 2 | IMG_4036 | train/ours_10000/00002 |
| 训练输入 3 | IMG_4045 | train/ours_10000/00001 |
| 新视角示例 1 | IMG_4026 | test/ours_10000/00000 |
| 新视角示例 2 | IMG_4034 | test/ours_10000/00001 |

训练相机顺序曾被打乱，因此不能按 `00001` 推测图像身份。导出脚本逐像素匹配原 GT，确认以上对应。测试划分还有 `IMG_4042`；本素材固定取测试列表首项与中间项，不按效果挑选。

原始 RGB 为 **4032×3024**；实际训练和新视角渲染为 **504×378**；MVS 深度为 **1920×1440**。高分辨率输入不等于高分辨率渲染；没有对最终渲染做超分辨率增强。R6 重新渲染的 PNG 与原测试输出逐像素一致。

## 3. 初始化点云与 MVS 深度

本次初始化完整保留基础点 **16,828** 个，从 **500,000** 个 MVS 候选中选取 **100,000** 个补充点，合计 **116,828** 个初始点；最终模型含 **120,881** 个高斯。

- 蓝色表示基础点，橙色表示补充 MVS 点。两段点云 XYZ/RGB 均逐点核验；候选池采样 hash 与原实验吻合。
- 基础数据实际来自 `fern/3_views/dense/fused.ply`，来源标为 `colmap_dense`。这不是重新生成的三视图 SfM 稀疏点云，已有文件的重建相机来源也未被本次导出重新验证。
- R2/R3 点云图是固定视角的几何散点投影，**不是 Gaussian 渲染**。投影图只检查相机前方和画幅，不判断遮挡；完整正交图保留全点和远端点，因此留白较多。基础点、选中 MVS 点与候选池的完整正交图共享画幅和方向。
- R2/R3 使用互补初始化的 COLMAP 校准内参，采用忽略径向畸变的针孔近似；R4/R6 沿用原训练渲染相机。没有为使图片“更好看”而修改训练相机。
- MVS 缓存已经过缓存生成流程的融合/筛选，并非未经筛选的网络输出。原缓存约 **592 万**个有效深度像素；本次复用缓存，不重新训练或推理 MVSAnywhere。
- 深度图统一采用三个训练视角有效深度的 P1–P99 范围 **[20.66080, 81.73578]**，近处红、远处蓝；无效像素为灰色或透明。仅 PNG 显示裁剪范围，`*_depth.npy` 与 `cached_depths_masks.npz` 保存原始未裁剪值。数值是场景坐标单位，**不是米制真值或置信度**。
- 旧 MVS 缓存包含图像名但没有位姿/内参 hash；本次能核对视角名称、顺序与原运行记录，不能补造缺失的历史校准证明。

## 4. 误差图与剪枝图不能混用

### R4：最终模型的训练视角诊断

R4 来自原实验 **10000 次迭代**最终模型的浮点 GPU 渲染，dropout 关闭。每像素误差是 RGB 三通道绝对误差均值。三视图误差图共用 `magma` 色标 **[0, 0.07526429]**，上限为三图合并误差的 P99.5；只压缩显示范围，NPZ 保留全部数值。

可编辑 PPT 使用另一组醒目的显示素材，保存在 `pptx_assets/r4_*_error_turbo.png` 和 `pptx_assets/r5_error_*_turbo.png`。三张 R4 图与 R5 剪枝前后两图统一采用线性 `turbo` 色标 **[0, 0.06763]**（五图合并 P99），附数值色条；仅显示饱和，不改变原始误差、掩码或算法阈值。原 `magma` 导出未覆盖。详见 [显示清单](pptx_assets/manifest_error_heatmaps.json) 和 [对照预览](pptx_assets/error_heatmaps_shared_preview.png)。复现命令为 `python article/pipeline/tools/export_fern_pptx_assets.py --heatmaps-only`。

EGD 图显示每视角误差超过其 75% 分位数的像素；DPP 图显示每视角 min-max 归一化误差大于 0.1 的像素。这些是**图像空间高误差区域**，不是 EGD 的跨视角高斯支持投票、实际增密集合或 DPP 删除集合。R4 也不是第 8000 次剪枝时刻的截图。

### R5：补跑捕获的真实剪枝事件

原实验没有保存第 8000 次事件前后状态。因此在独立目录重放相同配置和初始化，仅运行至实际剪枝事件被记录，保留原训练配置中的 10000 总迭代参数以维持原 dropout/优化调度，**不是把训练总长度改成 8000**。

重放在当前代码上只增加观察和导出，不替换评分、增密、原生清理或删除逻辑。剪枝前状态已经执行本轮 EGD 与原生清理；DPP 的保护集合只包含本轮实际增密、且清理后存活的谱系。导出的候选、保护、实际删除及候选与保护交集均来自真实执行，不是根据最终点云反推。

`observed_event.json` 给出本次事件计数；`manifest.json` 同时保留原实验事件计数和重放记录。历史运行来自不同提交且记录为脏工作区，历史实现没有完整冻结，因此本次是**当前代码按记录配置与初始化重放**，不能保证历史实现字节级一致。代码版本差异和数值非确定性都可能使事件结果不同；本次素材必须标注 **“Replayed iteration 8000”**，不能写成原历史实验的精确中间状态。R5 中的前后渲染彼此对应同一轮事件，R6 则来自原实验最终模型。

R5 日志中的事件耗时包含观察钩子的额外渲染、状态存盘与出图，不能拿它评估 DPP 的原生开销或与基线训练速度比较。

本次重放的实际计数为 **140,005 → 120,440**，删除 **19,565** 个；候选集 19,567 个，保护集 56 个，其中只有 **2 个同时属于候选集**、因此被保护机制阻止删除。不要将 56 个受保护高斯全部表述为“原本会被删除”。固定训练视角 `IMG_4036` 的即时 PSNR 为 **36.712 → 31.779 dB**，剪枝后尚未继续优化；这组图片不能用来声称即时画质改善，也不是最终测试集结果。

`gaussians_before/after.npz`、PLY、`state_before/after.pt` 保存原始数据。PT 是观察时刻快照，不包含训练循环所有恢复状态，不能当作完整续训 checkpoint。`setup_failure_*/` 仅记录启动时工具链路径、编译器版本等问题的失败，正式数据位于 R5 根目录。

这些素材用来解释算法过程；仅凭一次事件的删点数量或前后图片，不能证明模块提高最终新视角质量。

## 5. 复现与核查

从项目根目录运行，先激活已有环境：

```bash
conda activate DropGaussian
python article/pipeline/tools/export_fern_geometry.py
python article/pipeline/tools/export_fern_geometry.py --compact-only
python article/pipeline/tools/export_fern_depths.py
# GPU_ID 替换为运行时确认有余量的物理卡号；这一步只重新渲染，不训练。
GPU_ID=6
CUDA_VISIBLE_DEVICES="$GPU_ID" python article/pipeline/tools/export_fern_images.py
python article/pipeline/tools/build_fern_asset_index.py
```

R5 补跑脚本为 [replay_fern_pruning.py](tools/replay_fern_pruning.py)，本次在物理 GPU 2 执行。脚本绑定本次取材路径并拒绝覆盖已存在的 `replay_run`，不要在已有素材上直接重跑；若要新的事件样本，应先设置独立目标目录并重新确认 GPU 资源。导出过程与配置来源详见各目录的 manifest。

原始数组和补跑状态体积比 PNG 大，不必嵌入论文/PPT；保留它们用于溯源。若之后提交 Git，请先检查大文件，不要把训练状态作为普通图片一起上传。
