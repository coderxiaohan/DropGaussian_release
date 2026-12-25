# 覆盖选择的独立证据实验

正式方案仍为 `complement_gdr`。这里固定 GDR、DropGaussian 和原剪枝，只比较共同合格候选池内的三个选点策略：U=`balanced`（均匀）、D=`depth_weighted`（深度一致性加权）、C=`coverage`（现有深度一致性×覆盖缺口加权）。主要比较 C−D，辅助比较 C−U。

新建研究运行使用 `--densification_method gdr`。GDR 是项目模块的新名称，内部长轴分裂算子改编自 [ImprovedGS 的 LAS](https://github.com/XiaoBin2001/Improved-GS)，本次更名不改变计算或参数。旧运行的 `source/` 快照、协议、manifest 与结果目录保持原样；恢复或汇总旧运行仍须使用该运行冻结的代码，不能用当前源码改写其来源标识。正式入口的新默认结果路径为 `output/gdr/ablation/complement_gdr/`，历史 `output/las/` 不迁移。

每个场景保留全部原始基础几何，三组读取同一份最多 500000 点的候选池，要求至少两个训练视角深度支持且现有覆盖分数为正；实际各补 `min(100000, eligible_count)` 点。空候选直接失败，不强行补点。补点采样固定 seed 0，与训练 seed 0/1/2 分开记录。

## 运行

### 按数据集手动指定 GPU（已有审计的本轮实验）

自动后台队列已停止。以下入口在前台运行，每个数据集串行使用你指定的一张卡；两个数据集可以在两个终端、两张不同的空闲卡上同时运行。`GPU_ID` 是 `nvidia-smi` 显示的物理卡号，必须显式指定；脚本不会自动换卡，也不会后台等待。指定卡被占用或状态不明时直接退出。

任务切换时，显存释放及 GPU 利用率采样可能稍有延迟。新手动入口和 worker 的空闲检查各自最多复查 20 秒，检查条件仍为无计算进程、已用显存不超过 1 GiB、利用率不超过 10%；持续占用或状态异常仍退出，不自动切换卡。入口检查超时时，尚未启动的下一项保留为 pending，重新执行同一脚本即可继续。

允许与其他服务共享指定卡时，显式加 `--allow-shared-gpu`：

```bash
GPU_ID=2 bash scripts/research/coverage_evidence/train_mipnerf360.sh --allow-shared-gpu
```

此选项允许已驻留的计算进程及非零利用率，但仍检查指定设备状态、可用显存及本研究自己的 GPU 锁，不会切换卡或停止已有服务。剩余显存会变化，启动检查不保证整个训练一定不会显存不足。未知/N/A 状态仍拒绝使用。不加此选项保持整卡空闲检查；自动调度入口的规则不变。

手动模式通过独立、按内容指纹保存的适配器复用原冻结 worker，只调整该 worker 进程内的 GPU 准入检查：默认按原条件短暂复查，显式共享则采用共享检查。训练/渲染命令、模型代码、审计与协议指纹不变；任务记录的 `resource_override` 另行记录准入策略、设备读数及适配器指纹。并发最多仍为两个数据集各一个任务，每张卡至多一个本研究任务。共享环境下的耗时不能解释成受控的算法加速。

新手动入口统一向子进程设置 `MKL_THREADING_LAYER=GNU`，解决独立渲染启动时 Intel MKL 与 `libgomp` 的冲突；这不会改变已经运行的旧启动器环境。

对旧环境下已经训练完成、仅渲染失败的任务，等对应数据集的训练脚本退出后，可以在空闲卡上只补渲染/评估：

```bash
GPU_ID=1 python scripts/research/coverage_evidence/repair_render.py --dataset llff
```

这个修复入口不重训；它只选择标记失败、训练 manifest 已完成 10000 步且最终模型完整的任务，保留原失败记录和日志到各任务的 `recovery_history/`，成功评估后更新研究汇总。仍在运行的数据集会被锁拦住。修复入口默认要求指定卡整卡空闲。不要删除原模型或重新覆盖整个研究目录。

```bash
export PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python

# 第一阶段：全部 seed 0，0、1 仅为卡号示例，请换成你要使用的空闲卡。
GPU_ID=0 bash scripts/research/coverage_evidence/train_llff.sh
GPU_ID=1 bash scripts/research/coverage_evidence/train_mipnerf360.sh

# 两个数据集的第一阶段都结束后，再执行 seed 1、2。
GPU_ID=0 bash scripts/research/coverage_evidence/train_llff.sh --stage repeat
GPU_ID=1 bash scripts/research/coverage_evidence/train_mipnerf360.sh --stage repeat
```

LLFF 固定为 3 views、8 个场景，第一阶段 24 次、重复阶段 48 次；Mip-NeRF360 固定为 12 views、7 个场景，分别 21 次和 42 次。每次均包含 U/D/C 中对应一组的 10000 步训练、测试视角渲染、评估及研究汇总。两个数据集的 seed 0 全部结束（成功或明确失败）前，`--stage repeat` 会拒绝启动，保持原定阶段顺序。

默认复用 `output/coverage_evidence/run_20261224_core_v1/` 的完整审计、冻结训练代码和输出矩阵，主方案及实验参数不变。手动控制器另存执行记录，不改原协议或冻结源码指纹；训练、渲染仍通过冻结 worker 执行。`RUN_ROOT` 或 `--run-root` 可指向另一份通过 `run.sh --stage audit` 准备好的研究目录，但不会自动新建目录或重做审计。

重复执行会跳过已完成及已失败任务，只运行尚未启动的任务，不覆盖结果。按 Ctrl+C 只停止该入口自己的任务；另外一个数据集不受影响。可先加 `--dry-run` 查看固定命令，不写输出、不读取 GPU 状态。

### 自动调度入口

```bash
export PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python

# 只预览，不创建目录、不读取数据、不调用 GPU。
bash scripts/research/coverage_evidence/run.sh --stage all --dry-run

# 新目录：15 个场景 CPU 审计，然后执行全部 135 次训练/渲染/评估。
bash scripts/research/coverage_evidence/run.sh \
  --stage all --run-root output/coverage_evidence/my_run
```

分阶段执行同一份协议：

```bash
bash scripts/research/coverage_evidence/run.sh --stage audit --run-root output/coverage_evidence/my_run
bash scripts/research/coverage_evidence/run.sh --stage seed0 --run-root output/coverage_evidence/my_run --resume
bash scripts/research/coverage_evidence/run.sh --stage repeat --run-root output/coverage_evidence/my_run --resume
```

默认阶段为 `audit`。`seed0` 有 45 次，`repeat` 有 90 次，`all` 按这个顺序执行。范围固定为 LLFF 3 views 的 8 个场景、Mip-NeRF360 12 views 的 7 个场景，每次从头训练 10000 步、分辨率因子 8。可以通过 `--llff-root`、`--mipnerf360-root` 在创建实验时指定数据根目录；恢复时使用协议记录的目录。

最多两个任务并行，每张卡一个任务。只有没有 compute process、已用显存不超过 1 GiB、利用率不超过 10% 的卡才可分配；未知状态不视为空闲。无空闲卡时队列等待，每 30 秒重新检查，不抢占已有任务。各任务通过 GPU UUID 绑定设备，并持有设备锁。退出启动器只终止其自己创建的任务进程组。

新运行拒绝覆盖已有目录。`--resume` 只继续尚未启动的任务，不重写失败或已完成结果。已有 worker 仍存活时拒绝重复启动。失败任务完整保留并进入报告，不自动换设置重试，不基于测试指标中途调参或删场景。

## 产物与追踪

- `protocol.json`：固定范围、阈值、种子、数据路径与源代码指纹；`source/` 为实际执行的 Python 源码快照，恢复前会校验。
- `audit/<setting>/<scene>/`：`audit.json`、三个方法的选中索引、候选分量、4×4 像素覆盖网格与所有训练视角投影图。对基础云、候选池、深度、相机文件和图像文件记录指纹。训练前重新检查源文件，实际选点后核对索引及输出云。
- `runs/<setting>/<scene>/<U|D|C>/seed<0|1|2>/`：模型、训练/渲染日志、metrics、manifest 和 `research_record.json`。
- `_launcher/status.json`：当前审计、任务 PID/GPU、完成和失败状态。
- `summary/`：135 行运行表、完整配对场景表、数据集均值、`comparison.json` 和 `report.md`。

手动刷新汇总应使用该次实验的源码快照：

```bash
"$PYTHON_BIN" output/coverage_evidence/my_run/source/scripts/research/coverage_evidence/summarize.py \
  --run-root output/coverage_evidence/my_run
```

## 判断标准与边界

先对每个场景的三个训练种子取平均，再对场景取平均，最后对两个数据集等权平均。135 次全部有效完成后才作判断：C 相对 D、U 的各数据集 PSNR 均提高；两个比较的等权 SSIM 不下降、LPIPS 不上升；每个训练种子的等权 C−D PSNR 都为正；以场景为独立单位、数据集内分层的 10000 次 bootstrap（seed 20261224）中，C−D PSNR 的 95% 区间下界大于零。

未完成时结论为 `incomplete`，完整但不满足条件则证据不足，不能按已有最好场景宣布胜出。每项收益大小、波动和退步场景均需查看，不能把固定筛选标准当成全数据集收益证明。

4×4 网格使用 MVS 深度缓存分辨率，仅深度一致的投影占据有效单元。它解释选择行为，不等于真实几何精度。当前评分相对原基础云计算，不逐点更新覆盖，也不保证新增点相互分散。

基础 COLMAP 几何的训练视角来源尚未独立验证；旧深度缓存只校验图像名单，没有历史位姿/内参指纹。审计记录这一限制，不把同协议对照表述成整个重建链路已证明只使用训练图像。新增指纹用于发现本轮资源变化，不能追溯证明旧缓存生成过程。

CPU 初始化时间为共享加载/评分时间加各组选点/组装时间，不含指纹和绘图；原训练计时还包含实际 Scene 初始化，二者有重叠，不应相加。时间受共享服务器负载影响，不直接作为受控加速结论。当前补点采样始终 seed 0，三个训练种子仅测优化随机性。本轮不验证 DTU、Blender、其他视角、预算或 MVS×GDR 协同。
