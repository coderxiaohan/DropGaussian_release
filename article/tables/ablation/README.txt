GCI / EGD / DPP 模块消融表
=========================

表格组织
--------
ablation_comparison：正文总表，LLFF 3-view、DTU 3-view、Mip-NeRF360 12-view。
ablation_llff：LLFF 3 / 6 / 9-view。
ablation_dtu：DTU 3 / 6 / 9-view。
ablation_mipnerf360：Mip-NeRF360 12 / 24-view。
ablation_blender：Blender 8-view，仅保留四种有效密度控制配置。

每张表均提供 PNG、矢量 PDF、可编辑文字 SVG 和 LaTeX 源码。
表注仅说明数据集与排名颜色；方法定义及来源记录在本文件和 JSON 中。
PSNR 显示两位小数，SSIM / LPIPS 显示三位小数；排名按展示精度计算，
并列值使用同一颜色。红、橙、黄依次表示前三个不同的数值等级。
CSV 保留由场景级结果计算的完整均值，不因排版而截断源数据。

模块定义
--------
GCI：Geometry-Complementary Initialization，几何互补初始化。
     保留基础重建几何，通过深度支持与 coverage 筛选补充 MVS 点。
EGD：Error-Guided Densification，多视角误差引导的增密门控。
DPP：Densification-Protected Pruning，带同轮增密保护的剪枝。

勾选表示开启附加模块，横线表示关闭。所有行均保留 DropGaussian
正则化；关闭 EGD / DPP 不意味着关闭原有的全部增密 / 剪枝操作。
EGD 关闭但 DPP 开启时，仍计算 DPP 保护所需的多视角支持，
只是不用该支持门控原生增密。这不是“关闭所有共享支持计算”。

真实数据集采用完整 2^3 = 8 组组合：
  Baseline       0 0 0
  GCI            1 0 0
  EGD            0 1 0
  DPP            0 0 1
  GCI + EGD      1 1 0
  GCI + DPP      1 0 1
  EGD + DPP      0 1 1
  Full method    1 1 1
三列依次为 GCI、EGD、DPP。

关键对照
--------
Full vs. EGD + DPP：几何互补初始化在完整组合中的条件贡献。
Full vs. GCI + DPP：EGD 增密门控在完整组合中的条件贡献。
Full vs. GCI + EGD：DPP 在完整组合中的条件贡献。
单模块 vs. Baseline：相应模块单独加入基线时的作用。
不要仅凭 Baseline -> GCI -> GCI+EGD -> Full 的递进序列，
断言所有模块都具有与加入顺序无关的收益。

Blender 的当前协议关闭 GCI，使用 10,000 点随机初始化。
因此仅显示 Baseline / EGD / DPP / EGD+DPP 四行，最后一行是该数据集
实际启用的完整组合；不能将其解释为 Blender 上的 GCI 有效性实验。
没有把重复配置的另一轮完整方法结果添加为额外行或择优替换。

结果来源
--------
七种非完整组合：output/ablation/<variant>/<dataset><views>/。
真实数据的完整方法：
  output/mvs_complement_egd_fastgs/coverage/keep_base/<dataset><views>/。
该历史目录名中的 fastgs 保留原路径；manifest 中确认已开启同轮保护，
并有真实的 DPP 剪枝事件。没有使用旧 TBP 结果替代 DPP。
Blender 的四行取 output/ablation/{baseline,egd_only,dpp_only,egd_dpp}/blender8/。

当前共 68 行设置级结果：真实数据 8 种视角设置 x 8 种组合，
加 Blender 4 种组合。各设置按全部配置场景等权平均：
LLFF 8 场景、DTU 15 场景、Mip-NeRF360 7 场景、Blender 8 场景。
均取迭代 10,000 的结果，并核对 metrics_per_scene.csv 与
metrics_summary.json、各场景 manifest 的方法开关和完成状态。

本表使用本地消融实验的 baseline 和完整方法，不从相邻的 LLFF /
mipnerf / blender 对比表导入另一批实验结果，也没有覆盖这些对比表。
若论文对比表采用另一台服务器结果，应先确认属于同一套最终实验协议；
不要为了让两个表的数值一致而单独替换本表的 Baseline 或 Full 行。

ablation_sources.json 保存源路径、文件 SHA、逐场景代码提交与 dirty
状态及协议检查。已记录的输入、相机划分、分辨率、迭代数、随机种子、
背景和基础点云 SHA 一致，但各组提交版本不同且存在 dirty worktree，
不能因此宣称完全相同的冻结代码或计算环境。基础点云的训练视角来源
也未由这些排版检查重新认证。

GCI 保留基础点并添加候选点，这一开关实验不是严格等初始化点数实验。
消融数值只反映现有运行，不预先保证任何模块必然提升或统计显著。

剪枝效果的补充记录
------------------
ablation_metrics.csv 同时保留 gaussians（最终高斯数量均值）和
training_time_s（训练日志时间均值）。评估 DPP 时，应同时观察
重建质量与高斯数量变化，不能只凭删点数量证明质量收益。
现有时间来自不同运行，未控制 GPU 负载等条件，不宜直接作为加速结论。

编辑与重新生成
--------------
只改 ablation_metrics.csv 中对应行的实测指标，然后在仓库根目录运行：

  python -B article/tables/ablation/build_ablation.py

该命令只读取 CSV 并重新排版，不启动训练，也不覆盖 CSV。
来源更新时，请同步记录来源；渲染 provenance 会检查 CSV 是否与上次
采集快照一致。缺失的指标可以留空，表中显示横线且不参与排名。

若明确需要从上述本地 output 路径重新采集并覆盖表格 CSV：

  python -B article/tables/ablation/build_ablation.py --collect

--collect 是显式刷新，不要用于保留其他服务器手工录入结果的 CSV。
本机可使用 /home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python。

LaTeX 需要 booktabs、multirow、graphicx、amssymb、xcolor、colortbl。
PDF 由 Matplotlib 直接导出为矢量文件；此环境未编译 LaTeX。

表格检查：
  python -B -m unittest discover -s article/tables/ablation -p 'test_*.py'

四行递进消融表（黑白）
--------------------
ablation_mipnerf36024_progressive.{png,pdf,svg,tex,csv} 对应用户指定的
Mip-NeRF360 24-view：Baseline -> GCI -> GCI+EGD -> GCI+EGD+DPP。
使用最终高斯数量的场景均值，以百万（M）为单位。无背景颜色，仅对
这四行中每列的最优指标加粗：PSNR/SSIM 越高越好，LPIPS/点数越低越好。
源数字未改动，原有八组合及其他数据集的表格也未改动。
编辑该表独立 CSV 后运行：
  python -B article/tables/ablation/build_ablation_progressive.py
这是递进结果的紧凑展示，不取代完整模块消融，也不消除先前运行在
DPP 剪枝前已存在的训练轨迹差异；不据此单独断言保护机制的因果收益。

12 / 24 视图平均的递进表
----------------------
ablation_mipnerf360_mean_progressive.{png,pdf,svg,tex,csv} 为上述四种配置
在 Mip-NeRF360 12-view 和 24-view 下的等权平均。当前均值 CSV 已由
用户更新，用户说明来自另一台服务器的重跑结果；默认直接读取此文件，
只重新导出图表并计算加粗排名，不改写 CSV，不从本地旧指标重新填数。
来源说明保存在配套 provenance JSON 中；远端逐场景日志及两个视角的
未汇总结果未提供，本次排版未独立验证运行过程或重新计算远端均值。
最终高斯数量的单位仍为百万（M）。表注明确标示两种视角的均值；本地
单视角表与八组合表保留原结果，不因更新此表而自动修改。
重新生成（保留当前 CSV 的所有数据）：
  python -B article/tables/ablation/build_ablation_mipnerf_mean.py
可用 --source-note "数据来源说明" 更新记录，不在表注中添加该说明。

只有明确要放弃当前均值 CSV 并用本地 ablation_metrics.csv 重新计算时，
才执行下列命令；它会覆盖均值 CSV，不能用来更新本次远端重跑数据：
  python -B article/tables/ablation/build_ablation_mipnerf_mean.py --recompute-local
该显式重算先用未舍入指标按 (12-view + 24-view) / 2 计算，再格式化；
PSNR 是 dB 指标的算术均值，高斯数量先平均再转百万，不是相加。
