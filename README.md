# complement_gdr：MVS 几何补全 + GDR + DropGaussian

本分支保留 `complement_gdr` 作为唯一正式训练方案：在已有几何上进行训练视角覆盖驱动的 MVS 点云补全，使用梯度引导的定向细化（Gradient-Guided Directional Refinement，GDR）致密化，并保留 DropGaussian 的随机遮蔽、损失函数、透明度剪枝和优化流程。

项目基于 [DropGaussian（CVPR 2025）](https://openaccess.thecvf.com/content/CVPR2025/papers/Park_DropGaussian_Structural_Regularization_for_Sparse-view_Gaussian_Splatting_CVPR_2025_paper.pdf)。GDR 内部的长轴分裂算子改编自 [ImprovedGS 的 LAS](https://github.com/XiaoBin2001/Improved-GS/blob/20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a/scene/gaussian_model_densification.py#L312)，对应提交 `20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a`。GDR 是本项目的模块名称；本次更名不改变分裂算法、参数或来源，也未集成完整 ImprovedGS 方法。

## 方法总览

本方案把几何表示的构建分为两个阶段：MVS 补充初始化在训练开始前选择值得加入的几何点，GDR 在训练过程中根据优化反馈细分已有高斯。前者回答“在哪里补点”，后者回答“哪些高斯需要细化，以及怎样生成子高斯”。

```mermaid
flowchart LR
    A[基础重建点云] --> C[覆盖引导的 MVS 补充]
    B[MVS 候选点与训练视角深度] --> C
    C --> D[合并点云并初始化高斯]
    D --> E[训练渲染与反向传播]
    E --> F[累计位置梯度]
    F --> G[在致密化时刻执行 GDR 与原有剪枝]
    G --> H[持续优化高斯参数]
    H --> E
```

图中展示两个模块的衔接关系；GDR 只在指定的致密化时刻执行。补点评分不直接传入 GDR，合并后的所有高斯使用同一套训练和细化规则。

## MVS 补充初始化：保留基础几何，按覆盖价值选择补点

### 输入与基础几何保留

模块读取基础重建点云、MVS 候选点云、训练相机，以及与训练相机顺序严格对应的深度和有效性掩码缓存。基础点云取自数据加载器选定的重建结果，不预设它一定是稀疏点云。

默认 `mvs_complement_total_points=0`，保留基础点云的全部点，再添加选中的 MVS 点：

$$
P_{\mathrm{init}}=\operatorname{Concat}(P_{\mathrm{base}},P_{\mathrm{MVS,selected}}).
$$

`Concat` 表示按“基础点在前、补充点在后”的顺序拼接，不隐含坐标去重。模块只选择已有点，不移动坐标或修改颜色。若显式设置正的总点数预算，基础点云也可能被采样，此时不再保证完整保留基础几何。

### 多视角深度支持

对候选点 $p$，使用训练相机 $v$ 投影到深度图。设其相机坐标系的深度为 $z_v(p)$，对应像素的缓存深度为 $D_v(\pi_v(p))$，相对残差为：

$$
e_v(p)=\frac{|z_v(p)-D_v(\pi_v(p))|}{D_v(\pi_v(p))}.
$$

候选点需要位于相机前方、投影落在图像内，并命中有效深度和掩码。满足这些条件后，计算连续的深度支持权重：

$$
w_v(p)=\left[\max\left(1-\left(\frac{e_v(p)}{\tau_d}\right)^2,0\right)\right]^2,
\qquad \tau_d=0.02.
$$

相对残差越小，权重越高；达到或超过容差时，权重为零。其他无效投影同样不提供支持。定义支持视角集合 $\mathcal V_p=\{v:w_v(p)>0\}$，候选点至少需要两个训练视角支持。

这里使用的是相机坐标的 z 深度，而不是到相机中心的欧氏距离。该权重描述与 MVS 深度预测的一致程度，不是几何正确性的概率。

### 相对于基础点云的覆盖缺口

在每个训练视角中，将基础点云投影，并以其中通过相同深度支持检查的投影作为参照。这个筛选只影响覆盖评分的参照集合，不会因此删除基础点云中的点。

设 $P_{\mathrm{base},v}^{+}$ 为该视角具有正深度支持的基础点集合。候选投影到最近基础投影的距离为：

$$
d_v(p)=\min_{q\in P_{\mathrm{base},v}^{+}}
\|\pi_v(p)-\pi_v(q)\|_2.
$$

据此构造覆盖缺口权重：

$$
n_v(p)=1-\exp\left(-\frac{d_v(p)^2}{2r^2}\right),
\qquad r=2.
$$

距离和 $r$ 的单位均为缓存深度图中的像素，相机内参会缩放到该分辨率。靠近已有投影的候选权重较低，远离已有投影的候选权重较高；如果该视角没有可用基础投影，则设 $n_v(p)=1$。$r$ 是平滑距离尺度，不是硬性去重半径。

例如，距离分别为 0.5、2、4 像素时，缺口权重约为 0.031、0.393、0.865。这里的“缺口”指投影覆盖不足的代理量，不是对真实三维表面孔洞或渲染覆盖率的直接测量。

### 联合评分与固定预算采样

将同一视角的深度支持与覆盖缺口相乘，再对支持视角求平均：

$$
s(p)=
\begin{cases}
\displaystyle\frac{1}{|\mathcal V_p|}\sum_{v\in\mathcal V_p}w_v(p)n_v(p),&|\mathcal V_p|\ge2,\\
0,&|\mathcal V_p|<2.
\end{cases}
$$

计算的是 `mean(w * n)`，不是 `mean(w) * mean(n)`。这样，较高分数对应的是在同一视角同时具有深度支持和覆盖补充价值的候选；支持视角数量本身不额外加分。

默认最多加载 500000 个候选点，只从 $s(p)>0$ 的集合中选择补点。在默认补点预算 `mvs_budget=100000`、总点数预算 `total_budget=0` 时，实际数量为：

$$
K=\min(100000,\;|\{p:s(p)>0\}|).
$$

选择使用加权无放回抽样，不是按分数直接取前 K 个。实现为每个合格候选生成 $E_p\sim\operatorname{Exp}(1)$，取 $E_p/s(p)$ 最小的 K 个候选。分数控制抽样偏好，不等于最终入选概率。局部随机生成器固定为 `np.random.default_rng(0)`，与训练种子分开，也不改变训练所用的全局随机数状态。合格候选不超过预算时全部加入，不用不合格点填满预算。

所有候选都相对于固定基础点云评分；选入一个 MVS 点后，不重新计算其他候选的缺口权重。因此，该策略优先补充基础投影覆盖不足的位置，但不保证新增点之间均匀分散。

### 与后续高斯初始化的关系

合并点云后，仍使用常规高斯初始化：近邻距离重新计算，尺度由合并后的点分布决定，颜色转换为球谐特征，初始不透明度按统一规则设置。基础点坐标和颜色虽然保留，其高斯初始尺度仍可能因新增邻居而变化。训练不会冻结基础点，也没有根据补点分数额外设置高斯的形状或不透明度。

补点计算只读取提供的训练相机和匹配深度缓存。基础重建是否仅使用训练图像，需要另行核实；目前的来源记录不构成完整重建过程的证明。无法使用基础重建几何时，底层保留原有直接 MVS 回退并记录实际模式；Blender 的正式入口不启用 MVS 补全。

实现入口：[utils/mvs_complement.py](utils/mvs_complement.py)；点云加载、合并和来源记录：[scene/__init__.py](scene/__init__.py)。

## GDR：梯度引导的定向细化

### 用训练反馈选择细化对象

初始化完成后，高斯的位置、尺度、旋转和外观持续优化。GDR 利用训练过程中损失对屏幕空间中心位置的梯度，选择需要增加局部表示自由度的高斯。

在一个统计窗口内，对高斯 $i$ 累计可见时的二维位置梯度范数，再除以记录次数 $N_i$：

$$
\bar g_i=\frac{1}{N_i}\sum_t
\left\|\frac{\partial\mathcal L_t}{\partial\boldsymbol u_{i,t}}\right\|_2.
$$

当 $\bar g_i\ge\tau_g$ 时选择该高斯，默认 $\tau_g=0.0005$。这里是“梯度范数的平均”，不是“梯度向量平均后的范数”，也不是图像边缘梯度或 MVS 深度残差。

当前实现对所有梯度达标的高斯统一二分，包括原尺寸分界下会被克隆的小高斯；没有新增分裂重要性采样、总高斯数预算或 MVS 支持阈值。

### 从当前形状确定主轴方向

设父高斯中心为 $\boldsymbol\mu$，三个已激活尺度为 $\boldsymbol s=(s_1,s_2,s_3)$，局部到世界的旋转矩阵为 $R$。取最大尺度的轴：

$$
k=\arg\max_j s_j,\qquad \boldsymbol a=R\boldsymbol e_k.
$$

$\boldsymbol a$ 是当前高斯最长主轴在世界坐标系中的方向。分裂方向随训练学到的尺度和旋转变化，不是固定的世界坐标轴、图像边缘方向或 MVS 表面法线。多个尺度并列最大时，按实现选择第一个最大轴。

### 沿主轴构造两个子高斯

沿主轴对称生成两个子中心：

$$
\boldsymbol\mu_\pm=\boldsymbol\mu\pm3\lambda s_k\boldsymbol a,
\qquad \lambda=0.45.
$$

因此，实际偏移为 $\pm1.35s_k$。系数 0.45 作用于父高斯的 $3\sigma$ 尺度范围，而不是直接作用于一个标准差。给定父高斯参数，子中心位置确定，不进行随机位置采样。

同时收缩子高斯尺度：

$$
s'_k=(1-\lambda)s_k=0.55s_k,
\qquad
s'_j=\sqrt{1-\lambda^2}\,s_j\approx0.893s_j\quad(j\ne k).
$$

三个轴都会缩小，长轴方向缩小得更多。两个子高斯沿长轴分别承担局部区域，并保留较多横向范围。例：未旋转父高斯的中心为 $(0,0,0)$、尺度为 $(0.1,0.03,0.01)$ 时，子中心为 $(\pm0.135,0,0)$，各自尺度约为 $(0.055,0.0268,0.00893)$。

### 外观继承、父子替换与优化

两个子高斯复制父高斯的旋转和全部球谐颜色系数。每个子高斯的不透明度初始化为：

$$
\alpha'=0.6\alpha.
$$

先添加两个子高斯，再删除父高斯，因此每选中一个父高斯，剪枝前的总数净增加一个。分裂不强制保持图像、总体积或总不透明度完全不变，子高斯通过后续优化继续调整。

新增参数的 Adam 一阶、二阶矩初始化为零，父点及其对应状态被裁除；未删除高斯的状态保留，优化器参数组的 step 继续沿用。每次致密化事件重置梯度统计窗口。

默认训练从第 500 步之后、每隔 100 步执行致密化，并在第 10000 步之前停止，即第 600、700、……、9900 步。细化后仍执行原有 `opacity < 0.005` 剪枝；当前训练入口没有启用额外的屏幕尺寸剪枝。位置、形状和外观都继续参与训练。

分裂几何实现：[utils/gdr.py](utils/gdr.py)；父子替换与优化状态维护：[scene/gaussian_model.py](scene/gaussian_model.py)；训练调度：[train.py](train.py)。该算子的来源和许可见文首及“许可与引用”。

## 默认参数与训练行为

| 模块 | 参数 | 默认值 | 含义 |
|---|---|---:|---|
| MVS 补充 | `mvs_complement_candidate_points` | 500000 | 候选池加载上限 |
| MVS 补充 | `mvs_complement_max_points` | 100000 | 实际补点数量上限 |
| MVS 补充 | `mvs_complement_total_points` | 0 | 完整保留基础点云，不设合并总数上限 |
| MVS 补充 | `mvs_complement_depth_scale` | 0.02 | 相对相机 z 深度容差 |
| MVS 补充 | `mvs_complement_coverage_pixels` | 2.0 | 深度图像素中的覆盖距离尺度 |
| GDR | `densify_grad_threshold` | 0.0005 | 平均屏幕空间位置梯度阈值 |
| GDR | `GDR_SPLIT_DISTANCE` | 0.45 | 相对于父高斯 3σ 范围的偏移系数 |
| GDR | `GDR_OPACITY_REDUCTION` | 0.6 | 每个子高斯的不透明度比例 |

GDR 的几何常量定义在实现中；正式脚本固定训练协议，并不将表内所有参数都开放为命令行覆盖项。可配置资源和预算以各脚本的 `--help` 为准。

- LLFF、DTU 和 Mip-NeRF360：保留基础几何，添加 coverage 策略选出的 MVS 点。默认最多补充 100000 点，总点数预算为 0 时保留全部基础点。
- Blender：沿用 10000 个随机初始化点，不使用 MVS 缓存。
- GDR：达到原梯度阈值的父高斯替换为两个子高斯；中心沿旋转后的最长轴偏移 `±1.35 × 最大尺度`，子点不透明度为父点的 0.6 倍。实现见 [utils/gdr.py](utils/gdr.py)。
- 致密化从 500 步后开始，每 100 步执行一次，在 10000 步前结束；梯度阈值 0.0005，原不透明度剪枝阈值 0.005，不透明度重置间隔 3000 步。
- 保留原来的相机划分、学习率、损失、DropGaussian 随机遮蔽及 Adam 状态维护。

共享底层包含点云加载、几何初始化、Gaussian/Adam 参数维护等兼容实现；正式训练脚本固定主方案，不再提供其他消融变体或历史对照矩阵入口。

## 环境与资源

```bash
conda env create -f environment.yaml
conda activate DropGaussian
```

该环境配置基于 CUDA 12.1。已有环境可直接使用：

```bash
export PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python
```

数据集、相机、基础几何和匹配稀疏视角的 MVS 点云/深度缓存需要预先准备。脚本不运行 MVS 网络。缓存解析沿用已有规则；DTU 正式入口会在训练前检查实际选中缓存的训练视角、必需字段、尺寸和类型，缺失或不匹配时明确报错。预览命令无需数据或 GPU。

基础 COLMAP 预处理工具仍为 [tools/colmap_llff.py](tools/colmap_llff.py) 和 [tools/colmap_360.py](tools/colmap_360.py)。[预处理点云资源](https://drive.google.com/drive/folders/1P3I9m_HU0jF50qwxIIhXhegOVk-kihdI?usp=sharing)来自原项目。

## 按数据集和视角运行

所有正式入口位于 `scripts/ablation/complement_gdr/`，自动执行训练、渲染、评估和指标汇总。原入口目录已更名；新训练使用 `--densification_method gdr`。

| 数据集 | 场景数 | 固定视角脚本 | 默认分辨率因子 |
|---|---:|---|---:|
| LLFF | 8 | `train_llff_3.sh`、`train_llff_6.sh`、`train_llff_9.sh` | 8 |
| DTU | 15 | `train_dtu_3.sh`、`train_dtu_6.sh`、`train_dtu_9.sh` | 4 |
| Mip-NeRF360 | 7 | `train_mipnerf360_12.sh`、`train_mipnerf360_24.sh` | 8 |
| Blender | 8 | `train_blender_8.sh` | 1 |

固定视角入口会覆盖继承的 `N_VIEWS`，默认从头训练 10000 步。选择空闲 GPU 和新的输出父目录，例如：

```bash
PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python \
GPU_ID=0 OUTPUT_ROOT=output/complement_gdr_new_seed0 \
bash scripts/ablation/complement_gdr/train_llff_3.sh
```

数据集级入口 `train_llff.sh`、`train_dtu.sh`、`train_mipnerf360.sh`、`train_blender.sh` 仍接受 `N_VIEWS`。可用 `SCENES=horns` 只运行一个场景。

完整矩阵为 9 个视角设置、91 个场景运行，依次执行。先预览，再去掉 `--dry-run` 实际运行：

```bash
PYTHON_BIN=/home/wuxiaohan/miniforge3/envs/DropGaussian/bin/python \
GPU_ID=0 OUTPUT_ROOT=output/complement_gdr_matrix_new_seed0 \
bash scripts/ablation/complement_gdr/train_all_views.sh --dry-run
```

新运行的默认结果目录为 `output/gdr/ablation/complement_gdr/<dataset><views>/<scene>`。指定 `OUTPUT_ROOT` 时，布局为 `<OUTPUT_ROOT>/complement_gdr/<dataset><views>/<scene>`。已有非空设置目录会被拒绝，重复实验请使用新的输出父目录。

可通过 `SEED`、`ITERATIONS`、`RESOLUTION`、`DATA_ROOT`、`DTU_MASK_ROOT`、`MVS_INIT_PATH` 及数值型 `MVS_COMPLEMENT_*` 环境变量配置资源和预算；正式方法固定为 coverage + GDR。详见 [运行脚本说明](scripts/ablation/README.md) 和各入口的 `--help`。

## 结果与评估

覆盖选择的独立证据实验见 [研究入口说明](scripts/research/coverage_evidence/README.md)。该入口在新目录中对比同候选池、同补点数的均匀、深度加权及覆盖加权选择，不改变正式 `complement_gdr` 脚本的固定方案。研究结果由独立汇总器处理。

更名前的主方案实验结果仍位于 `output/las/ablation/complement_las/`；从研究目录中保留下来的主方案重复运行单独放在 `output/las/repeats/`，不覆盖或混入主表。历史 manifest 保留原始方法名称、运行命令、路径和采样记录，指标与点云不作改写，无需因更名重新训练。主方案汇总器兼容读取旧名称，保留其原始字段，并拒绝在同一设置中混合新旧名称。

每个设置包含 `metrics_mean.txt`、`metrics_per_scene.csv`、`metrics_summary.json`。场景目录保留初始化来源、训练视角名单、训练记录及模型，便于复核。曾开启被动诊断的重复运行保留原始 provenance，但其训练时间不应与无诊断运行直接比较。

单独重渲染已有模型可使用：

```bash
python render.py -m MODEL_PATH --eval --skip_train -r 8
```

这条命令渲染测试视角，并计算 PSNR、SSIM、LPIPS 等常规指标；设置级汇总另行执行，DTU 还需带掩码评估。正式脚本会完成相应评估与汇总。Blender 的默认分辨率因子为 1。

论文稿件、答辩资料及制图资产位于 `article/`，属于历史写作材料；其中的历史方法描述不代表当前运行实现。

## 许可与引用

- DropGaussian 原创部分：[LICENSE](LICENSE)，Apache 2.0。
- Gaussian Splatting 派生组件：[LICENSE_GAUSSIAN_SPLATTING.md](LICENSE_GAUSSIAN_SPLATTING.md)，非商业研究许可。
- GDR 所用长轴分裂算子的来源与许可：[LICENSE_IMPROVEDGS.md](LICENSE_IMPROVEDGS.md)。研究中使用该算子时请同时引用 *Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering*。

感谢原项目及 [GraphDeco-INRIA/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)、[VITA-Group/FSGS](https://github.com/VITA-Group/FSGS) 的作者。

```bibtex
@inproceedings{park2025dropgaussian,
  title={Dropgaussian: Structural regularization for sparse-view gaussian splatting},
  author={Park, Hyunwoo and Ryu, Gun and Kim, Wonjun},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={21600--21609},
  year={2025}
}
```
