# Fern 真实素材版：可编辑 PPT 流程图

- [PPTX：可编辑源文件](geometry_complement_egd_dpp_pipeline_v3_fern_editable.pptx)
- [PNG：实际 PPT 渲染预览](geometry_complement_egd_dpp_pipeline_v3_fern_editable.png)
- [PDF：论文插图导出](geometry_complement_egd_dpp_pipeline_v3_fern_editable.pdf)
- [图片映射与对象清单](geometry_complement_egd_dpp_pipeline_v3_fern_editable.assets.json)

以 `geometry_complement_egd_dpp_pipeline_v3.png` 为布局参照，保留上方 Overall pipeline、左下 EGD、右下 DPP。没有将原图整张铺入 PPT；原始 PNG 未修改。

## 编辑方式

单页自定义画布为 32×18 英寸（16:9），含 301 个对象，其中 26 个是独立图片位（包含两处色条）。面板、文字、公式、逻辑门、连接线、漏斗和克隆/分裂椭圆均为原生 PowerPoint 对象，可以逐项选择、改字、换色和移动。

最新样式修订：69 个原生矩形统一改为圆角矩形，圆角半径取短边的 10%，上限为 16 个绘图像素。只修改形状几何，其他 232 个对象的 XML 完全不变；文字、图片、位置、尺寸和连接线路径均保留。修改前的 PPT 保存在 `backups/`，校验记录见 `.assets.json` 的 `rounded_boxes_revision`。

箭头线宽修订：75 段流程连接线（包括保护与训练监督虚线）统一加粗至原来的 1.8 倍；框线、图标、文字、图片和连接线路径不变。其余 226 个对象的 XML 完全不变，校验记录见 `.assets.json` 的 `thicker_arrows_revision`。

此前布局修订将初始化直接横向连接 Current Gaussians，密度更新回流从其下沿进入，避免交叉；同时删除右下角的 Removed 小字和小删除图标，保留真实剪枝点图。历史记录见同名 `.layout_verification.json`（当时的直角样式已由本次圆角样式替换）。

EGD 判定框用 View 1、View 2 两组比例条替代孤立勾号，保留共享判据 `q > ρ` 和底部 `≥ 2 votes`（至少两个不同视角支持）。为避免精简后符号含义不明，框内补充共同说明 `High-error fractions`，并注明 `q: Gaussian contribution`、`ρ: image area`。q 是该高斯在高误差区域的合成贡献 / 该高斯在该视角的总贡献；ρ 是高误差区域像素数 / 图像总像素数，ρ 为希腊字母 rho，不是 p。两组条针对同一个高斯，且仅为机制示意，完整定义和示意性质均保留在 PPT 备注中。本次补充定义保留其他 287 个对象及全部图片，修改记录见 `.assets.json` 的 `ratio_definitions_revision`；之前的精简记录仍保留。

保护通路的底部注解已进一步精简：左侧改为 `Densified lineage` 和高斯示意，右侧改为 `Same-event protection` 和掩码图标，两个框水平对齐，用紫色虚线传递保护信息至 `Exclude protected`。概览中的紫色标签也统一使用 `Same-event protection`（同轮增密保护）。删除了谱系组成、同轮时效、重复跨框文字及剪枝集合公式等底注，完整说明移至幻灯片备注。四格掩码仅为图标，不表示实际事件数据；此前精简保留其余 296 个对象及全部图片，校验见同名 `.protection_verification.json`。

上方密度控制概览将 Current Gaussians 直接向下连接 EGD，不再绕行到左侧。顶部紫色虚线为同轮保护掩码，起点已向右错开，避免与下行实线拥挤。EGD 与原生清理合入一个框，DPP 框内标注 `Scheduled only`（仅预定轮次执行）；不使用 `Late event?` 菱形或 Yes/No 标签，也不单独绘制跳过 DPP 的旁路，只保留一条状态回流线。省略旁路仅是概览简化，实际训练仍在非预定轮次跳过 DPP。详细 EGD 子图保留独立清理节点，初始化入口保持不变。本次直线化修改保留其他 299 个对象及全部真实图片，校验见同名 `.straight_arrows_verification.json`；此前修改的校验记录仍保留。

在 PowerPoint 中可通过“开始 → 选择 → 选择窗格”查找命名对象；图片可右键“更改图片”。所有图片都已嵌入，不需要原服务器路径即可打开 PPT。保留图像纵横比，不建议随意裁剪对比图。

矩形节点上符合几何位置的连接线端点已绑定；圆形逻辑门、折线路径和中间分叉仍是独立可编辑线段。移动整个模块时，请将模块内文字、图片、节点和相关线段一同选择/组合，并复查箭头位置。

字体使用 DejaVu Sans / DejaVu Serif。PDF/PNG 已实际渲染检查。若本机没有这些字体，PPT 可能发生字体替换；建议安装对应字体，或通过“替换字体”统一更换后检查窄框中的文字。公式是可编辑 Unicode 文本，不是截图。

## 实验素材与示意元素的区别

真实素材全部来自 [article/pipeline](../pipeline/README.md)：

- 输入：fern 的 IMG_4027、IMG_4036、IMG_4045；新视角输出：保留测试视角 IMG_4026、IMG_4034。
- 初始化：真实基础点、选中 MVS 补点、MVSAnywhere 缓存深度与候选点投影。
- 总体图的 Current Gaussians 与 Render + loss 均对应原实验第 **10000** 次迭代；中心投影不是完整高斯体积渲染。
- EGD 的 RGB/误差图是原最终模型的 **10000 次诊断示例**。视角比例条及克隆/分裂椭圆用于解释判据，不是假称已测得的特定高斯投票或增密结果。简图省略了可见性、总贡献大于零及数值 epsilon 条件，实际算法保持不变。
- DPP 的误差、候选、删除点来自独立补跑的 **8000 次真实事件**，与原历史实验的中间状态有明确区别。误差节点只展示一个训练视角，聚合仍针对全部训练视角。

底部紫色虚线表示同轮保护掩码，不是新增一批高斯；只有实际增密且经原生清理存活的谱系进入保护集合。DPP 仅在预定晚期事件执行，未触发时直接继续优化，此分支不再单独画出。基础几何保留独立 Preserve 路径，没有额外宣称由当前三张输入重新重建基础点云。

DPP 右侧包含叠层视图、评分条及紫色保护盾牌。这些均为可编辑的机制图标：评分条高度不表示真实统计，盾牌不表示新增高斯或额外保护集合。候选/删除点云仍为原始真实素材；高分与低不透明度通过 OR 构成候选、同轮保护掩码仅进入过滤器的算法关系保持不变。

## 误差图显示更新

EGD 和 DPP 的误差图已替换为更清晰的 `turbo` 配色，并配有数值色条。三张最终模型训练视图和同一次 DPP 补跑的剪枝前后两图，共用线性色标 **[0, 0.06763]**；上限取这五张原始 RGB-L1 误差图合并后的 P99，而非逐图自动拉伸。蓝色为较低误差，青、黄、红色依次表示较高误差，超上限仅在显示时饱和。

没有平滑误差、修改原始数组、重算算法阈值或训练结果；原始深色 `magma` 图片也保留。可在 [统一色标预览](../pipeline/pptx_assets/error_heatmaps_shared_preview.png) 查看五张图，在 [显示参数与原始数据哈希](../pipeline/pptx_assets/manifest_error_heatmaps.json) 中核对来源。R4 最终状态与 R5 补跑事件不是匹配的前后对照，不能根据两者颜色宣称算法提升。

## 复现

先在已有科学计算环境（NumPy、Matplotlib、Pillow、plyfile）导出新的显示素材：

```bash
python article/pipeline/tools/export_fern_pptx_assets.py --heatmaps-only
```

然后在独立绘图 Python 环境安装 `python-pptx` 和 `Pillow`，从项目根目录运行：

```bash
python article/pipeline/tools/build_pipeline_pptx.py
libreoffice --headless --convert-to pdf --outdir article/pipeline_figures \
  article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3_fern_editable.pptx
pdftoppm -png -r 110 -singlefile \
  article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3_fern_editable.pdf \
  article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3_fern_editable
```

额外的无标题点投影素材位于 `article/pipeline/pptx_assets/`，由 `export_fern_pptx_assets.py` 从保存的原始数据导出。此次未启动新训练、未改动算法或原实验结果。
