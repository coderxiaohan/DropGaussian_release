硕士学位论文中期答辩材料
======================

主要文件
1. 吴晓涵_硕士学位论文中期答辩.pptx
   22 页正文 + 4 页备用材料；文字、表格、统计条形图及方法示意可编辑。
   第 5、23 页迁移了原流程图的原生 PowerPoint 对象；选择组合后可取消组合修改。
   定性结果图保留原图片及 ROI 标记，图片本身不是生成图。
2. 吴晓涵_硕士学位论文中期答辩.pdf
   已渲染的固定版式预览。建议先检查 PDF，再使用 PowerPoint/WPS 放映。
3. 逐页讲稿.txt
   与每页备注相同，可用于答辩演练。正文建议约 12–15 分钟，按实际时间删减。
4. 总览_1.png、总览_2.png、总览_3.png
   全部 26 页的缩略图。
5. midterm_manifest.json / verification.json
   素材和实验表路径、SHA256、逐页提纲以及结构检查结果。

内容安排
01–02  封面、目录
03–09  研究任务、研究思路、总体框架、GCI、EGD、DPP、执行时序
10–18  实现与实验设置、三类数据集对比、定性结果、Mip-NeRF360 消融、阶段性成果
19–21  存在问题、下一步研究计划、总结
22     致谢
23–26  完整可编辑流程图、完整 LLFF/Blender 表、方法边界与数据来源

模板与素材
- 视觉模板：article/pipeline/开题.pptx
- 章节参考：article/pipeline/内容排版参考.pptx
- 流程图实际路径：article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3_fern_editable.pptx
- 定性结果：article/figure/3DGS对比实验结果.pptx（采用前两页；第三页为空白）
- 主对比：article/tables/LLFF、mipnerf、blender 下的当前 comparison.csv
- 消融：article/tables/ablation/ablation_mipnerf360_mean_progressive.csv
- 方法解释：article/method_innovations_zh.md

实验表述约定
- 主对比与另一服务器重跑的消融属于不同批次，各自计算提升；不混算基线。
- 消融均值直接采用用户更新的 CSV，未用旧的本地结果重新覆盖。
- LLFF 附录中 NeRF 数值来自文献表；Blender 的 NeRF 数值采用用户提供的远程复现指标。
- 远程原始日志与逐视角汇总未独立核验；在正式定稿前应归档核对运行配置。
- Blender 页说明当前主脚本默认随机初始化、不启用 GCI/MVS；不把默认设置当作历史运行证明。
- 当前消融支持条件贡献与质量—规模权衡，不能单独证明 DPP 保护部分的独立贡献。
- 当前没有用高斯数量减少推断训练加速或 FPS 提升。
- 定性源 PPT 未标明逐图视角数量和测试帧编号；未自行补造。正式论文前建议补齐映射。
- 不把频域初始化、旧 TBP 联合试删或 CUDA 加速写成当前已完成模块。

字体与可编辑性
- 新增文字使用 Microsoft YaHei（微软雅黑）；Windows PowerPoint 通常可直接使用。
- 本机 PDF 预览通过 Noto Sans CJK SC 字体替代渲染；PDF 已嵌入所需字形。
- 换机器后如发现换行差异，可安装相应字体，或以随附 PDF 为固定版式参考。
- 本文件夹没有覆盖、删除或修改输入模板、原图、CSV；未提交或推送 Git。

重建
依赖：python-pptx 1.0.2、Pillow（本次使用 13.0.0）。
在仓库根目录执行：
  python article/midterm/tools/build_midterm.py
导出 PDF 需要已安装的 LibreOffice 或 PowerPoint。
  libreoffice --headless --convert-to pdf --outdir article/midterm article/midterm/吴晓涵_硕士学位论文中期答辩.pptx
结构与源文件检查：
  python article/midterm/tools/verify_midterm.py
验证脚本还可从 /tmp/midterm-input-previews/defense-*.png 创建总览图。

注意：重新构建会覆盖本目录生成的 PPT、讲稿与 manifest。
如果已在 PowerPoint 中手工修改，请先另存为新文件再重建。
