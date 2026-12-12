"""Motivation + real fern assets + editable mechanisms + key equations."""
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

import build_midterm as b
from method_reference_layout import text, arrow, equation_png


STYLE='visual_flow_with_motivation_and_key_equations'
FORMULAS={4:['gci_union'],5:['egd_ratio_simple','egd_vote_simple'],6:['dpp_difference']}
ASSET_RECORDS={}


def picture(slide,relative,x,y,w,h):
    path=b.ASSETS/relative
    sh=b.image_fit(slide,path,x,y,w,h)
    sh.name='Scientific image: '+relative
    ASSET_RECORDS[relative]=str(path.relative_to(b.ROOT))
    return sh


def equation(slide,key,x,y,w,h):
    from method_reference_layout import FORMULAS
    sh=b.image_fit(slide,equation_png(key),x,y,w,h)
    sh.name='Equation: '+key
    sh._element.find('.//p:cNvPr',sh._element.nsmap).set('descr',FORMULAS[key])
    return sh


def panel(slide,x,title):
    b.box(slide,x,2.12,3.85,3.16,b.WHITE,'D9E3F0',False)
    b.box(slide,x,2.12,3.85,.48,'EAF1FA',radius=False)
    text(slide,title,x+.13,2.16,3.59,.38,20,True)


def subtitle(slide,content,x,y,w,size=16,color=b.NAVY):
    text(slide,content,x,y,w,.32,size,False,color,PP_ALIGN.CENTER)


def start(slide,clear,title,page,motivation):
    previous=slide.notes_slide.notes_text_frame.text
    clear(slide,title,page)
    text(slide,motivation,.62,.98,12.06,.86,19)
    return previous


def footer_label(slide,content):
    text(slide,content,.63,5.42,12.03,.35,20,True)


def base_formula_band(slide,key,explanation):
    b.box(slide,.60,5.94,12.13,1.07,'EAF1FA',radius=False)
    equation(slide,key,.85,6.15,3.65,.48)
    arrow(slide,4.71,6.36,.35,.16)
    text(slide,explanation,5.30,6.08,7.15,.80,18)


def ellipse(slide,x,y,w=.28,h=.16,color='9C84D1',fill='E8DFF6',angle=-22):
    sh=slide.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=b.rgb(fill)
    sh.line.color.rgb=b.rgb(color);sh.line.width=Pt(1.1)
    sh.rotation=angle
    return sh


def gci(slide,assets,clear,notes):
    old=start(slide,clear,'一、GCI：保留已有几何，让 MVS 有选择地补缺',4,
              '研究动机：稀疏基础点云存在覆盖空缺，直接替换为 MVS 又可能损失已有结构。\n'
              '核心思路：保留基础点，联合“位置是否可信”与“是否补充覆盖”选择新增点。')
    for x,title in [(.60,'1  保留基础几何'),(4.74,'2  筛选 MVS 补充点'),(8.88,'3  合并形成初始化')]:panel(slide,x,title)
    picture(slide,'fern_llff3/R2_geometry/base_projection_IMG_4036_compact.png',.83,2.78,3.39,1.77)
    subtitle(slide,'基础点云：16,828 点',.83,4.57,3.39,17,b.BLUE)
    subtitle(slide,'初始化时保留，训练中仍可优化',.76,4.91,3.53,16)
    picture(slide,'fern_llff3/R3_mvs_prior/IMG_4036_mvs_depth.png',4.93,2.94,1.60,1.20)
    picture(slide,'fern_llff3/R2_geometry/mvs_projection_IMG_4036_compact.png',6.78,2.94,1.60,1.20)
    subtitle(slide,'MVS 预测深度',4.92,4.17,1.63,14)
    subtitle(slide,'选中的 MVS 点',6.76,4.17,1.66,14,b.ORANGE)
    text(slide,'至少 2 视角深度支持\n优先补充投影覆盖不足处',4.96,4.57,3.42,.61,17,True,align=PP_ALIGN.CENTER)
    picture(slide,'fern_llff3/R2_geometry/combined_projection_IMG_4036_compact.png',9.10,2.78,3.40,1.77)
    subtitle(slide,'合并点集：116,828 点',9.10,4.57,3.40,17,b.BLUE)
    subtitle(slide,'蓝：基础点  /  橙：选中补充点',9.04,4.91,3.52,16)
    arrow(slide,4.49,3.64,.20,.18);arrow(slide,8.63,3.64,.20,.18)
    footer_label(slide,'关键区别：MVS 由替代者变为补充者，由已有几何决定其补充价值。')
    base_formula_band(slide,'gci_union',
                      'Pbase：保留的基础点；Padd：经过筛选的 MVS 补充点。\n'
                      '联合深度支持与覆盖需求，进行加权无放回采样。')
    notes(slide,old+'\n【本页图像】来自fern三视图初始化的同一IMG_4036相机点中心投影，不是高斯渲染。'
          '保留基础点16828、所选MVS点100000、合并116828，均与实际保存的初始化匹配。'
          'MVS图来自冻结MVSAnywhere，预测深度并非真实深度。基础点为继承的COLMAP dense资产，训练相机来源未独立核实；不能称为仅三张训练图重新恢复的稀疏SfM点。'
          '蓝橙颜色只表达来源，不按颜色铺满程度量化覆盖。P_init为最终初始化点集。')


def egd(slide,assets,clear,notes):
    old=start(slide,clear,'二、EGD：用跨视角误差证据选择值得细化的高斯',5,
              '研究动机：高斯覆盖范围大，并不意味着更值得增密；仅统计高误差像素容易偏向大高斯。\n'
              '核心思路：先比较贡献集中程度，再以多视角支持和原有梯度条件共同决定细化。')
    for x,title in [(.60,'1  诊断训练视角误差'),(4.74,'2  判断贡献是否集中'),(8.88,'3  多视角支持后细化')]:panel(slide,x,title)
    subtitle(slide,'训练 RGB',.82,2.69,1.50,14)
    subtitle(slide,'RGB-L1 误差',2.66,2.69,1.54,14)
    for y,n in [(3.04,'4027'),(3.93,'4036')]:
        picture(slide,f'fern_llff3/R1_inputs/IMG_{n}_training_rgb.png',.82,y,1.50,.80)
        picture(slide,f'pptx_assets/r4_IMG_{n}_error_turbo.png',2.66,y,1.54,.80)
        arrow(slide,2.37,y+.34,.19,.13)
    subtitle(slide,'最终模型误差示例 · 诊断关闭 Dropout',.72,4.88,3.61,13,b.GRAY)
    text(slide,'示意：高误差区占图像 25%',4.96,2.76,3.40,.40,17,True)
    for y,name,share,color in [(3.39,'A',.70,b.PURPLE),(4.26,'B',.25,'9DAFC7')]:
        text(slide,name,4.98,y-.055,.30,.30,18,True,color)
        b.box(slide,5.43,y,2.68,.21,'E1E7F0',radius=False)
        b.box(slide,5.43,y,2.68*share,.21,color,radius=False)
        b.line(slide,5.43+2.68*.25,y-.08,5.43+2.68*.25,y+.28,b.ORANGE,1.4,dash=True)
    text(slide,'70% > 25%：获得该视角支持',4.96,3.72,3.42,.34,16,True,b.PURPLE)
    text(slide,'25% 未超过：不投支持票',4.96,4.61,3.42,.34,16,False,b.GRAY)
    text(slide,'≥2 视角支持 ∧ 原有梯度条件',9.02,2.73,3.57,.47,17,True)
    for y,label,kind in [(3.42,'小高斯：克隆','clone'),(4.28,'大高斯：分裂','split')]:
        text(slide,label,9.07,y-.03,1.82,.32,17,True)
        ellipse(slide,9.18,y+.40,.46 if kind=='split' else .30,.24 if kind=='split' else .17)
        arrow(slide,9.87,y+.44,.40,.15)
        ellipse(slide,10.56,y+.40);ellipse(slide,11.04,y+.40)
        text(slide,'保留父点' if kind=='clone' else '替换父点',11.49,y+.32,1.04,.42,14,False,b.PURPLE)
    arrow(slide,4.49,3.64,.20,.18);arrow(slide,8.63,3.64,.20,.18)
    footer_label(slide,'关键区别：增加“谁值得增密”的多视角依据，不改变原有克隆与分裂机制。')
    b.box(slide,.60,5.94,5.97,1.07,'EAF1FA',radius=False)
    equation(slide,'egd_ratio_simple',.82,6.09,1.40,.73)
    text(slide,'高误差区贡献 / 自身总贡献\ni：高斯；v：视角；C：合成贡献',2.42,6.08,3.94,.80,17)
    b.box(slide,6.77,5.94,5.96,1.07,'EAF1FA',radius=False)
    equation(slide,'egd_vote_simple',6.96,6.25,2.00,.42)
    text(slide,'ρ：高误差区面积占比\nε：数值容差；超过才支持',9.12,6.08,3.40,.80,17)
    notes(slide,old+'\n【本页图像与示意】两个训练视角RGB和误差图均来自最终10000步模型的事后诊断，非EGD增密事件位置记录；热图采用共享色标。'
          '中间70%与25%是教学示意条形图，不是实验测量。贡献比为该高斯高误差区合成权重之和除以全图合成权重之和。'
          '视锥内且总贡献大于零才可投票，q大于rho加数值容差才获该视角支持。默认至少2个不同视角支持且累计梯度达标，再按原有尺度规则克隆或分裂。'
          '右侧椭圆是机制示意，不是实际导出的克隆/分裂高斯，孩子布局仅为示意。')


def dpp(slide,assets,clear,notes):
    old=start(slide,clear,'三、DPP：保留本轮细化机会，协调增密与晚期剪枝',6,
              '研究动机：高误差区域既可能需要细化，也可能被剪枝规则选中，造成同轮“刚加又删”。\n'
              '核心思路：EGD 增密并完成原生清理后，重新筛选候选，排除当轮保护对象再删除。')
    for x,title in [(.60,'1  形成剪枝候选'),(4.74,'2  读取当轮保护（示意）'),(8.88,'3  过滤候选并继续优化')]:panel(slide,x,title)
    picture(slide,'pptx_assets/r5_error_before_turbo.png',.82,2.93,1.53,1.15)
    picture(slide,'pptx_assets/r5_candidates.png',2.67,2.93,1.53,1.15)
    subtitle(slide,'训练误差',.82,4.13,1.53,14)
    subtitle(slide,'候选中心投影',2.67,4.13,1.53,14,b.ORANGE)
    text(slide,'高误差像素数 × 视角损失\n高分 或 低不透明度 → 候选',.81,4.57,3.44,.61,17,True)
    text(slide,'实际增密且原生清理后存活',4.96,2.75,3.43,.45,16,True,b.PURPLE)
    for y,label,kind in [(3.44,'克隆','clone'),(4.32,'分裂','split')]:
        text(slide,label,4.98,y-.07,.69,.32,17,True)
        ellipse(slide,5.77,y+.02,.40 if kind=='split' else .27,.23 if kind=='split' else .17)
        arrow(slide,6.34,y+.045,.28,.14)
        b.box(slide,6.79,y-.13,1.50,.50,'F1ECFA','9C84D1')
        ellipse(slide,7.04,y+.02);ellipse(slide,7.68,y+.02)
        subtitle(slide,'父点 + 子点' if kind=='clone' else '仅子点；父点已替换',6.69,y+.43,1.70,13,b.PURPLE)
    picture(slide,'pptx_assets/r5_pruned.png',9.08,2.93,1.53,1.15)
    picture(slide,'pptx_assets/r5_point_after.png',10.94,2.93,1.53,1.15)
    subtitle(slide,'删除中心',9.08,4.13,1.53,14,b.RED)
    subtitle(slide,'保留中心',10.94,4.13,1.53,14,b.GREEN)
    text(slide,'独立回放：140,005 → 120,440\nfern · 8,000 步 · 中心投影',9.05,4.57,3.50,.61,15,False,b.GRAY)
    arrow(slide,4.49,3.64,.20,.18);arrow(slide,8.63,3.64,.20,.18)
    footer_label(slide,'关键区别：保护仅对同轮额外剪枝有效；仅获支持但未实际增密，不受保护。')
    base_formula_band(slide,'dpp_difference',
                      'B：剪枝候选；P：当轮保护集合；R：过滤后的候选。\n'
                      '保护仅在本次晚期事件有效，不豁免原生清理。')
    notes(slide,old+'\n【本页图像】来自fern同初始化同配置的独立8000步回放，不是原实验缺失的历史状态。'
          '回放发生在EGD和原生清理之后、该步优化器更新之前；不是最终收敛质量对比。'
          '候选19567、保护集合56，二者交集仅2，实际删除19565，因此高斯从140005变成120440；不能说保护集合56个都阻止了删除。'
          '中心投影不等于高斯渲染，本页不把即时剪枝描述为质量提升。训练误差图、候选和被删点均来自回放保存的真实掩码。'
          '紫色框和椭圆仅示意当轮增密谱系；实际模型有防删空安全检查。历史源码完全一致性未建立，不把回放差异只归结为数值随机性。')
