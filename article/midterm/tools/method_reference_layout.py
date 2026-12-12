"""Three method slides in the user's horizontal academic-reference layout.

Only four key equations are shown; every equation has adjacent explanations.
Flow rows, arrows, explanations, and problem/decision pairs remain editable.
"""
import io
import re
from functools import lru_cache

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

import build_midterm as b


FORMULAS = {
    'gci_union': r'P_{\mathrm{init}}=P_{\mathrm{base}}\cup P_{\mathrm{add}}',
    'egd_ratio_simple': r'q_{iv}=\frac{C_{iv}^{\mathrm{high}}}{C_{iv}^{\mathrm{all}}}',
    'egd_vote_simple': r'q_{iv}>\rho_v+\varepsilon',
    'dpp_difference': r'\mathcal{R}=\mathcal{B}\setminus\mathcal{P}',
}


def text(slide, content, x, y, w, h, size=20, bold=False, color=b.NAVY,
         align=PP_ALIGN.LEFT):
    sh=b.text(slide,content,x,y,w,h,size,color,bold,align,MSO_ANCHOR.MIDDLE)
    for p in sh.text_frame.paragraphs:
        p.space_after=Pt(0)
        p.line_spacing=1.08
        # Match the subscripts/superscripts in the adjacent equation while
        # keeping symbol definitions editable in PowerPoint.
        if re.search(r'Pbase|Padd|Pinit|Chigh|Call',p.text):
            content=p.text
            for run in list(p.runs):p._p.remove(run._r)
            for token in re.split(r'(Pbase|Padd|Pinit|Chigh|Call)',content):
                if not token:continue
                if token in ('Pbase','Padd','Pinit','Chigh','Call'):
                    run=p.add_run();run.text=token[0];b.add_font(run,size,color,bold)
                    run=p.add_run();run.text=token[1:];b.add_font(run,size*.72,color,bold)
                    run._r.get_or_add_rPr().set('baseline','-20000' if token[0]=='P' else '30000')
                else:
                    run=p.add_run();run.text=token;b.add_font(run,size,color,bold)
    return sh


def shadow(shape):
    effects=OxmlElement('a:effectLst')
    sh=OxmlElement('a:outerShdw')
    for k,v in {'blurRad':'70000','dist':'30000','dir':'5400000',
                'algn':'ctr','rotWithShape':'0'}.items():sh.set(k,v)
    color=OxmlElement('a:srgbClr');color.set('val','8A9CB9')
    alpha=OxmlElement('a:alpha');alpha.set('val','22000')
    color.append(alpha);sh.append(color);effects.append(sh)
    shape._element.spPr.append(effects)


def arrow(slide,x,y,w=.44,h=.19):
    sh=slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=b.rgb('4A586B')
    sh.line.fill.background()
    return sh


def label(slide,content,y):
    sh=b.box(slide,.62,y+.065,.16,.16,b.WHITE,b.NAVY,radius=False)
    sh.line.width=Pt(1.8)
    text(slide,content,.92,y-.02,11.7,.34,22,True)


def row(slide,y,stage,operation,outcome):
    sh=b.box(slide,.60,y,12.13,.66,b.WHITE,'DCE3EC',radius=False)
    shadow(sh)
    b.box(slide,.60,y+.055,.46,.55,'7592C6',radius=False)
    text(slide,'›',.64,y+.015,.38,.62,34,True,b.WHITE,PP_ALIGN.CENTER)
    text(slide,stage,1.22,y+.04,2.08,.58,21,True,align=PP_ALIGN.CENTER)
    arrow(slide,3.44,y+.23)
    text(slide,operation,4.02,y+.055,4.80,.55,19,True,align=PP_ALIGN.CENTER)
    arrow(slide,8.98,y+.23)
    text(slide,outcome,9.57,y+.04,2.96,.58,20,True,align=PP_ALIGN.CENTER)


@lru_cache(maxsize=None)
def equation_png(key):
    with plt.rc_context({'mathtext.fontset':'stix','font.family':'STIXGeneral'}):
        fig=plt.figure(figsize=(8,1),dpi=300)
        obj=fig.text(.01,.5,'$'+FORMULAS[key]+'$',fontsize=30,va='center',color='#082B66')
        fig.canvas.draw()
        bounds=obj.get_window_extent(fig.canvas.get_renderer()).expanded(1.06,1.15)
        bounds=bounds.transformed(fig.dpi_scale_trans.inverted())
        output=io.BytesIO()
        fig.savefig(output,format='png',dpi=300,bbox_inches=bounds,transparent=True,pad_inches=0)
        plt.close(fig)
        return output.getvalue()


def pair(slide,y,meaning,formula=None,left=None,formula_height=.42):
    b.box(slide,.72,y,5.14,.78,'E8EEF8','9AA9BD')
    b.box(slide,6.74,y,5.88,.78,'E8EEF8','9AA9BD')
    arrow(slide,6.04,y+.29,.48,.20)
    if formula:
        sh=b.image_fit(slide,equation_png(formula),1.02,y+(.78-formula_height)/2,4.54,formula_height)
        sh.name='Equation: '+formula
        node=sh._element.find('.//p:cNvPr',sh._element.nsmap)
        node.set('descr',FORMULAS[formula])
    else:
        text(slide,left,.92,y+.055,4.74,.67,19,True,align=PP_ALIGN.CENTER)
    text(slide,meaning,6.94,y+.055,5.48,.67,18)


def intro(slide,clear,title,page,paragraph):
    clear(slide,title,page)
    text(slide,paragraph,.62,1.04,12.06,.81,20)
    label(slide,'研究内容：方法流程',2.00)


def gci(slide,assets,clear,notes):
    intro(slide,clear,'一、GCI：深度支持与覆盖感知的几何互补初始化',4,
          '研究动机：基础点云覆盖不足，而直接用 MVS 替换又可能损失已有结构。\n'
          '本模块保留基础几何，以深度一致性和覆盖补充需求共同约束新增点。')
    row(slide,2.43,'保留基础几何','保留原有重建点；获取冻结 MVS 先验','基础点 + 候选点')
    row(slide,3.26,'筛选补充点','跨视角深度支持 + 投影覆盖需求','联合评估补充价值')
    row(slide,4.09,'采样并融合','按补充价值加权采样，再与基础点合并','形成高斯初始化')
    label(slide,'核心判据与关键区别',4.99)
    pair(slide,5.39,
         'Pbase：基础点；Padd：筛选的 MVS 补充点。\nPinit：融合后用于高斯初始化的点集。',
         formula='gci_union')
    pair(slide,6.29,
         '联合两类证据加权无放回采样；\nMVS 从整体替代者变为补充者。',
         left='至少 2 个视角深度支持\n同时优先补充未覆盖区域')
    notes(slide,
          '动机是稀疏基础点云覆盖不足，但不能因此把原有结构整体换成MVS预测。'
          '第一步保留基础点，使用冻结的MVSAnywhere输出深度与候选点，网络不参与联合训练。'
          '第二步，候选点至少得到两个不同训练视角的深度支持；根据其投影到最近受深度支持的基础点投影的距离，评估覆盖补充需求。'
          '这是覆盖距离代理，不是局部点数，也不是频率检测。第三步，联合深度支持和覆盖新颖性加权无放回采样，再并入基础点。'
          '唯一集合公式只总结融合关系：P_init是初始化点集，P_base是保留的基础点，P_add是筛选出的MVS补充点。'
          '当前主配置total_budget=0保留全部基础点，新增点受补充预算控制；若使用其他总预算，应把P_base解释为预算下保留下来的基础点。'
          '保留是初始化时保留，不是训练时冻结；加权采样不保证新增点完全无重叠，也不证明预测几何一定正确。')


def egd(slide,assets,clear,notes):
    intro(slide,clear,'二、EGD：归一化贡献驱动的多视角误差引导增密',5,
          '研究动机：累计梯度提示细化需求，却不直接反映多个视角是否支持该细化。\n'
          '本模块检查高斯对高误差区域的贡献是否集中，再联合多视角证据选择增密对象。')
    row(slide,2.43,'定位高误差区','关闭 Dropout，比较渲染图与训练图','获取逐视角误差图')
    row(slide,3.26,'归一化贡献','比较贡献占比与高误差区域面积占比','视锥内且有贡献时\n判定单视角支持')
    row(slide,4.09,'联合决定增密','至少 2 视角支持，并达到梯度阈值','小高斯克隆\n大高斯分裂')
    label(slide,'核心判据与关键区别',4.99)
    pair(slide,5.39,
         'i：高斯；v：视角；q：高误差贡献占比。\nChigh、Call：高误差区、全图的合成贡献。',
         formula='egd_ratio_simple',formula_height=.61)
    pair(slide,6.29,
         'ρ：高误差区面积占比；ε：数值容差。\n示意：贡献 70% 对面积 25%，获得支持。',
         formula='egd_vote_simple')
    notes(slide,
          'EGD不是替代原有梯度，也不能说基线只用单视角：基线有跨迭代累计梯度。'
          '新增的是跨视角贡献集中程度的选择依据。先在关闭Dropout的诊断渲染中比较当前渲染和训练RGB，逐图以0.75分位数取高误差区域。'
          '第一式中i是高斯索引，v是视角索引；C_high是该高斯在高误差区域的合成贡献总和，C_all是它在整个视角的合成贡献总和。'
          '贡献是透明度乘前方透射率的合成权重，不是普通像素计数，也不表示证明高斯对误差有因果作用。'
          'q是二者比值。第二式中rho是高误差像素面积占整张图的比例；epsilon仅为数值容差。'
          '只有高斯在视锥内且总贡献为正时才参与判定。若高误差区占25%，某高斯70%的贡献集中在那里，则其贡献集中程度高于面积基准，获得该视角支持；这是教学示意，不是实验统计。'
          '至少两个不同视角支持，并满足原有累计平均梯度阈值后，再按原有尺寸规则执行：小高斯克隆且保留父点，大高斯分裂且替换父点。'
          '因此改变的是谁值得增密，而不是重写克隆/分裂机制。诊断关闭Dropout，正常训练策略不变；支持不保证测试质量必然提高。')


def dpp(slide,assets,clear,notes):
    intro(slide,clear,'三、DPP：基于同轮增密保护的晚期剪枝',6,
          '研究动机：晚期剪枝控制表示规模，但新增高斯也可能成为候选，导致“刚加又删”。\n'
          'EGD 增密与原生清理后，本模块保护同轮存活的增密谱系，再剪枝其余候选。')
    row(slide,2.43,'形成剪枝候选','按高误差参与数与视角损失综合评分','高分或低不透明度')
    row(slide,3.26,'读取保护集合','追踪本轮实际克隆 / 分裂后的存活对象','仅获支持但未增密\n不纳入保护集合')
    row(slide,4.09,'过滤后剪枝','从候选中排除保护集合，再执行删除','继续优化保留高斯')
    label(slide,'核心判据与关键区别',4.99)
    pair(slide,5.39,
         'B：剪枝候选；P：同轮存活增密保护集合。\nR：排除保护后的删除候选，并有防删空检查。',
         formula='dpp_difference')
    pair(slide,6.29,
         '仅预定晚期事件执行，保护只在本轮有效；\n先完成原生清理，不提供永久保留。',
         left='克隆：保护父点 + 子点\n分裂：保护子点（父点已替换）')
    notes(slide,
          'DPP的动机是避免额外剪枝直接撤销同轮细化，而不是断言所有候选都无用。'
          '实际时序：EGD增密，原生清理并对齐存活保护掩码，对当前高斯重新评分，形成候选，排除保护集合，再剪枝。'
          'DPP只在预定晚期事件触发，默认8000步，不是每次EGD后都执行。'
          '候选评分统计高误差像素参与数，按视角损失加权并跨视角累积、归一化；高评分或低不透明度任一满足即可成为候选。'
          '这里的像素计数不同于EGD的归一化合成贡献，不能说DPP直接使用q作为剪枝分数。'
          '集合式R=B减P只是保护过滤规则：B为当前剪枝候选，P为本轮实际增密且经原生清理后仍存活的保护谱系，R为过滤后的删除候选。'
          '实现还有防止删除全部高斯的安全检查，因此不把集合式当作无条件实际删除保证。'
          '克隆保护父点和新增子点；分裂的父点已被替换，只保护子点。仅得到EGD支持却没有实际增密的高斯不保护。'
          '这项保护只在当前事件有效，不豁免原生清理、不提供长期保留、也不是试删损失验证。'
          '评价应结合重建质量与最终高斯规模，并用保护开关对照检验事件级协调的独立贡献。')
