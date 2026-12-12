"""Academic explanations for the 15-page deck; all layouts stay native PPT."""
from pptx.enum.text import PP_ALIGN
from pptx.util import Pt

import build_midterm as b
from method_reference_layout import gci, egd, dpp


def body(slide, s, x, y, w, h, size=18, color=b.INK, bold=False, align=PP_ALIGN.LEFT):
    sh=b.text(slide,s,x,y,w,h,size,color,bold,align)
    for p in sh.text_frame.paragraphs:
        p.space_after=Pt(0)
        p.line_spacing=1.10
    return sh


def research_task(slide, clear, notes):
    clear(slide,'研究任务：从稀疏观测恢复三维场景',2)
    paragraph=('稀疏视角三维重建旨在从有限图像及相机位姿中联合估计场景几何与外观，'
               '并实现未观测视角的图像合成。该任务属于观测约束不足的逆问题，易产生几何歧义与视角过拟合。'
               '三维高斯泼溅采用显式基元与可微光栅化，其稀疏重建质量受到初始几何覆盖和高斯密度分布的共同影响。'
               '本研究融合多视图几何先验与跨视角误差证据，探索初始化增强和密度优化的协同机制，兼顾新视角泛化质量与表示规模。')
    b.box(slide,.55,1.02,12.23,2.04,b.LIGHT)
    body(slide,paragraph,.77,1.20,11.79,1.75,20)
    for i,n in enumerate(['4027','4036','4045']):
        b.image_fit(slide,b.ASSETS/f'fern_llff3/R1_inputs/IMG_{n}_training_rgb.png',.72+i*1.05,3.20,.98,1.25)
    b.image_fit(slide,b.ASSETS/'pptx_assets/final_point_centers_IMG_4036.png',5.0,3.20,2.9,1.30)
    b.image_fit(slide,b.ASSETS/'fern_llff3/R6_novel_views/test_00001_IMG_4034_render_iter10000.png',10.1,3.20,2.55,1.30)
    b.line(slide,3.91,3.80,4.68,3.80,b.BLUE,2.3,True)
    b.line(slide,8.35,3.80,9.65,3.80,b.BLUE,2.3,True)
    for x,w,t in [(.72,3.12,'稀疏图像 + 相机位姿'),(4.99,2.91,'优化三维高斯表示'),(10.08,2.58,'新视角合成')]:
        body(slide,t,x,4.61,w,.36,18,b.BLUE,True,PP_ALIGN.CENTER)
    for x,t,desc in [(.55,'几何初始化','补充有限观测下的几何覆盖'),(4.72,'增密依据','以跨视角证据约束局部细化'),(8.89,'密度协调','兼顾细节表达与高斯规模')]:
        b.box(slide,x,5.22,3.89,1.10,b.LIGHT)
        body(slide,t,x+.18,5.34,3.53,.38,21,b.BLUE,True)
        body(slide,desc,x+.18,5.86,3.53,.32,17)
    b.takeaway(slide,'研究目标：从有限观测恢复可泛化的三维表示，协调几何先验、细节表达与表示规模。',y=6.60)
    notes(slide,paragraph+'\n任务输入为稀疏训练图像和相机位姿，输出为可在未见视角渲染的三维高斯场景。研究从三个环节展开：GCI改进初始点集，EGD约束细化对象，DPP协调晚期删点与同轮增密。这里不声称已达到稠密输入性能上限，也不把点数减少直接等同于运行加速。')


def plans(slide, clear, notes):
    clear(slide,'存在的问题与后续研究计划',14)
    body(slide,'围绕机制证据、适用范围与效率验证，完善现阶段实验结论。',.65,1.06,12.00,.51,23,b.NAVY)
    for i,(title,problem,plan) in enumerate([
        ('机制验证','独立机制贡献仍需进一步区分。','补充等点数初始化与 DPP 保护开关对照。'),
        ('泛化与效率','跨场景收益及运行效率尚需完善。','补充分场景分析、收敛速度与耗时 / FPS 评测。'),
        ('CUDA 渲染优化','重复渲染与贡献统计开销待降低。','探索专用贡献统计与中间结果复用，验证数值一致性、耗时和显存。')]):
        y=2.04+i*1.48
        b.box(slide,.60,y,12.14,1.25,b.LIGHT)
        b.circle(slide,.83,y+.34,.51,str(i+1),b.BLUE,size=19)
        body(slide,title,1.58,y+.17,3.25 if i==2 else 2.28,.38,23,b.BLUE,True)
        body(slide,problem,1.58,y+.72,4.10,.35,17,b.GRAY)
        b.line(slide,6.00,y+.61,6.65,y+.61,b.BLUE,1.8,True)
        body(slide,plan,7.00,y+.34,5.38,.73,21,b.INK)
    notes(slide,'后续安排精简为三项。第一，利用等点数初始化与固定剪枝候选规则的保护开关实验区分机制贡献。第二，补充分场景分析和统一硬件下的收敛、耗时与FPS测量，不以点数减少替代加速证据。第三，针对多视角诊断中的重复渲染和反向贡献统计，探索专用CUDA统计内核与可共享中间结果复用，评估数值一致性、训练耗时和峰值显存。该项为后续研究计划，不宣称已经实现加速；复用需保持相机、高斯状态和统计语义一致。')


def enrich(prs, assets, clear, notes):
    research_task(prs.slides[1],clear,notes)
    gci(prs.slides[3],assets,clear,notes)
    egd(prs.slides[4],assets,clear,notes)
    dpp(prs.slides[5],assets,clear,notes)
    plans(prs.slides[13],clear,notes)
