#!/usr/bin/env python3
"""Build the midterm defense from the user's native template and current CSVs.

No source decks, experiment tables, or scientific images are modified.
Text, tables, charts, and diagrams are native PowerPoint objects.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.opc.package import Part
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'article/midterm'
TEMPLATE = ROOT / 'article/pipeline/开题.pptx'
REFERENCE = ROOT / 'article/pipeline/内容排版参考.pptx'
PIPELINE = ROOT / 'article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3_fern_editable.pptx'
QUAL = ROOT / 'article/figure/3DGS对比实验结果.pptx'
ASSETS = ROOT / 'article/pipeline'
TABLES = ROOT / 'article/tables'
NAME = '吴晓涵_硕士学位论文中期答辩'
FONT = 'Microsoft YaHei'
NAVY, BLUE, CYAN = '082B66', '306BB2', '087EA4'
INK, GRAY, LIGHT = '24344B', '65758B', 'EFF5FC'
PURPLE, PLIGHT, GREEN, GLIGHT = '7653B6', 'F1ECFA', '128577', 'E9F6F1'
ORANGE, OLIGHT, RED, WHITE = 'B97716', 'FFF4E2', 'B54545', 'FFFFFF'


def rgb(s):
    return RGBColor.from_string(s)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


LLFF_PATH = TABLES / 'LLFF/llff_comparison.csv'
MIP_PATH = TABLES / 'mipnerf/mipnerf_comparison.csv'
BLENDER_PATH = TABLES / 'blender/blender_comparison.csv'
ABLATION_PATH = TABLES / 'ablation/ablation_mipnerf360_mean_progressive.csv'
LLFF, MIP, BLENDER, ABL = map(read_csv, [LLFF_PATH, MIP_PATH, BLENDER_PATH, ABLATION_PATH])


def add_font(run, size, color=INK, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    rpr = run._r.get_or_add_rPr()
    for tag in ('a:ea', 'a:cs'):
        old = rpr.find(tag, rpr.nsmap)
        if old is not None:
            rpr.remove(old)
        el = OxmlElement(tag)
        el.set('typeface', FONT)
        rpr.append(el)


def text(slide, s, x, y, w, h, size=20, color=INK, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    sh = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.025)
    tf.margin_top = tf.margin_bottom = Inches(.015)
    tf.vertical_anchor = valign
    for k, line in enumerate(s.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(4)
        p.line_spacing = 1.12
        add_font(p.add_run(), size, color, bold)
        p.runs[0].text = line
    return sh


def box(slide, x, y, w, h, fill=LIGHT, line=None, radius=True):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(.8)
    else:
        sh.line.fill.background()
    if radius:
        sh.adjustments[0] = .11
    return sh


def line(slide, x1, y1, x2, y2, color=GRAY, width=1.5, arrow=False, dash=False):
    sh = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(width)
    ln = sh._element.spPr.get_or_add_ln()
    if dash:
        d = OxmlElement('a:prstDash'); d.set('val', 'dash'); ln.append(d)
    if arrow:
        d = OxmlElement('a:tailEnd'); d.set('type', 'triangle'); ln.append(d)
    return sh


def circle(slide, x, y, d, label='', fill=BLUE, color=WHITE, size=20):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.fill.background()
    if label:
        text(slide, label, x, y+.02, d, d-.04, size, color, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    return sh


def image_fit(slide, path_or_blob, x, y, w, h):
    from PIL import Image
    raw = path_or_blob if isinstance(path_or_blob, bytes) else Path(path_or_blob).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        iw, ih = im.size
    ratio = min(w/iw, h/ih)
    ww, hh = iw*ratio, ih*ratio
    return slide.shapes.add_picture(io.BytesIO(raw), Inches(x+(w-ww)/2), Inches(y+(h-hh)/2),
                                    width=Inches(ww), height=Inches(hh))


def bullet(slide, title, desc, x, y, w, color=BLUE, size=19):
    circle(slide, x, y+.10, .10, fill=color)
    text(slide, title, x+.23, y, w-.23, .44, size+1, color, True)
    text(slide, desc, x+.23, y+.52, w-.28, 1.0, size, INK)


def pill(slide, s, x, y, w, color=BLUE, fill=LIGHT, size=16):
    box(slide, x, y, w, .42, fill)
    text(slide, s, x+.04, y+.025, w-.08, .35, size, color, True, PP_ALIGN.CENTER)


def card(slide, label, value, desc, x, y, w=3.9, h=1.58, color=BLUE, fill=LIGHT):
    box(slide, x, y, w, h, fill)
    text(slide, label, x+.18, y+.12, w-.36, .34, 16, color, True)
    text(slide, value, x+.18, y+.48, w-.36, .54, 30, color, True)
    text(slide, desc, x+.18, y+1.08, w-.36, .42, 15, GRAY)


def takeaway(slide, s, y=6.44, color=NAVY, fill=LIGHT):
    box(slide, .45, y, 12.43, .54, fill)
    text(slide, s, .65, y+.08, 12.03, .39, 18, color, True)


def transplant(src, dst, indices=None, rect=None, dest=None, name='Imported editable artwork'):
    """Clone shapes, remapping media relationships, optionally in a scaled group."""
    selected = list(src.shapes) if indices is None else [src.shapes[i] for i in indices]
    container = dst.shapes._spTree
    group = None
    if rect is not None:
        group = dst.shapes.add_group_shape()
        container = group._element
        group.name = name
    rid_map = {}
    next_id = max((int(el.get('id')) for el in dst._element.iter() if el.tag.endswith('}cNvPr')), default=1)+1
    id_map = {}
    for shape in selected:
        for node in shape._element.iter():
            if node.tag.endswith('}cNvPr'):
                id_map[node.get('id')] = str(next_id)
                next_id += 1
    for shape in selected:
        el = deepcopy(shape._element)
        for node in list(el.iter()):
            if node.tag.endswith('}cNvPr'):
                node.set('id', id_map[node.get('id')])
            if node.tag.endswith('}stCxn') or node.tag.endswith('}endCxn'):
                if node.get('id') in id_map:
                    node.set('id', id_map[node.get('id')])
                else:
                    # A partial figure may omit an endpoint shape; keep the
                    # absolute line geometry rather than attaching elsewhere.
                    node.getparent().remove(node)
                    continue
            for key, val in list(node.attrib.items()):
                if key.startswith('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'):
                    if val not in rid_map:
                        rel = src.part.rels[val]
                        if rel.is_external:
                            rid_map[val] = dst.part.relate_to(rel.target_ref, rel.reltype, is_external=True)
                        elif rel.reltype.endswith('/image'):
                            # Import into the destination package so image part names
                            # cannot collide across three independent source decks.
                            _, rid_map[val] = dst.part.get_or_add_image_part(io.BytesIO(rel.target_part.blob))
                        elif rel.reltype.endswith('/hdphoto'):
                            package = dst.part.package
                            imported = Part(package.next_partname('/ppt/media/imported_hd%d.wdp'),
                                            rel.target_part.content_type, package, rel.target_part.blob)
                            rid_map[val] = dst.part.relate_to(imported, rel.reltype)
                        else:
                            raise ValueError(f'Unsupported non-image relationship: {rel.reltype}')
                    node.set(key, rid_map[val])
        container.insert_element_before(el, 'p:extLst')
    if group is not None:
        x,y,w,h = rect; dx,dy,dw,dh = dest
        sx, sy = dw/w, dh/h
        # Normalize all native child coordinates and text sizes explicitly.
        # Relying only on group chExt scaling makes LibreOffice retain original
        # font sizes and produces unreadable overlapped pipeline text.
        for shape in group.shapes:
            ox,oy,ow,oh = shape.left,shape.top,shape.width,shape.height
            shape.left = int(Inches(dx)+(ox-Inches(x))*sx)
            shape.top = int(Inches(dy)+(oy-Inches(y))*sy)
            shape.width = int(ow*sx)
            shape.height = int(oh*sy)
            for node in shape._element.iter():
                tag=node.tag.rsplit('}',1)[-1]
                if tag in ('rPr','defRPr','endParaRPr') and node.get('sz'):
                    node.set('sz',str(max(100,int(int(node.get('sz'))*sy))))
                if tag=='ln' and node.get('w'):
                    node.set('w',str(max(1,int(int(node.get('w'))*sx))))
                if tag=='bodyPr':
                    for attr in ('lIns','rIns','tIns','bIns'):
                        if node.get(attr): node.set(attr,str(int(int(node.get(attr))*sy)))
        xf = group._element.grpSpPr.xfrm
        xf.off.x = Inches(dx); xf.off.y = Inches(dy)
        xf.ext.cx = Inches(dw); xf.ext.cy = Inches(dh)
        xf.chOff.x = Inches(dx); xf.chOff.y = Inches(dy)
        xf.chExt.cx = Inches(dw); xf.chExt.cy = Inches(dh)
    return group


def editable_table(slide, rows, x, y, w, h, widths=None, font=18, bold_cells=(),
                   highlight_rows=(), head_rows=1, white_only=False):
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    if widths:
        for c, cw in zip(table.columns, widths): c.width = Inches(cw)
    for i,row in enumerate(rows):
        for j,v in enumerate(row):
            cell=table.cell(i,j)
            cell.text=str(v)
            cell.margin_left=Inches(.10 if j==0 else .03)
            cell.margin_right=Inches(.04)
            cell.margin_top=cell.margin_bottom=Inches(.045)
            cell.vertical_anchor=MSO_ANCHOR.MIDDLE
            fill = WHITE if white_only else (NAVY if i<head_rows else LIGHT if i in highlight_rows else ('F7F9FC' if i%2==0 else WHITE))
            cell.fill.solid(); cell.fill.fore_color.rgb=rgb(fill)
            for p in cell.text_frame.paragraphs:
                p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
                p.space_after=Pt(0); p.line_spacing=1.0
                for r in p.runs:
                    add_font(r,font,WHITE if i<head_rows and not white_only else INK,
                             i<head_rows or (i,j) in bold_cells or (i in highlight_rows and j==0))
            tcpr=cell._tc.get_or_add_tcPr()
            for edge in ('lnL','lnR','lnT','lnB'):
                old=tcpr.find('a:'+edge,tcpr.nsmap)
                if old is not None: tcpr.remove(old)
                el=OxmlElement('a:'+edge); el.set('w','5500')
                sf=OxmlElement('a:solidFill'); co=OxmlElement('a:srgbClr'); co.set('val','D8E2F0'); sf.append(co); el.append(sf)
                tcpr.append(el)
    return table


class Deck:
    def __init__(self):
        self.template=Presentation(TEMPLATE)
        self.prs=Presentation(TEMPLATE)
        for sid in list(self.prs.slides._sldIdLst):
            self.prs.part.drop_rel(sid.rId)
            self.prs.slides._sldIdLst.remove(sid)
        self.items=[]
        self.pipeline=Presentation(PIPELINE)
        self.qual=Presentation(QUAL)

    def slide(self, title, section=0, notes='', appendix=False):
        s=self.prs.slides.add_slide(self.prs.slide_layouts[1])
        for sh in list(s.shapes):
            sh._element.getparent().remove(sh._element)
        text(s,title,1.94,.17,10.95,.48,25,NAVY,True)
        sections=['研究内容介绍','研究工作进展','问题及后续计划']
        text(s,'硕士学位论文中期考核  /  '+('补充材料' if appendix else sections[section]),.47,7.15,8.8,.22,10,GRAY)
        text(s,f'{len(self.items)+1:02d}',12.15,7.10,.65,.30,12,BLUE,True,PP_ALIGN.RIGHT)
        line(s,.47,7.08,12.88,7.08,'DFE7F1',.7)
        s.notes_slide.notes_text_frame.text=notes
        self.items.append({'title':title,'section':sections[section], 'notes':notes,'appendix':appendix})
        return s

    def cover(self, thanks=False):
        s=self.prs.slides.add_slide(self.prs.slide_layouts[6])
        for sh in list(s.shapes): sh._element.getparent().remove(sh._element)
        s._element.set('showMasterSp','0')
        transplant(self.template.slides[0],s,range(9))
        text(s,'硕士学位论文中期答辩' if not thanks else '感谢各位老师，请批评指正',.9,4.55,11.5,.50,24,WHITE,True,PP_ALIGN.CENTER)
        text(s,'稀疏视角条件下的\n3D高斯泼溅重建方法研究',1.0,5.20,11.3,1.14,29,WHITE,True,PP_ALIGN.CENTER)
        text(s,'汇报人：吴晓涵    学号：2024564021    导师：伍铁如',.7,6.57,11.9,.40,18,WHITE,False,PP_ALIGN.CENTER)
        text(s,'吉林大学人工智能学院',.7,7.03,11.9,.29,15,'D7E6FF',False,PP_ALIGN.CENTER)
        n='各位老师好，我汇报的题目是稀疏视角条件下的3D高斯泼溅重建方法研究。本次重点介绍两个研究阶段、三个设计点，以及现有实验能够支持的结论。' if not thanks else '以上是目前的研究进展。后续将围绕关键对照、效率测量和论文整理完成研究闭环，恳请各位老师批评指正。'
        s.notes_slide.notes_text_frame.text=n
        self.items.append({'title':'封面' if not thanks else '致谢','section':'','notes':n,'appendix':False})
        return s


def best_cells(data, keys, start=1):
    result=[]
    for j,k in enumerate(keys,1):
        vals=[float(r[k]) for r in data if r.get(k)]
        opt=min(vals) if 'lpips' in k or 'gaussians' in k else max(vals)
        for i,r in enumerate(data,start):
            if r.get(k) and float(r[k])==opt: result.append((i,j))
    return result


def table_data(data, keys):
    return [[r['method']]+[r.get(k) or '—' for k in keys] for r in data]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=Deck()
    d.cover()

    # 02 — reuse the proposal's palette, logos, and contents motif.
    s=d.slide('汇报目录',notes='汇报分为三部分。首先介绍研究内容和方法，再展示完成的实现、对比和消融结果，最后说明目前证据的边界与下一步计划。')
    box(s,0,.79,4.25,6.28,BLUE,radius=False)
    box(s,.45,2.8,3.8,1.45,NAVY)
    text(s,'目  录',.65,2.94,3.2,.62,36,WHITE,True,PP_ALIGN.CENTER)
    text(s,'CONTENTS',.65,3.65,3.2,.4,19,'D6E5FB',False,PP_ALIGN.CENTER)
    for y,num,t,sub in [(1.65,'01','研究内容介绍','研究问题 · 技术路线 · 核心方法'),(3.35,'02','研究工作进展','方法实现 · 定量/定性结果 · 模块消融'),(5.05,'03','问题及后续计划','研究边界 · 补充验证 · 论文安排')]:
        circle(s,4.9,y,.72,num,BLUE,size=23)
        text(s,t,5.9,y+.03,6.4,.51,26,NAVY,True)
        text(s,sub,5.9,y+.64,6.4,.47,18,GRAY)

    # 03
    s=d.slide('研究任务：从稀疏观测恢复三维场景',notes='输入是少量图像与相机位姿，输出是可渲染的三维高斯表示。难点不只是图像数量少：初始点云覆盖不足、单视角误差可能误导细化，而且增密后容易出现冗余。研究希望兼顾重建质量与表示规模，不声称已经达到稠密输入上限。')
    text(s,'有限图像 + 相机位姿  →  三维高斯表示  →  未见视角渲染',.55,1.02,12.2,.55,25,NAVY,True,PP_ALIGN.CENTER)
    for i,n in enumerate(['4027','4036','4045']): image_fit(s,ASSETS/f'fern_llff3/R1_inputs/IMG_{n}_training_rgb.png',.65+i*1.02,1.94,1.0,1.36)
    image_fit(s,ASSETS/'pptx_assets/final_point_centers_IMG_4036.png',5.0,1.75,2.9,1.9)
    image_fit(s,ASSETS/'fern_llff3/R6_novel_views/test_00001_IMG_4034_render_iter10000.png',10.0,1.75,2.6,1.9)
    line(s,3.9,2.62,4.7,2.62,BLUE,2.4,True); line(s,8.35,2.62,9.6,2.62,BLUE,2.4,True)
    for x,t in [(1.03,'稀疏训练输入'),(5.35,'优化三维表示'),(10.4,'新视角合成')]: text(s,t,x,3.64,2.5,.4,18,GRAY,False,PP_ALIGN.CENTER)
    for x,title,desc in [(0.55,'覆盖不足','SfM 点云稀疏，\n未充分覆盖的区域缺少几何起点。'),(4.72,'细化依据不足','只依赖局部梯度，\n难以区分真实细节与视角误差。'),(8.89,'表示冗余','增密与剪枝可能相互抵消，\n质量与高斯数量需要共同考察。')]:
        box(s,x,4.35,3.89,1.72,LIGHT)
        text(s,title,x+.2,4.52,3.49,.39,22,BLUE,True)
        text(s,desc,x+.2,5.08,3.49,.76,18)
    takeaway(s,'研究目标：在有限视角条件下改善几何表达，并实现质量与表示规模的合理权衡。')

    # 04
    s=d.slide('研究思路：几何补充与密度调整协同',notes='开题时关注频率感知初始化与多视角一致性。结合代码实现和实验，当前方法收敛为几何互补初始化和多视角密度控制。频域模块并未实现，因此不作为已完成创新。MVSAnywhere提供冻结先验，我们研究的是怎样使用先验、怎样选择细化以及怎样避免同轮剪枝撤销细化。')
    pill(s,'开题关注：初始化增强 + 多视角一致性',.6,1.1,7.0)
    text(s,'当前形成：两个研究阶段、三个相互衔接的设计点',.6,1.76,12,.6,26,NAVY,True)
    specs=[(.6,'01','GCI','几何互补初始化','保留基础重建几何\n优先补充覆盖不足的区域',BLUE,LIGHT),
           (4.85,'02','EGD','多视角误差引导增密','贡献比例建立跨视角支持\n与梯度、尺度条件联合决策',PURPLE,PLIGHT),
           (9.1,'03','DPP','增密保护剪枝','晚期候选删除\n排除同轮实际增密谱系',GREEN,GLIGHT)]
    for x,num,abbr,t,desc,c,f in specs:
        box(s,x,2.62,3.65,2.9,f)
        circle(s,x+.20,2.83,.49,num,c,size=15)
        text(s,abbr,x+.85,2.8,2.3,.58,30,c,True)
        text(s,t,x+.20,3.57,3.25,.48,21,c,True)
        text(s,desc,x+.20,4.25,3.25,.97,18)
    line(s,4.35,4.05,4.72,4.05,BLUE,2,True); line(s,8.6,4.05,8.98,4.05,PURPLE,2,True)
    pill(s,'初始化阶段：训练前一次',.6,5.78,3.65)
    pill(s,'优化阶段：周期增密 + 晚期剪枝',4.85,5.78,7.9,PURPLE,PLIGHT)
    takeaway(s,'方法重点不是重新训练 MVS 网络，而是几何先验的选择性利用与密度决策的协调。')

    # 05 — native editable overview from the actual figure deck.
    s=d.slide('总体框架：从几何互补到多视角密度控制',notes='这里使用项目现有流程图的可编辑对象。上游保留基础点云，同时通过MVSAnywhere获得深度和候选点，经过深度支持和覆盖选择后初始化高斯。训练中持续进行渲染与参数更新，EGD周期触发，DPP只在预定晚期事件执行。未触发DPP时，EGD经过原生清理后直接继续训练。Blender例外在实验设置页单独说明。')
    ids=[i for i,sh in enumerate(d.pipeline.slides[0].shapes) if sh.top/Inches(1)<9.3 and (sh.top+sh.height)/Inches(1)<9.4]
    transplant(d.pipeline.slides[0],s,ids,(0,0,32,9.4),(.4,1.14,12.53,3.68),'Native editable pipeline overview')
    for x,t,b,c,f in [(.55,'保留与补缺','不整体替换原始几何',BLUE,LIGHT),(4.78,'按证据细化','多视角误差支持 + 梯度',PURPLE,PLIGHT),(9.01,'受保护删除','只保护本次实际增密谱系',GREEN,GLIGHT)]:
        box(s,x,5.12,3.78,.98,f)
        text(s,t,x+.15,5.22,3.48,.35,21,c,True)
        text(s,b,x+.15,5.67,3.48,.30,16,INK)
    takeaway(s,'保持原有优化目标与 Dropout 正则化；新增机制分别作用于点集初始化和密度事件。')

    # 06
    s=d.slide('GCI：保留已有结构，补充几何覆盖',notes='先保留基础重建点云。冻结的MVSAnywhere产生候选点及深度，候选点需要至少两个训练视角提供深度支持；随后依据候选点相对基础点云的投影距离构建覆盖需求分数，并进行加权采样。图中蓝色是基础点，橙色是选中的补充点。这里改变初始点集，不对基础点进行非刚性变形，也不使用频域先验。')
    steps=[(.55,'1  基础几何保留','已有重建点不被替换'),(4.77,'2  MVS 候选筛选','跨视角深度支持 ≥ 2'),(8.99,'3  覆盖感知补充','优先填补投影未覆盖区域')]
    for x,t,sub in steps:
        box(s,x,1.25,3.79,3.62,LIGHT)
        text(s,t,x+.18,1.43,3.43,.43,20,BLUE,True)
        text(s,sub,x+.18,4.24,3.43,.45,17,GRAY,False,PP_ALIGN.CENTER)
    image_fit(s,ASSETS/'fern_llff3/R2_geometry/base_projection_IMG_4036_compact.png',.8,2.08,3.28,1.92)
    image_fit(s,ASSETS/'fern_llff3/R3_mvs_prior/IMG_4036_mvs_depth_transparent.png',5.0,2.08,1.55,1.92)
    image_fit(s,ASSETS/'fern_llff3/R2_geometry/mvs_projection_IMG_4036_compact.png',6.62,2.08,1.65,1.92)
    image_fit(s,ASSETS/'fern_llff3/R2_geometry/combined_projection_IMG_4036_compact.png',9.24,2.08,3.28,1.92)
    line(s,4.38,3.02,4.70,3.02,BLUE,2,True); line(s,8.60,3.02,8.92,3.02,BLUE,2,True)
    bullet(s,'几何依据','用深度一致性降低明显错误候选进入初始化的机会。',.65,5.13,5.75,BLUE,18)
    bullet(s,'互补依据','越缺少基础点覆盖的区域，获得补充的优先级越高。',6.75,5.13,5.75,BLUE,18)
    takeaway(s,'GCI = 保留基础点 + 有深度支持、能补充覆盖的 MVS 点。')

    # 07
    s=d.slide('EGD：让多视角证据决定在哪里细化',notes='每次密度事件关闭dropout进行诊断，误差图来自训练图像与当前渲染的比较。不是直接数高误差像素，而是计算某个高斯在高误差区域内的alpha乘透射率贡献占其总贡献的比例。如果该比例高于误差区域面积占比，则该视角投一票。至少两个视角支持，再结合原有梯度与尺度条件决定克隆或分裂。图片是最终模型误差示例，不冒充每次事件原始截图。')
    box(s,.55,1.22,3.54,4.7,LIGHT)
    text(s,'训练图像 / 误差诊断',.75,1.43,3.13,.45,21,BLUE,True)
    for y,n in [(2.05,'4027'),(3.49,'4036')]:
        image_fit(s,ASSETS/f'fern_llff3/R1_inputs/IMG_{n}_training_rgb.png',.75,y,1.35,1.1)
        image_fit(s,ASSETS/f'pptx_assets/r4_IMG_{n}_error_turbo.png',2.33,y,1.5,1.1)
        line(s,2.1,y+.55,2.3,y+.55,GRAY,1.3,True)
    text(s,'训练视角诊断 · Dropout 关闭\n示例误差图采用共享色标',.75,5.18,3.13,.56,14,GRAY)
    box(s,4.6,1.65,3.35,3.85,PLIGHT)
    text(s,'归一化贡献证据',4.83,1.85,2.9,.44,23,PURPLE,True)
    text(s,'高误差区贡献占比\n大于误差区域面积占比',4.83,2.55,2.9,.95,20)
    pill(s,'qᵢᵥ > ρᵥ',5.05,3.69,2.45,PURPLE,WHITE,23)
    text(s,'至少 2 个训练视角支持',4.83,4.55,2.9,.52,18,PURPLE,True,PP_ALIGN.CENTER)
    line(s,4.13,3.45,4.52,3.45,PURPLE,2,True)
    line(s,8.02,3.45,8.45,3.45,PURPLE,2,True)
    box(s,8.55,1.65,4.22,3.85,WHITE,'C9B8E1')
    text(s,'与原始条件联合',8.8,1.85,3.7,.44,23,PURPLE,True)
    text(s,'多视角支持  AND  梯度条件',8.8,2.59,3.7,.56,19)
    pill(s,'小高斯 → 克隆（保留父点）',8.82,3.51,3.66,PURPLE,PLIGHT,16)
    pill(s,'大高斯 → 分裂（替换父点）',8.82,4.35,3.66,PURPLE,PLIGHT,16)
    takeaway(s,'与原始 3DGS 的区别：保留克隆 / 分裂机制，增加跨视角、贡献归一化的增密门控。',color=PURPLE,fill=PLIGHT)

    # 08
    s=d.slide('DPP：在晚期剪枝中保护本轮新增细化',notes='DPP只在预定晚期事件执行。候选来自误差关联评分较高或者不透明度较低的高斯；误差关联评分不是删除收益的概率，因此不能保证测试质量提高。DPP的设计重点是从候选中剔除同轮实际克隆或分裂、且经过原生清理后仍存活的谱系。保护只持续本轮，不免除原生清理，也没有联合试删和逐视角损失接受判断。候选规则沿用现有方法的适配，贡献是与EGD的事件级协调。')
    pill(s,'预定晚期事件执行；并非每次 EGD 都剪枝',.55,1.03,8.15,GREEN,GLIGHT)
    box(s,.6,1.92,3.14,1.17,GLIGHT)
    text(s,'误差关联评分较高',.82,2.10,2.7,.41,21,GREEN,True)
    text(s,'多视角误差计数 × 视角损失',.82,2.64,2.7,.3,14,GRAY)
    box(s,.6,3.56,3.14,.83,GLIGHT)
    text(s,'低不透明度',.82,3.77,2.7,.40,21,GREEN,True)
    line(s,3.75,2.52,4.19,2.52,GREEN,1.8);line(s,4.19,2.52,4.19,3.23,GREEN,1.8)
    line(s,3.75,3.99,4.19,3.99,GREEN,1.8);line(s,4.19,3.99,4.19,3.23,GREEN,1.8)
    circle(s,4.0,3.02,.43,'或',GREEN,size=14)
    line(s,4.45,3.23,4.80,3.23,GREEN,1.8,True)
    box(s,4.88,2.50,2.03,1.46,OLIGHT)
    text(s,'剪枝候选集',5.05,2.91,1.69,.61,23,ORANGE,True,PP_ALIGN.CENTER)
    line(s,6.95,3.23,7.48,3.23,GREEN,1.8,True)
    box(s,7.56,2.50,2.35,1.46,PLIGHT)
    text(s,'排除\n受保护高斯',7.75,2.77,1.97,.9,22,PURPLE,True,PP_ALIGN.CENTER)
    line(s,9.96,3.23,10.47,3.23,GREEN,1.8,True)
    box(s,10.55,2.50,2.18,1.46,GLIGHT)
    text(s,'删除剩余\n未保护候选',10.72,2.77,1.84,.9,21,GREEN,True,PP_ALIGN.CENTER)
    box(s,4.88,4.82,7.84,1.06,PLIGHT)
    text(s,'保护集合：本轮实际增密、经原生清理后存活的谱系',5.08,4.96,7.44,.40,19,PURPLE,True)
    text(s,'Clone：父点 + 子点；Split：子点。仅在本次事件有效。',5.08,5.50,7.44,.29,15,GRAY)
    line(s,8.73,4.78,8.73,4.00,PURPLE,1.7,True,True)
    takeaway(s,'DPP = 候选删除 − 当轮增密保护；目标是控制表示规模，而非保证所有质量指标增加。',color=GREEN,fill=GLIGHT)

    # 09
    s=d.slide('执行关系：周期增密与晚期剪枝并不等价',notes='初始化在训练前执行一次。当前默认训练为一万步，EGD在600到9900之间每100步执行；额外DPP在8000步执行。关键顺序为增密、原生清理、对齐保护集合、重新评分、过滤删除，再继续优化。原有opacity reset仍然保留，不把所有优化步骤替换成新控制器。这里展示当前代码默认调度，不保证所有远程历史运行都已独立核验。')
    text(s,'当前默认训练安排：10,000 iterations',.6,1.10,12,.55,26,NAVY,True)
    line(s,1.0,3.1,12.25,3.1,BLUE,3,True)
    for x,t,sub,c in [(1.05,'0','GCI 初始化',BLUE),(2.3,'600','EGD 开始',PURPLE),(9.45,'8,000','DPP 晚期事件',GREEN),(12.0,'10,000','训练完成',BLUE)]:
        circle(s,x-.09,3.0,.20,fill=c)
        text(s,t,x-.62,2.42,1.24,.46,21,c,True,PP_ALIGN.CENTER)
        text(s,sub,x-.93,3.45,1.86,.65,17,c,True,PP_ALIGN.CENTER)
    for i in range(18):
        x=2.3+i*.50
        line(s,x,2.96,x,3.24,PURPLE,.9)
    text(s,'EGD：每 100 步一次（600–9,900）',3.6,1.92,6.4,.42,20,PURPLE,True,PP_ALIGN.CENTER)
    seq=[('实际增密',PURPLE,PLIGHT),('原生清理',BLUE,LIGHT),('保护索引对齐',PURPLE,PLIGHT),('DPP 重新评分',GREEN,GLIGHT),('排除保护后删除',GREEN,GLIGHT)]
    for i,(t,c,f) in enumerate(seq):
        x=.63+i*2.53
        box(s,x,4.76,2.25,.94,f)
        text(s,t,x+.10,4.99,2.05,.45,18,c,True,PP_ALIGN.CENTER)
        if i<4: line(s,x+2.27,5.23,x+2.49,5.23,c,1.5,True)
    text(s,'第 8,000 步的同轮顺序',.65,4.19,7,.39,18,GRAY)
    text(s,'示意为当前代码默认调度，具体实验以对应运行记录为准。',.65,6.02,12,.27,13,GRAY)
    takeaway(s,'其他 EGD 事件：经过原生清理后直接继续优化，不执行额外 DPP。')

    # 10
    s=d.slide('研究进展：实现与实验体系已建立',1,notes='已完成GCI、EGD和DPP的实现以及训练、渲染、评估与汇总流程。本次汇报的主对比覆盖LLFF、Mip-NeRF360和Blender，递进消融仅展示Mip-NeRF360。工程支持DTU并不等于本次有可用的DTU对比表，因此不列入已完成成果。Blender采用原始一万随机点初始化，不使用MVS，不把其结果当作GCI有效性证据。统计来自用户维护的CSV。')
    data=[['实验项目','当前汇报范围','验证目的'],['主对比实验','LLFF：3 / 6 / 9 views','稀疏前向场景重建'],['主对比实验','Mip-NeRF360：12 / 24 views','复杂无界场景重建'],['主对比实验','Blender：合成场景','合成场景的密度控制'],['递进消融','Mip-NeRF360：12 / 24 均值','质量与高斯规模的权衡']]
    editable_table(s,data,.6,1.27,12.1,2.95,[2.4,5.3,4.4],18)
    bullet(s,'统一指标','PSNR ↑、SSIM ↑、LPIPS ↓；消融增加最终高斯数量 N_GS。',.6,4.55,6.2,BLUE,17)
    bullet(s,'当前脚本默认','Blender：8 views，10,000 个随机点，不启用 MVS；运行配置仍需逐项归档核对。',6.9,4.55,5.8,BLUE,17)
    takeaway(s,'已完成方法实现与现有批次评测；对比表与跨服务器消融表分别汇报，不跨批次计算提升。')

    # 11 — readable main talk table; full NeRF rows in backup.
    keys=[f'{metric}_{v}' for v in (3,6,9) for metric in ('psnr','ssim','lpips')]
    gs=[r for r in LLFF if r['family']=='3DGS-based']
    s=d.slide('对比实验一：LLFF',1,notes='主报告先展示自行实验的3DGS类方法。三种输入视角下，完整方法相对DropGaussian的PSNR分别提高0.90、0.27和0.12dB，SSIM和LPIPS也改善。最稀疏三视图的提升较突出。这里只能说当前批次有一致提升，没有重复实验方差就不使用统计显著的说法。包含NeRF文献结果的完整表放在附录。')
    for x,label in [(2.93,'3 views'),(6.14,'6 views'),(9.35,'9 views')]: pill(s,label,x,1.17,3.07)
    rows=[['方法']+['PSNR ↑','SSIM ↑','LPIPS ↓']*3]+table_data(gs,keys)
    editable_table(s,rows,.6,1.77,12.1,3.22,[2.47]+[1.07]*9,16,best_cells(gs,keys),[5])
    for x,label,val,desc in [(.6,'3 views','+0.90 dB','21.35 vs. 20.45'),(4.77,'6 views','+0.27 dB','24.95 vs. 24.68'),(8.94,'9 views','+0.12 dB','26.21 vs. 26.09')]:
        card(s,label,val,desc,x,5.24,3.79,1.58)
    text(s,'相对 DropGaussian；每列最优加粗。完整 NeRF 对比见附录。',.64,6.89,11.5,.18,10,GRAY)

    # 12
    keys=[f'{metric}_{v}' for v in (12,24) for metric in ('psnr','ssim','lpips')]
    s=d.slide('对比实验二：Mip-NeRF360',1,notes='在12视图和24视图设置下，完整方法PSNR分别达到20.25和24.40dB，较DropGaussian提高0.76和0.47dB，SSIM和LPIPS也同时改善。主对比两种视角平均提升0.615dB，四舍五入约0.62dB。注意这个主对比不是后面消融实验的同一批基线，不能混算。')
    pill(s,'12 views',3.10,1.17,4.46);pill(s,'24 views',7.91,1.17,4.46)
    rows=[['方法']+['PSNR ↑','SSIM ↑','LPIPS ↓']*2]+table_data(MIP,keys)
    editable_table(s,rows,.6,1.77,12.1,3.22,[2.47]+[1.605]*6,20,best_cells(MIP,keys),[5])
    card(s,'12 views','+0.76 dB','LPIPS：0.368 → 0.329',.6,5.24,3.79,1.58)
    card(s,'24 views','+0.47 dB','LPIPS：0.228 → 0.198',4.77,5.24,3.79,1.58)
    card(s,'视角设置等权均值','约 +0.62 dB','相对主对比 DropGaussian',8.94,5.24,3.79,1.58)

    # 13
    gs=[r for r in BLENDER if r['family']=='3DGS-based']
    s=d.slide('对比实验三：Blender',1,notes='Blender需要单独解释协议。当前主协议使用原始随机初始化，不启用GCI或MVS，因此这里评估的是密度控制组合。相对DropGaussian，SSIM提高0.007，但PSNR下降0.12dB、LPIPS增加0.001，属于不同指标之间的权衡，不支持所有数据集全面领先的结论。后续应分析场景差异与密度控制的适用边界。完整NeRF结果在附录保留。')
    rows=[['方法','PSNR ↑','SSIM ↑','LPIPS ↓']]+table_data(gs,['psnr','ssim','lpips'])
    editable_table(s,rows,.6,1.56,7.7,3.72,[2.66,1.68,1.68,1.68],21,best_cells(gs,['psnr','ssim','lpips']),[5])
    box(s,8.68,1.56,4.05,3.72,OLIGHT)
    text(s,'相对 DropGaussian',8.9,1.80,3.61,.5,22,ORANGE,True)
    for y,t,c in [(2.58,'PSNR    −0.12 dB',GRAY),(3.28,'SSIM    +0.007',GREEN),(3.98,'LPIPS   +0.001',GRAY)]: text(s,t,8.95,y,3.5,.46,22,c,True)
    text(s,'当前主脚本默认：随机初始化 10,000 点；不启用 GCI / MVS。',.65,5.55,12,.43,20,BLUE,True)
    text(s,'对应运行配置与远程原始日志仍需归档核对。',.65,6.02,12,.27,13,GRAY)
    takeaway(s,'当前结果体现指标权衡；本组实验不作为几何互补初始化有效性的证据。',color=ORANGE,fill=OLIGHT)

    # 14/15 — reuse actual independent images and native ROI overlays.
    for idx,dataset,conclusion in [(0,'LLFF','观察局部纹理、细杆结构与边缘；相同测试图像和局部区域横向对比。'),(1,'Mip-NeRF360','观察地板纹理、桌面边缘与室内结构；保留原结果中的相同关注区域。')]:
        s=d.slide('定性结果：'+dataset,1,notes='本页直接复用用户提供的定性结果PPT中的真实渲染图与局部标记，不生成或美化实验图像。列顺序保持3DGS、FastGS、DropGaussian、Ours、GT。请沿同一行比较局部纹理、几何边缘和模糊伪影，不仅看整体亮度。原文件没有标明每张图的训练视角数量与测试帧编号，正式论文前需要补全对应记录。')
        src=d.qual.slides[idx]
        pics=[(i,sh) for i,sh in enumerate(src.shapes) if sh.shape_type==13]
        for col,t in enumerate(['3DGS','FastGS','DropGaussian','Ours','GT']):
            x=.50+col*2.48
            pill(s,t,x,1.0,2.32,BLUE if col!=3 else GREEN,LIGHT if col!=3 else GLIGHT,17)
        rowh=1.54 if idx==0 else 1.47
        for row in range(3):
            for col in range(5):
                i,sh=pics[row*5+col]
                x=.50+col*2.48; y=1.57+row*(rowh+.08)
                # Preserve the source image and exact crop; no recomputation of ROI.
                ids=[i]
                if idx==1:
                    for k,other in enumerate(src.shapes):
                        if other.shape_type==1 and other.width<Inches(1.2) and sh.left<=other.left<=sh.left+sh.width and sh.top-Inches(.04)<=other.top<sh.top+sh.height:
                            ids.append(k)
                ratio=min(2.32/(sh.width/Inches(1)),rowh/(sh.height/Inches(1)))
                ww=sh.width/Inches(1)*ratio; hh=sh.height/Inches(1)*ratio
                transplant(src,s,ids,(sh.left/Inches(1),sh.top/Inches(1),sh.width/Inches(1),sh.height/Inches(1)),(x+(2.32-ww)/2,y,ww,hh),'Original qualitative panel')
        takeaway(s,conclusion,6.63)

    # 16 — latest CSV is authoritative; never recompute using older outputs.
    s=d.slide('模块消融：Mip-NeRF360 递进配置',1,notes='这是用户在另一服务器重新运行后更新的消融表，使用12和24视图均值，不能与主对比批次的数值混算。GCI相对本表基线提升0.42dB，EGD在GCI基础上再提升0.12dB。DPP使高斯数量由0.889M降至0.539M，PSNR仅变化负0.02dB。这个表展示条件贡献和质量规模权衡，不足以单独证明增密保护机制本身有效，还需要同剪枝规则的保护开关对照。')
    pill(s,'消融实验批次 · 12 / 24 views 等权均值',.6,1.13,8.1)
    keys=['psnr','ssim','lpips','gaussians_m']
    rows=[['配置','PSNR ↑','SSIM ↑','LPIPS ↓','N_GS (M) ↓']]+[[r['configuration']]+[r[k] for k in keys] for r in ABL]
    editable_table(s,rows,.6,1.88,12.1,2.8,[4.1,2.,2.,2.,2.],21,best_cells(ABL,keys),white_only=True)
    for x,t,b,c,f in [(.6,'加入 GCI','PSNR +0.42 dB',BLUE,LIGHT),(4.77,'继续加入 EGD','PSNR +0.12 dB',PURPLE,PLIGHT),(8.94,'继续加入 DPP','高斯数量 −39.4%',GREEN,GLIGHT)]:
        box(s,x,5.08,3.79,1.03,f)
        text(s,t,x+.15,5.18,3.49,.33,18,c,True)
        text(s,b,x+.15,5.63,3.49,.36,21,c,True)
    takeaway(s,'每列最优加粗；GCI / EGD 主要改善质量，DPP 进一步压缩表示规模。')

    # 17
    s=d.slide('DPP 的作用：质量接近，表示规模更小',1,notes='从同一张消融表看，DPP相对GCI加EGD减少约39.4%的最终高斯数量。PSNR由22.35变为22.33，SSIM下降0.003，LPIPS由0.266改善到0.264。这表明当前结果存在较好的质量规模权衡，但没有测FPS或时间就不能宣称实现加速，也不能把规模减少全部归因于保护部分。保护开关对照是下一步的重要实验。')
    text(s,'最终高斯数量（百万，越低越小）',.65,1.19,7.05,.48,23,NAVY,True)
    mx=1.0
    for i,(label,v,c) in enumerate([('Baseline',.875,'A6B5C8'),('GCI',.936,BLUE),('GCI + EGD',.889,PURPLE),('Full',.539,GREEN)]):
        y=2.05+i*.85
        text(s,label,.65,y+.06,2.1,.40,19,c,True)
        box(s,2.82,y,4.2*v/mx,.51,c,radius=False)
        text(s,f'{v:.3f}',2.94+4.2*v/mx,y+.01,.9,.43,19,c,True)
    box(s,8.20,1.25,4.55,4.55,GLIGHT)
    text(s,'DPP 相对 GCI + EGD',8.47,1.53,4.01,.48,22,GREEN,True)
    text(s,'−39.4%',8.47,2.19,4.01,.84,46,GREEN,True)
    text(s,'最终高斯数量',8.47,3.05,4.01,.45,19,GREEN)
    text(s,'PSNR    −0.02 dB\nSSIM    −0.003\nLPIPS   −0.002',8.47,3.75,4.01,1.4,22,INK)
    takeaway(s,'规模减少 ≠ 已证明加速；训练总耗时、峰值显存和渲染 FPS 仍需独立测量。',color=GREEN,fill=GLIGHT)

    # 18
    s=d.slide('阶段性成果：形成从方法到评测的研究闭环',1,notes='阶段性成果包括三个设计点的实现、三类数据集对比、两类真实数据定性展示，以及Mip-NeRF360递进消融。相对DropGaussian，LLFF平均PSNR提高0.43dB，Mip-NeRF360约0.62dB；这两个均值都是各自输入视角设置等权统计，不混入Blender，也不混入消融批次。已有论文方法说明和流程图不代表论文已经发表。')
    card(s,'LLFF 主对比','+0.43 dB','3 / 6 / 9 views 等权平均',.6,1.22,3.8,1.7)
    card(s,'Mip-NeRF360 主对比','约 +0.62 dB','12 / 24 views 等权平均',4.77,1.22,3.8,1.7)
    card(s,'DPP 递进消融','−39.4%','相对 GCI + EGD 的高斯数量',8.94,1.22,3.8,1.7,GREEN,GLIGHT)
    rows=[['层面','已形成的阶段性产出'],['方法','GCI 初始化、EGD 增密门控、DPP 事件级保护剪枝'],['实验','3 类数据集定量对比；2 类数据集定性图；Mip-NeRF360 消融'],['材料','真实 fern 素材流程图、可编辑结果图、表格与方法说明']]
    editable_table(s,rows,.6,3.38,12.1,2.51,[1.7,10.4],20)
    takeaway(s,'阶段结论：真实场景质量改善具有一致趋势，密度压缩表现出可量化的质量—规模权衡。')

    # 19
    s=d.slide('存在的问题：还需要补齐哪些证据',2,notes='存在问题分为四类。第一，当前递进消融只覆盖Mip-NeRF360，不足以证明跨数据集稳定性。第二，GCI增加点数与筛选策略的作用需要等点数比较；DPP本身的效果与保护机制的作用要分开验证。第三，Blender的PSNR和LPIPS没有优于基线，说明方法存在场景适用边界。第四，尚无统一硬件上的时间、显存和FPS测量，不能将点数减少直接写成加速。')
    problems=[(.6,1.28,'01','消融覆盖有限','当前递进消融仅覆盖 Mip-NeRF360。\n需补充其他数据集与分场景结果。',BLUE,LIGHT),
              (6.9,1.28,'02','作用来源需进一步拆分','等点数比较筛选策略；固定候选规则，\n对比 DPP 保护开启与关闭。',PURPLE,PLIGHT),
              (.6,3.72,'03','场景适用边界','Blender 各指标改善不一致。\n需结合初始化和局部失败案例分析。',ORANGE,OLIGHT),
              (6.9,3.72,'04','效率与可复现性','补充时间 / 显存 / FPS 实测；\n归档远程日志、配置及逐场景结果。',GREEN,GLIGHT)]
    for x,y,n,t,b,c,f in problems:
        box(s,x,y,5.82,2.1,f)
        circle(s,x+.18,y+.20,.46,n,c,size=15)
        text(s,t,x+.83,y+.18,4.71,.48,23,c,True)
        text(s,b,x+.24,y+.95,5.34,.86,19)
    takeaway(s,'已有实验支持阶段性判断；尚未完成的验证不作为既定结论。')

    # 20
    s=d.slide('后续研究计划：先完善论证，再推进效率优化',2,notes='计划按相对阶段安排，避免沿用开题中过时日期。第一阶段整理实验协议与远程日志，补做等点数和保护开关对照。第二阶段补充跨场景消融、失败案例、收敛曲线及统一硬件开销。第三阶段完善论文图表与章节。在这些证据闭环后，才探索贡献统计和重复渲染的CUDA复用；其优先级低于核心实验，且不预先承诺性能收益。')
    stages=[(.6,'阶段一','关键对照与数据核查',['coverage / balanced / concat 等点数比较','固定候选评分，保护 ON / OFF','核对拆分、分辨率、迭代与远程日志'],BLUE,LIGHT),
            (4.82,'阶段二','适用范围与代价评估',['补充跨数据集 / 分场景消融','收敛曲线、耗时、显存、FPS','统一测试帧与 ROI，整理失败案例'],PURPLE,PLIGHT),
            (9.04,'阶段三','论文完善与效率探索',['完善方法、实验和局限性章节','统一图表与讲稿，完成修改','证据闭环后探索 CUDA 统计复用'],GREEN,GLIGHT)]
    for x,l,t,items,c,f in stages:
        box(s,x,1.42,3.7,4.69,f)
        pill(s,l,x+.17,1.65,1.28,c,WHITE,16)
        text(s,t,x+.19,2.32,3.32,.87,24,c,True)
        for j,item in enumerate(items):
            text(s,'• '+item,x+.19,3.44+j*.75,3.32,.64,17)
    takeaway(s,'优先级：实验论证完整性 → 适用范围与效率评测 → 论文定稿；CUDA 作为后续探索。')

    # 21
    s=d.slide('总结：围绕几何覆盖、有效细化与表示压缩',2,notes='总结来看，本研究不是单纯引入一个预训练网络，而是围绕几何覆盖、增密依据和晚期删除的协调建立完整流程。GCI回答补哪里，EGD回答哪里有多视角支持值得细化，DPP回答如何删除候选又不立即撤销本轮细化。当前真实场景对比和Mip-NeRF360递进消融提供阶段性证据，后续以匹配对照和效率评测补全论证。')
    for y,abbr,t,b,c,f in [(1.4,'GCI','几何互补：补哪里？','保留原有结构，以深度支持和覆盖需求选择 MVS 补充点。',BLUE,LIGHT),
                         (2.97,'EGD','误差引导：细化哪里？','将跨视角归一化贡献证据与梯度、尺寸条件共同用于增密。',PURPLE,PLIGHT),
                         (4.54,'DPP','增密保护：如何协调删除？','在晚期删除候选中排除本轮实际增密谱系，控制表示规模。',GREEN,GLIGHT)]:
        box(s,.6,y,12.1,1.23,f)
        text(s,abbr,.84,y+.30,1.45,.56,30,c,True)
        text(s,t,2.5,y+.13,9.8,.47,24,c,True)
        text(s,b,2.5,y+.72,9.8,.38,19)
    takeaway(s,'下一步聚焦关键机制对照、跨场景验证和实际计算代价，完成学位论文论证闭环。')
    d.cover(thanks=True)

    # Appendix A: the full user-provided editable figure.
    s=d.slide('附录 A：完整方法流程图（可编辑）',2,notes='完整流程图由原始PPT中的301个对象迁移而来，保留图片、文字、连线和局部示意，不是整页截图。若需要详细讨论保护集合，可以放大DPP子图。',appendix=True)
    transplant(d.pipeline.slides[0],s,rect=(0,0,32,18),dest=(1.42,1.04,10.49,5.90),name='Complete native editable research pipeline')

    # Appendix B: full LLFF table, including reported NeRF literature values.
    s=d.slide('附录 B：LLFF 完整对比',1,notes='NeRF类数值保留自用户提供的DropGaussian论文表格；3DGS类来自用户实验表。两种来源不混同为全部重新运行。正式论文需要确认相同数据划分、分辨率和评估口径。',appendix=True)
    keys=[f'{m}_{v}' for v in (3,6,9) for m in ('psnr','ssim','lpips')]
    rows=[['方法']+['PSNR ↑','SSIM ↑','LPIPS ↓']*3]+table_data(LLFF,keys)
    for x,label in [(2.93,'3 views'),(6.14,'6 views'),(9.35,'9 views')]:pill(s,label,x,1.00,3.07,size=15)
    editable_table(s,rows,.6,1.53,12.1,4.96,[2.47]+[1.07]*9,14.6,best_cells(LLFF,keys),[10])
    text(s,'NeRF：文献表格；3DGS 类：实验表。缺失数据以 — 表示。',.63,6.68,12,.32,14,GRAY)

    # Appendix C
    s=d.slide('附录 C：Blender 完整对比',1,notes='完整表来自当前blender_comparison.csv。NeRF类为用户声明在另一服务器运行的结果，当前没有远程原始日志可独立核验；其他3DGS类来自用户实验表。保留当前值，未修改或推测任何实验数据。',appendix=True)
    rows=[['方法','PSNR ↑','SSIM ↑','LPIPS ↓']]+table_data(BLENDER,['psnr','ssim','lpips'])
    editable_table(s,rows,1.2,1.13,10.9,5.4,[3.7,2.4,2.4,2.4],19,best_cells(BLENDER,['psnr','ssim','lpips']),[10])
    text(s,'来源：当前实验 CSV；NeRF 为用户提供的远程复现实验指标。',1.23,6.69,10.8,.30,13,GRAY)

    # Appendix D — reproducibility and attribution beyond the main talk.
    s=d.slide('附录 D：方法边界与数据来源',2,notes='本页用于答辩追问。主对比和消融是不同批次，不强行对齐基线；MVS网络采用现成预训练模型，创新在利用规则；DPP候选评分来自现有FastGS适配，新增点是事件级增密保护。完整源文件路径与SHA256保存在随附manifest，未篡改源CSV、原PPT或科学图像。',appendix=True)
    entries=[('MVSAnywhere','冻结预训练几何先验；不与高斯模型联合训练。'),('基础优化','保留 DropGaussian 的优化与 Dropout；不是重新提出基础渲染器。'),('EGD / DPP','EGD 为归一化贡献门控；DPP 候选评分沿用 FastGS 适配，新增事件级保护协调。'),('数据批次','主对比与远程重跑消融分别统计；不跨表计算模块增益。'),('素材与来源','结果由当前 CSV 读取；流程图和定性图来自用户原 PPT；源文件未覆盖。')]
    for i,(t,b) in enumerate(entries):
        y=1.18+i*1.04
        box(s,.6,y,12.1,.88,LIGHT if i%2==0 else 'F8FAFD')
        text(s,t,.81,y+.2,2.35,.42,20,BLUE,True)
        text(s,b,3.28,y+.14,9.15,.64,18,INK)

    d.prs.core_properties.title='稀疏视角条件下的3D高斯泼溅重建方法研究—中期答辩'
    d.prs.core_properties.author='吴晓涵'
    d.prs.core_properties.subject='几何互补初始化与多视角密度控制'
    d.prs.core_properties.comments='Generated from the user-provided native proposal template, actual result assets, and current CSV files. Main talk: 22 slides; backup: 4 slides.'
    target=OUT/(NAME+'.pptx')
    d.prs.save(target)
    sources=[TEMPLATE,REFERENCE,PIPELINE,QUAL,LLFF_PATH,MIP_PATH,BLENDER_PATH,ABLATION_PATH,ROOT/'article/method_innovations_zh.md']
    manifest={
        'output':str(target.relative_to(ROOT)), 'slides':len(d.prs.slides),'main_slides':22,'backup_slides':4,
        'font':FONT,'sources':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
        'data_notes':[
            'Comparison and remote progressive ablation are separate batches. No source values were modified.',
            'User reports updated ablation and Blender NeRF measurements from another server; raw remote logs not independently verified.',
            'Blender main protocol skips GCI/MVS and uses original random initialization.',
            'Existing qualitative PPT has no per-image view-count/test-frame metadata. Preserve originals without inventing this metadata.',
            'Ablation is progressive and does not independently isolate DPP protection or equal-point-count GCI selection.',
        ],
        'slide_outline':d.items,
    }
    (OUT/'midterm_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    speech=[]
    for i,it in enumerate(d.items,1):
        speech.append(f"第 {i:02d} 页｜{it['title']}"+('（备用）' if it['appendix'] else '')+'\n'+it['notes'])
    (OUT/'逐页讲稿.txt').write_text('\n\n'.join(speech)+'\n',encoding='utf-8')
    print(json.dumps({'pptx':str(target),'slides':len(d.prs.slides)},ensure_ascii=False))


if __name__=='__main__':
    main()
