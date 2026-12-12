#!/usr/bin/env python3
"""15-slide revision: full native pipeline, PDF table images, no appendix/footer."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import build_midterm as b
import enrich_midterm_slides

ROOT = b.ROOT
OUT = ROOT / 'article/midterm/15页精简版'
ASSETS = OUT / 'assets'
SOURCE = ROOT / 'article/midterm/吴晓涵_硕士学位论文中期答辩.pptx'
NAME = '吴晓涵_硕士学位论文中期答辩_15页版'
PDFS = {
    'llff': b.TABLES/'LLFF/llff_comparison.pdf',
    'mipnerf': b.TABLES/'mipnerf/mipnerf_comparison.pdf',
    'blender': b.TABLES/'blender/blender_comparison.pdf',
    'ablation': b.TABLES/'ablation/ablation_mipnerf360_mean_progressive.pdf',
}


def remove(shape):
    shape._element.getparent().remove(shape._element)


def clear(slide, title, page):
    for shape in list(slide.shapes):
        remove(shape)
    header(slide, title, page)


def header(slide, title, page):
    b.text(slide,title,1.94,.17,10.95,.48,25,b.NAVY,True)
    b.text(slide,f'{page:02d}',12.40,7.13,.48,.28,12,b.BLUE,True,PP_ALIGN.RIGHT)


def keep_in_order(prs, indices):
    slides=list(prs.slides._sldIdLst)
    for idx,sid in enumerate(slides):
        if idx not in indices:
            prs.part.drop_rel(sid.rId)
        prs.slides._sldIdLst.remove(sid)
    for idx in indices:
        prs.slides._sldIdLst.append(slides[idx])


def strip_chrome(prs):
    # Remove the long header rule in the layout; logo artwork stays intact.
    for layout in prs.slide_layouts:
        for shape in list(layout.shapes):
            if shape.shape_type==9 and shape.width>Inches(8) and shape.height<Inches(.08):
                remove(shape)
    for page,slide in enumerate(prs.slides,1):
        for shape in list(slide.shapes):
            if shape.shape_type==9 and shape.width>Inches(8) and shape.top>Inches(7):
                remove(shape)
            elif shape.has_text_frame:
                if shape.text.startswith('硕士学位论文中期考核'):
                    remove(shape)
                elif shape.text.isdigit() and shape.top>Inches(7):
                    remove(shape)
        if page not in (1,15):
            b.text(slide,f'{page:02d}',12.40,7.13,.48,.28,12,b.BLUE,True,PP_ALIGN.RIGHT)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text=s


def main():
    ASSETS.mkdir(parents=True,exist_ok=True)
    for key,path in PDFS.items():
        # Rasterize the actual published table PDF unchanged, including caption.
        subprocess.run(['pdftoppm','-f','1','-singlefile','-r','240','-png',str(path),str(ASSETS/key)],check=True)
    prs=Presentation(SOURCE)
    # 15 formal slides, including all result groups previously in the appendix.
    keep_in_order(prs,[0,2,22,5,6,7,9,10,11,12,13,14,15,18,21])
    strip_chrome(prs)

    # Page 3 is the complete source slide, not a crop or re-created overview.
    s=prs.slides[2]
    clear(s,'整体方法：几何互补初始化与多视角密度控制',3)
    source=Presentation(b.PIPELINE)
    group=b.transplant(source.slides[0],s,rect=(0,0,32,18),dest=(.90,.90,11.52,6.48),
                       name='Complete original pipeline — 301 editable objects')
    assert len(group.shapes)==len(source.slides[0].shapes)==301
    notes(s,'本页完整迁入原流程图的全部对象，只添加学院标识与标题，没有拆分流程图。图中包括几何互补初始化、EGD增密和DPP剪枝。MVSAnywhere是冻结预训练先验，先保留基础重建点，再按深度支持与投影覆盖选择补充点。训练中EGD周期执行，DPP仅在预定晚期事件执行；保护仅作用于同轮实际增密并经原生清理后存活的谱系。后面三页分别解释三个设计点。')

    # Page 7 consolidates research progress and the experiment scope.
    s=prs.slides[6]
    clear(s,'研究进展与实验设置',7)
    for x,title,desc,c,f in [(.6,'方法实现','GCI + EGD + DPP\n训练、渲染与评估流程',b.BLUE,b.LIGHT),
                            (4.77,'对比实验','LLFF / Mip-NeRF360 / Blender\n定量指标与真实定性图',b.PURPLE,b.PLIGHT),
                            (8.94,'模块分析','Mip-NeRF360 递进消融\n质量 + 最终高斯数量',b.GREEN,b.GLIGHT)]:
        b.box(s,x,1.22,3.79,1.67,f)
        b.text(s,title,x+.18,1.41,3.43,.43,23,c,True)
        b.text(s,desc,x+.18,2.05,3.43,.72,17,b.INK)
    rows=[['实验对象','视角设置 / 当前范围','评价指标'],
          ['LLFF','3 / 6 / 9 views','PSNR ↑ / SSIM ↑ / LPIPS ↓'],
          ['Mip-NeRF360','12 / 24 views','PSNR ↑ / SSIM ↑ / LPIPS ↓'],
          ['Blender','合成场景对比','PSNR ↑ / SSIM ↑ / LPIPS ↓'],
          ['Mip-NeRF360 消融','12 / 24 views 等权均值','质量指标 + 最终 N_GS']]
    b.editable_table(s,rows,.6,3.33,12.1,2.66,[2.6,5.0,4.5],18)
    b.text(s,'当前主脚本：真实场景采用几何互补；Blender 默认 8 views、10,000 个随机点，不启用 MVS。',.65,6.31,12,.67,17,b.BLUE)
    notes(s,'已完成三个设计点以及训练、渲染、评估和结果汇总流程。本次正式汇报对比覆盖LLFF、Mip-NeRF360、Blender；消融只展示Mip-NeRF360的12/24视图均值。主对比与用户另一服务器重跑的消融属于不同批次，不跨表计算提升。Blender的8视图与10000随机点是当前主脚本默认配置，对应历史/远程运行仍需按日志归档核对。')

    # Pages 8–10 use high-resolution PDF images, including all NeRF rows.
    s=prs.slides[7]
    clear(s,'定量对比：LLFF',8)
    b.image_fit(s,ASSETS/'llff.png',.32,1.02,12.65,4.35)
    for x,label,value,desc in [(.6,'3 views','+0.90 dB','21.35 vs. 20.45'),(4.77,'6 views','+0.27 dB','24.95 vs. 24.68'),(8.94,'9 views','+0.12 dB','26.21 vs. 26.09')]:
        b.card(s,label,value,desc,x,5.46,3.79,1.55)
    notes(s,'表格为现有LLFF对比PDF的高清渲染图，完整保留NeRF与3DGS类方法。NeRF行来自用户提供的DropGaussian论文表格，3DGS行来自用户实验，不称为所有方法均重新运行。相对DropGaussian，3/6/9视图PSNR提高0.90/0.27/0.12dB，SSIM与LPIPS也改善。下方数值卡片均相对DropGaussian，不是统计显著性结论。')

    s=prs.slides[8]
    clear(s,'定量对比：Mip-NeRF360',9)
    b.image_fit(s,ASSETS/'mipnerf.png',.38,1.13,12.58,4.03)
    b.card(s,'12 views','+0.76 dB','LPIPS：0.368 → 0.329',.6,5.40,3.79,1.60)
    b.card(s,'24 views','+0.47 dB','LPIPS：0.228 → 0.198',4.77,5.40,3.79,1.60)
    b.card(s,'两种设置等权均值','约 +0.62 dB','相对主对比 DropGaussian',8.94,5.40,3.79,1.60)
    notes(s,'直接使用当前Mip-NeRF360对比PDF图。完整方法在12/24视图下的PSNR为20.25/24.40dB，较DropGaussian提高0.76/0.47dB，SSIM与LPIPS也改善。两种视角等权平均提升0.615dB，约0.62dB。此处的主对比批次与后面的最新消融批次不相同，不混算基线和模块增益。')

    s=prs.slides[9]
    clear(s,'定量对比：Blender',10)
    b.image_fit(s,ASSETS/'blender.png',.42,1.10,8.82,5.65)
    b.box(s,9.60,1.59,3.18,4.89,b.OLIGHT)
    b.text(s,'相对 DropGaussian',9.78,1.84,2.82,.75,21,b.ORANGE,True)
    for y,t,val,c in [(2.91,'PSNR','−0.12 dB',b.GRAY),(3.98,'SSIM','+0.007',b.GREEN),(5.05,'LPIPS','+0.001',b.GRAY)]:
        b.text(s,t,9.8,y,2.78,.35,18,c,True)
        b.text(s,val,9.8,y+.40,2.78,.51,27,c,True)
    notes(s,'本页完整包含当前Blender对比PDF中的NeRF与3DGS方法。NeRF数值采用用户声明的另一服务器复现实验指标，不当作文献原值；远程原始日志尚未独立核验。当前主脚本的Blender不启用GCI/MVS，使用原始随机初始化。SSIM提高0.007，PSNR下降0.12dB，LPIPS增加0.001，体现指标权衡，不声称所有指标均优于基线。')

    # No stale appendix references remain in the carried-over qualitative notes.
    for idx,dataset in [(10,'LLFF'),(11,'Mip-NeRF360')]:
        notes(prs.slides[idx],f'直接使用原定性结果PPT中的{dataset}渲染图及对应ROI标记，列顺序为3DGS、FastGS、DropGaussian、Ours、GT。图像未重新生成或美化。沿同一行比较纹理、边缘与伪影；源PPT没有逐图视角数和测试帧编号，不自行补造，论文定稿前应补齐对应记录。')

    # Page 13: the newly updated mean ablation PDF, not older local data.
    s=prs.slides[12]
    clear(s,'消融实验：Mip-NeRF360',13)
    b.pill(s,'12 / 24 views 等权均值 · 递进消融',.60,1.03,8.20)
    b.image_fit(s,ASSETS/'ablation.png',.35,1.67,12.63,3.40)
    for x,t,v,c,f in [(.6,'加入 GCI','PSNR +0.42 dB',b.BLUE,b.LIGHT),(4.77,'继续加入 EGD','PSNR +0.12 dB',b.PURPLE,b.PLIGHT),(8.94,'继续加入 DPP','高斯数量 −39.4%',b.GREEN,b.GLIGHT)]:
        b.box(s,x,5.23,3.79,1.01,f)
        b.text(s,t,x+.16,5.36,3.47,.32,18,c,True)
        b.text(s,v,x+.16,5.79,3.47,.36,22,c,True)
    b.takeaway(s,'DPP：PSNR 变化 −0.02 dB，LPIPS 降低 0.002；体现质量与表示规模的权衡。',y=6.52,color=b.GREEN,fill=b.GLIGHT)
    notes(s,'该表直接来自最新消融均值PDF，与用户更新的CSV一致。相对本表基线，GCI提高0.42dB；再加EGD提高0.12dB。加入DPP后最终高斯数由0.889M降至0.539M，约减少39.4%；PSNR变化负0.02dB，SSIM变化负0.003，LPIPS改善0.002。主对比和消融批次不同，因此不跨表算提升。该递进表支持条件贡献及质量规模权衡，保护开关的独立贡献仍需单独对照；点数减少不等同于已证明FPS提升。')

    # Expand academic principles on pages 2/4/5/6; simplify page 14.
    enrich_midterm_slides.enrich(prs,ASSETS,clear,notes)

    # Preserve the original cover and closing slide; no appendix exists.
    notes(prs.slides[0],'各位老师好，我的题目是稀疏视角条件下的3D高斯泼溅重建方法研究。本次用15页汇报研究内容、研究进展与阶段性结果，以及存在问题和后续计划。')
    notes(prs.slides[14],'以上是目前的研究进展，后续将重点补全机制对照和效率评测，完成论文相关章节的修改。感谢各位老师，恳请批评指正。')
    prs.core_properties.title='稀疏视角条件下的3D高斯泼溅重建方法研究—中期答辩（15页版）'
    prs.core_properties.comments='15 formal slides, no appendix. Full source pipeline is native editable artwork; quantitative tables are images rendered directly from the supplied PDFs.'
    target=OUT/(NAME+'.pptx')
    prs.save(target)

    # Also provide the complete original figure with the requested header alone.
    one=Presentation(target)
    keep_in_order(one,[2])
    for shape in list(one.slides[0].shapes):
        if shape.has_text_frame and shape.text=='03' and shape.top>Inches(7):remove(shape)
    one.core_properties.title='完整流程图（带学院抬头）'
    one.core_properties.comments='Single-slide full original pipeline with institution header; native editable shapes retained.'
    one.save(OUT/'完整流程图_带抬头.pptx')

    source_paths=[SOURCE,b.PIPELINE,b.QUAL,b.TEMPLATE,b.REFERENCE,*PDFS.values(),b.LLFF_PATH,b.MIP_PATH,b.BLENDER_PATH,b.ABLATION_PATH,ROOT/'article/method_innovations_zh.md']
    titles=[]
    for i,slide in enumerate(prs.slides,1):
        title='封面' if i==1 else '致谢' if i==15 else next(sh.text for sh in slide.shapes if sh.has_text_frame and sh.top<Inches(.7) and sh.text)
        titles.append({'page':i,'title':title,'notes':slide.notes_slide.notes_text_frame.text})
    manifest={'output':str(target.relative_to(ROOT)),'slides':15,'appendix':False,
              'full_pipeline_page':3,'full_pipeline_native_objects':301,
              'pdf_table_pages':{'8':'llff','9':'mipnerf','10':'blender','13':'ablation'},
              'footer_text':False,'footer_rule':False,'header_rule':False,
              'academic_revision_pages':[2,4,5,6,14],
              'method_explanation_style':'reference_horizontal_flow_with_key_equations',
              'method_equations':{4:['gci_union'],5:['egd_ratio_simple','egd_vote_simple'],6:['dpp_difference']},
              'sources':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in source_paths],
              'slide_outline':titles}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'逐页讲稿_15页版.txt').write_text('\n\n'.join(f"第 {item['page']:02d} 页｜{item['title']}\n{item['notes']}" for item in titles)+'\n',encoding='utf-8')
    print(json.dumps({'pptx':str(target),'slides':15,'appendix':False},ensure_ascii=False))


if __name__=='__main__':main()
