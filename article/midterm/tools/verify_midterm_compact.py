#!/usr/bin/env python3
"""Verify the compact deck and build a 15-slide contact sheet."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'article/midterm/15页精简版'


def main():
    visual='--visual' in sys.argv
    p=OUT/('吴晓涵_硕士学位论文中期答辩_15页版_图文版.pptx' if visual else '吴晓涵_硕士学位论文中期答辩_15页版.pptx')
    prs=Presentation(p)
    m=json.loads((OUT/('manifest_visual.json' if visual else 'manifest.json')).read_text())
    assert len(prs.slides)==15
    with ZipFile(p) as z:
        assert z.testzip() is None
        assert not any(v>1 for v in Counter(z.namelist()).values())
    for entry in m['sources']:
        assert hashlib.sha256((ROOT/entry['path']).read_bytes()).hexdigest()==entry['sha256'],entry['path']
    for i,s in enumerate(prs.slides,1):
        assert s.notes_slide.notes_text_frame.text
        assert not any(sh.has_text_frame and ('附录' in sh.text or sh.text.startswith('硕士学位论文中期考核')) for sh in s.shapes)
        ids=[n.get('id') for n in s._element.iter() if n.tag.endswith('}cNvPr')]
        assert len(ids)==len(set(ids)),i
        for n in s._element.iter():
            if n.tag.endswith('}stCxn') or n.tag.endswith('}endCxn'):assert n.get('id') in ids,i
        for sh in s.shapes:
            if sh.has_text_frame and sh.text:
                assert sh.left>=0 and sh.top>=0,(i,sh.text)
                assert sh.left+sh.width<=prs.slide_width,(i,sh.text)
                assert sh.top+sh.height<=prs.slide_height,(i,sh.text)
    for l in prs.slide_layouts:
        assert not any(sh.shape_type==9 and sh.width>Inches(8) and sh.height<Inches(.08) for sh in l.shapes)
    groups=[sh for sh in prs.slides[2].shapes if sh.shape_type==6]
    assert len(groups)==1 and len(groups[0].shapes)==301
    for page,key in m['pdf_table_pages'].items():
        data=(OUT/'assets'/f'{key}.png').read_bytes()
        assert any(sh.shape_type==13 and sh.image.blob==data for sh in prs.slides[int(page)-1].shapes),(page,key)
    formula_counts={}
    for page,count in [(4,1),(5,2),(6,1)]:
        formulas=[sh for sh in prs.slides[page-1].shapes if sh.name.startswith('Equation: ')]
        assert len(formulas)==count,(page,len(formulas))
        formula_counts[page]=len(formulas)
        page_text='\n'.join(sh.text for sh in prs.slides[page-1].shapes if sh.has_text_frame)
        assert '动机' in page_text and '关键区别' in page_text,page
        assert 'Survive' not in page_text and 'MinMax' not in page_text,page
    for page,digest in m.get('unchanged_slide_xml',{}).items():
        assert hashlib.sha256(prs.slides[int(page)-1]._element.xml.encode()).hexdigest()==digest,page
    focused=OUT/m.get('focused_pptx','核心方法_三页讲解版.pptx')
    if focused.exists():assert len(Presentation(focused).slides)==3
    task_text=''.join(sh.text for sh in prs.slides[1].shapes if sh.has_text_frame)
    assert '观测约束不足的逆问题' in task_text
    previews=sorted(Path('/tmp/midterm-input-previews').glob('visual-*.png' if visual else 'compact-*.png'))
    if len(previews)==15:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
        canvas=Image.new('RGB',(1500,1550),'#e8edf4')
        draw=ImageDraw.Draw(canvas)
        for i,png in enumerate(previews):
            im=Image.open(png).convert('RGB'); im.thumbnail((480,270))
            x=10+(i%3)*500;y=10+(i//3)*309
            canvas.paste(im,(x,y)); draw.text((x+4,y+273),f'{i+1:02d}',font=font,fill='#082b66')
        canvas.save(OUT/('15页图文版总览.png' if visual else '15页总览.png'))
    result={'slides':15,'appendix':False,'sources_unchanged':True,'full_pipeline_objects':301,
            'four_pdf_tables_embedded_exactly':True,'all_notes_present':True,
            'footer_text_removed':True,'header_and_footer_rules_removed':True,
            'zip_and_connector_checks_passed':True,'preview_pages':len(previews)}
    result['academic_formula_counts']=formula_counts
    result['method_explanation_style']=m['method_explanation_style']
    if visual:
        counts={}
        for page in [4,5,6]:
            images=[sh for sh in prs.slides[page-1].shapes if sh.name.startswith('Scientific image: ')]
            assert len(images)>=4,(page,len(images))
            counts[page]=len(images)
        for item in m['scientific_images']:
            assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
        item=m['previous_deck_preserved']
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256']
        result['scientific_image_counts']=counts
        result['previous_deck_preserved']=True
    result['unchanged_pages_verified']=len(m.get('unchanged_slide_xml',{}))
    result['academic_task_paragraph_present']=True
    (OUT/('verification_visual.json' if visual else 'verification.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
