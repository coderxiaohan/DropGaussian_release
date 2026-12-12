#!/usr/bin/env python3
"""Revise only the three method slides, preserving every other slide's XML."""
import hashlib
import json

from pptx import Presentation
from pptx.util import Inches

import build_midterm_compact as c
import enrich_midterm_slides as methods


def fingerprint(slide):
    return hashlib.sha256(slide._element.xml.encode()).hexdigest()


def main():
    target=c.OUT/(c.NAME+'.pptx')
    prs=Presentation(target)
    unchanged={str(i+1):fingerprint(s) for i,s in enumerate(prs.slides) if i not in (3,4,5)}
    for i,fn in [(3,methods.gci),(4,methods.egd),(5,methods.dpp)]:
        fn(prs.slides[i],c.ASSETS,c.clear,c.notes)
    prs.save(target)
    restored=Presentation(target)
    for page,digest in unchanged.items():
        assert fingerprint(restored.slides[int(page)-1])==digest,page
    focused=Presentation(target)
    c.keep_in_order(focused,[3,4,5])
    focused.core_properties.title='GCI、EGD、DPP 核心方法：动机与算法思想'
    focused.save(c.OUT/'核心方法_三页讲解版.pptx')
    manifest=json.loads((c.OUT/'manifest.json').read_text())
    manifest.pop('equations_source',None)
    manifest['method_explanation_style']='reference_horizontal_flow_with_key_equations'
    manifest['method_equations']={4:['gci_union'],5:['egd_ratio_simple','egd_vote_simple'],6:['dpp_difference']}
    manifest['latest_revision_pages']=[4,5,6]
    manifest['unchanged_slide_xml']=unchanged
    titles=[]
    for i,s in enumerate(restored.slides,1):
        title='封面' if i==1 else '致谢' if i==15 else next(sh.text for sh in s.shapes if sh.has_text_frame and sh.top<Inches(.7) and sh.text)
        titles.append({'page':i,'title':title,'notes':s.notes_slide.notes_text_frame.text})
    manifest['slide_outline']=titles
    (c.OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (c.OUT/'逐页讲稿_15页版.txt').write_text('\n\n'.join(f"第 {item['page']:02d} 页｜{item['title']}\n{item['notes']}" for item in titles)+'\n')
    print(json.dumps({'pptx':str(target),'revised_pages':[4,5,6],'unchanged_pages':len(unchanged),'focused_slides':3},ensure_ascii=False))


if __name__=='__main__':main()
