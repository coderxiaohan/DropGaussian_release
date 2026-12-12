#!/usr/bin/env python3
"""Create a separate illustrated revision; never overwrite the text-first deck."""
import hashlib
import json
from copy import deepcopy

from pptx import Presentation
from pptx.util import Inches

import build_midterm_compact as c
import method_visual_layout as methods
from revise_midterm_methods import fingerprint


def main():
    source=c.OUT/(c.NAME+'.pptx')
    target=c.OUT/(c.NAME+'_图文版.pptx')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    prs=Presentation(source)
    unchanged={str(i+1):fingerprint(s) for i,s in enumerate(prs.slides) if i not in (3,4,5)}
    for i,fn in [(3,methods.gci),(4,methods.egd),(5,methods.dpp)]:
        fn(prs.slides[i],c.ASSETS,c.clear,c.notes)
    prs.save(target)
    restored=Presentation(target)
    for page,digest in unchanged.items():assert fingerprint(restored.slides[int(page)-1])==digest,page
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash
    focused=Presentation(target)
    c.keep_in_order(focused,[3,4,5])
    focused.core_properties.title='GCI、EGD、DPP：真实图像、算法思想与关键判据'
    focused.save(c.OUT/'核心方法_三页图文版.pptx')
    manifest=deepcopy(json.loads((c.OUT/'manifest.json').read_text()))
    manifest.update(output=str(target.relative_to(c.ROOT)),
                    focused_pptx='核心方法_三页图文版.pptx',
                    method_explanation_style=methods.STYLE,
                    method_equations=methods.FORMULAS,
                    latest_revision_pages=[4,5,6],unchanged_slide_xml=unchanged,
                    previous_deck_preserved={'path':str(source.relative_to(c.ROOT)),'sha256':source_hash})
    manifest['scientific_images']=[{'path':p,'sha256':hashlib.sha256((c.ROOT/p).read_bytes()).hexdigest()}
                                   for p in methods.ASSET_RECORDS.values()]
    for p in ['article/pipeline/fern_llff3/R2_geometry/manifest_geometry.json',
              'article/pipeline/pptx_assets/manifest_pptx_assets.json',
              'article/pipeline/pptx_assets/manifest_error_heatmaps.json']:
        manifest['sources'].append({'path':p,'sha256':hashlib.sha256((c.ROOT/p).read_bytes()).hexdigest()})
    titles=[]
    for i,s in enumerate(restored.slides,1):
        title='封面' if i==1 else '致谢' if i==15 else next(sh.text for sh in s.shapes if sh.has_text_frame and sh.top<Inches(.7) and sh.text)
        titles.append({'page':i,'title':title,'notes':s.notes_slide.notes_text_frame.text})
    manifest['slide_outline']=titles
    (c.OUT/'manifest_visual.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (c.OUT/'逐页讲稿_15页图文版.txt').write_text('\n\n'.join(f"第 {item['page']:02d} 页｜{item['title']}\n{item['notes']}" for item in titles)+'\n')
    print(json.dumps({'pptx':str(target),'revised_pages':[4,5,6],'unchanged_pages':len(unchanged),
                      'scientific_image_assets':len(methods.ASSET_RECORDS),'original_deck_preserved':True},ensure_ascii=False))


if __name__=='__main__':main()
