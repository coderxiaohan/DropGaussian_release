#!/usr/bin/env python3
"""Structural checks and rendered contact sheets; no source data changes."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'article/midterm'
NAME = '吴晓涵_硕士学位论文中期答辩'


def main():
    p = OUT / (NAME + '.pptx')
    prs = Presentation(p)
    manifest = json.loads((OUT/'midterm_manifest.json').read_text())
    assert len(prs.slides) == 26
    with ZipFile(p) as z:
        assert z.testzip() is None
        assert not [k for k,v in Counter(z.namelist()).items() if v>1]
    for source in manifest['sources']:
        assert hashlib.sha256((ROOT/source['path']).read_bytes()).hexdigest()==source['sha256'],source['path']
    for i,s in enumerate(prs.slides,1):
        assert s.notes_slide.notes_text_frame.text, i
        ids=[el.get('id') for el in s._element.iter() if el.tag.endswith('}cNvPr')]
        assert len(ids)==len(set(ids)),('duplicate shape ids',i)
        for el in s._element.iter():
            if el.tag.endswith('}stCxn') or el.tag.endswith('}endCxn'):
                assert el.get('id') in ids,('missing connector target',i,el.get('id'))
        for sh in s.shapes:
            if sh.has_text_frame and sh.text:
                assert sh.left >= 0 and sh.top >= 0,(i,sh.text)
                assert sh.left+sh.width <= prs.slide_width,(i,sh.text)
                assert sh.top+sh.height <= prs.slide_height,(i,sh.text)
    # Native tables must preserve the exact latest ablation strings.
    tables=[sh.table for sh in prs.slides[15].shapes if sh.has_table]
    assert len(tables)==1
    actual=[[c.text for c in row.cells] for row in tables[0].rows]
    expected=[['Baseline','21.81','0.667','0.296','0.875'],
              ['GCI','22.23','0.697','0.265','0.936'],
              ['GCI + EGD','22.35','0.699','0.266','0.889'],
              ['GCI + EGD + DPP','22.33','0.696','0.264','0.539']]
    assert actual[1:]==expected,actual
    # The full pipeline must retain its original editable object count.
    groups=[sh for sh in prs.slides[22].shapes if sh.shape_type==6]
    assert len(groups)==1 and len(groups[0].shapes)==301
    images=sorted(Path('/tmp/midterm-input-previews').glob('defense-*.png'))
    if len(images)==26:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        for part in range(3):
            batch=images[part*9:(part+1)*9]
            canvas=Image.new('RGB',(1500,3*309+20),'#e8edf4')
            draw=ImageDraw.Draw(canvas)
            for j,img in enumerate(batch):
                im=Image.open(img).convert('RGB'); im.thumbnail((480,270))
                x=10+(j%3)*500; y=12+(j//3)*309
                canvas.paste(im,(x,y))
                draw.text((x+4,y+274),f'{part*9+j+1:02d}',font=font,fill='#082b66')
            canvas.save(OUT/f'总览_{part+1}.png')
    result={'slides':26,'source_hashes_unchanged':True,'zip_relationship_package_valid':True,
            'all_slide_notes_present':True,'latest_ablation_values_exact':True,
            'full_pipeline_native_shapes':301,'connector_targets_valid':True,'rendered_previews':len(images)}
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
