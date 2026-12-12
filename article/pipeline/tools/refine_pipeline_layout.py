#!/usr/bin/env python3
"""Patch only the requested layout details in the existing editable PPTX.

Preserve all scientific image bytes, positions, other text and routing.
The full builder is updated separately; this does not rebuild the user's deck.
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

from build_pipeline_pptx import ROOT, FIGURES, NAME, INK, px, rgb


ROUTES={
    'Initialization_to_current':[(1046,303),(1110,303)],
    'Density_state_feedback':[(1581,481),(1581,515),(1078,515),(1078,343),(1144,343),(1144,333)],
}
REMOVE={'Removed','DPP_deletion_badge','DPP_deletion_cross'}


def digest(raw):return hashlib.sha256(raw).hexdigest()


def rerouted(shape):return any(shape.name.startswith(prefix+'_') for prefix in ROUTES)


def geometry(shape):
    return shape._element.find('.//a:prstGeom',shape._element.nsmap)


def route(slide,name,points):
    for i,(a,b) in enumerate(zip(points,points[1:])):
        sh=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,px(a[0]),px(a[1]),px(b[0]),px(b[1]))
        sh.name=f'{name}_{i}'
        sh.line.color.rgb=rgb(INK);sh.line.width=Pt(1.7)
        style=sh._element.find('p:style',sh._element.nsmap)
        if style is not None:sh._element.remove(style)
        sh._element.spPr.append(OxmlElement('a:effectLst'))
        if i==len(points)-2:
            end=OxmlElement('a:tailEnd')
            for key,val in {'type':'triangle','w':'med','len':'med'}.items():end.set(key,val)
            sh.line._get_or_add_ln().append(end)


def main():
    path=FIGURES/(NAME+'.pptx')
    prs=Presentation(path);assert len(prs.slides)==1
    slide=prs.slides[0]
    before=digest(path.read_bytes())
    backups=FIGURES/'backups';backups.mkdir(exist_ok=True)
    backup=backups/(NAME+'_before_layout_cleanup_'+before[:10]+'.pptx')
    if not backup.exists():shutil.copy2(path,backup)
    pictures={s.shape_id:(digest(s.image.blob),s.left,s.top,s.width,s.height)
              for s in slide.shapes if s.shape_type==13}
    protected={}
    rounded=[];removed=[]
    for sh in list(slide.shapes):
        g=geometry(sh)
        if rerouted(sh) or sh.name in REMOVE:
            removed.append(sh.name)
            sh._element.getparent().remove(sh._element)
        elif g is not None and g.get('prst')=='roundRect':
            rounded.append(sh.name)
            g.set('prst','rect')
            for child in g:
                if child.tag.endswith('}avLst'):child.clear()
        else:
            protected[sh.shape_id]=digest(sh._element.xml.encode())
    for name,points in ROUTES.items():route(slide,name,points)
    slide.notes_slide.notes_text_frame.text+=(
        '\nLayout-only revision: rounded rectangles converted to rectangles; initialization enters Current directly; '
        'density-update feedback enters Current from its lower edge, separately from the EGD outlet. '
        'The Removed annotation and its small deletion badge were omitted. All scientific images and algorithmic branches are unchanged.'
    )
    prs.save(path)
    out=Presentation(path);s=out.slides[0]
    assert pictures=={sh.shape_id:(digest(sh.image.blob),sh.left,sh.top,sh.width,sh.height)
                      for sh in s.shapes if sh.shape_type==13}
    by_id={sh.shape_id:sh for sh in s.shapes}
    for ident,value in protected.items():assert digest(by_id[ident]._element.xml.encode())==value,ident
    assert not any(geometry(sh) is not None and geometry(sh).get('prst')=='roundRect' for sh in s.shapes)
    assert not any(sh.name in REMOVE for sh in s.shapes)
    assert len([sh for sh in s.shapes if sh.name.startswith('Initialization_to_current_')])==1
    assert len([sh for sh in s.shapes if sh.name.startswith('Density_state_feedback_')])==5
    ids=[node.get('id') for node in s._element.iter() if node.tag.endswith('}cNvPr')]
    assert len(ids)==len(set(ids))
    for node in s._element.iter():
        if node.tag.endswith('}stCxn') or node.tag.endswith('}endCxn'):assert node.get('id') in ids
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert max(Counter(z.namelist()).values())==1
    manifest_path=FIGURES/(NAME+'.assets.json')
    manifest=json.loads(manifest_path.read_text())
    manifest['reference']='article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3.png'
    manifest['output']=str(path.relative_to(ROOT))
    elements=[]
    for sh in s.shapes:
        kind='embedded_picture' if sh.shape_type==13 else 'connector' if sh.shape_type==9 else 'editable_text' if sh.has_text_frame and sh.text else 'shape'
        elements.append({'name':sh.name,'kind':kind,'box_px':[round(v/15240,4) for v in (sh.left,sh.top,sh.width,sh.height)]})
    manifest['elements']=elements
    manifest['layout_revision']={'squared_shapes':rounded,'removed_shapes':removed,
                                  'routes':ROUTES,'backup':str(backup.relative_to(ROOT)),
                                  'scientific_images_preserved':True,'other_shapes_verified':len(protected)}
    manifest['bound_connector_endpoints']=sum(node.tag.endswith('}stCxn') or node.tag.endswith('}endCxn') for node in s._element.iter())
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    result={'pptx':str(path),'backup':str(backup),'native_shapes':len(s.shapes),
            'rectangles_converted':len(rounded),'scientific_picture_placements_unchanged':len(pictures),
            'other_shapes_verified':len(protected),'zip_and_connector_checks_passed':True}
    (FIGURES/(NAME+'.layout_verification.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
