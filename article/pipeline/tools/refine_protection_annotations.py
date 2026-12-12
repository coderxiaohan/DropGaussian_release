#!/usr/bin/env python3
"""Simplify only the annotated bottom protection path of the editable figure."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation

from build_pipeline_pptx import FIGURES, NAME, ROOT, Figure, draw_compact_protection_link


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    path = FIGURES / (NAME + '.pptx')
    prs = Presentation(path)
    assert len(prs.slides) == 1
    slide = prs.slides[0]
    backup = FIGURES / 'backups' / (NAME + '_before_compact_protection_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    labels = {
        'Surviving densification lineage', 'Clone: parent + child; split: children',
        'Protected lineage → protection mask', 'This event only; after native cleanup',
        'Same-event protection', 'Prune = candidates − protected   ·   Native cleanup unchanged',
    }
    nodes = {'Surviving_lineage_definition', 'DPP_same_event_protection_mask'}
    def selected(s):
        return (s.name in nodes or s.name.startswith(('EGD_to_DPP_mask_', 'Mask_to_exclusion_'))
                or s.has_text_frame and s.text in labels and s.top / 15240 > 970)
    removed = [s for s in slide.shapes if selected(s)]
    assert len(removed) == 13, [(s.name, s.text if s.has_text_frame else '') for s in removed]
    preserved = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if not selected(s)}
    pictures = {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                for s in slide.shapes if s.shape_type == 13}
    for shape in removed:
        shape._element.getparent().remove(shape._element)
    f = Figure()
    f.prs, f.slide = prs, slide
    draw_compact_protection_link(f)
    slide.notes_slide.notes_text_frame.text += (
        '\nCompact protection-link revision: the bottom row uses two short labels and native icons. '
        'Densified lineage means actual same-event clone parents and children plus split children '
        'that survive native cleanup; it does not mean all surviving Gaussians or every EGD-supported Gaussian. '
        'The purple dashed link transfers an aligned Boolean protection mask, not another Gaussian population. '
        'The four mask cells are a schematic icon, not measured counts or an actual event mask. '
        'The mask only vetoes deletion of protected candidates during this event. '
        'Prune = candidates minus protected; native cleanup and late-stage pruning schedules are unchanged. '
        'These details remain here in the notes instead of repeated footnotes on the figure.'
    )
    prs.save(path)
    out = Presentation(path)
    result_slide = out.slides[0]
    by_id = {s.shape_id: s for s in result_slide.shapes}
    for ident, value in preserved.items():
        assert digest(by_id[ident]._element.xml.encode()) == value, ident
    assert pictures == {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                        for s in result_slide.shapes if s.shape_type == 13}
    ids = [n.get('id') for n in result_slide._element.iter() if n.tag.endswith('}cNvPr')]
    assert len(ids) == len(set(ids))
    for node in result_slide._element.iter():
        if node.tag.endswith('}stCxn') or node.tag.endswith('}endCxn'):
            assert node.get('id') in ids
    with ZipFile(path) as z:
        assert z.testzip() is None
    manifest_path = FIGURES / (NAME + '.assets.json')
    manifest = json.loads(manifest_path.read_text())
    manifest['elements'] = [{
        'name': s.name,
        'kind': 'embedded_picture' if s.shape_type == 13 else 'connector' if s.shape_type == 9
                else 'editable_text' if s.has_text_frame and s.text else 'shape',
        'box_px': [round(v / 15240, 4) for v in (s.left, s.top, s.width, s.height)],
    } for s in result_slide.shapes]
    manifest['compact_protection_revision'] = {
        'backup': str(backup.relative_to(ROOT)), 'removed_elements': [s.name for s in removed],
        'new_elements': f.elements, 'details_preserved_in_notes': True,
        'all_other_shape_xml_unchanged': len(preserved),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    verification = {
        'pptx': str(path), 'backup': str(backup), 'native_shapes': len(result_slide.shapes),
        'unchanged_other_shapes': len(preserved), 'unchanged_picture_placements': len(pictures),
        'removed_elements': len(removed), 'new_elements': len(f.elements),
        'zip_and_connector_checks_passed': True,
    }
    (FIGURES / (NAME + '.protection_verification.json')).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + '\n'
    )
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
