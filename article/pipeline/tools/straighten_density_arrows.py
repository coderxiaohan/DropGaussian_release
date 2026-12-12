#!/usr/bin/env python3
"""Straighten Current -> EGD and omit the separately drawn DPP bypass."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation

from build_pipeline_pptx import FIGURES, NAME, ROOT, PURPLE, Figure, OVERVIEW_DENSITY_ROUTES


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    path = FIGURES / (NAME + '.pptx')
    prs = Presentation(path)
    assert len(prs.slides) == 1
    slide = prs.slides[0]
    backup = FIGURES / 'backups' / (NAME + '_before_straight_arrows_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    def selected(s):
        return s.name == 'Density_periodic_label' or s.name.startswith(
            ('Current_to_EGD_', 'Overview_same_event_mask_', 'Otherwise_branch_'))
    removed = [s for s in slide.shapes if selected(s)]
    assert len(removed) == 10, [s.name for s in removed]
    preserved = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if not selected(s)}
    pictures = {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                for s in slide.shapes if s.shape_type == 13}
    for s in removed:
        s._element.getparent().remove(s._element)
    f = Figure()
    f.prs, f.slide = prs, slide
    f.line(OVERVIEW_DENSITY_ROUTES['Current_to_EGD'], name='Current_to_EGD')
    f.line(OVERVIEW_DENSITY_ROUTES['Overview_same_event_mask'], PURPLE, 1.4, True,
           name='Overview_same_event_mask')
    f.text('Periodic',1100,409,77,19,13,italic=True,name='Density_periodic_label')
    notes = slide.notes_slide.notes_text_frame
    notes.text = notes.text.replace(
        'DPP is labeled Scheduled only; non-scheduled updates use the bypass.',
        'DPP is labeled Scheduled only; the separate bypass is omitted in the latest compact drawing.'
    ).replace(
        'The lower branch bypasses DPP on all other density updates.',
        'Other density updates still skip DPP in training; this bypass is no longer explicitly drawn.'
    ) + (
        '\nStraight-arrow revision: Current Gaussians now connects vertically down into EGD. '
        'The overview no longer draws a separate bypass next to DPP; Scheduled only remains explicit, '
        'so DPP is not implied to run on every update. The bottom solid line is the single state-return path. '
        'The purple mask route starts farther right to stay distinct from the downward input. '
        'Only diagram routing and the Periodic label position changed; training behavior is unchanged.'
    )
    prs.save(path)
    result_slide = Presentation(path).slides[0]
    by_id = {s.shape_id: s for s in result_slide.shapes}
    for ident, value in preserved.items():
        assert digest(by_id[ident]._element.xml.encode()) == value, ident
    assert pictures == {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                        for s in result_slide.shapes if s.shape_type == 13}
    assert not any(s.name.startswith('Otherwise_branch_') for s in result_slide.shapes)
    down = [s for s in result_slide.shapes if s.name.startswith('Current_to_EGD_')]
    assert len(down) == 1 and down[0].begin_x == down[0].end_x
    ids = [n.get('id') for n in result_slide._element.iter() if n.tag.endswith('}cNvPr')]
    assert len(ids) == len(set(ids))
    for n in result_slide._element.iter():
        if n.tag.endswith('}stCxn') or n.tag.endswith('}endCxn'):
            assert n.get('id') in ids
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
    manifest['straight_arrows_revision'] = {
        'backup': str(backup.relative_to(ROOT)), 'removed_elements': [s.name for s in removed],
        'new_elements': f.elements, 'routes': OVERVIEW_DENSITY_ROUTES,
        'all_other_shape_xml_unchanged': len(preserved), 'bypass_omitted_only_in_drawing': True,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    verification = {
        'pptx': str(path), 'backup': str(backup), 'native_shapes': len(result_slide.shapes),
        'unchanged_other_shapes': len(preserved), 'unchanged_picture_placements': len(pictures),
        'removed_elements': len(removed), 'new_elements': len(f.elements),
        'zip_and_connector_checks_passed': True,
    }
    (FIGURES / (NAME + '.straight_arrows_verification.json')).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
