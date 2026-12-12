#!/usr/bin/env python3
"""Remove the overview decision diamond without changing other diagram areas."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation

from build_pipeline_pptx import (
    FIGURES, NAME, ROOT, Figure, OVERVIEW_DENSITY_ROUTES, draw_scheduled_dpp_label,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    path = FIGURES / (NAME + '.pptx')
    prs = Presentation(path)
    assert len(prs.slides) == 1
    slide = prs.slides[0]
    backup = FIGURES / 'backups' / (NAME + '_before_remove_diamond_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    remove_names = {'DPP_event_decision', 'Density_event_label', 'Density_yes_label',
                    'Density_no_label', 'Density_DPP_label'}
    def selected(s):
        return s.name in remove_names or s.name.startswith(('EGD_to_event_', 'Late_DPP_branch_', 'Otherwise_branch_'))
    removed = [s for s in slide.shapes if selected(s)]
    assert len(removed) == 9, [s.name for s in removed]
    preserved = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if not selected(s)}
    pictures = {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                for s in slide.shapes if s.shape_type == 13}
    for s in removed:
        s._element.getparent().remove(s._element)
    f = Figure()
    f.prs, f.slide = prs, slide
    draw_scheduled_dpp_label(f)
    for name in ('Late_DPP_branch', 'Otherwise_branch'):
        f.line(OVERVIEW_DENSITY_ROUTES[name], name=name)
    notes = slide.notes_slide.notes_text_frame
    notes.text = notes.text.replace(
        'Periodic updates enter this node. A scheduled late-event decision sends Yes through DPP and '
        'No through a bypass.',
        'Periodic updates enter this node. DPP is labeled Scheduled only; non-scheduled updates use the bypass.'
    ) + (
        '\nDecision-diamond removal: the Late event?/Yes/No drawing has been replaced with a direct EGD-to-DPP '
        'connection and a Scheduled only label inside DPP. The lower branch bypasses DPP on all other density updates. '
        'The protection mask and native cleanup remain unchanged. No additional algorithmic decision is introduced.'
    )
    prs.save(path)
    result_slide = Presentation(path).slides[0]
    by_id = {s.shape_id: s for s in result_slide.shapes}
    for ident, value in preserved.items():
        assert digest(by_id[ident]._element.xml.encode()) == value, ident
    assert pictures == {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                        for s in result_slide.shapes if s.shape_type == 13}
    assert not any(s.name in remove_names - {'Density_DPP_label'} for s in result_slide.shapes)
    assert any(s.name == 'Density_schedule_label' and s.text == 'Scheduled only' for s in result_slide.shapes)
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
    manifest['removed_decision_revision'] = {
        'backup': str(backup.relative_to(ROOT)), 'removed_elements': [s.name for s in removed],
        'new_elements': f.elements, 'routes': OVERVIEW_DENSITY_ROUTES,
        'all_other_shape_xml_unchanged': len(preserved),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    verification = {
        'pptx': str(path), 'backup': str(backup), 'native_shapes': len(result_slide.shapes),
        'unchanged_other_shapes': len(preserved), 'unchanged_picture_placements': len(pictures),
        'removed_elements': len(removed), 'new_elements': len(f.elements),
        'zip_and_connector_checks_passed': True,
    }
    (FIGURES / (NAME + '.remove_diamond_verification.json')).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
