#!/usr/bin/env python3
"""Replace only the crowded overview density-control subgraph."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation

from build_pipeline_pptx import (
    FIGURES, NAME, ROOT, Figure, OVERVIEW_DENSITY_ROUTES,
    draw_overview_density_control,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    path = FIGURES / (NAME + '.pptx')
    prs = Presentation(path)
    assert len(prs.slides) == 1
    slide = prs.slides[0]
    backup = FIGURES / 'backups' / (NAME + '_before_density_routing_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    labels = {'Multi-view density control', 'EGD (b)', 'Periodic', 'Native\ncleanup',
              'DPP (c)', 'Late-stage\nevent only', 'Otherwise', 'Same-event protection'}
    nodes = {'Density_control', 'EGD_overview', 'Native_cleanup_overview', 'DPP_overview'}
    prefixes = tuple(name + '_' for name in (*OVERVIEW_DENSITY_ROUTES, 'EGD_to_cleanup'))
    def selected(s):
        return (s.name in nodes or s.name.startswith(prefixes)
                or s.has_text_frame and s.text in labels
                and 1090 < s.left / 15240 < 1680 and 350 <= s.top / 15240 < 521)
    removed = [s for s in slide.shapes if selected(s)]
    assert len(removed) == 27, [(s.name, s.text if s.has_text_frame else '') for s in removed]
    preserved = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if not selected(s)}
    pictures = {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                for s in slide.shapes if s.shape_type == 13}
    for shape in removed:
        shape._element.getparent().remove(shape._element)
    f = Figure()
    f.prs, f.slide = prs, slide
    draw_overview_density_control(f)
    slide.notes_slide.notes_text_frame.text += (
        '\nOverview density-control layout revision: EGD and the following native cleanup are grouped '
        'into a single overview node; the detailed EGD panel still shows their separate order. '
        'Periodic updates enter this node. A scheduled late-event decision sends Yes through DPP and '
        'No through a bypass. Both rejoin at the right and use one return route to Current Gaussians. '
        'The purple upper lane is the same-event protection mask from surviving densification lineage '
        'after native cleanup. It is metadata, not an alternative Gaussian-state flow. '
        'This grouping changes only the drawing, not the schedule or training algorithm.'
    )
    prs.save(path)
    result_slide = Presentation(path).slides[0]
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
    assert not any(s.name == 'Native_cleanup_overview' for s in result_slide.shapes)
    assert any(s.name == 'DPP_event_decision' for s in result_slide.shapes)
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
    manifest['density_overview_revision'] = {
        'backup': str(backup.relative_to(ROOT)), 'removed_elements': [s.name for s in removed],
        'new_elements': f.elements, 'routes': OVERVIEW_DENSITY_ROUTES,
        'all_other_shape_xml_unchanged': len(preserved),
    }
    manifest['bound_connector_endpoints'] = sum(
        n.tag.endswith('}stCxn') or n.tag.endswith('}endCxn') for n in result_slide._element.iter())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    verification = {
        'pptx': str(path), 'backup': str(backup), 'native_shapes': len(result_slide.shapes),
        'unchanged_other_shapes': len(preserved), 'unchanged_picture_placements': len(pictures),
        'removed_elements': len(removed), 'new_elements': len(f.elements),
        'zip_and_connector_checks_passed': True,
    }
    (FIGURES / (NAME + '.density_overview_verification.json')).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + '\n'
    )
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
