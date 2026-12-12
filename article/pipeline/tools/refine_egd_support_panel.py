#!/usr/bin/env python3
"""Replace the isolated EGD check marks; preserve every other slide object."""
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation

from build_pipeline_pptx import FIGURES, NAME, ROOT, Figure, draw_egd_support_evidence


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    path = FIGURES / (NAME + '.pptx')
    prs = Presentation(path)
    assert len(prs.slides) == 1
    slide = prs.slides[0]
    backup = FIGURES / 'backups' / (NAME + '_before_support_labels_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    old_labels = {'Normalized\ncontribution', '✓', 'bᵢᵥ = 1[qᵢᵥ > ρᵥ]', 'Σᵥ bᵢᵥ ≥ 2'}
    selected = [s for s in slide.shapes if s.has_text_frame and s.text in old_labels
                and 290 <= s.left / 15240 <= 465 and 677 <= s.top / 15240 < 919]
    assert len(selected) == 5, [s.text for s in selected]
    selected_ids = {s.shape_id for s in selected}
    preserved = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if s.shape_id not in selected_ids}
    pictures = {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                for s in slide.shapes if s.shape_type == 13}
    for shape in selected:
        shape._element.getparent().remove(shape._element)
    f = Figure()
    f.prs, f.slide = prs, slide
    draw_egd_support_evidence(f)
    slide.notes_slide.notes_text_frame.text = slide.notes_slide.notes_text_frame.text.replace(
        'Ellipses and green votes are mechanism schematics.',
        'Ellipses and per-view ratio bars are mechanism schematics.'
    ) + (
        '\nEGD support-panel revision: two labeled per-view comparisons replace isolated check marks. '
        'Both rows concern the same Gaussian. q is its high-error contribution divided by its total contribution; '
        'rho is the high-error image-area fraction. Bar lengths are illustrative, not experimental measurements. '
        'A view supports when q > rho (visibility, positive contribution and numerical epsilon omitted in the compact figure). '
        'At least two supporting views and the unchanged native gradient condition are required.'
    )
    prs.save(path)
    out = Presentation(path)
    result_slide = out.slides[0]
    by_id = {s.shape_id: s for s in result_slide.shapes}
    for ident, value in preserved.items():
        assert digest(by_id[ident]._element.xml.encode()) == value, ident
    assert pictures == {s.shape_id: (digest(s.image.blob), s.left, s.top, s.width, s.height)
                        for s in result_slide.shapes if s.shape_type == 13}
    assert not any(s.has_text_frame and s.text == '✓' for s in result_slide.shapes)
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
    manifest['egd_support_revision'] = {
        'backup': str(backup.relative_to(ROOT)), 'schematic_bars_not_measurements': True,
        'removed_labels': [s.text for s in selected], 'new_elements': f.elements,
        'all_other_shape_xml_unchanged': len(preserved),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    verification = {
        'pptx': str(path), 'backup': str(backup), 'native_shapes': len(result_slide.shapes),
        'unchanged_other_shapes': len(preserved), 'unchanged_picture_placements': len(pictures),
        'new_support_elements': len(f.elements), 'zip_and_connector_checks_passed': True,
    }
    (FIGURES / (NAME + '.egd_support_verification.json')).write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + '\n'
    )
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
